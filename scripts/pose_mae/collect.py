"""Run P1 and P2 once in a released CPU checkout. No inference or model fitting."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import time

import numpy as np

from scripts.trajectory_pose import panel
from . import metadata, p1, p2
from .launch import CAMPAIGN, PLAN, REPO, STAGES, WORK, check_release


def _write(path, obj):
    data = (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(data)
    return dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def _check_parity(descriptive, diagnostics, audit):
    full = descriptive["all"]
    if (full["users"], full["windows"], full["supported_windows"], full["elements"]) != (
            15, 18548, 16647, 41195100):
        raise ValueError("unexpected full-panel support")
    if sum(g["elements"] for g in descriptive["by_condition"].values()) != full["elements"]:
        raise ValueError("condition coverage")
    for system in ("fm", "raw", "ema"):
        if not np.isclose(full["models"][system]["macro_deg"],
                          audit["crop_parity"][system]["mae_all_deg"], rtol=0, atol=1e-8):
            raise ValueError("MAE mismatch for " + system)
    oracle = diagnostics["window_oracle"]["per_user"]
    if set(oracle) != set(full["per_user"]):
        raise ValueError("P1 and P2 have different users")
    for u, row in full["per_user"].items():
        if (oracle[u]["elements"] != row["elements"] or
                abs(oracle[u]["mae"]["fm"] - row["mae_deg"]["fm"]) > 1e-8):
            raise ValueError("P1 and P2 have different baselines for " + u)


def _paths():
    manifest = panel._anchor("preflight/manifest.json")["inputs"]
    temp = panel._anchor("prediction_arrays_WORK.json")
    files = {name: Path(temp[name]["path"]) for name in ("raw_rad.npy", "ema_rad.npy")}
    files["val.npz"] = Path(manifest["cache_val"]["path"])
    return files, Path(manifest["pose_stats"]["path"]), Path(manifest["csv"]["path"])


def _collect(out, sha, job_id):
    start = time.monotonic()
    files, stats, csv = _paths()
    out.mkdir(exist_ok=False, parents=True)
    # The original reader expects one directory. Link the three fixed inputs,
    # leaving no raw data in the result and never duplicating the latent cache.
    with TemporaryDirectory(dir=out) as folder:
        for name, path in files.items():
            (Path(folder) / name).symlink_to(path)
        data, audit = panel.load(Path(folder), stats)
    labels, audit["metadata"] = metadata.conditions(csv, data["rows"])
    means = json.loads(stats.read_bytes())["all"]["mean"]
    panel._verify(stats, audit["inputs"]["pose_stats.json"])
    descriptive = p1.analyze(data, labels, np.rad2deg(np.asarray(means, dtype=np.float64)))
    diagnostics = p2.analyze(data)
    _check_parity(descriptive, diagnostics, audit)
    evidence = {k + ".json": _write(out / (k + ".json"), obj)
                for k, obj in (("audit", audit), ("p1", descriptive), ("p2", diagnostics))}
    receipt = dict(status="complete", campaign=CAMPAIGN, code_sha=sha, job_id=job_id,
                   plan_sha256=hashlib.sha256((REPO / PLAN).read_bytes()).hexdigest(),
                   criteria_commit="b684ed125494b67ab32de686a0765be21b46894c",
                   split="val", official_test=False, artifacts=evidence,
                   bootstrap=dict(unit="user", seed=p1.SEED, draws=p1.DRAWS),
                   numpy=np.__version__, python=platform.python_version(),
                   wall_seconds=time.monotonic() - start)
    # A missing receipt invalidates the run even when individual files exist.
    print(json.dumps(_write(out / "receipt.json", receipt)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", action="store_true", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    check_release(json.loads((REPO / PLAN).read_bytes()))
    sha = os.environ["WEARUSFM_CODE_SHA"]
    if (REPO != Path(WORK) / "wearusfm_campaigns" / CAMPAIGN or
            args.out != Path(WORK) / "wearusfm_runs/results" / CAMPAIGN or
            sha != os.environ["EXPECTED_SHA"] or os.environ["SLURM_JOB_NAME"] != STAGES["analysis"]["id"]):
        raise ValueError("expected the frozen campaign checkout, job and dedicated output")
    _collect(args.out, sha, os.environ["SLURM_JOB_ID"])


if __name__ == "__main__":
    main()
