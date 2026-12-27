"""Fit two paired readers on train only, then evaluate the fixed validation panel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np
import torch

from . import data, reader, metrics
from .launch import CAMPAIGN, PLAN, REPO, WORK, check_release


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def prepare(panel, split):
    segments = data.chains(panel["meta"])
    users = {row["user"] for row in panel["meta"]}
    with_history = {panel["meta"][seq[0]]["user"] for seq in segments if len(seq) > 1}
    facts = (len(panel["meta"]) - len(segments), len(with_history))
    if facts != {"train": (528, 30), "val": (3908, 15)}[split]:
        raise ValueError("unexpected transition count")
    return segments, users


def main(out):
    started = time.monotonic()
    release = os.environ["WEARUSFM_CODE_SHA"]
    job = os.environ["SLURM_JOB_ID"]
    if (out != Path(WORK) / "wearusfm_runs/results" / CAMPAIGN or not job.isdigit()
            or not re.fullmatch("[0-9a-f]{40}", release) or release != os.environ["EXPECTED_SHA"]
            or REPO != Path(os.environ["WEARUSFM_CODE_DIR"]) or Path.cwd() != REPO):
        raise ValueError("unexpected deployment")
    check_release(json.loads((REPO / PLAN).read_bytes()))
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train = data.load("train")
    segments, train_users = prepare(train, "train")
    norm = reader.normalize(train["features"])
    audit = {"train": train["audit"]}
    nets, fits = {}, {}
    for arm in ("reset", "memory"):
        nets[arm], fits[arm] = reader.fit(train, segments, norm, arm == "memory")
        print("fit", arm, fits[arm]["updates"], fits[arm]["final"], flush=True)
    if any(fits["reset"][k] != fits["memory"][k] for k in ("init", "updates", "order", "parameters")):
        raise ValueError("unpaired arms")
    del train
    torch.save(dict(normalization=tuple(map(torch.from_numpy, norm)),
                    **{k: v.state_dict() for k, v in nets.items()}), out / "readers.pt")
    val = data.load("val")
    groups, val_users = prepare(val, "val")
    if not val_users.isdisjoint(train_users):
        raise ValueError("held-out user leakage")
    audit["val"] = val["audit"]
    pred = {"native": np.zeros((len(val["meta"]), 20))}
    for arm in ("memory", "off", "reset"):
        model = nets["memory" if arm == "off" else arm]
        pred[arm] = reader.predict(model, val["features"], groups, norm, arm == "memory")
    result = metrics.measure(val, groups, pred)
    if abs(result["all"]["estimates"]["native"]["mean"] - audit["val"]["native_macro_mae_deg"]) > 1e-8:
        raise ValueError("native MAE mismatch")
    save(out / "report.json", result)
    save(out / "audit.json", audit)
    save(out / "fits.json", fits)
    files = ("report.json", "audit.json", "fits.json", "readers.pt")
    save(out / "receipt.json", dict(campaign=CAMPAIGN, status="complete", code_sha=release,
                                    plan_sha256=sha(REPO / PLAN), job_id=job, split="val", official_test=False,
                                    torch=torch.__version__, numpy=np.__version__, cpu_threads=torch.get_num_threads(),
                                    elapsed_s=time.monotonic()-started, seed=reader.SEED, epochs=reader.EPOCHS,
                                    bootstrap=dict(unit="user", seed=metrics.SEED, draws=metrics.N_BOOT),
                                    artifacts={f: sha(out / f) for f in files}))
    print("MEMORY_COMPLETE", job, sha(out / "receipt.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    main(cli.parse_args().out)
