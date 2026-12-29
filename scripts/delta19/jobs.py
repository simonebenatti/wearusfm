"""Run one pre-registered DELTA19 task. This module never submits jobs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

from release import eval19618_jobs as prior
from release.contrastive_long_jobs import SCRATCH, WORK, identity, read, write

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = "delta19-20261229"
CHECKOUT = WORK / "wearusfm_campaigns" / CAMPAIGN
DEST = SCRATCH / "wearusfm_runs" / CAMPAIGN
REFERENCE = SCRATCH / "wearusfm_runs/results/contrastive-eval19618-20261216/C0-pose"
C0 = WORK / "wearusfm_runs/archive/contrastive_targets_long_20261203/C0/19618"
DELTA = WORK / "wearusfm_runs/archive/backbone_delta_20261217/train-start"
EVIDENCE = ROOT / "results/infra/backbone_delta_20261217"
CE19 = ROOT / "results/infra/contrastive_targets_20261118/evaluation_19618_20261216/pose_execution_20261216"
C0_CODE = "be9aef3169bc55926a33b9ab3bd73696f92c4ad4"
C0_SHA = "19d8ed21cd147fb2a116c6417e033b1a7399d189e34a8509d0a194409a99cd58"
DELTA_SHA = "3f85ff17e8a5c5444da24391a3e50c8ab59935f91dca9f389366e5335548830e"
C0_PHASE = "e35c56eb7a41b1d6fea973fe6f733aede2dccb1a12e9c76b477fc7b2e88a5168"
DELTA_PHASE = "e452cab7d99792a15e29e76676bc02d94476d36c117fc0659f6beba214da27b5"
HISTORY = {"67014911": "CONTRAST-LONG-C0-19618-20261203", "421898": "DELTA-train-start-20261217",
           "110271": "CE19-C0-pose-20261216", "110549": "CE19-C0-ridge-20261216"}


def spec(name, cpu, gpu, mem, wall, parent):
    return dict(id=f"DELTA19-{name}-20261229", cpu=cpu, gpu=gpu, mem_gib=mem, wall_s=wall,
                partition="boost_usr_prod" if gpu else "lrd_all_serial", parent=parent)


JOBS = {
    "checkout": spec("checkout", 4, 0, 2, 240, None),
    "verify": spec("verify", 2, 0, 30, 900, "checkout"),
    "extract": spec("extract", 8, 1, 100, 7200, "verify"),
    "paired": spec("paired", 2, 0, 30, 2700, "extract"),
    "ridge": spec("ridge", 8, 0, 30, 2700, "extract"),
}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def pinned(path, sha):
    require(not path.is_symlink() and identity(path)["sha256"] == sha, f"invalid pin: {path}")


def check_parent(root, arm, number, phase_pin, checkpoint_pin):
    path = root / "phase_receipt.json"
    pinned(path, phase_pin)
    r = read(path)
    require(not (root / "STOP").exists() and
            (r["arm"], r["slurm_job_id"], r["endpoint"], r["status"], r["errors"]) ==
            (arm, number, 19618, "PASSED", []), "wrong training receipt")
    require(r["files"]["checkpoint.pt"]["sha256"] == checkpoint_pin, "wrong checkpoint")
    for name, pin in r["files"].items():
        require(Path(name).name == name and not (root / name).is_symlink() and
                identity(root / name) == pin, "training artifact changed: " + name)
    return r


def check_cache(full):
    pinned(CE19 / "products.json", "e028fd1d23845b16c2680485a27f27d99ac8bca017a4e6b01ae9edbd43e889b1")
    products = read(CE19 / "products.json")
    pins = products["C0-pose"]
    for name, sha in pins.items():
        if full or name != "train_subset.npz":
            pinned(REFERENCE / name, sha)
    pinned(CE19 / "analysis/C0-ridge/report.json", products["C0-ridge"]["report.json"])
    return pins


def origins():
    """Recreate both cumulative fingerprints from the verified training logs."""
    import hashlib
    from itertools import zip_longest

    ref = read(EVIDENCE / "panel_interim_20261229/panel.json")
    hashes = ref["hashes"]["origin_sessions.json"]
    # C0 and DELTA session indices were compared before the panel report.
    # Their SHA-256s match. Decode both using the frozen DELTA copy.
    require(hashes["C0"] == hashes["DELTA"], "different historical session indices")
    pinned(DELTA / "origin_sessions.json", hashes["DELTA"])
    names = read(DELTA / "origin_sessions.json")
    h = hashlib.sha256()
    got, n = {}, 0
    with (C0 / "metrics.jsonl").open("rb") as control, (DELTA / "metrics.jsonl").open("rb") as candidate:
        for n, (left, right) in enumerate(zip_longest(control, candidate), 1):
            require(left and right, "missing training step")
            a, b = json.loads(left), json.loads(right)
            require(n == a["step"] == b["step"] and a["lr"] == b["lr"]
                    and len(a["origin"]) == 32 and a["origin"] == b["origin"], f"P-1: step {n}")
            origins = [(names[k], trial, start) for k, trial, start in a["origin"]]
            h.update((json.dumps(origins, separators=(",", ":")) + "\n").encode())
            if n in (5000, 19618):
                got[str(n)] = dict(windows=32*n, ordered_origins_sha256=h.hexdigest())
    require(n == 19618 and got == ref["origins"], "P-1: historical stream differs")
    return got


def training():
    c = check_parent(C0, "C0", "67014911", C0_PHASE, C0_SHA)
    d = check_parent(DELTA, "DELTA", "421898", DELTA_PHASE, DELTA_SHA)
    base, tested = (read(p / "config.json") for p in (C0, DELTA))
    require(tested["model"].pop("temporal_delta") is True and base == tested, "recipe drift")
    return {"C0": len(c["files"]), "DELTA": len(d["files"]), "origins": origins()}


def sources():
    from release import eval19618_extract as x
    plan, refs = x._plan(), x._references("pose")
    states = x.check_inputs("pose")
    selections, inventory = x._sources("pose", plan, refs)
    current = {"count": len(inventory), "stat_sha256": x.state_sha256(inventory), "unchanged": True}
    require(current == read(REFERENCE / "receipt.json")["raw_inputs"], "CE19 input inventory changed")
    return plan, refs, states, selections, current


def verify():
    from release import eval19618_extract as x
    require(sorted(prior.sacct(HISTORY.keys())) ==
            sorted(f"{k}|{v}|COMPLETED|0:0" for k, v in HISTORY.items()), "historical accounting")
    files = training()
    pins = check_cache(True)
    x.validate_receipt(REFERENCE, "C0", "pose", C0_SHA, C0_CODE)
    _, refs, states, _, inputs = sources()
    for key, path in x._paths(REFERENCE, "pose").items():
        x._pose_cache(path, x._details(refs[key], "pose", C0 / "checkpoint.pt", C0_CODE))
    from delta19.extract import load_delta
    from delta19.diagnostics import preflight
    _, guard = load_delta(states)
    panel = preflight(DELTA / "checkpoint.pt")
    x.P.check_unchanged(states)
    return dict(files=files, pins=pins, inputs=inputs, delta_teacher=guard, diagnostic_panel=panel)


def previous(parent, number, sha, review):
    require(number.isdecimal(), "invalid SLURM parent")
    expected = [f"{number}|{JOBS[parent]['id']}|COMPLETED|0:0"]
    for i in range(4):
        if prior.sacct([number]) == expected:
            break
        if i == 3:
            raise ValueError("parent accounting")
        time.sleep(5)
    if parent == "checkout":
        return
    folder = DEST / parent
    rec = read(folder / "passed.json")
    require((rec["cell"], rec["job"], rec["code"], rec["review"], rec["spec"], rec["status"]) ==
            (parent, number, sha, review, JOBS[parent], "PASSED"), "foreign parent receipt")
    require(rec["files"] == prior.inventory(folder / "out"), "parent products changed")


def execute(cell, parent_job):
    import shutil
    sha = os.environ["WEARUSFM_CODE_SHA"]
    review = os.environ["DELTA19_REVIEW"]
    require(ROOT == CHECKOUT and sha == os.environ["EXPECTED_SHA"] and
            all(re.fullmatch("[a-f0-9]{40}", v) for v in (sha, review)), "wrong checkout")
    spec = JOBS[cell]
    job = os.environ["SLURM_JOB_ID"]
    info = subprocess.check_output(["scontrol", "show", "job", "-o", job], text=True, timeout=30)
    prior.check_allocation(spec, job, info)
    dest = DEST / cell
    dest.mkdir(parents=True, exist_ok=False)
    out = dest / "out"
    out.mkdir()
    started = time.monotonic()
    record = dict(cell=cell, job=job, code=sha, review=review, spec=spec, parent=parent_job)
    write(dest / "start.json", record)
    try:
        require(shutil.disk_usage(dest).free >= 12 * 2**30, "low temporary space")
        previous(spec["parent"], parent_job, sha, review)
        if cell == "verify":
            result = verify()
        elif cell == "extract":
            from delta19.extract import run
            result = run(out, sha, started)
        else:
            cache = DEST / "extract/out"
            if cell == "paired":
                from delta19.analyze import analyze
                check_cache(False)
                result = analyze(REFERENCE / "val.npz", cache / "val.npz")
            elif cell == "ridge":
                from delta19.ridge import run
                result = run(cache / "train_subset.npz", cache / "val.npz", out)
            else:
                raise ValueError("unplanned analysis")
            if cell == "paired":
                check_cache(False)
            previous("extract", parent_job, sha, review)
        write(out / "report.json", result)
        write(dest / "passed.json", {**record, "status": "PASSED", "files": prior.inventory(out),
                                     "seconds": time.monotonic() - started})
    except Exception as exc:
        write(dest / "failed.json", {**record, "error": str(exc), "type": type(exc).__name__})
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cell", choices=[k for k in JOBS if k != "checkout"])
    p.add_argument("parent_job")
    args = p.parse_args()
    execute(args.cell, args.parent_job)
