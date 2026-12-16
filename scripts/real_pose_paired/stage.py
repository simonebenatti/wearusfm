"""Run one stage in its frozen checkout and attest its immediate predecessor."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .launch import PLAN, REPO

OUTPUT = {"preflight": ("preflight", "manifest.json"), "benchmark": ("benchmark", "benchmark.json"),
          "infer": ("inference", "inference.json"), "analysis": ("analysis", "analysis.json")}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def invocation(stage, root):
    pre = str(root / "preflight")
    if stage == "preflight":
        return ["-m", "real_pose_paired.preflight", "--out", pre]
    if stage == "benchmark":
        return ["-m", "real_pose_paired.inference", "benchmark", "--manifest-dir", pre, "--out", str(root / "benchmark")]
    if stage == "infer":
        return ["-m", "real_pose_paired.inference", "infer", "--manifest-dir", pre, "--benchmark",
                str(root / "benchmark" / "benchmark.json"), "--out", str(root / "inference")]
    if stage == "analysis":
        return ["-m", "real_pose_paired.analysis", "--preflight", pre, "--inference", str(root / "inference"),
                "--out", str(root / "analysis")]
    raise ValueError(f"unknown stage {stage}")


def verify_predecessor(root, stage, plan, sha, plan_hash):
    prior = plan["stages"][stage]["after"]
    if prior == "checkout":
        return None  # code_dir_setup has checked HEAD, clean state and immutable permissions
    path = root / "receipts" / (prior + ".json")
    receipt = json.loads(path.read_text())
    output = root.joinpath(*OUTPUT[prior])
    expected = {"complete": True, "stage": prior, "logical_id": plan["stages"][prior]["id"],
                "code_sha": sha, "plan_sha256": plan_hash, "result_sha256": digest(output)}
    for field, value in expected.items():
        if receipt.get(field) != value:
            raise ValueError(f"{prior} receipt mismatch: {field}")
    return digest(path)


def run(stage):
    plan_path = REPO / PLAN
    plan = json.loads(plan_path.read_text())
    plan_hash = digest(plan_path)
    sha = os.environ["WEARUSFM_CODE_SHA"]
    job = plan["stages"][stage]
    if os.environ["SLURM_JOB_NAME"] != job["id"] or int(os.environ["SLURM_CPUS_PER_TASK"]) != job["cpus"]:
        raise ValueError("SLURM job name or CPU allocation differ from plan")
    root = Path(plan["work"]) / "wearusfm_runs/results" / plan["campaign"]
    job_id = os.environ["SLURM_JOB_ID"]
    receipt_dir = root / "receipts"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = receipt_dir / (stage + ".json")
    output = root.joinpath(*OUTPUT[stage])
    if output.parent.exists() or receipt_path.exists():
        raise FileExistsError(f"output/receipt already exists for {stage}")
    prior_sha = verify_predecessor(root, stage, plan, sha, plan_hash)
    base = dict(stage=stage, code_sha=sha, plan_sha256=plan_hash, logical_id=job["id"], slurm_job_id=job_id,
                previous_receipt_sha256=prior_sha, started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    start = time.monotonic()
    try:
        subprocess.run([sys.executable, *invocation(stage, root)], check=True)
        base.update(complete=True, result=str(output.relative_to(root)), result_sha256=digest(output))
    except Exception as exc:
        base.update(complete=False, error=str(exc))
        raise
    finally:
        base["elapsed_seconds"] = time.monotonic() - start
        # A partial receipt cannot validate the next stage.
        temp = receipt_path.with_suffix("." + job_id + ".tmp")
        with temp.open("x") as f:
            json.dump(base, f, sort_keys=True, indent=2)
            f.write("\n")
        os.link(temp, receipt_path)
        temp.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=list(OUTPUT))
    run(parser.parse_args().stage)
