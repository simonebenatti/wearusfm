"""Verify the copied CPU result, including the release and the independent P1/P2 counts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from .collect import _check_parity
from .launch import CAMPAIGN, REPO, PLAN
from .p2 import verdict


def verify(folder, sha, job_id, receipt_sha):
    data = (folder / "receipt.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != receipt_sha:
        raise ValueError("receipt digest differs from the job log")
    receipt = json.loads(data)
    if (receipt["status"] != "complete" or receipt["split"] != "val" or
            receipt["campaign"] != CAMPAIGN or receipt["official_test"] is not False or
            receipt["code_sha"] != sha or receipt["job_id"] != job_id):
        raise ValueError("wrong campaign, job, commit or split")
    plan = subprocess.check_output(["git", "show", f"{sha}:{PLAN}"], cwd=REPO)
    if (json.loads(plan)["status"] != "released" or
            receipt["plan_sha256"] != hashlib.sha256(plan).hexdigest()):
        raise ValueError("wrong plan")
    files = {}
    for name in ("audit.json", "p1.json", "p2.json"):
        content = (folder / name).read_bytes()
        if receipt["artifacts"][name] != dict(bytes=len(content), sha256=hashlib.sha256(content).hexdigest()):
            raise ValueError("artifact digest mismatch " + name)
        files[name] = json.loads(content)
    audit, desc, diag = (files[name] for name in ("audit.json", "p1.json", "p2.json"))
    if audit["status"] != "passed" or audit["metadata"]["status"] != "passed":
        raise ValueError("incomplete audit")
    _check_parity(desc, diag, audit)
    checks = {"window": diag["window_oracle"], "cross4": diag["B"]["other_session"]["4"],
              "initial": diag["C"]["one"]}
    for kind, group in checks.items():
        if verdict(kind, group["ci95_deg"], group["users"]) != group["decision"]:
            raise ValueError("decision mismatch " + kind)
    return {k: g["decision"] for k, g in checks.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("sha")
    cli.add_argument("job_id")
    cli.add_argument("receipt_sha")
    print(json.dumps(verify(**vars(cli.parse_args()))))
