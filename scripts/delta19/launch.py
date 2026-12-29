"""Print a plan or prepare a single review-gated invocation. No submissions."""
import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import re
import subprocess
import time

from backbone_delta_jobs import PREPARER, check_review
from delta19.jobs import CAMPAIGN, CHECKOUT, ROOT, SCRATCH, HISTORY, JOBS, read, require
from release.contrastive_long_jobs import duration

REVIEW = "docs/reviews/claude_review_delta19_paired_20261229.md"
SCRIPT = "scripts/slurm/delta19.sbatch"
DEADLINE = "2027-01-06T23:30:00"


def matrix():
    return dict(campaign=CAMPAIGN, deadline_cet=DEADLINE, jobs=JOBS,
                gpu_hours=sum(j["gpu"]*j["wall_s"] for j in JOBS.values()) / 3600,
                cpu_hours=sum(j["cpu"]*j["wall_s"] for j in JOBS.values()) / 3600)


def release(sha, review):
    require(all(re.fullmatch("[0-9a-f]{40}", h) for h in (sha, review)), "full release and review SHA required")
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip() == sha and
            not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT),
            "candidate must be clean and at the approved SHA")
    check_review(sha, review + ":" + REVIEW)
    text = subprocess.check_output(["git", "show", f"{review}:{REVIEW}"], cwd=ROOT, text=True)
    require([line for line in text.splitlines() if line.startswith("APPROVED ")] == ["APPROVED " + sha],
            "ambiguous approval")


def parents(ledger, cell, sha, review):
    require(not os.path.lexists(ledger / JOBS[cell]["id"]), "existing ID, reconcile instead of submitting")
    if cell == "checkout":
        require(not any(os.path.lexists(ledger / spec["id"]) for spec in JOBS.values()), "already started")
        return HISTORY.copy()
    result = {}
    parent = JOBS[cell]["parent"]
    while parent:
        name = JOBS[parent]["id"]
        record = read(ledger / name / "state.json")
        number = str(record["job_slurm"])
        require((record["id"], record["agente"], record["campagna"], record["codice_sha"], record["stato"]) ==
                (name, "gpt", CAMPAIGN, sha, "sottomesso") and number.isdecimal() and number not in result,
                "wrong ledger predecessor")
        require(any(f"DELTA19_REVIEW={review}" in arg.split(",") for arg in record["sbatch"]),
                "review changed since first job")
        result[number] = name
        parent = JOBS[parent]["parent"]
    return result


def accounting(ids, cell, path):
    require(0 <= time.time() - path.stat().st_mtime <= 300, "refresh accounting")
    active = []
    remaining = ids.copy()
    for line in path.read_text().splitlines():
        number, name, state, exitcode = line.split("|")
        require(remaining.pop(number, None) == name and exitcode == "0:0", "foreign, duplicate or failed job")
        if state == "COMPLETED":
            continue
        require(cell in ("paired", "ridge") and name == JOBS["extract"]["id"]
                and state in ("PENDING", "RUNNING"), "predecessor not eligible")
        active.append(name)
    require(not remaining, "incomplete accounting")
    return active


def render_args(cell, sha, review, ids, active):
    spec = JOBS[cell]
    args = ["python3", "scripts/submit_job.py", "--id", spec["id"], "--agente", "gpt",
            "--campagna", CAMPAIGN, "--gpu-ore", str(spec["gpu"] * spec["wall_s"] / 3600)]
    if cell == "checkout":
        args += ["--script-stdin", "scripts/slurm/campaign_checkout.sbatch"]
    for name in active:
        args += ["--dopo", name]
    args += ["--", "--no-requeue", "--deadline=" + DEADLINE, f"--cpus-per-task={spec['cpu']}", f"--mem={spec['mem_gib']}G",
             "--time=" + duration(spec["wall_s"]), "--partition=" + spec["partition"],
             f"--output={SCRATCH}/wearusfm_runs/%x_%j.out", f"--error={SCRATCH}/wearusfm_runs/%x_%j.err"]
    if cell == "checkout":
        return args + [f"--export=ALL,CAMPAIGN={CAMPAIGN},CAMPAIGN_SHA={sha},EXPECTED_SHA={sha},DELTA19_REVIEW={review}"]
    if active:
        args.append("--kill-on-invalid-dep=yes")
    if spec["gpu"]:
        args += ["--gres=gpu:1", "--qos=normal"]
    parent, = [num for num, name in ids.items() if name == JOBS[spec["parent"]]["id"]]
    return args + [f"--export=ALL,CODE_DIR={CHECKOUT},EXPECTED_SHA={sha},DELTA19_REVIEW={review}",
                   str(CHECKOUT / SCRIPT), cell, parent]


def prepare(args):
    release(args.sha, args.review)
    end = datetime.fromisoformat(DEADLINE).replace(tzinfo=timezone(timedelta(hours=1)))
    require(time.time() + JOBS[args.cell]["wall_s"] < end.timestamp(), "insufficient time before account close")
    ids = parents(Path.home() / "wearusfm_local/jobs", args.cell, args.sha, args.review)
    if args.action == "parents":
        return dict(sacct_ids=",".join(ids), jobs=ids)
    active = accounting(ids, args.cell, args.accounting)
    cmd = render_args(args.cell, args.sha, args.review, ids, active)
    return json.loads(subprocess.check_output(["python3", PREPARER, str(ROOT), args.sha, "--", *cmd]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("matrix")
    for action in ("parents", "command"):
        p = sub.add_parser(action)
        p.add_argument("cell", choices=JOBS)
        p.add_argument("--sha", required=True)
        p.add_argument("--review", required=True)
        if action == "command":
            p.add_argument("--accounting", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(matrix() if args.action == "matrix" else prepare(args), indent=2))
