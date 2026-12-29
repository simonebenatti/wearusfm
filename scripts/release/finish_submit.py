"""Render only. All launches use the shared Mac submitter after application-level gates."""
import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from release import finish_review as review
from release import contrastive_extension_jobs as base
from release.finish_review import CAMPAIGN, CELLS, LEAD, REC_JOB, REC_ID
from release.contrastive_long_jobs import read, duration, SCRATCH, WORK

CHECKOUT = WORK / "wearusfm_campaigns" / CAMPAIGN
RUNS = SCRATCH / "wearusfm_runs" / CAMPAIGN
ARCHIVE = WORK / "wearusfm_runs/archive" / CAMPAIGN
ALL = ("checkout", *CELLS)
PREPARER = "/Users/simonebenatti/dev/wearusfm/scripts/mac_launcher_command.py"


def job_id(cell):
    if cell not in ALL:
        raise ValueError("outside the five remaining segments")
    return f"CONTRAST-FIN-{cell}-20261229"


def allocation(cell):
    data = review.budget()
    return data["checkout"] if cell == "checkout" else data["cells"][cell]


def check_window(cell, now):
    data = allocation(cell)
    end = datetime.fromisoformat(data["deadline"]).replace(tzinfo=timezone(timedelta(hours=1)))
    if now >= end.timestamp() - data["wall_s"]:
        raise ValueError("latest safe start exceeded")


def ledger_job(ledger, cell, deploy):
    name = job_id(cell)
    record = read(ledger / name / "state.json")
    number = str(record["job_slurm"])
    if ((record["id"], record["campagna"], record["agente"], record["codice_sha"], record["stato"]) !=
            (name, CAMPAIGN, review.OPERATOR, deploy, "sottomesso") or not number.isdecimal()):
        raise ValueError("wrong campaign, submission or operator")
    return number


def needs_lead(cell):
    return cell in ("CN-49046", "CR-49046")


def required_jobs(ledger, cell, deploy):
    job_id(cell)
    # A previous or ambiguous reservation in either naming scheme is terminal.
    if os.path.lexists(ledger / job_id(cell)):
        raise ValueError("ID already used, reconcile first")
    for name in CELLS:
        if os.path.lexists(ledger / base.job_id(name)):
            raise ValueError("legacy submission exists: overlapping release")
        if cell == "checkout" and os.path.lexists(ledger / job_id(name)):
            raise ValueError("campaign already used")
    rec = read(ledger / REC_ID / "state.json")
    if (rec["id"], rec["codice_sha"], str(rec["job_slurm"]), rec["stato"]) != (
            REC_ID, review.REC_DEPLOY, REC_JOB, "sottomesso"):
        raise ValueError("wrong recovery ledger")
    required = {REC_ID: REC_JOB}
    if cell != "checkout":
        required[job_id("checkout")] = ledger_job(ledger, "checkout", deploy)
        arm, end = CELLS[cell]
        if end == 39237:
            required[base.old.job_id(arm + "-19618")] = base.binding.PARENT_JOBS[arm]
        if needs_lead(cell):
            for item in (arm + "-39237", LEAD):
                required[job_id(item)] = ledger_job(ledger, item, deploy)
    if len(set(required.values())) != len(required):
        raise ValueError("ambiguous SLURM numbers")
    return required


def accounting_ok(required, path):
    if not path or not 0 <= time.time() - path.stat().st_mtime <= 300:
        raise ValueError("refresh accounting")
    lines = path.read_text().splitlines()
    if len(lines) != len(required):
        raise ValueError("wrong number of accounting rows")
    for name, number in required.items():
        valid = [f"{number}|{name}|COMPLETED|0:0"]
        if name == job_id(LEAD):
            valid.append(f"{number}|{name}|RUNNING|0:0")
        if sum(row in valid for row in lines) != 1:
            raise ValueError(f"{name} not admitted in accounting")


def login_record(cell, sha, number, receipt, checkpoint, result, lead):
    arm, end = CELLS[cell]
    return {"cell": cell, "deployment_commit": sha, "parent_job": number, "parent_receipt": receipt,
            "parent_checkpoint": checkpoint, "recovery_receipt": review.REC_PHASE,
            "lead": lead, "runner": result}


def runner_ok(cell, result):
    arm, end = CELLS[cell]
    expected = {"recipe_valid": True, "release_valid": True, "execution_started": False,
                "source_sha256": review.recovery.TRAINER, "config_sha256": base.recipe_hashes()[f"{arm}.{end}.config.json"]}
    if json.dumps(result, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("wrong runner dry run")


def check_lead(proof, sha, number):
    if ((proof["cell"], proof["arm"], proof["endpoint"], proof["deployment_commit"],
         proof["slurm_job_id"], proof["status"], proof["update"]) !=
            (LEAD, "C0", 49046, sha, number, "FIRST_UPDATE_VERIFIED", 39238)
            or proof["prefix_sha256"] != read(ROOT / review.AREA / "parents/C0-39237.json")["files"]["metrics.jsonl"]["sha256"]):
        raise ValueError("wrong first decay update")
    layout = proof["O-A"]
    observed = read(ROOT / review.AREA / "parents/C0-39237.json")["observations"]["O-A"]
    if layout != {**observed, "updates": [*observed["updates"], 39238]}:
        raise ValueError("wrong first decay layout")
    for key, prefix in (("O-C", "ddp_resume_warmup.step0039238"), ("profiles", "numeric_profile.resume49046")):
        if (set(proof[key]) != {f"{prefix}.rank{i}.json" for i in range(4)}
                or any(not re.fullmatch("[0-9a-f]{64}", s) for s in proof[key].values())):
            raise ValueError("four phase-specific receipts and profiles required")


def validate_login(cell, signed, jobs, data):
    sha = signed["deployment_commit"]
    arm, end = CELLS[cell]
    if needs_lead(cell):
        number = jobs[job_id(arm + "-39237")]
        check_lead(data["lead"], sha, jobs[job_id(LEAD)])
        receipt, checkpoint = data["parent_receipt"], data["parent_checkpoint"]
        historical = {v for pins in signed["parent_pins"].values() for v in pins.values()}
        historical |= {review.REC_CP, review.REC_PHASE}
        if (not all(re.fullmatch("[0-9a-f]{64}", pin) for pin in (receipt, checkpoint))
                or checkpoint == receipt or historical.intersection((receipt, checkpoint))):
            raise ValueError("invalid intermediate parent")
    else:
        if data["lead"] is not None:
            raise ValueError("unexpected decay proof")
        if cell == LEAD:
            number, receipt, checkpoint = REC_JOB, review.REC_PHASE, review.REC_CP
        else:
            pins = signed["parent_pins"][arm]
            number = base.binding.PARENT_JOBS[arm]
            receipt, checkpoint = pins["receipt"], pins["checkpoint.pt"]
    runner_ok(cell, data["runner"])
    if data != login_record(cell, sha, number, receipt, checkpoint, data["runner"], data["lead"]):
        raise ValueError("wrong login validation, parent or checkout")


def submit_arguments(cell, sha, login=None):
    name = job_id(cell)
    a = allocation(cell)
    args = ["python3", "scripts/submit_job.py", "--id", name, "--agente", review.OPERATOR,
            "--campagna", CAMPAIGN, "--gpu-ore", str(0 if cell == "checkout" else a["wall_s"] / 900)]
    if cell == "checkout":
        args += ["--script-stdin", "scripts/slurm/campaign_checkout.sbatch"]
    args += ["--", "--no-requeue", "--deadline=" + a["deadline"], "--time=" + duration(a["wall_s"])]
    if cell == "checkout":
        return args + ["--cpus-per-task=4", "--mem=2G",
                       f"--output={SCRATCH}/wearusfm_runs/%x_%j.out", f"--error={SCRATCH}/wearusfm_runs/%x_%j.err",
                       f"--export=ALL,CAMPAIGN={CAMPAIGN},CAMPAIGN_SHA={sha},EXPECTED_SHA={sha}"]
    extra = f",LEAD_JOB={login['lead']['slurm_job_id']}" if needs_lead(cell) else ""
    return args + ["--signal=B:USR1@180", "--cpus-per-task=32", "--gres=gpu:4", "--mem=240G",
                   f"--export=ALL,CODE_DIR={CHECKOUT},EXPECTED_SHA={sha},TORCH_DIST_INIT_BARRIER=1,"
                   f"PARENT_JOB={login['parent_job']},PARENT_RECEIPT={login['parent_receipt']},"
                   f"PARENT_CHECKPOINT={login['parent_checkpoint']}{extra}", str(CHECKOUT / review.LAUNCHER), cell]


def prepare(args, ledger):
    signed = review.require_binding()
    if signed["deployment_commit"] != args.sha:
        raise ValueError("wrong deployment")
    review.check_inventory()
    check_window(args.cell, time.time())
    jobs = required_jobs(ledger, args.cell, args.sha)
    if args.action == "requires":
        return {"cell": args.cell, "sacct_ids": ",".join(jobs.values()), "jobs": jobs}
    accounting_ok(jobs, args.accounting)
    if (args.cell == "checkout") != (args.validation is None):
        raise ValueError("login validation required for every GPU job only")
    login = None
    if args.validation is not None:
        login = read(args.validation)
        validate_login(args.cell, signed, jobs, login)
    args = submit_arguments(args.cell, args.sha, login)
    return json.loads(subprocess.check_output(["python3", PREPARER, str(ROOT), signed["deployment_commit"], "--", *args]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("matrix")
    for action in ("requires", "command"):
        cmd = sub.add_parser(action)
        cmd.add_argument("cell", choices=ALL)
        cmd.add_argument("--sha", required=True)
        if action == "command":
            cmd.add_argument("--accounting", type=Path, required=True)
            cmd.add_argument("--validation", type=Path)
    args = parser.parse_args()
    if args.action == "matrix":
        print(json.dumps({cell: {"id": job_id(cell), **allocation(cell)} for cell in ALL}, indent=2))
    else:
        print(json.dumps(prepare(args, Path.home() / "wearusfm_local/jobs")))
