"""Frozen Leonardo controller. No submission API, no new model, no implicit retry."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from release import contrastive_extension_jobs as base
from release import contrastive_long_jobs as old
from release import c0_recovery
from release import finish_review as review
from release import finish_submit as submit
from release.finish_review import CELLS, CAMPAIGN, LEAD, REC_JOB
from release.finish_submit import CHECKOUT, RUNS, ARCHIVE, job_id
from release.contrastive_long_jobs import read, write, identity

BUDGET = ROOT / review.AREA / "estimate.json"
PINS = ROOT / review.AREA / "parents"


def check_machine(signed):
    if ROOT != CHECKOUT or os.environ.get("EXPECTED_SHA") != signed["deployment_commit"]:
        raise ValueError("requires reviewed finish checkout")


def archive(arm, step):
    if step in (5000, 19618):
        return base.archive(arm, step)
    if (arm, step) == ("C0", 39237):
        return c0_recovery.ARCHIVE
    if (arm, step) not in CELLS.values():
        raise ValueError("unrecognized archive")
    return ARCHIVE / arm / str(step)


def check_scan(scan):
    c0_recovery.check_totals(scan)
    if scan["metadata_and_header_inventory_sha256"] != review.HEADER_DIGEST:
        raise ValueError("the metadata, paths or array headers differ from 474339")


def completed_receipt(arm, end, signed):
    cell = f"{arm}-{end}"
    folder = archive(arm, end)
    archived = folder / "phase_receipt.json"
    rec = read(archived)
    if (arm, end) == ("C0", 39237):
        scratch = c0_recovery.RUNS
        if identity(archived)["sha256"] != review.REC_PHASE or rec["slurm_job_id"] != REC_JOB:
            raise ValueError("only recovered C0 474339 is eligible")
    else:
        scratch = RUNS
        if rec["binding"] != signed:
            raise ValueError("receipt belongs to another deployment")
    if archived.read_bytes() != (scratch / "control" / cell / archived.name).read_bytes():
        raise ValueError("SCRATCH and WORK phase receipts differ")
    if ((rec["cell"], rec["arm"], rec["endpoint"], rec["status"], rec["errors"],
         rec["observations"]["status"]) != (cell, arm, end, "PASSED", [], "PASSED")
            or not rec["slurm_job_id"].isdecimal()):
        raise ValueError("ineligible completion")
    return rec


def recovery_gate(signed):
    rec = completed_receipt("C0", 39237, signed)
    base.check_accounting(REC_JOB, review.REC_ID)
    path = archive("C0", 39237) / "first_update.json"
    if (identity(path) != rec["files"]["first_update.json"]
            or path.read_bytes() != (PINS / "C0-19619.json").read_bytes()):
        raise ValueError("missing authenticated first update at 19619")
    return rec


def parent_for(cell, signed):
    arm, end = CELLS[cell]
    step = base.PARENTS[end]
    if step == 19618:
        return base.receipt_for(arm, step, signed)
    return completed_receipt(arm, step, signed)


def limit(cell, preparation_s):
    if cell not in CELLS or type(preparation_s) is not int or preparation_s < 0:
        raise ValueError("invalid cell or preparation time")
    a = submit.allocation(cell)
    seconds = a["trainer_limit_s"] - preparation_s
    if seconds < a["minimum_trainer_s"]:
        raise ValueError("insufficient time after preparation")
    return seconds


def release_for(cell, signed, prep):
    arm, end = CELLS[cell]
    rec = parent_for(cell, signed)
    release = base.release_fields(arm, end, signed, rec, prep, limit(cell, prep), BUDGET)
    return {**release, "finish_campaign": CAMPAIGN,
            "parent_receipt_sha256": identity(archive(arm, base.PARENTS[end]) / "phase_receipt.json")["sha256"],
            "recovered_c0_receipt_sha256": review.REC_PHASE}


def validate_release(release, budget_path, time_limit_s):
    signed = review.require_binding()
    check_machine(signed)
    cell = f"{release['arm']}-{release['endpoint']}"
    if cell not in CELLS or budget_path != BUDGET:
        raise ValueError("out of scope or wrong budget")
    expected = release_for(cell, signed, release["preparation_s"])
    if (time_limit_s != expected["time_limit_s"] or
            json.dumps(release, sort_keys=True) != json.dumps(expected, sort_keys=True)):
        raise ValueError("unexpected release or allocation")


def proof_for(folder, cell, release, number):
    from release.contrastive_extension_readout import verify_first_update
    arm, end = CELLS.get(cell, (None, None))
    if cell == "C0-39237":
        arm, end = "C0", 39237
    report = verify_first_update(folder, arm, end, release, archive(arm, base.PARENTS[end]))
    return {**report, "cell": cell, "deployment_commit": release["deployment_commit"], "slurm_job_id": number}


def first_update(cell, signed):
    control = RUNS / "control" / cell
    allocation = read(control / "allocation.json")
    if (allocation["cell"], allocation["campaign"]) != (cell, CAMPAIGN):
        raise ValueError("different lead allocation")
    release = read(control / "release.json")
    if release["deployment_commit"] != signed["deployment_commit"] or CELLS[cell] != (
            release["arm"], release["endpoint"]):
        raise ValueError("first update not from the intended cell")
    validate_release(release, BUDGET, release["time_limit_s"])
    return proof_for(RUNS / "runs" / cell, cell, release, allocation["slurm_job_id"])


def verify_completed(arm, end, signed):
    from release.contrastive_extension_readout import verify_phase
    cell = f"{arm}-{end}"
    folder = archive(arm, end)
    rec = completed_receipt(arm, end, signed)
    recovered = cell == "C0-39237"
    number = rec["slurm_job_id"]
    base.check_accounting(number, review.REC_ID if recovered else job_id(cell))
    files = rec["files"]
    required = {"checkpoint.pt", base.SNAPSHOT[end], "summary.json", "metrics.jsonl", "config.json",
                "release.json", "allocation.json", "input_check.json", "first_update.json", f"{arm}.{end}.config.json"}
    if submit.needs_lead(cell):
        required.add("lead_decay.json")
    if not required.issubset(files):
        raise ValueError("incomplete continuation archive")
    for name, pin in files.items():
        path = folder / name
        if Path(name).name != name or path.is_symlink() or identity(path) != pin:
            raise ValueError(f"{cell}: altered archive member {name}")
    release = read(folder / "release.json")
    if recovered:
        # Its exact receipt pins all 39 archive members, including the release.
        checkout = c0_recovery.CHECKOUT
        if (release["deployment_commit"] != review.REC_DEPLOY or release["parent_slurm_job_id"] != "67014911"
                or release["review_pin"] != review.REC_REVIEW or files["checkpoint.pt"]["sha256"] != review.REC_CP):
            raise ValueError("wrong recovered parent")
    else:
        checkout = CHECKOUT
        validate_release(release, BUDGET, release["time_limit_s"])
    if (release["arm"], release["endpoint"]) != (arm, end):
        raise ValueError("wrong arm or endpoint")
    allocation = read(folder / "allocation.json")
    if (allocation["cell"], allocation["slurm_job_id"], allocation["campaign"]) != (
            cell, number, c0_recovery.CAMPAIGN if recovered else CAMPAIGN):
        raise ValueError("archive allocation mismatch")
    scan = read(folder / "input_check.json")
    check_scan(scan)
    if (files[f"{arm}.{end}.config.json"]["sha256"] != release["config_sha256"]
            or scan["preparation_s"] != release["preparation_s"]):
        raise ValueError("archive recipe or preparation differs from its release")
    if submit.needs_lead(cell):
        # Re-read the immutable first-update evidence without imposing a new
        # condition on the subsequent outcome of the independent C0 training.
        lead = read(folder / "lead_decay.json")
        expected = first_update(LEAD, signed)
        submit.check_lead(lead, signed["deployment_commit"], expected["slurm_job_id"])
        if lead != expected:
            raise ValueError("archived lead proof differs from C0")
    parent = archive(arm, base.PARENTS[end])
    first = proof_for(folder, cell, release, number)
    if first["status"] != "FIRST_UPDATE_VERIFIED" or read(folder / "first_update.json") != first:
        raise ValueError("first update does not reproduce")
    if verify_phase(folder, arm, end, release, parent) != rec["observations"]:
        raise ValueError("observations do not reproduce")
    base.check_final(folder, arm, end, release, checkout=checkout)
    return rec


def verified_parent(cell, signed):
    arm, end = CELLS[cell]
    # The historical helper stops at 19,618 when the target is pre-decay.
    # Never ask it for 39,237: it would refer to the failed 110748 archive.
    parent = base.verified_parent(arm, 39237, signed)
    if end == 49046:
        parent = verify_completed(arm, 39237, signed)
    return parent


def lead_proof(cell, signed):
    if not submit.needs_lead(cell):
        return None
    first = first_update(LEAD, signed)
    number = first["slurm_job_id"]
    if not number.isdecimal():
        raise ValueError("invalid lead job")
    submit.check_lead(first, signed["deployment_commit"], number)
    row = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", number, "-o",
                                   "JobIDRaw,JobName,State,ExitCode"], text=True, timeout=30).strip()
    if row == f"{number}|{job_id(LEAD)}|COMPLETED|0:0":
        rec = completed_receipt("C0", 49046, signed)
        if rec["slurm_job_id"] != number or read(archive("C0", 49046) / "first_update.json") != first:
            raise ValueError("completed lead does not match the first-update proof")
    elif row != f"{number}|{job_id(LEAD)}|RUNNING|0:0":
        raise ValueError("the decay lead is neither running nor successful")
    return first


def runner_args(cell, out, control, signed, prep):
    arm, end = CELLS[cell]
    release = release_for(cell, signed, prep)
    config, path = control / f"{arm}.{end}.config.json", control / "release.json"
    with config.open("xb") as f:
        f.write(base.recipe_bytes(arm, end))
    write(path, release)
    history = read(old.HISTORICAL / f"benchmark_{arm}.job.json")
    return old.runner_args(history, config, path, out, release, BUDGET)


def dry_run(cell, out, signed, prep):
    with tempfile.TemporaryDirectory() as tmp:
        args = runner_args(cell, out, Path(tmp), signed, prep)
        result = json.loads(subprocess.check_output([sys.executable, *args, "--validate-only"], text=True))
    submit.runner_ok(cell, result)
    return result


def pins_from_parent(cell, rec):
    arm, end = CELLS[cell]
    return (rec["slurm_job_id"], identity(archive(arm, base.PARENTS[end]) / "phase_receipt.json")["sha256"],
            rec["files"]["checkpoint.pt"]["sha256"])


def execute(cell, signed, validate_only):
    from release.contrastive_extension_readout import verify_phase
    from release.contrastive_c0_monitor import run_monitored

    started = time.monotonic()
    arm, end = CELLS[cell]
    parent = archive(arm, base.PARENTS[end])
    out, control, destination = RUNS / "runs" / cell, RUNS / "control" / cell, archive(arm, end)
    if any(os.path.lexists(p) for p in (out, control, destination)):
        raise ValueError("existing continuation, never retry")
    submit.check_window(cell, time.time())
    recovery_gate(signed)
    if validate_only:
        rec = verified_parent(cell, signed)
        result = dry_run(cell, parent, signed, 0)
        return submit.login_record(cell, signed["deployment_commit"], *pins_from_parent(cell, rec),
                                   result, lead_proof(cell, signed))
    number = os.environ["SLURM_JOB_ID"]
    actual = subprocess.check_output(["scontrol", "show", "job", "-o", number], text=True, timeout=30)
    old.check_resources(actual, number, job_id(cell), submit.allocation(cell)["wall_s"])
    control.mkdir(parents=True, exist_ok=False)
    write(control / "allocation.json", {"slurm_job_id": number, "cell": cell, "campaign": CAMPAIGN})
    errors, checks = [], {}

    def notice(signum, frame):
        os.write(2, b"Approaching SLURM time limit. Preserve evidence, no retry.\n")
        try:
            (control / "SLURM_WALLTIME_NOTICE").write_text("USR1\n")
        except OSError:
            pass

    def elapsed():
        return math.ceil(time.monotonic() - started)

    previous = signal.signal(signal.SIGUSR1, notice)
    try:
        try:
            rec = verified_parent(cell, signed)
            if pins_from_parent(cell, rec) != tuple(os.environ[key] for key in
                                                     ("PARENT_JOB", "PARENT_RECEIPT", "PARENT_CHECKPOINT")):
                raise ValueError("parent changed since login validation")
            lead = lead_proof(cell, signed)
            if lead:
                if lead["slurm_job_id"] != os.environ["LEAD_JOB"]:
                    raise ValueError("different lead since login validation")
                write(control / "lead_decay.json", lead)
            scan = json.loads(subprocess.check_output(
                [sys.executable, str(Path(__file__).resolve()), "scan", cell], text=True, timeout=1800))
            check_scan(scan)
            base.stage(parent, out, rec)
            dry_run(cell, out, signed, elapsed())
            prep = elapsed()
            write(control / "input_check.json", {**scan, "preparation_s": prep})
            args = runner_args(cell, out, control, signed, prep)
            run_monitored([sys.executable, "-m", "torch.distributed.run", "--standalone",
                           "--nproc_per_node=4", *args], out, control, limit(cell, elapsed()), cell=cell)
        except Exception as exc:
            errors.append(f"preparation or training: {type(exc).__name__}: {exc}")
        try:
            release = read(control / "release.json")
            validate_release(release, BUDGET, release["time_limit_s"])
            checks = verify_phase(out, arm, end, release, parent)
            base.check_final(out, arm, end, release, checkout=CHECKOUT)
            first = first_update(cell, signed)
            if first["status"] != "FIRST_UPDATE_VERIFIED":
                raise ValueError("missing first update")
            write(control / "first_update.json", first)
        except Exception as exc:
            errors.append(f"endpoint: {type(exc).__name__}: {exc}")
        result = old.archive_phase(arm, end, signed, out, control, destination, errors, checks,
                                   extra_files=(base.SNAPSHOT[end],))
    finally:
        signal.signal(signal.SIGUSR1, previous)
    if result["status"] != "PASSED":
        raise RuntimeError(json.dumps(result["errors"]))
    return {"cell": cell, "status": result["status"], "slurm_job_id": number}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("scan", "first-update", "verify-archive", "run"):
        cmd = sub.add_parser(action)
        cmd.add_argument("cell", choices=CELLS)
        if action == "run":
            cmd.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    signed = review.require_binding()
    check_machine(signed)
    review.check_inventory()
    review.budget()
    arm, end = CELLS[args.cell]
    if args.action == "scan":
        from release.contrastive_c0_inputs import check_inputs
        result = check_inputs(arm, end, finish=True)
    elif args.action == "first-update":
        result = first_update(args.cell, signed)
    elif args.action == "verify-archive":
        verified_parent(args.cell, signed)
        result = verify_completed(arm, end, signed)
    else:
        result = execute(args.cell, signed, args.validate_only)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
