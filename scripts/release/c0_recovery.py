"""One C0 replacement, same 19,618 WORK parent. Command rendering never calls sbatch."""
import argparse
from datetime import datetime, timezone, timedelta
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
from release import c0_review as review
from release import contrastive_long_jobs as old
from release.c0_review import CELL, CAMPAIGN, OPERATOR
from release.contrastive_long_jobs import read, write, identity

BUDGET = ROOT / review.AREA / "estimate.json"
CHECKOUT = old.WORK / "wearusfm_campaigns" / CAMPAIGN
RUNS = old.SCRATCH / "wearusfm_runs" / CAMPAIGN
ARCHIVE = old.WORK / "wearusfm_runs/archive" / CAMPAIGN / "C0/39237"
LAUNCHER = "scripts/slurm/c0_recovery.sbatch"
PARENT = "C0-19618"
PREVIOUS_ID = "CONTRAST-49K-C0-39237-20261216"
ARM, END = "C0", 39237
CELLS = ("checkout", CELL)
# SLURM uses local civil time. Both dates are in CET. First observed exposure
# to the 40-day threshold is 2026-12-29 00:02:28 CET, before any new reads.
DEADLINE = {"checkout": "2026-12-28T03:45:00", CELL: "2026-12-28T23:30:00"}


def latest_start(cell):
    end = datetime.fromisoformat(DEADLINE[cell]).replace(tzinfo=timezone(timedelta(hours=1)))
    return end.timestamp() - (240 if cell == "checkout" else 69000)


def check_window(cell, now):
    if now >= latest_start(cell):
        raise ValueError("outside verified SCRATCH window, update storage evidence and review")


def job_id(cell):
    if cell not in CELLS:
        raise ValueError("outside the C0 recovery")
    return f"CONTRAST-REC-{cell}-20261226"


def submit_arguments(cell, sha):
    name = job_id(cell)
    budget = review.budget()
    wall = (budget["checkout"] if cell == "checkout" else budget["cells"][CELL])["wall_s"]
    args = ["python3", "scripts/submit_job.py", "--id", name, "--agente", OPERATOR,
            "--campagna", CAMPAIGN, "--gpu-ore", str(0 if cell == "checkout" else wall / 900)]
    if cell == "checkout":
        return args + ["--script-stdin", "scripts/slurm/campaign_checkout.sbatch", "--", "--no-requeue", "--deadline=" + DEADLINE[cell],
                       "--cpus-per-task=4", "--mem=2G", "--time=" + old.duration(wall),
                       f"--output={old.SCRATCH}/wearusfm_runs/%x_%j.out", f"--error={old.SCRATCH}/wearusfm_runs/%x_%j.err",
                       f"--export=ALL,CAMPAIGN={CAMPAIGN},CAMPAIGN_SHA={sha},EXPECTED_SHA={sha}"]
    return args + ["--", "--no-requeue", "--deadline=" + DEADLINE[cell], "--signal=B:USR1@180", "--cpus-per-task=32", "--gres=gpu:4",
                   "--mem=240G", "--time=" + old.duration(wall),
                   f"--export=ALL,CODE_DIR={CHECKOUT},EXPECTED_SHA={sha},TORCH_DIST_INIT_BARRIER=1",
                   str(CHECKOUT / LAUNCHER), CELL]


def prerequisites(cell, sha, ledger, accounting):
    if os.path.lexists(ledger / job_id(cell)):
        raise ValueError("ID already used, reconcile instead of submitting")
    failed = read(ledger / PREVIOUS_ID / "state.json")
    if (failed["id"], failed["codice_sha"], failed["stato"], str(failed["job_slurm"])) != (
            PREVIOUS_ID, review.OLD_DEPLOY, "sottomesso", "110748"):
        raise ValueError("prior ledger mismatch")
    if not accounting or not 0 <= time.time() - accounting.stat().st_mtime <= 300:
        raise ValueError("refresh accounting")
    lines = [review.evidence()[1]["accounting"]]
    if cell == "checkout":
        if os.path.lexists(ledger / job_id(CELL)):
            raise ValueError("replacement already recorded")
    else:
        logical = job_id("checkout")
        record = read(ledger / logical / "state.json")
        if (record["id"], record["campagna"], record["codice_sha"], record["stato"], record["agente"]) != (
                logical, CAMPAIGN, sha, "sottomesso", OPERATOR):
            raise ValueError("wrong checkout ledger")
        number = str(record["job_slurm"])
        if not number.isdecimal():
            raise ValueError("invalid checkout job")
        # Accounting includes actual elapsed seconds. The checkout can
        # complete early, but never accept the row of another allocation.
        matches = [l for l in accounting.read_text().splitlines() if l.startswith(number + "|")]
        if len(matches) != 1 or matches[0].split("|")[:4] != [number, logical, "COMPLETED", "0:0"]:
            raise ValueError("checkout did not complete successfully")
        _, _, _, _, seconds = matches[0].split("|")
        if not seconds.isdecimal():
            raise ValueError("missing elapsed time")
        lines += matches
    if sorted(accounting.read_text().splitlines()) != sorted(lines):
        raise ValueError("wrong prior accounting")


def command(args):
    signed = review.require_binding()
    if args.sha != signed["deployment_commit"]:
        raise ValueError("wrong deployment")
    review.check_inventory()
    check_window(args.cell, time.time())
    prerequisites(args.cell, args.sha, Path.home() / "wearusfm_local/jobs", args.accounting)
    return json.loads(subprocess.check_output([
        "python3", "/Users/simonebenatti/dev/wearusfm/scripts/mac_launcher_command.py", str(ROOT),
        args.sha, "--", *submit_arguments(args.cell, args.sha)]))


def check_machine(signed):
    if ROOT != CHECKOUT or os.environ.get("EXPECTED_SHA") != signed["deployment_commit"]:
        raise ValueError("requires reviewed C0 checkout")


def check_failed_attempt():
    failure = review.evidence()[1]
    row = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", "110748", "-o",
                                   "JobIDRaw,JobName,State,ExitCode,ElapsedRaw"], text=True, timeout=30)
    path = base.archive(ARM, END) / "phase_receipt.json"
    if row.strip() != failure["accounting"] or identity(path)["sha256"] != failure["phase_receipt_sha256"]:
        raise ValueError("previous attempt is not the documented failure")
    record = read(path)
    if (record["cell"] != CELL or record["slurm_job_id"] != failure["job"]
            or record["status"] != failure["status"] or record["binding"]["deployment_commit"] != review.OLD_DEPLOY
            or any(record["files"][k] != v for k, v in failure["files"].items())):
        raise ValueError("failure archive mismatch")


def limit(preparation_s):
    cell = review.budget()["cells"][CELL]
    if type(preparation_s) is not int or preparation_s < 0:
        raise ValueError("invalid preparation time")
    seconds = cell["trainer_limit_s"] - preparation_s
    if seconds < cell["minimum_trainer_s"]:
        raise ValueError("insufficient wall time after input checks")
    return seconds


def release_for(signed, preparation_s):
    # Reuse the exact training family and authentication path. Operational ID,
    # budget, failed predecessor and output directories belong only to recovery.
    expected, failed = review.evidence()
    if signed["parent_pins"] != {ARM: expected}:
        raise ValueError("only the original WORK C0 parent is permitted")
    result = base.release_for(ARM, END, signed)
    if (result["parent_slurm_job_id"] != "67014911" or result["source_sha256"] != review.TRAINER
            or result["resume_checkpoint_sha256"] != expected["checkpoint.pt"]):
        raise ValueError("not the signed C0 configuration")
    return {**result, "recovery_campaign": CAMPAIGN, "preparation_s": preparation_s,
            "time_limit_s": limit(preparation_s), "measured_budget_sha256": identity(BUDGET)["sha256"],
            "supersedes_failed_job": failed["job"], "failed_receipt_sha256": failed["phase_receipt_sha256"]}


def validate_release(release, budget_path, time_limit_s):
    signed = review.require_binding()
    check_machine(signed)
    review.check_inventory()
    expected = release_for(signed, release["preparation_s"])
    if (budget_path != BUDGET or time_limit_s != expected["time_limit_s"]
            or json.dumps(release, sort_keys=True) != json.dumps(expected, sort_keys=True)):
        raise ValueError("wrong C0 recovery release or time allocation")


def runner_args(out, control, signed, prep):
    release = release_for(signed, prep)
    config, path = control / "C0.39237.config.json", control / "release.json"
    with config.open("xb") as f:
        f.write(base.recipe_bytes(ARM, END))
    write(path, release)
    history = read(old.HISTORICAL / "benchmark_C0.job.json")
    return old.runner_args(history, config, path, out, release, BUDGET)


def first_update(signed):
    from release.contrastive_extension_readout import verify_first_update
    control = RUNS / "control" / CELL
    release = read(control / "release.json")
    validate_release(release, BUDGET, release["time_limit_s"])
    observation = verify_first_update(RUNS / "runs" / CELL, ARM, END, release, base.archive(ARM, 19618))
    return {**observation, "cell": CELL, "deployment_commit": signed["deployment_commit"],
            "slurm_job_id": read(control / "allocation.json")["slurm_job_id"]}


def check_totals(scan):
    if (scan["sessions"], scan["pose_sessions"], scan["arrays"]) != (18972, 17074, 53120):
        raise ValueError("session counts differ from the original allocation")
    return scan


def execute(signed, validate_only):
    from release.contrastive_extension_readout import verify_phase
    from release.contrastive_c0_monitor import run_monitored

    started = time.monotonic()
    out, control = RUNS / "runs" / CELL, RUNS / "control" / CELL
    if any(os.path.lexists(p) for p in (out, control, ARCHIVE)):
        raise ValueError("existing C0 output or receipt, no retry")
    parent = base.archive(ARM, 19618)
    check_failed_attempt()
    if validate_only:
        base.verified_parent(ARM, END, signed)
        with tempfile.TemporaryDirectory() as tmp:
            args = runner_args(parent, Path(tmp), signed, 0)
            subprocess.run([sys.executable, *args, "--validate-only"], check=True)
        return
    check_window(CELL, time.time())
    number = os.environ["SLURM_JOB_ID"]
    actual = subprocess.check_output(["scontrol", "show", "job", "-o", number], text=True, timeout=30)
    old.check_resources(actual, number, job_id(CELL), 69000)
    control.mkdir(parents=True, exist_ok=False)
    write(control / "allocation.json", {"slurm_job_id": number, "cell": CELL, "campaign": CAMPAIGN})
    errors, checks = [], {}

    def notice(signum, frame):
        os.write(2, b"SLURM walltime notice. Preserve evidence, no retry.\n")
        try:
            (control / "SLURM_WALLTIME_NOTICE").write_text("USR1\n")
        except OSError:
            pass

    previous = signal.signal(signal.SIGUSR1, notice)
    try:
        try:
            receipt = base.verified_parent(ARM, END, signed)
            # Bound a filesystem stall before starting any ranks. This child only reads data.
            scan = subprocess.check_output([sys.executable, str(Path(__file__).resolve()), "scan"],
                                           text=True, timeout=1800)
            inputs = check_totals(json.loads(scan))
            base.stage(parent, out, receipt)
            with tempfile.TemporaryDirectory() as tmp:
                dry = runner_args(out, Path(tmp), signed, math.ceil(time.monotonic() - started))
                subprocess.run([sys.executable, *dry, "--validate-only"], check=True)
            prep = math.ceil(time.monotonic() - started)
            write(control / "input_check.json", {**inputs, "preparation_s": prep})
            args = runner_args(out, control, signed, prep)
            remaining = limit(math.ceil(time.monotonic() - started))
            run_monitored([sys.executable, "-m", "torch.distributed.run", "--standalone",
                           "--nproc_per_node=4", *args], out, control, remaining)
        except Exception as exc:
            errors.append(f"preparation or training: {type(exc).__name__}: {exc}")
        try:
            release = read(control / "release.json")
            validate_release(release, BUDGET, release["time_limit_s"])
            checks = verify_phase(out, ARM, END, release, parent)
            base.check_final(out, ARM, END, release, checkout=CHECKOUT)
            first = first_update(signed)
            if first["status"] != "FIRST_UPDATE_VERIFIED":
                raise ValueError("first update not verified")
            write(control / "first_update.json", first)
        except Exception as exc:
            errors.append(f"endpoint: {type(exc).__name__}: {exc}")
        result = old.archive_phase(ARM, END, signed, out, control, ARCHIVE, errors, checks,
                                   extra_files=(base.SNAPSHOT[END],))
    finally:
        signal.signal(signal.SIGUSR1, previous)
    if result["status"] != "PASSED":
        raise RuntimeError(json.dumps(result["errors"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cmd = sub.add_parser("command")
    cmd.add_argument("cell", choices=CELLS)
    cmd.add_argument("--sha", required=True)
    cmd.add_argument("--accounting", required=True, type=Path)
    sub.add_parser("run").add_argument("--validate-only", action="store_true")
    sub.add_parser("first-update")
    sub.add_parser("scan")
    args = parser.parse_args()
    if args.action == "command":
        print(json.dumps(command(args)))
        return
    signed = review.require_binding()
    check_machine(signed)
    review.check_inventory()
    review.budget()
    if args.action == "run":
        execute(signed, args.validate_only)
    elif args.action == "first-update":
        print(json.dumps(first_update(signed), indent=2))
    else:
        from release.contrastive_c0_inputs import check_inputs
        print(json.dumps(check_inputs(ARM, END), allow_nan=False))


if __name__ == "__main__":
    main()
