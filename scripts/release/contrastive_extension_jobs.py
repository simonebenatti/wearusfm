"""Two WSD continuations per arm. Render submissions on the Mac; run only on a bound checkout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import stat
import json
import os
import re
from pathlib import Path
import runpy
import shutil
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from release import contrastive_extension_binding as binding
from release import contrastive_long_jobs as old
from release import contrastive_long_sources as sources
from release.contrastive_extension_recipe import CAMPAIGN, PARENTS, recipe, recipe_bytes, recipe_hashes
from release.contrastive_long_jobs import ARMS, WORK, SCRATCH, read, write, identity, duration

AREA = ROOT / binding.AREA
BUDGET = AREA / "estimate.json"
INVENTORY = AREA / "inventory.json"
RUNS = SCRATCH / "wearusfm_runs" / CAMPAIGN
ARCHIVE = WORK / "wearusfm_runs/archive" / CAMPAIGN
CHECKOUT = WORK / "wearusfm_campaigns" / CAMPAIGN
CELLS = {f"{arm}-{end}": (arm, end) for arm in ARMS for end in PARENTS}
SNAPSHOT = {39237: "checkpoint_predecay.pt", 49046: "checkpoint_postdecay.pt"}


def inventory():
    original = read(sources.MANIFEST)["release"]
    current = sources.inventory(sources.live_files())
    if sources.inventory(original["files"]) != original or original["source_sha256"] != sources.RELEASE_SOURCE:
        raise ValueError("unrecognized historical source inventory")
    controls = sorted((ROOT / "scripts/release").glob("contrastive_*.py"))
    controls.extend(ROOT / p for p in ("scripts/submit_job.py", "scripts/slurm/campaign_checkout.sbatch"))
    return {"predecessor": binding.PREVIOUS, "original_source_sha256": sources.RELEASE_SOURCE,
            "controls": {str(p.relative_to(ROOT)): identity(p) for p in controls},
            "current": current, "delta": sources.delta(original["files"], current["files"]),
            "recipes": recipe_hashes(), "budget": identity(BUDGET)}


def verify_sources():
    observed = inventory()
    # This candidate freezes the operational changes separately. The source
    # fingerprint and all historical recipes still have to match exactly.
    from release.finish_review import check_inventory
    check_inventory(observed)
    return observed["current"]["source_sha256"]


def budget():
    data = read(BUDGET)
    if (data != runpy.run_path(str(AREA / "estimate.py"))["estimate"]()
            or data["scope"] != CAMPAIGN or set(data["cells"]) != set(CELLS)
            or sum(v["wall_s"] for v in data["cells"].values()) != 175200
            or data["requested"] != {"gpu_h": 194.666667, "core_h": 1557.6}):
        raise ValueError("incremental allocation differs from signed plan")
    return data


def job_id(cell):
    if cell not in CELLS and cell != "checkout":
        raise ValueError("unknown 49,046 cell")
    return f"CONTRAST-49K-{cell}-20261216"


def allocation(cell):
    data = budget()
    if cell == "checkout":
        return data["checkout"]["wall_s"]
    return data["cells"][cell]["wall_s"]


def submit_arguments(cell, sha):
    wall = allocation(cell)
    args = ["python3", "scripts/submit_job.py", "--id", job_id(cell), "--agente", "claude",
            "--campagna", CAMPAIGN, "--gpu-ore", str(0 if cell == "checkout" else 4 * wall / 3600)]
    if cell == "checkout":
        return args + ["--script-stdin", "scripts/slurm/campaign_checkout.sbatch", "--", "--no-requeue",
                       "--cpus-per-task=4", "--mem=2G", "--time=" + duration(wall),
                       f"--output={SCRATCH}/wearusfm_runs/%x_%j.out", f"--error={SCRATCH}/wearusfm_runs/%x_%j.err",
                       f"--export=ALL,CAMPAIGN={CAMPAIGN},CAMPAIGN_SHA={sha},EXPECTED_SHA={sha}"]
    return args + ["--", "--no-requeue", "--signal=B:USR1@180", "--cpus-per-task=32", "--gres=gpu:4",
                   "--mem=240G", "--time=" + duration(wall),
                   f"--export=ALL,CODE_DIR={CHECKOUT},EXPECTED_SHA={sha},TORCH_DIST_INIT_BARRIER=1",
                   str(CHECKOUT / "scripts/slurm/contrastive_extension_training.sbatch"), cell]


def ledger_job(ledger, cell, sha):
    logical = job_id(cell)
    record = read(ledger / logical / "state.json")
    if (record["id"], record["campagna"], record["codice_sha"], record["stato"]) != (
            logical, CAMPAIGN, sha, "sottomesso"):
        raise ValueError("prerequisite ledger identifies a different release or job")
    return str(record["job_slurm"])


def prerequisites(cell, sha, ledger, accounting, first):
    if (ledger / job_id(cell)).exists():
        raise ValueError("logical ID already used: reconcile the ledger")
    if cell == "checkout":
        if accounting or first:
            raise ValueError("checkout takes no prerequisite")
        return
    arm, end = CELLS[cell]
    previous = "checkout" if end == 39237 else f"{arm}-39237"
    number = ledger_job(ledger, previous, sha)
    if not accounting or not 0 <= time.time() - accounting.stat().st_mtime <= 300:
        raise ValueError("refresh prerequisite sacct snapshot")
    if accounting.read_text().strip() != f"{number}|{job_id(previous)}|COMPLETED|0:0":
        raise ValueError("prerequisite did not complete successfully")
    # The first eligible decay can be any arm. Use its recorded launch order.
    submitted = [f"{a}-{end}" for a in ARMS if (ledger / job_id(f"{a}-{end}")).exists()]
    if not submitted:
        if first or (end == 39237 and arm != "C0"):
            raise ValueError("C0 opens 39237, the first admitted arm opens decay")
        return
    if not first:
        raise ValueError("need the first verified update at this dose")
    report = read(first)
    lead = min(submitted, key=lambda name: read(ledger / job_id(name) / "state.json")["creato"])
    update = PARENTS[end] + 1
    if (report["cell"] != lead or report["status"] != "FIRST_UPDATE_VERIFIED"
            or (end == 39237 and lead != "C0-39237")
            or report["deployment_commit"] != sha or report["endpoint"] != end
            or report["update"] != update or report["arm"] != CELLS[lead][0]
            or report["slurm_job_id"] != ledger_job(ledger, lead, sha)
            or report["O-A"]["status"] != "PASSED" or report["O-A"]["updates"][-1] != update
            or report["O-A"]["parameters"] != 270 or report["O-A"]["ranks"] != 4):
        raise ValueError("first update proof differs from this release or dose")
    for field, prefix in (("O-C", f"ddp_resume_warmup.step{update:07d}"),
                          ("profiles", f"numeric_profile.resume{end}")):
        files = report[field]
        if (set(files) != {f"{prefix}.rank{rank}.json" for rank in range(4)}
                or any(not re.fullmatch("[a-f0-9]{64}", digest) for digest in files.values())):
            raise ValueError("four authenticated warm-up receipts and profiles required")


def command(args):
    signed = binding.require_binding()
    if signed["deployment_commit"] != args.sha:
        raise ValueError("wrong deployment commit")
    verify_sources()
    prerequisites(args.cell, args.sha, Path.home() / "wearusfm_local/jobs",
                  args.prerequisite_sacct, args.first_proof)
    preparer = "/Users/simonebenatti/dev/wearusfm/scripts/mac_launcher_command.py"
    return json.loads(subprocess.check_output(
        ["python3", preparer, str(ROOT), args.sha, "--", *submit_arguments(args.cell, args.sha)]))


def archive(arm, step):
    base = old.ARCHIVE if step in (5000, 19618) else ARCHIVE
    return base / arm / str(step)


def check_accounting(number, logical):
    if not isinstance(number, str) or not number.isdecimal():
        raise ValueError("invalid job number")
    row = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", number,
                                   "-o", "JobIDRaw,JobName,State,ExitCode"], text=True, timeout=30)
    if row.strip() != f"{number}|{logical}|COMPLETED|0:0":
        raise ValueError(f"{logical}: missing completed parent allocation")


def receipt_for(arm, step, signed):
    folder = archive(arm, step)
    cell = f"{arm}-{step}"
    raw = (folder / "phase_receipt.json").read_bytes()
    receipt = json.loads(raw)
    if step == 19618:
        if binding.parent_pins(arm, raw) != signed["parent_pins"][arm]:
            raise ValueError("historical continuation differs from reviewed parent")
    elif step == 5000:
        if raw != (AREA / "parents" / (cell + ".json")).read_bytes():
            raise ValueError("initial phase differs from recorded parent")
    elif step == 39237:
        if raw != (RUNS / "control" / cell / "phase_receipt.json").read_bytes():
            raise ValueError("pre-decay receipt differs between SCRATCH and WORK")
    else:
        raise ValueError("invalid parent dose")
    if (receipt["cell"] != cell or receipt["arm"] != arm or receipt["endpoint"] != step
            or receipt["binding"] != (signed if step == 39237 else binding.PREVIOUS)
            or receipt["status"] != "PASSED" or receipt["errors"] or receipt["observations"]["status"] != "PASSED"):
        raise ValueError("ineligible parent receipt")
    return receipt


def verified_parent(arm, end, signed):
    from release.contrastive_long_readout import verify_recorded_phase
    from release.contrastive_extension_readout import verify_phase

    for step in (5000, 19618, 39237):
        folder = archive(arm, step)
        receipt = receipt_for(arm, step, signed)
        cell = receipt["cell"]
        check_accounting(receipt["slurm_job_id"], job_id(cell) if step == 39237 else old.job_id(cell))
        files = receipt["files"]
        required = {"checkpoint.pt", "config.json", "metrics.jsonl", "summary.json", "release.json"}
        if step == 39237:
            required.add(SNAPSHOT[step])
        if not required.issubset(files):
            raise ValueError("incomplete archive")
        for name, pin in files.items():
            if Path(name).name != name or identity(folder / name) != pin:
                raise ValueError(f"{cell}: altered archive member {name}")
        recorded = read(folder / "release.json")
        if step == 39237:
            validate_extension_release(recorded, BUDGET, recorded["time_limit_s"])
            observations = verify_phase(folder, arm, step, recorded, archive(arm, 19618))
        else:
            observations = verify_recorded_phase(folder, arm, step, sources.RELEASE_SOURCE)
        if observations != receipt["observations"]:
            raise ValueError("archive does not reproduce its scientific receipt")
        if step == PARENTS[end]:
            return receipt
    raise ValueError("unknown parent")


def trainer_limit(cell, preparation_s):
    # The login dry run uses the maximum. On the compute node the manifest
    # walk, re-reading the parent and staging all consume the same allocation.
    data = budget()["cells"][cell]
    if type(preparation_s) is not int or preparation_s < 0:
        raise ValueError("invalid preparation time")
    limit = data["trainer_limit_s"] - preparation_s
    if limit < math.ceil(max(data["benchmark_s_per_update"], data["observed_s_per_update"]) * data["updates"]):
        raise ValueError("insufficient remaining training time after input checks")
    return limit


def release_for(arm, end, signed, preparation_s=0):
    receipt = receipt_for(arm, PARENTS[end], signed)
    return release_fields(arm, end, signed, receipt, preparation_s,
                          trainer_limit(f"{arm}-{end}", preparation_s), BUDGET)


def release_fields(arm, end, signed, receipt, preparation_s, limit, budget_path):
    history = read(old.HISTORICAL / f"benchmark_{arm}.job.json")
    return {"campaign": CAMPAIGN, "stage": "training", "phase": "resume", "endpoint": end,
            "arm": arm, "status": "APPROVED_FOR_TRAINING", "ddp_resume_policy": "neutral_backward_v1",
            "world_size": 4, "workers_per_rank": 6, "review_pin": signed["review_commit"],
            "deployment_commit": signed["deployment_commit"], "source_sha256": verify_sources(),
            "inputs": {k: v["sha256"] for k, v in history["inputs"].items()},
            "audit_sha256": history["audit"]["sha256"], "audit_sacct": history["audit_sacct"],
            "cohort_sha256": history["cohort"]["sha256"], "calibration_sha256": history["calibration_report"]["sha256"],
            "config_sha256": recipe_hashes()[f"{arm}.{end}.config.json"],
            "preparation_s": preparation_s, "time_limit_s": limit,
            "measured_budget_sha256": identity(budget_path)["sha256"],
            "parent_slurm_job_id": receipt["slurm_job_id"],
            "resume_checkpoint_sha256": receipt["files"]["checkpoint.pt"]["sha256"],
            "resume_summary_sha256": receipt["files"]["summary.json"]["sha256"]}


def validate_extension_release(release, budget_path, time_limit_s):
    if "finish_campaign" in release:
        from release.finish_49046 import validate_release
        return validate_release(release, budget_path, time_limit_s)
    if "recovery_campaign" in release:
        from release.c0_recovery import validate_release
        return validate_release(release, budget_path, time_limit_s)
    signed = binding.require_binding()
    if (ROOT != CHECKOUT or os.environ.get("EXPECTED_SHA") != signed["deployment_commit"]
            or budget_path != BUDGET or release["time_limit_s"] != time_limit_s
            or release != release_for(release["arm"], release["endpoint"], signed, release["preparation_s"])):
        raise ValueError("extension release, parent or allocation does not match the reviewed checkout")


def stage(folder, out, receipt):
    # The archived parent is immutable. Carry forward only state, logs and previous boundary evidence.
    out.mkdir(parents=True, exist_ok=False)
    for name, pin in receipt["files"].items():
        if name not in ("checkpoint.pt", "summary.json", "metrics.jsonl") and not name.startswith("ddp_"):
            continue
        if Path(name).name != name:
            raise ValueError("invalid staged name")
        shutil.copyfile(folder / name, out / name)
        if identity(out / name) != pin:
            raise ValueError(f"staged bytes differ: {name}")


def runner_args(arm, end, signed, control, out, preparation_s=0):
    release = release_for(arm, end, signed, preparation_s)
    config_path = control / f"{arm}.{end}.config.json"
    config_path.write_bytes(recipe_bytes(arm, end))
    path = control / "release.json"
    write(path, release)
    history = read(old.HISTORICAL / f"benchmark_{arm}.job.json")
    return old.runner_args(history, config_path, path, out, release, BUDGET)


def check_final(out, arm, end, release, *, checkout=None):
    import torch
    from wearusfm.training.pairing import state_sha256

    old.checked_checkpoint(out, arm, end, release)
    summary = read(out / "summary.json")
    if summary["code"] != {"sha": release["deployment_commit"], "dir": str(CHECKOUT if checkout is None else checkout)}:
        raise ValueError("summary from a different checkout")
    rolling = torch.load(str(out / "checkpoint.pt"), map_location="cpu", mmap=True, weights_only=False)
    named = torch.load(str(out / SNAPSHOT[end]), map_location="cpu", mmap=True, weights_only=False)
    if (rolling["config"] != recipe(arm, end) or state_sha256(rolling) != state_sha256(named)
            or not rolling["optimizer"]["state"] or not rolling.get("data_signature")):
        raise ValueError("incomplete or inconsistent WSD snapshot")
    for model in ("student", "teacher"):
        if state_sha256(rolling[model]) != summary["contrastive"][f"final_{model}_sha256"]:
            raise ValueError(f"{model} checkpoint differs from final summary")


def first_update(cell, signed):
    from release.contrastive_extension_readout import verify_first_update

    arm, end = CELLS[cell]
    control = RUNS / "control" / cell
    release = read(control / "release.json")
    validate_extension_release(release, BUDGET, release["time_limit_s"])
    result = verify_first_update(RUNS / "runs" / cell, arm, end, release, archive(arm, PARENTS[end]))
    return {**result, "cell": cell, "deployment_commit": signed["deployment_commit"],
            "slurm_job_id": read(control / "allocation.json")["slurm_job_id"]}


def check_inputs(arm, end):
    """Check all eligible session paths using the same root priority as training."""
    from wearusfm.data.pose_targets import POSE_FILE, VALID_FILE, PoseStore, pose_dir
    from wearusfm.training.run import load_index

    cfg = recipe(arm, end)
    history = read(old.HISTORICAL / f"benchmark_{arm}.job.json")
    for item in history["inputs"].values():
        if identity(Path(item["path"]))["sha256"] != item["sha256"]:
            raise ValueError(f"input file differs: {item['path']}")
    roots = [Path(p) for p in history["roots"]]
    index = load_index(Path(history["inputs"]["manifest"]["path"]), roots, cfg["datasets"], cfg["nested"])
    pose_root = Path(cfg["loader"]["pose_root"])
    def inspect(row):
        folder = index.path_of(row)
        required = [folder / "data_int16.npy"]
        pose = PoseStore.applies(row)
        if pose:
            targets = pose_dir(pose_root, folder)
            required.extend([targets / POSE_FILE, targets / VALID_FILE])
        for path in required:
            try:
                meta = path.stat()
            except FileNotFoundError as exc:
                raise ValueError(f"training input missing or empty: {path}") from exc
            if not stat.S_ISREG(meta.st_mode) or meta.st_size == 0:
                raise ValueError(f"training input missing or empty: {path}")
        return pose

    # Bounded parallelism on the compute node only. Never open the recordings.
    eligible = (r for r, w in zip(index.rows, index.weights, strict=True) if w > 0)
    with ThreadPoolExecutor(max_workers=8) as pool:
        flags = list(pool.map(inspect, eligible))
    sessions, pose_sessions = len(flags), sum(flags)
    if not pose_sessions:
        raise ValueError("no eligible pose sessions")
    return {"sessions": sessions, "pose_sessions": pose_sessions}


def execute(cell, signed, validate_only):
    from release.contrastive_extension_readout import verify_phase

    arm, end = CELLS[cell]
    parent = archive(arm, PARENTS[end])
    out = RUNS / "runs" / cell
    control = RUNS / "control" / cell
    destination = archive(arm, end)
    if any(p.exists() or p.is_symlink() for p in (out, control, destination)):
        raise ValueError("existing output or receipt, no implicit retry")
    if validate_only:
        verified_parent(arm, end, signed)
        with tempfile.TemporaryDirectory() as tmp:
            args = runner_args(arm, end, signed, Path(tmp), parent)
            subprocess.run([sys.executable, *args, "--validate-only"], check=True)
        return
    started = time.monotonic()
    number = os.environ["SLURM_JOB_ID"]
    actual = subprocess.check_output(["scontrol", "show", "job", "-o", number], text=True)
    old.check_resources(actual, number, job_id(cell), allocation(cell))
    control.mkdir(parents=True, exist_ok=False)
    write(control / "allocation.json", {"slurm_job_id": number, "cell": cell})
    errors, checks = [], {}

    def warn_walltime(signum, frame):
        try:
            (control / "SLURM_WALLTIME_NOTICE").write_text("USR1\n")
        except OSError as exc:
            os.write(2, f"Could not preserve wall time notice: {exc}\n".encode())
        os.write(2, b"Approaching wall time. Preserve evidence and do not resubmit.\n")

    prior = signal.signal(signal.SIGUSR1, warn_walltime)
    try:
        try:
            receipt = verified_parent(arm, end, signed)
            inputs = check_inputs(arm, end)
            stage(parent, out, receipt)
            preparation_s = math.ceil(time.monotonic() - started)
            write(control / "input_check.json", {**inputs, "preparation_s": preparation_s})
            args = runner_args(arm, end, signed, control, out, preparation_s)
            subprocess.run([sys.executable, *args, "--validate-only"], check=True)
            subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                            "--nproc_per_node=4", *args], check=True)
        except Exception as exc:
            errors.append(f"preparation or training: {type(exc).__name__}: {exc}")
        try:
            release = read(control / "release.json")
            checks = verify_phase(out, arm, end, release, parent)
            check_final(out, arm, end, release)
        except Exception as exc:
            errors.append(f"endpoint: {type(exc).__name__}: {exc}")
        result = old.archive_phase(arm, end, signed, out, control, destination, errors, checks,
                                   extra_files=(SNAPSHOT[end],))
    finally:
        signal.signal(signal.SIGUSR1, prior)
    if result["status"] != "PASSED":
        raise RuntimeError(json.dumps(result["errors"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("matrix")
    cmd = sub.add_parser("command")
    cmd.add_argument("cell", choices=("checkout", *CELLS))
    cmd.add_argument("--sha", required=True)
    cmd.add_argument("--prerequisite-sacct", type=Path)
    cmd.add_argument("--first-proof", type=Path)
    run = sub.add_parser("run")
    run.add_argument("cell", choices=CELLS)
    run.add_argument("--validate-only", action="store_true")
    sub.add_parser("first-update").add_argument("cell", choices=CELLS)
    args = parser.parse_args()
    if args.action == "matrix":
        print(json.dumps({cell: {"id": job_id(cell), "wall_s": allocation(cell)}
                          for cell in ("checkout", *CELLS)}, indent=2))
    elif args.action == "command":
        print(json.dumps(command(args)))
    else:
        signed = binding.require_binding()
        if ROOT != CHECKOUT or os.environ.get("EXPECTED_SHA") != signed["deployment_commit"]:
            raise ValueError("requires frozen extension checkout")
        if args.action == "first-update":
            print(json.dumps(first_update(args.cell, signed), indent=2))
        else:
            execute(args.cell, signed, args.validate_only)


if __name__ == "__main__":
    main()
