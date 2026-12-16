"""Prepare the six signed RMS100/fast125 cells or run one in its frozen allocation."""
import argparse
import hashlib
import json
import os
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
from release.contrastive_long_binding import require_binding

AREA = ROOT / "results/infra/contrastive_targets_20261118"
PROPOSAL = AREA / "training_proposal_20261202"
ESTIMATE = PROPOSAL / "estimate.json"
DECISION = AREA / "training_release_20261203/decisions.json"
CALIBRATION = AREA / "calibration_execution_20261121"
HISTORICAL = AREA / "releases/benchmark_20261121"
ARMS = ("C0", "CN", "CR")
CELLS = tuple(f"{arm}-{step}" for arm in ARMS for step in (5000, 19618))
CAMPAIGN = "contrastive-long-20261203"
WORK = Path("/leonardo_work/IscrB_WearUsFM")
SCRATCH = Path("/leonardo_scratch/large/userexternal/sbenatti")
CHECKOUT = WORK / "wearusfm_campaigns" / CAMPAIGN
RUNS = SCRATCH / "wearusfm_runs/contrastive_targets_long_20261203"
ARCHIVE = WORK / "wearusfm_runs/archive/contrastive_targets_long_20261203"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def identity(path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return {"bytes": size, "sha256": digest.hexdigest()}


def split(cell):
    if cell not in CELLS:
        raise ValueError(f"unknown training cell: {cell}")
    arm, step = cell.split("-")
    return arm, int(step)


def allocation(cell):
    estimate = read(ESTIMATE)
    if cell == "checkout":
        return estimate["shared_checkout"]["wall_s"]
    arm, endpoint = split(cell)
    phase, = [p for p in estimate["arms"][arm]["phases"] if p["end_step"] == endpoint]
    return phase["requested_wall_s"]


def duration(seconds):
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def job_id(cell):
    if cell != "checkout":
        split(cell)
    return f"CONTRAST-LONG-{cell}-20261203"


def parent_cell(cell):
    return None if cell == "checkout" else ("checkout" if split(cell)[1] == 5000 else cell.split("-")[0] + "-5000")


def dependencies(cell, sha, accounting, ledger):
    """Match a fresh sacct snapshot to the immutable common ledger before rendering."""
    if (ledger / job_id(cell)).exists():
        raise ValueError("logical ID already used: collect the existing receipt")
    previous = parent_cell(cell)
    if previous is None:
        if accounting is not None:
            raise ValueError("checkout takes no prerequisite")
        return []
    if accounting is None:
        raise ValueError("a current sacct -X -n -P -j ID -o JobIDRaw,JobName,State,ExitCode snapshot is required")
    logical = job_id(previous)
    record = read(ledger / logical / "state.json")
    if (record.get("id"), record.get("campagna"), record.get("codice_sha"), record.get("stato")) != (
            logical, CAMPAIGN, sha, "sottomesso"):
        raise ValueError("prerequisite ledger identifies a different release or job")
    if not 0 <= time.time() - accounting.stat().st_mtime <= 300:
        raise ValueError("refresh prerequisite sacct snapshot (last five minutes)")
    fields = accounting.read_text().strip().split("|")
    if len(fields) != 4 or fields[:2] != [str(record["job_slurm"]), logical]:
        raise ValueError("sacct must contain exactly the expected prerequisite allocation row")
    if fields[2:] == ["COMPLETED", "0:0"]:
        return []
    if fields[2] in ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING"):
        return ["--dopo", logical]
    raise ValueError("prerequisite did not complete successfully")


def submit_arguments(cell, sha, deps):
    wall = allocation(cell)
    quota = 0 if cell == "checkout" else wall * 4 / 3600
    common = ["python3", "scripts/submit_job.py", "--id", job_id(cell), "--agente", "claude",
              "--campagna", CAMPAIGN, "--gpu-ore", str(quota), *deps]
    if cell == "checkout":
        return common + ["--script-stdin", "scripts/slurm/campaign_checkout.sbatch", "--",
                         "--no-requeue", "--cpus-per-task=4", "--mem=2G", "--time=" + duration(wall),
                         f"--output={SCRATCH}/wearusfm_runs/%x_%j.out", f"--error={SCRATCH}/wearusfm_runs/%x_%j.err",
                         f"--export=ALL,CAMPAIGN={CAMPAIGN},CAMPAIGN_SHA={sha},EXPECTED_SHA={sha}"]
    return common + ["--", "--no-requeue", "--signal=B:USR1@180", "--cpus-per-task=32", "--gres=gpu:4", "--mem=240G", "--time=" + duration(wall),
                     f"--export=ALL,CODE_DIR={CHECKOUT},EXPECTED_SHA={sha},TORCH_DIST_INIT_BARRIER=1",
                     str(CHECKOUT / "scripts/slurm/contrastive_long_training.sbatch"), cell]


def prepared_command(cell, sha, accounting):
    if require_binding()["deployment_commit"] != sha:
        raise ValueError("deployment SHA differs from the signed review binding")
    deps = dependencies(cell, sha, accounting, Path.home() / "wearusfm_local/jobs")
    preparer = Path("/Users/simonebenatti/dev/wearusfm/scripts/mac_launcher_command.py")
    raw = subprocess.check_output(["python3", str(preparer), str(ROOT), sha, "--", *submit_arguments(cell, sha, deps)])
    return json.loads(raw)


def checked_allocation(cell, fields, job_number):
    check_resources(fields, job_number, job_id(cell), allocation(cell))


def check_resources(fields, job_number, name, wall_s):
    info = dict(item.split("=", 1) for item in fields.split() if "=" in item)
    expected = {"JobId": job_number, "JobName": name, "NumNodes": "1", "NumCPUs": "32",
                "Partition": "boost_usr_prod", "QOS": "normal", "TimeLimit": duration(wall_s)}
    if any(info.get(k) != v for k, v in expected.items()):
        raise ValueError(f"actual SLURM allocation differs: expected {expected}")
    tres = dict(t.split("=", 1) for t in info.get("AllocTRES", "").split(",") if "=" in t)
    if tres.get("gres/gpu") != "4" or tres.get("mem") not in ("240G", "245760M"):
        raise ValueError("actual SLURM GPU/memory allocation differs")



def first_phase_pins(out, archive, arm, binding):
    from release.contrastive_long_readout import verify_phase

    receipt = archive / "phase_receipt.json"
    initial_cell = arm + "-5000"
    result = read(receipt)
    if (result.get("status"), result.get("arm"), result.get("endpoint"), result.get("binding")) != (
            "PASSED", arm, 5000, binding):
        raise ValueError("no successful first-phase receipt for this release")
    if (result.get("cell") != initial_cell or result.get("errors") != []
            or identity(receipt) != identity(RUNS / "control" / initial_cell / receipt.name)):
        raise ValueError("first phase receipt disagrees with scratch control or contains errors")
    slurm_id = result.get("slurm_job_id")
    if not isinstance(slurm_id, str) or not slurm_id.isdecimal():
        raise ValueError("first phase allocation ID missing")
    row = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", slurm_id, "-o", "JobIDRaw,JobName,State,ExitCode"],
                                  text=True, timeout=30).strip().split("|")
    if row != [slurm_id, job_id(initial_cell), "COMPLETED", "0:0"]:
        raise ValueError("first phase allocation was not COMPLETED 0:0")
    for name in ("checkpoint.pt", "summary.json", "config.json", "metrics.jsonl",
                 *(f"numeric_profile.rank{r}.json" for r in range(4)),
                 *(f"ddp_layout.step0005000.rank{r}.json" for r in range(4))):
        pin = result["files"][name]
        if identity(archive / name) != pin or identity(out / name) != pin:
            raise ValueError(f"first phase changed in archive or scratch: {name}")
    if result["observations"] != verify_phase(archive, arm, 5000):
        raise ValueError("first phase archived observations differ on independent reread")
    return {"resume_checkpoint_sha256": result["files"]["checkpoint.pt"]["sha256"],
            "resume_summary_sha256": result["files"]["summary.json"]["sha256"]}


def cell_files(cell, binding, control, out):
    from contrastive_prepare import source_digest

    arm, endpoint = split(cell)
    history = read(HISTORICAL / f"benchmark_{arm}.job.json")
    name = f"{arm}.{endpoint}.config.json"
    cfg = runpy.run_path(str(PROPOSAL / "prepare_recipes.py"))["candidate_files"]()[name]
    cfg_path = control / name
    cfg_path.write_bytes(cfg)
    config_sha = identity(cfg_path)["sha256"]
    if config_sha != read(PROPOSAL / "plan.json")["config_sha256"][name] or history["arm"] != arm:
        raise ValueError("historical recipe or arm mismatch")
    release = {"campaign": CAMPAIGN, "status": "APPROVED_FOR_TRAINING", "stage": "training", "arm": arm,
               "phase": "initial" if endpoint == 5000 else "resume", "ddp_resume_policy": "neutral_backward_v1",
               "source_sha256": source_digest(), "config_sha256": config_sha, "review_pin": binding["review_commit"],
               "world_size": 4, "workers_per_rank": 6, "time_limit_s": allocation(cell) - 300,
               "inputs": {k: v["sha256"] for k, v in history["inputs"].items()},
               "audit_sha256": history["audit"]["sha256"], "audit_sacct": history["audit_sacct"],
               "calibration_sha256": history["calibration_report"]["sha256"], "cohort_sha256": history["cohort"]["sha256"],
               "approved_training_gpu_hours": 131, "measured_budget_sha256": identity(ESTIMATE)["sha256"]}
    for kind, file in (("scientific_decision_pin", DECISION), ("budget_decision_pin", ESTIMATE)):
        release[kind] = {"path": str(file.relative_to(ROOT)), **identity(file)}
    if endpoint == 19618:
        release.update(first_phase_pins(out, ARCHIVE / arm / "5000", arm, binding))
    rel_path = control / "release.json"
    write(rel_path, release)
    return runner_args(history, cfg_path, rel_path, out, release, ESTIMATE)


def runner_args(history, cfg_path, rel_path, out, release, estimate):
    cmd = [str(ROOT / "scripts/contrastive_run.py"), "--config", str(cfg_path), "--stage", "training",
           "--release", str(rel_path), "--out-dir", str(out), "--time-limit-s", str(release["time_limit_s"]),
           "--calibration-report", str(CALIBRATION / "calibration_report.json"),
           "--calibration-run-dir", str(CALIBRATION / "calibration"), "--audit-report", history["audit"]["path"],
           "--cohort", str(ROOT / history["cohort"]["path"]), "--measured-budget", str(estimate)]
    for key in ("manifest", "window_seconds", "scales"):
        cmd.extend(["--" + key.replace("_", "-"), history["inputs"][key]["path"]])
    for folder in history["roots"]:
        cmd.extend(["--root", folder])
    for member in ARMS:
        cmd.extend(["--benchmark-summary", f"{member}={AREA}/benchmark_execution_20261121/{member}/summary.json"])
    return cmd


def checked_checkpoint(out, arm, endpoint, release):
    import torch

    cp = torch.load(str(out / "checkpoint.pt"), map_location="cpu", mmap=True, weights_only=False)
    provenance = cp["contrastive_provenance"]
    if (cp["step"] != endpoint or cp["world_size"] != 4 or len(cp["rank_rng"]) != 4
            or cp["ddp_resume_policy"] != "neutral_backward_v1"
            or cp["config"]["contrastive"]["arm"] != arm or cp["config"]["max_steps"] != endpoint
            or cp["contrastive_state"]["queue"]["last_step"] != endpoint - 1
            or cp["contrastive_initial_sha256"] != read(HISTORICAL / "cohort/cohort.json")["initial_state_sha256"]
            or provenance != {"source_sha256": release["source_sha256"], "cohort_sha256": release["cohort_sha256"],
                              "calibration_sha256": release["calibration_sha256"], "input_sha256": release["inputs"]}):
        raise ValueError("rolling checkpoint does not identify this arm, cohort and endpoint")


def preserve(cell, binding, out, control, archive, errors, checks):
    arm, endpoint = split(cell)
    return archive_phase(arm, endpoint, binding, out, control, archive, errors, checks)


def archive_phase(arm, endpoint, binding, out, control, archive, errors, checks, *, extra_files=()):
    """Publish the outcome even if a completed trainer fails its scientific postcondition."""
    cell = f"{arm}-{endpoint}"
    record = {"cell": cell, "arm": arm, "endpoint": endpoint, "binding": binding,
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "errors": errors,
              "observations": checks, "files": {}, "status": "FAILED_REQUIRES_REVIEW"}
    started = time.monotonic()
    names = ["checkpoint.pt", "summary.json", "config.json", "metrics.jsonl", *extra_files]
    for pattern in ("ddp_*.json", "numeric_profile*.json"):
        names.extend(sorted(p.name for p in out.glob(pattern)))
    try:
        # The receipt is written last. A partial archive cannot admit a continuation.
        archive.mkdir(parents=True, exist_ok=False)
        files = [(out / n, n) for n in names]
        files.extend((file, file.name) for file in control.glob("*.json"))
        for src, name in files:
            if not src.is_file():
                errors.append(f"archive: missing {name}")
                continue
            dst = archive / name
            shutil.copyfile(src, dst)
            expected = identity(src)
            if identity(dst) != expected:
                raise ValueError(f"archive checksum mismatch: {name}")
            record["files"][name] = expected
        record["archive_copy_verify_s"] = time.monotonic() - started
        record["slurm_walltime_notice"] = (control / "SLURM_WALLTIME_NOTICE").exists()
        if not errors:
            record["status"] = "PASSED"
        write(archive / "phase_receipt.json", record)
    except (OSError, ValueError) as exc:
        record["status"] = "FAILED_REQUIRES_REVIEW"
        errors.append(f"archive: {exc}")
    write(control / "phase_receipt.json", record)
    if record["status"] == "PASSED" and identity(archive / "phase_receipt.json") != identity(control / "phase_receipt.json"):
        raise ValueError("durable phase receipt differs")
    return record


def execute(cell, validate_only):
    from release.contrastive_long_readout import verify_phase

    binding = require_binding()
    if ROOT != CHECKOUT or os.environ.get("EXPECTED_SHA") != binding["deployment_commit"]:
        raise ValueError("frozen campaign path and release SHA required")
    arm, endpoint = split(cell)
    out = RUNS / "runs" / arm
    control = RUNS / "control" / cell
    archive = ARCHIVE / arm / str(endpoint)
    if control.exists() or archive.exists() or (endpoint == 5000 and out.exists()):
        raise ValueError("existing phase, receipt or output: inspect it; no implicit retry")
    if validate_only:
        with tempfile.TemporaryDirectory() as tmp:
            args = cell_files(cell, binding, Path(tmp), out)
            subprocess.run([sys.executable, *args, "--validate-only"], check=True)
        return
    job_number = os.environ["SLURM_JOB_ID"]
    actual = subprocess.check_output(["scontrol", "show", "job", "-o", job_number], text=True)
    checked_allocation(cell, actual, job_number)
    control.mkdir(parents=True, exist_ok=False)
    # SLURM signals only the batch controller. Do not interrupt a valid optimizer step;
    # if SLURM later kills the job, the earlier endpoint is already immutable in WORK.
    def warn_walltime(signum, frame):
        try:
            (control / "SLURM_WALLTIME_NOTICE").touch()
        except OSError as exc:
            os.write(2, f"Could not persist walltime notice: {exc}\n".encode())
        os.write(2, b"SLURM walltime notice; collect this phase and its accounting.\n")

    prior_handler = signal.signal(signal.SIGUSR1, warn_walltime)
    errors, checks = [], {}
    try:
        args = cell_files(cell, binding, control, out)
        subprocess.run([sys.executable, *args, "--validate-only"], check=True)
        subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                        "--nproc_per_node=4", *args], check=True)
    except Exception as exc:  # with nonzero exit, still publish available evidence, including rank receipts
        errors.append(f"trainer/preparation: {type(exc).__name__}: {exc}")
    # Diagnose the boundary independently even if the neutral backward or trainer failed.
    try:
        checks = verify_phase(out, arm, endpoint)
        checked_checkpoint(out, arm, endpoint, read(control / "release.json"))
    except Exception as exc:
        errors.append(f"endpoint: {type(exc).__name__}: {exc}")
    try:
        receipt = preserve(cell, binding, out, control, archive, errors, checks)
    finally:
        signal.signal(signal.SIGUSR1, prior_handler)
    if receipt["status"] != "PASSED":
        raise RuntimeError(json.dumps(receipt["errors"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("matrix", help="show the reviewed cells and limits, without rendering a submission")
    command = subs.add_parser("command", help="prepare cmd/workdir on the Mac; never submit")
    command.add_argument("cell", choices=("checkout", *CELLS))
    command.add_argument("--sha", required=True, help="published binding-only deployment commit")
    command.add_argument("--prerequisite-sacct", type=Path,
                         help="fresh sacct -X -n -P -j ID -o JobIDRaw,JobName,State,ExitCode from launcher")
    run = subs.add_parser("run", help="validate or execute from the frozen checkout on Leonardo")
    run.add_argument("cell", choices=CELLS)
    run.add_argument("--validate-only", action="store_true", help="check the real prerequisites, no training")
    args = parser.parse_args()
    if args.action == "matrix":
        print(json.dumps({cell: {"id": job_id(cell), "parent": parent_cell(cell), "wall_s": allocation(cell)}
                          for cell in ("checkout", *CELLS)}, indent=2))
    elif args.action == "command":
        print(json.dumps(prepared_command(args.cell, args.sha, args.prerequisite_sacct)))
    else:
        execute(args.cell, args.validate_only)


if __name__ == "__main__":
    main()
