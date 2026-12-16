"""Only prepare local commands. Execute a single named evaluation inside its reviewed SLURM allocation."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from release import eval19618_binding as binding
from release.eval19618_plan import CAMPAIGN, ARMS, SHARDS, verify
from release import contrastive_long_jobs as training
from release.contrastive_long_jobs import read, write, identity, duration, SCRATCH, WORK

CHECKOUT = WORK / "wearusfm_campaigns" / CAMPAIGN
RESULTS = WORK / "wearusfm_runs/results" / CAMPAIGN
CACHES = SCRATCH / "wearusfm_runs/results" / CAMPAIGN
LEDGER = Path.home() / "wearusfm_local/jobs"
SCRIPT = "scripts/slurm/eval19618.sbatch"
ACCOUNTING = "JobIDRaw,JobName,State,ExitCode"


def sacct(numbers):
    cmd = ["sacct", "-X", "-n", "-P", "-j", ",".join(numbers), "-o", ACCOUNTING]
    return subprocess.check_output(cmd, timeout=60, text=True).splitlines()


def validate_g1(signed, out):
    """Gate the entire matrix before opening even the first extraction."""
    from release.contrastive_long_readout import verify_recorded_phase
    from release.contrastive_long_sources import RELEASE_SOURCE
    from release.contrastive_long_evidence import checked_recipes

    ids = [number for jobs in binding.JOBS.values() for number in jobs.values()]
    rows = sacct(ids)
    if sorted(rows) != sorted(binding.accounting_line(a, s) for s in binding.JOBS for a in ARMS):
        raise ValueError("G-1 requires exact sacct COMPLETED 0:0 for all six allocations")
    _, configs, hashes = checked_recipes()
    proof = {}
    for arm in ARMS:
        first = None
        for step in (5000, 19618):
            cell = f"{arm}-{step}"
            folder = training.ARCHIVE / arm / str(step)
            if folder.is_symlink() or (folder / "STOP").exists() or (folder / "phase_receipt.json").is_symlink():
                raise ValueError(f"G-1 invalid archive directory for {cell}")
            raw = (folder / "phase_receipt.json").read_bytes()
            pin = binding.parent_pin(arm, step, raw)
            if step == 19618 and pin != signed["parents"][arm]:
                raise ValueError(f"G-1 {cell} not bound to this review")
            receipt = json.loads(raw)
            for name, file_pin in receipt["files"].items():
                path = folder / name
                if Path(name).name != name or path.is_symlink() or identity(path) != file_pin:
                    raise ValueError(f"G-1 altered archive member {cell}/{name}")
            key = f"{arm}.{step}.config.json"
            release = read(folder / "release.json")
            if (read(folder / "config.json") != configs[key] or release["arm"] != arm
                    or release["phase"] != ("initial" if step == 5000 else "resume")
                    or release["status"] != "APPROVED_FOR_TRAINING" or release["stage"] != "training"
                    or release["campaign"] != training.CAMPAIGN or release["ddp_resume_policy"] != "neutral_backward_v1"
                    or release["config_sha256"] != hashes[key] or identity(folder / key)["sha256"] != hashes[key]
                    or release["source_sha256"] != RELEASE_SOURCE
                    or release["review_pin"] != binding.PREVIOUS["review_commit"]):
                raise ValueError("G-1 historical recipe or training release mismatch")
            if first is not None and (release["resume_checkpoint_sha256"] != first["checkpoint.pt"]
                                      or release["resume_summary_sha256"] != first["summary.json"]):
                raise ValueError("G-1 broken chain of training checkpoints")
            if verify_recorded_phase(folder, arm, step, RELEASE_SOURCE) != receipt["observations"]:
                raise ValueError(f"G-1 failed O-A/O-B/O-C verification of {cell}")
            if step == 19618:
                training.checked_checkpoint(folder, arm, step, release)
            else:
                first = pin
            proof[cell] = pin
    out.mkdir(parents=True, exist_ok=False)
    write(out / "g1.json", {"status": "PASSED", "parents": signed["parents"],
                             "verified_archives": proof, "sacct": rows, "dose_evaluated": 19618})


def output(cell, spec):
    return (CACHES if spec["gpu"] else RESULTS / "analysis") / cell


def control(cell):
    return RESULTS / "control" / cell


def unused(cell, spec):
    for path in (control(cell), output(cell, spec)):
        if path.exists() or path.is_symlink():
            raise ValueError(f"existing output for {cell}, no retry")


def inventory(folder):
    pins = {}
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"not an independent output directory: {folder}")
    for path in sorted(folder.rglob("*")):
        if path.is_symlink() or path.name in ("failed.json", "STOP"):
            raise ValueError(f"incomplete or noncanonical output {path}")
        if path.is_file():
            pins[str(path.relative_to(folder))] = identity(path)
    if not pins:
        raise ValueError("missing job products")
    return pins


def prerequisite_records(jobs, cell, parent_ids):
    needs = jobs[cell]["needs"]
    if (set(parent_ids) != set(needs) or len(set(parent_ids.values())) != len(needs)
            or any(not re.fullmatch("[0-9]+", n) for n in parent_ids.values())):
        raise ValueError("missing, reused or unexpected predecessor")
    return {jobs[k]["id"]: parent_ids[k] for k in needs}


def dependencies(jobs, cell, signed, parent_ids):
    # Slurm may finish a predecessor a moment before accounting catches up.
    names = prerequisite_records(jobs, cell, parent_ids)
    expected = sorted(f"{num}|{name}|COMPLETED|0:0" for name, num in names.items())
    for attempt in range(4):
        if sorted(sacct(names.values())) == expected:
            break
        if attempt == 3:
            raise ValueError("predecessors did not all complete successfully")
        time.sleep(3)
    proof = {}
    for key in jobs[cell]["needs"]:
        if key == "checkout":
            continue
        path = control(key) / "passed.json"
        report = read(path)
        if (report["status"] != "PASSED" or report["cell"] != key or report["binding"] != signed
                or report["slurm_job_id"] != parent_ids[key] or report["spec"] != jobs[key]
                or (control(key) / "failed.json").exists()):
            raise ValueError(f"receipt mismatch for prerequisite {key}")
        # A classification extractor needs prior pose completion, not the pose tensors.
        if jobs[cell]["gpu"] and jobs[key]["gpu"]:
            if identity(CACHES / key / "receipt.json") != report["outputs"]["receipt.json"]:
                raise ValueError("missing or changed pose extraction receipt")
        elif report["outputs"] != inventory(output(key, jobs[key])):
            raise ValueError(f"changed products for {key}")
        proof[key] = identity(path)
    if jobs[cell]["gpu"]:
        gate = read(output("g1", jobs["g1"]) / "g1.json")
        if gate["status"] != "PASSED" or gate["parents"] != signed["parents"]:
            raise ValueError("G-1 pending or different parents")
    return proof


def dispatch(jobs, cell, signed, out):
    spec = jobs[cell]
    arm, kind = spec["arm"], spec["task"]
    hashes = {a: signed["parents"][a]["checkpoint.pt"] for a in ARMS}
    code = signed["deployment"]
    if cell == "g1":
        validate_g1(signed, out)
    elif spec["gpu"]:
        from release import eval19618_extract as extract
        folder = training.ARCHIVE / arm / "19618"
        if binding.parent_pin(arm, 19618, (folder / "phase_receipt.json").read_bytes()) != signed["parents"][arm]:
            raise ValueError("parent changed after G-1")
        for name, digest in signed["parents"][arm].items():
            if name != "receipt" and identity(folder / name)["sha256"] != digest:
                raise ValueError(f"{name} changed after G-1")
        extract.extract(arm, kind, folder / "checkpoint.pt", out, spec["wall_s"])
        extract.validate_receipt(out, arm, kind, hashes[arm], code)
        archived = control(cell) / "metadata"
        archived.mkdir()
        for src in out.glob("*.json"):
            dst = archived / src.name
            shutil.copyfile(src, dst)
            if identity(src) != identity(dst):
                raise ValueError("extraction provenance copy differs")
    elif kind == "ridge":
        from release import eval19618_pose as pose
        pose.fit(arm, CACHES / f"{arm}-pose", hashes[arm], out, wall_s=spec["wall_s"])
    elif cell == "pose-report":
        from release import eval19618_pose as pose
        pose.report({a: RESULTS / "analysis" / f"{a}-ridge" for a in ARMS}, hashes, out)
        pose.verify_report(out, hashes)
    else:
        from release import eval19618_class as probes
        def cache(a, tasks):
            folders = [CACHES / f"{a}-{t}" if t in tasks else None for t in ("p1","p2")]
            pins = probes.caches_for(a, *folders, hashes[a])
            if any(p["extraction_code_sha"] != code for p in pins.values()):
                raise ValueError("mismatched feature extraction deployment")
            return pins
        if kind in SHARDS:
            task = "p2" if kind == "p2" else "p1"
            probes.run_shard(arm, kind, cache(arm, [task]), out, code)
        elif cell == "joint":
            shards = {a: {s: RESULTS / "analysis" / f"{a}-fit-{s}" / "shard.json" for s in SHARDS} for a in ARMS}
            probes.compare(shards, {a: cache(a, ["p1", "p2"]) for a in ARMS},
                           RESULTS / "analysis/pose-report", out, code)
        else:
            raise ValueError("not a registered evaluation job")


def check_allocation(spec, number, info):
    fields = dict(x.split("=", 1) for x in info.split() if "=" in x)
    expected = {"JobId": number, "JobName": spec["id"], "NumNodes": "1", "NumCPUs": str(spec["cpu"]),
                "Partition": spec["partition"], "TimeLimit": duration(spec["wall_s"])}
    tres = dict(t.split("=", 1) for t in fields.get("AllocTRES", "").split(",") if "=" in t)
    if (any(fields.get(k) != v for k, v in expected.items())
            or tres.get("mem") not in (f"{spec['mem_gib']}G", f"{spec['mem_gib'] * 1024}M")
            or tres.get("gres/gpu", "0") != str(spec["gpu"])
            or (spec["gpu"] and fields.get("QOS") != "normal")):
        raise ValueError(f"foreign SLURM allocation, expected {spec}")
    threads = str(1 if spec["gpu"] else spec["cpu"])
    if any(os.environ.get(k) != threads for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS")):
        raise ValueError("wrong numerical thread limit")


def execute(jobs, cell, signed, parent_ids):
    spec = jobs[cell]
    unused(cell, spec)
    number = os.environ["SLURM_JOB_ID"]
    info = subprocess.check_output(["scontrol", "show", "job", "-o", number], text=True, timeout=30)
    check_allocation(spec, number, info)
    folder = control(cell)
    folder.mkdir(parents=True, exist_ok=False)
    begun = time.monotonic()
    record = {"cell": cell, "spec": spec, "binding": signed, "slurm_job_id": number,
              "predecessors": parent_ids}
    write(folder / "start.json", record)
    try:
        record["dependencies"] = dependencies(jobs, cell, signed, parent_ids)
        out = output(cell, spec)
        dispatch(jobs, cell, signed, out)
        record["outputs"] = inventory(out)
        record["elapsed_s"] = time.monotonic() - begun
        write(folder / "passed.json", {**record, "status": "PASSED"})
    except BaseException as exc:
        write(folder / "failed.json", {**record, "status": "FAILED_REQUIRES_REVIEW",
                                       "error": f"{type(exc).__name__}: {exc}"})
        raise


def ledger_ids(jobs, cell, signed, ledger):
    if (ledger / jobs[cell]["id"]).exists():
        raise ValueError("ID already present: reconcile instead of resubmitting")
    ids = {}
    for key in jobs[cell]["needs"]:
        name = jobs[key]["id"]
        record = read(ledger / name / "state.json")
        if (record["id"], record["campagna"], record["codice_sha"], record["stato"]) != (
                name, CAMPAIGN, signed["deployment"], "sottomesso"):
            raise ValueError("ledger does not identify this evaluation deployment")
        ids[key] = str(record["job_slurm"])
    prerequisite_records(jobs, cell, ids)
    return ids


def active_dependencies(jobs, cell, ids, snapshot):
    expected = prerequisite_records(jobs, cell, ids)
    if not expected:
        if snapshot:
            raise ValueError("checkout needs no predecessor")
        return []
    if not snapshot or not 0 <= time.time() - snapshot.stat().st_mtime <= 300:
        raise ValueError("refresh the parent accounting snapshot")
    seen = set()
    active = []
    for line in snapshot.read_text().splitlines():
        num, name, state, exitcode = line.split("|")
        if expected.get(name) != num or name in seen:
            raise ValueError("wrong or duplicate accounting row")
        seen.add(name)
        if (state, exitcode) == ("COMPLETED", "0:0"):
            continue
        # CPU computations may follow an unfinished same-task predecessor,
        # but no GPU extraction may bypass G-1, and all fits await the pose report.
        if (state in ("PENDING", "RUNNING") and exitcode == "0:0" and not jobs[cell]["gpu"]
                and cell != "g1" and name != jobs["pose-report"]["id"]):
            active.append(name)
        else:
            raise ValueError("required predecessor not accepted")
    if seen != set(expected):
        raise ValueError("incomplete accounting snapshot")
    return active


def submit_args(jobs, cell, sha, ids, active):
    spec = jobs[cell]
    args = ["python3", "scripts/submit_job.py", "--id", spec["id"], "--agente", "claude",
            "--campagna", CAMPAIGN, "--gpu-ore", str(spec["gpu"] * spec["wall_s"] / 3600)]
    for name in active:
        args += ["--dopo", name]
    if cell == "checkout":
        args += ["--script-stdin", "scripts/slurm/campaign_checkout.sbatch"]
    args += ["--", "--no-requeue", f"--cpus-per-task={spec['cpu']}", f"--mem={spec['mem_gib']}G",
             "--time=" + duration(spec["wall_s"]), "--partition=" + spec["partition"],
             f"--output={SCRATCH}/wearusfm_runs/%x_%j.out", f"--error={SCRATCH}/wearusfm_runs/%x_%j.err"]
    if cell == "checkout":
        return args + [f"--export=ALL,CAMPAIGN={CAMPAIGN},CAMPAIGN_SHA={sha},EXPECTED_SHA={sha}"]
    if active:
        args.append("--kill-on-invalid-dep=yes")
    if spec["gpu"]:
        args += ["--gres=gpu:1", "--qos=normal"]
    return args + [f"--export=ALL,CODE_DIR={CHECKOUT},EXPECTED_SHA={sha}", str(CHECKOUT / SCRIPT), cell,
                   ",".join(f"{key}={value}" for key, value in ids.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("matrix", "parents", "command", "validate", "run"))
    parser.add_argument("cell", nargs="?")
    parser.add_argument("allocations", nargs="?")
    parser.add_argument("--sha")
    parser.add_argument("--accounting", type=Path)
    args = parser.parse_args()
    jobs = verify()["jobs"]
    if args.action == "matrix":
        print(json.dumps(jobs, indent=2))
        return
    signed = binding.require_binding()
    if args.cell not in jobs:
        parser.error("registered cell required")
    cell = args.cell
    if args.action in ("parents", "command"):
        if args.sha != signed["deployment"]:
            parser.error("wrong deployment")
        ids = ledger_ids(jobs, cell, signed, LEDGER)
        if args.action == "parents":
            print("sacct -X -n -P -j " + ",".join(ids.values()) + " -o " + ACCOUNTING if ids else "checkout")
            return
        active = active_dependencies(jobs, cell, ids, args.accounting)
        submission = submit_args(jobs, cell, args.sha, ids, active)
        preparer = "/Users/simonebenatti/dev/wearusfm/scripts/mac_launcher_command.py"
        raw = subprocess.check_output(["python3", preparer, str(ROOT), args.sha, "--", *submission])
        print(raw.decode().strip())
        return
    if ROOT != CHECKOUT or os.environ.get("EXPECTED_SHA") != signed["deployment"] or cell == "checkout":
        parser.error("requires a frozen evaluation checkout and a science allocation")
    if args.action == "validate":
        unused(cell, jobs[cell])
        if jobs[cell]["gpu"]:
            from release.eval19618_extract import check_inputs
            check_inputs(jobs[cell]["task"])
            g1 = read(control("g1") / "passed.json")
            gate = output("g1", jobs["g1"])
            if (g1["status"] != "PASSED" or g1["cell"] != "g1" or g1["binding"] != signed
                    or g1["spec"] != jobs["g1"] or (control("g1") / "failed.json").exists()
                    or g1["outputs"] != inventory(gate) or read(gate / "g1.json")["parents"] != signed["parents"]
                    or read(gate / "g1.json")["status"] != "PASSED"):
                raise ValueError("wrong G-1 receipt")
        print(json.dumps({"cell": cell, "deployment": signed["deployment"], "execution_started": False}))
        return
    pairs = [p.split("=", 1) for p in (args.allocations or "").split(",")]
    if any(len(p) != 2 for p in pairs) or len(dict(pairs)) != len(pairs):
        parser.error("one distinct allocation ID per predecessor required")
    execute(jobs, cell, signed, dict(pairs))


if __name__ == "__main__":
    main()
