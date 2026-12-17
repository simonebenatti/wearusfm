"""Temporal branch. The Mac renders one released command. Only the compute node runs training."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from release import contrastive_long_jobs as old
from release.contrastive_extension_jobs import check_inputs

CAMPAIGN = "backbone-delta-20261217"
CHECKOUT = old.WORK / "wearusfm_campaigns" / CAMPAIGN
RUNS = old.SCRATCH / "wearusfm_runs/backbone_delta_20261217"
ARCHIVE = old.WORK / "wearusfm_runs/archive/backbone_delta_20261217"
RELEASE = ROOT / "results/infra/backbone_delta_20261217/training_release.json"
PREPARER = "/Users/simonebenatti/dev/wearusfm/scripts/mac_launcher_command.py"
REVIEW_REF = "refs/remotes/origin/claude/scaling-49046-ops-20261123"
PARENT = {"checkout": None, "bench": "checkout", "train-start": "bench", "train-resume": "train-start"}
PHASES = {"bench": ("bench-start", "bench-resume"), "train-start": ("train-start",),
          "train-resume": ("train-resume",)}
STEPS = {"bench-start": 544, "bench-resume": 576, "train-start": 19618, "train-resume": 49046}
CAP = {"checkout": 240, "bench": 3600, "train-start": 43200, "train-resume": 61200}
DIAGNOSTICS = ("origin_sessions.json", "fixed_eval_set.json", "pose_panel_set.json",
               "pose_provenance.json", "fixed_eval.jsonl", "pose_panel.jsonl")


def job_id(cell):
    if cell not in PARENT:
        raise ValueError("unknown job")
    return f"DELTA-{cell}-20261217"


def estimate(gates):
    for phase in PHASES["bench"]:
        entry = gates[phase]
        if (entry["status"] != "PASSED" or entry["steps"] != STEPS[phase] or entry["phase"] != phase
                or entry["trainable_tensors"] != 272 or not 0 < entry["peak_memory_gib"] <= 36
                or not 0 < entry["seconds_per_step"] < math.inf):
            raise ValueError("benchmark quality, memory or timing")
    a, b = gates["bench-start"], gates["bench-resume"]
    if a["initial_sha256"] != b["initial_sha256"] or a["layout_sha256"] != b["layout_sha256"]:
        raise ValueError("benchmark changed initialization or DDP layout")
    rate = max(1.05, a["seconds_per_step"])
    walls = {"checkout": CAP["checkout"], "bench": CAP["bench"]}
    for name, count in (("train-start", 19618), ("train-resume", 49046 - 19618)):
        walls[name] = 300 * math.ceil((900 + 1.30 * rate * count) / 300)
        if walls[name] > CAP[name]:
            raise ValueError(f"{name} exceeds time envelope")
    return {"wall_s": walls, "rate": rate, "initial_sha256": a["initial_sha256"],
            "layout_sha256": a["layout_sha256"], "train_gpu_hours_est": 4 * rate * 49046 / 3600,
            "reserved_gpu_hours_including_bench": 4 * (sum(walls.values()) - CAP["checkout"]) / 3600}


def checked_receipt(path, cell, sha, number):
    r = old.read(path)
    if (r["status"] != "PASSED" or r["errors"] or r["slurm_job_id"] != number
            or r["binding"]["deploy"] != sha or r["binding"]["job"] != job_id(cell)
            or r["endpoint"] != STEPS[PHASES[cell][-1]] or r["slurm_walltime_notice"]):
        raise ValueError("failed or mismatched parent receipt")
    gates = r["observations"]["gates"]
    if cell == "bench" and estimate(gates) != r["observations"]["estimate"]:
        raise ValueError("incorrect benchmark budget")
    for p in PHASES[cell]:
        gate = gates[p]
        if (gate["phase"] != p or gate["steps"] != STEPS[p] or gate["status"] != "PASSED"
                or gate["trainable_tensors"] != 272):
            raise ValueError("missing parent postcondition")
    if gates[PHASES[cell][-1]]["checkpoint_sha256"] != r["files"]["checkpoint.pt"]["sha256"]:
        raise ValueError("parent checkpoint does not match verification")
    return r


def prerequisites(cell, sha, accounting, ledger):
    if (ledger / job_id(cell)).exists():
        raise ValueError("ID already exists, reconcile it")
    before = PARENT[cell]
    if before is None:
        if accounting is not None:
            raise ValueError("unexpected dependency")
        return None
    if not accounting or not 0 <= time.time() - accounting.stat().st_mtime <= 300:
        raise ValueError("current sacct snapshot required")
    prev = job_id(before)
    state = old.read(ledger / prev / "state.json")
    number = str(state["job_slurm"])
    if (state["id"], state["campagna"], state["agente"], state["codice_sha"], state["stato"]) != (
            prev, CAMPAIGN, "gpt", sha, "sottomesso"):
        raise ValueError("wrong ledger provenance")
    if not number.isdigit() or accounting.read_text().strip().split("|") != [number, prev, "COMPLETED", "0:0"]:
        raise ValueError("accounting must match exactly one successful prior job")
    return number


def check_review(sha, ref):
    """The operator refreshes origin before each phase. Check one local snapshot of Claude's branch."""
    if not ref or not re.fullmatch(r"[a-f0-9]{40}:docs/reviews/[A-Za-z0-9_][A-Za-z0-9_.-]*\.md", ref):
        raise ValueError("Claude 2 review commit and document required before any job")
    review, path = ref.split(":")
    try:
        tip = subprocess.check_output(["git", "rev-parse", "--verify", REVIEW_REF + "^{commit}"], cwd=ROOT).decode().strip()
        subprocess.check_output(["git", "merge-base", "--is-ancestor", review, tip], cwd=ROOT)
        verdict = subprocess.check_output(["git", "cat-file", "blob", ref], cwd=ROOT)
        current = subprocess.check_output(["git", "cat-file", "blob", f"{tip}:{path}"], cwd=ROOT)
    except subprocess.CalledProcessError as exc:
        raise ValueError("review or its ancestry cannot be verified on " + REVIEW_REF) from exc
    if current != verdict:
        raise ValueError("Claude 2 review changed or was withdrawn on " + REVIEW_REF)
    if f"APPROVED {sha}".encode() not in verdict.splitlines():
        raise ValueError("approval for this deployment is missing")


def release_binding(sha, digest, budget):
    # The independent verdict and measured envelope are published separately after the benchmark.
    item = old.read(RELEASE)
    if (item["deploy"] != sha or item["benchmark_sha256"] != digest or item["estimate"] != budget
            or item["verdict"] != "APPROVED" or not re.fullmatch("[0-9a-f]{40}", item["review_commit"])):
        raise ValueError("missing or inconsistent training release")
    check_review(sha, item["review_commit"] + ":" + item["review_path"])
    snapshot = subprocess.check_output(["git", "show", "HEAD:" + str(RELEASE.relative_to(ROOT))], cwd=ROOT)
    if snapshot != RELEASE.read_bytes():
        raise ValueError("uncommitted training release")
    return old.identity(RELEASE)["sha256"]


def arguments(cell, sha, wall, exports):
    argv = ["python3", "scripts/submit_job.py", "--id", job_id(cell), "--agente", "gpt",
            "--campagna", CAMPAIGN, "--gpu-ore", str(0 if cell == "checkout" else 4 * wall / 3600)]
    if cell == "checkout":
        return argv + ["--script-stdin", "scripts/slurm/campaign_checkout.sbatch", "--", "--no-requeue",
                       "--cpus-per-task=4", "--mem=2G", "--time=" + old.duration(wall),
                       f"--output={old.SCRATCH}/wearusfm_runs/%x_%j.out", f"--error={old.SCRATCH}/wearusfm_runs/%x_%j.err",
                       f"--export=ALL,CAMPAIGN={CAMPAIGN},CAMPAIGN_SHA={sha},EXPECTED_SHA={sha}"]
    env = [f"CODE_DIR={CHECKOUT}", f"EXPECTED_SHA={sha}", "TORCH_DIST_INIT_BARRIER=1", *exports]
    return argv + ["--", "--no-requeue", "--cpus-per-task=32", "--gres=gpu:4", "--mem=240G",
                   "--time=" + old.duration(wall), "--export=ALL," + ",".join(env),
                   str(CHECKOUT / "scripts/slurm/backbone_delta.sbatch"), cell]


def prepare(args):
    cell, sha = args.cell, args.sha
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("full deployment SHA required")
    for cmd in (["status", "--porcelain"], ["diff", sha, "--", "scripts", "src", "tests"]):
        if subprocess.check_output(["git", *cmd], cwd=ROOT):
            raise ValueError("dirty worktree or changed executable code")
    ledger = Path.home() / "wearusfm_local/jobs"
    parent = prerequisites(cell, sha, args.accounting, ledger)
    env, wall = [], CAP[cell]
    if cell.startswith("train"):
        parent_receipt = checked_receipt(args.receipt, PARENT[cell], sha, parent)
        budget = parent_receipt["observations"]["estimate"]
        digest = old.identity(args.receipt)["sha256"]
        bench_sha = digest if cell == "train-start" else parent_receipt["binding"]["benchmark_sha256"]
        release_sha = release_binding(sha, bench_sha, budget)
        if cell == "train-resume" and release_sha != parent_receipt["binding"]["release_sha256"]:
            raise ValueError("release changed during training")
        wall = budget["wall_s"][cell]
        if type(wall) is not int or not 0 < wall <= CAP[cell]:
            raise ValueError("outside envelope")
        env = [f"DELTA_PARENT_ID={parent}", f"DELTA_PARENT_SHA={digest}", f"DELTA_RELEASE_SHA={release_sha}"]
    else:
        check_review(sha, args.review)
        if args.receipt is not None:
            raise ValueError("unexpected receipt")
    cmd = ["python3", PREPARER, str(ROOT), sha, "--", *arguments(cell, sha, wall, env)]
    return json.loads(subprocess.check_output(cmd, cwd=ROOT))


def parent_on_cluster(cell, sha, out):
    before = PARENT[cell]
    receipt = ARCHIVE / before / "phase_receipt.json"
    digest, number = os.environ["DELTA_PARENT_SHA"], os.environ["DELTA_PARENT_ID"]
    release = os.environ["DELTA_RELEASE_SHA"]
    if old.identity(receipt)["sha256"] != digest or not re.fullmatch("[0-9a-f]{64}", release):
        raise ValueError("parent or release changed")
    prev = checked_receipt(receipt, before, sha, number)
    if cell == "train-resume":
        if prev["binding"]["release_sha256"] != release:
            raise ValueError("release changed")
        for name in ("gate.train-start.json", "checkpoint.pt", "metrics.jsonl", "checkpoint_step0019618.pt", *DIAGNOSTICS):
            if old.identity(out / name) != prev["files"][name]:
                raise ValueError("training output changed since archival")
        digest = prev["binding"]["benchmark_sha256"]
    bench = ARCHIVE / "bench/phase_receipt.json"
    if old.identity(bench)["sha256"] != digest:
        raise ValueError("benchmark changed")
    budget = estimate(old.read(bench)["observations"]["gates"])
    if prev["observations"]["estimate"] != budget:
        raise ValueError("changed budget")
    initial = old.read(bench)["observations"]["gates"]["bench-start"]["initial_sha256"]
    return budget, {"benchmark_sha256": digest, "initial_sha256": initial, "release_sha256": release, "parent_id": number,
                    "parent_sha256": os.environ["DELTA_PARENT_SHA"]}


def check_snapshot(out, phase):
    import torch
    from wearusfm.training.pairing import state_sha256
    copies = {"bench-start": "checkpoint_step0000544.pt", "train-start": "checkpoint_step0019618.pt",
              "train-resume": "checkpoint_postdecay.pt"}
    if phase not in copies:
        return
    def load(name):
        return torch.load(str(out / name), map_location="cpu", mmap=True, weights_only=False)
    state = load("checkpoint.pt")
    if (state["step"] != STEPS[phase] or not state.get("data_signature")
            or state_sha256(state) != state_sha256(load(copies[phase]))):
        raise ValueError("named checkpoint differs from rolling state")


def execute(cell):
    from backbone_delta_gate import verify_phase
    begun = time.monotonic()
    sha, job = os.environ["WEARUSFM_CODE_SHA"], os.environ["SLURM_JOB_ID"]
    if ROOT != CHECKOUT or sha != os.environ["EXPECTED_SHA"] or cell not in PHASES:
        raise ValueError("wrong checkout or job")
    control, archive = RUNS / "control" / cell, ARCHIVE / cell
    out = RUNS / cell.split("-")[0]
    if any(p.exists() or p.is_symlink() for p in [control, archive] + ([] if cell == "train-resume" else [out])):
        raise ValueError("output exists, no implicit restart")
    binding = {"job": job_id(cell), "deploy": sha}
    budget = None
    if cell != "bench":
        budget, parent = parent_on_cluster(cell, sha, out)
        binding.update(parent)
        os.environ["DELTA_INITIAL_SHA256"] = parent["initial_sha256"]
    wall = CAP[cell] if budget is None else budget["wall_s"][cell]
    fields = subprocess.check_output(["scontrol", "show", "job", "-o", job], text=True)
    old.check_resources(fields, job, job_id(cell), wall)
    control.mkdir(parents=True, exist_ok=False)
    obs, errors, extras = {"gates": {}}, [], list(DIAGNOSTICS)
    try:
        obs["availability"] = check_inputs("C0", 49046)
        for phase in PHASES[cell]:
            remaining = int(wall - (time.monotonic() - begun) - (900 if phase == "bench-start" else 420))
            updates = STEPS[phase] - (19618 if phase == "train-resume" else 544 if phase == "bench-resume" else 0)
            rate = budget["rate"] if budget is not None else 1.05
            if remaining < max(120, math.ceil(rate * updates)):
                raise ValueError("insufficient time for checkpoint and verification")
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=4",
                   "scripts/backbone_delta_train.py", "--phase", phase, "--out-dir", str(out),
                   "--time-limit-s", str(remaining)]
            subprocess.run(cmd, check=True)
            gate = verify_phase(out, phase)
            check_snapshot(out, phase)
            if budget is not None and any(gate[k] != budget[k] for k in ("initial_sha256", "layout_sha256")):
                raise ValueError("training initialization or bucket layout differs from benchmark")
            old.write(out / f"gate.{phase}.json", gate)
            obs["gates"][phase] = gate
            extras.extend([f"gate.{phase}.json", *(f"delta.{phase}.rank{n}.json" for n in range(4))])
            if phase == "bench-start":
                for name in ("summary.json", "config.json"):
                    old.write(control / ("start_" + name), old.read(out / name))
        if cell == "bench":
            extras.append("checkpoint_step0000544.pt")
            budget = estimate(obs["gates"])
        elif cell == "train-start":
            extras.extend(["checkpoint_step0005000.pt", "checkpoint_step0019618.pt"])
        else:
            extras.extend(["gate.train-start.json", "checkpoint_predecay.pt", "checkpoint_postdecay.pt"])
        obs["estimate"] = budget
    except Exception as exc:
        errors.append(repr(exc))
        raise
    finally:
        record = old.archive_phase("DELTA", STEPS[PHASES[cell][-1]], binding, out, control, archive,
                                   errors, obs, extra_files=extras)
    if record["status"] != "PASSED":
        raise RuntimeError(record["errors"])
    print(json.dumps(record, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    render = commands.add_parser("command")
    render.add_argument("cell", choices=PARENT)
    render.add_argument("--sha", required=True)
    render.add_argument("--accounting", type=Path)
    render.add_argument("--receipt", type=Path)
    render.add_argument("--review", help="Claude 2 SHA:docs/path for checkout and benchmark")
    commands.add_parser("run").add_argument("cell", choices=PHASES)
    args = parser.parse_args()
    if args.action == "command":
        if args.cell.startswith("train") and not args.receipt:
            parser.error("prior phase receipt required")
        print(json.dumps(prepare(args)))
    else:
        execute(args.cell)


if __name__ == "__main__":
    main()
