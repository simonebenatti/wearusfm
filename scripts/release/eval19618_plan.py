"""One fixed evaluation of the three 19,618 teachers. Pure planning code, no scheduler calls."""
from pathlib import Path
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = "contrastive-eval19618-20261216"
AREA = Path("results/infra/contrastive_targets_20261118/evaluation_19618_20261216")
PLAN = AREA / "plan.json"
ARMS = ("C0", "CN", "CR")
TASKS = ("pose", "p1", "p2")
SHARDS = ("db2-01", "db2-23", "db3", "db6", "p2")
T = Path("results/infra/tokenizer_evaluation_20261103")
L = Path("results/infra/logsquare_evaluation_20261107")
PROTOCOL = {
    "docs/contrastive_long_release_20261203.md": "8d2392343fb451faf032db503f5ca8e74f339ba574151b201979c11dfbfb912d",
    "docs/contrastive_comparison_protocol_20261116.md": "378d0e587481ee34d664eb5729bc306ff200d02ccff0e6e5c2d309487c90195e",
    "docs/contrastive_targets_amendment_20261118.md": "69c9c2a74d8bcc7a4d457f7855bcc196a06c16b61e746018def4694bddd97e15",
    "scripts/contrastive_compare.py": "108edc8dd00374eb6d8022d32cc6c5e5c83debc320f33decf72f6e0a3cf4242f",
    "results/infra/contrastive_targets_20261118/plan.json": "b03c0bc679f7247d703635d7065c9fc7bda4a292f2c8c106e29004e0527e021a",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources(root):
    paths = [*root.glob("src/wearusfm/**/*.py"), *root.glob("scripts/*.py"),
             *root.glob("scripts/release/*.py")]
    paths.extend(root / "scripts/slurm" / n for n in ("campaign_checkout.sbatch", "lib_code_dir.sh", "eval19618.sbatch"))
    return {str(p.relative_to(root)): sha(p) for p in sorted(paths) if p.is_file()}


def load_history(root):
    pins = {}
    def load(path):
        pins[str(path)] = sha(root / path)
        return json.loads((root / path).read_bytes())

    def elapsed(row):
        if (row["state"], row["exit_code"], row["cpus"]) != ("COMPLETED", "0:0", 8):
            raise ValueError("unusable historical allocation")
        return row["elapsed_seconds"]

    tok = load(T / "completed_19618/extraction_resources.json")
    durations = {row["job_id"]: elapsed(row) for row in tok["jobs"]}
    history = {}
    for task, job in zip(TASKS, ("63491945", "63491947", "63491948")):
        lq = load(L / f"completed_{task}/verification.json")
        if lq["slurm_state"] != "COMPLETED 0:0":
            raise ValueError("failed extraction reference")
        outputs = lq["receipt_summary"]["outputs"]
        history[task] = {"T100-G": durations[job], "T100-G_job": job, "T100-LQ": lq["elapsed_seconds"],
                         "T100-LQ_job": lq["job"], "cache_bytes": sum(p["bytes"] for p in outputs.values())}
    fits = load(T / "probe_cpu_19618/resources_fit_aggregate.json")["jobs"]
    shards = {}
    for shard in SHARDS:
        records = [r for r in fits if r["logical_id"].endswith(f"-{shard}-20261104")]
        old, = [r for r in records if "T100-G-" in r["logical_id"]]
        shards[shard] = {"T100-G": elapsed(old), "job": old["job_id"], "maximum": max(map(elapsed, records))}
    cpu = {}
    for name, path in (("validate", "cpu_preparators/19618/validate"), ("benchmark", "cpu_preparators/19618/benchmark"),
                       ("ridge", "completed_ridge/19618"), ("pose-report", "final/pose19618")):
        row = load(L / path / "verification.json")["accounting"]
        if (row["State"], row["ExitCode"]) != ("COMPLETED", "0:0"):
            raise ValueError("failed CPU reference")
        cpu[name] = int(row["ElapsedRaw"])
    return {"extraction_seconds": history, "shard_seconds": shards, "LQ_cpu_seconds": cpu, "pins": pins}


def matrix(history):
    jobs = {}
    def add(cell, phase, seconds, cap, cores, needs, *, gpu=0, arm=None, task=None):
        if not (0 < seconds <= cap and cap % 60 == 0 and set(needs) <= jobs.keys()):
            raise ValueError(f"unbudgeted or unordered cell {cell}")
        jobs[cell] = {"id": f"CE19-{cell}-20261216", "phase": phase, "arm": arm, "task": task,
                      "partition": "boost_usr_prod" if gpu else "lrd_all_serial",
                      "cpu": cores, "gpu": gpu, "mem_gib": 100 if gpu else (2 if cell == "checkout" else 30),
                      "estimate_s": seconds, "wall_s": cap, "needs": list(needs)}

    add("checkout", "pose", 21, 240, 4, [])
    add("g1", "pose", 120, 1200, 2, ["checkout"])
    cpu = history["LQ_cpu_seconds"]
    for task in TASKS:
        ref = history["extraction_seconds"][task]
        for arm in ARMS:
            add(f"{arm}-{task}", "pose" if task == "pose" else "classification",
                max(ref["T100-G"], ref["T100-LQ"]) + 120, 2700 if task == "p1" else 3600, 8,
                ["g1"] if task == "pose" else ["g1", *(f"{a}-pose" for a in ARMS)],
                gpu=1, arm=arm, task=task)
    for arm in ARMS:
        add(f"{arm}-ridge", "pose", sum(cpu[k] for k in ("validate", "benchmark", "ridge")) + 60,
            2700, 8, [f"{arm}-pose"], arm=arm, task="ridge")
    add("pose-report", "pose", cpu["pose-report"] + 60, 1800, 2,
        [f"{a}-ridge" for a in ARMS])
    for arm in ARMS:
        for shard in SHARDS:
            data = history["shard_seconds"][shard]
            cap = 1800 if shard in ("db3", "db6") else 3600
            if math.ceil(1.5 * data["maximum"] + 120) > cap:
                raise ValueError(f"{shard}: historical proxy exceeds cap")
            add(f"{arm}-fit-{shard}", "classification", data["T100-G"] + 60, cap, 8,
                ["pose-report", f"{arm}-{'p2' if shard == 'p2' else 'p1'}"], arm=arm, task=shard)
    add("joint", "classification", 300, 1800, 2,
        ["pose-report", *(f"{a}-{t}" for a in ARMS for t in ("p1","p2")),
         *(f"{a}-fit-{s}" for a in ARMS for s in SHARDS)])
    return jobs


def costs(jobs):
    def group(rows):
        def total(resource, timing):
            return round(sum(c[resource] * (c[timing] if timing else 360) for c in rows) / 3600, 6)
        result = {name: {"gpu_h": total("gpu", key), "core_h": total("cpu", key)}
                  for name, key in (("estimate", "estimate_s"), ("request", "wall_s"), ("margin", None))}
        result["envelope"] = {k: round(result["request"][k] + result["margin"][k], 6)
                              for k in ("gpu_h", "core_h")}
        return {"allocations": len(rows), **result, "serialized_cap_s": sum(c["wall_s"] for c in rows)}
    return {part: group([v for v in jobs.values() if part == "all" or v["phase"] == part])
            for part in ("pose", "classification", "all")}


def timings(jobs, gpu_slots, delay_s=0, field="estimate_s"):
    """Serial CPU slot and independent GPU slots. Delay charged on every ready job, overlaps other waits."""
    done = {}
    free = {"cpu": [0], "gpu": [0] * gpu_slots}
    while len(done) < len(jobs):
        options = []
        for i, (name, cell) in enumerate(jobs.items()):
            if name in done or not all(n in done for n in cell["needs"]):
                continue
            pool = "gpu" if cell["gpu"] else "cpu"
            ready = max((done[n] for n in cell["needs"]), default=0) + delay_s
            options.append((max(ready, min(free[pool])), i, name, pool))
        start, _, name, pool = min(options)
        done[name] = start + jobs[name][field]
        free[pool][free[pool].index(min(free[pool]))] = done[name]
    return {k: done[k] for k in ("pose-report", "joint")}


def build(root=ROOT):
    if any(sha(root / p) != h for p, h in PROTOCOL.items()):
        raise ValueError("registered protocol changed")
    history = load_history(root)
    jobs = matrix(history)
    budget = costs(jobs)
    if len(jobs) != 31 or budget["all"]["request"] != {"gpu_h": 8.25, "core_h": 182.933333}:
        raise ValueError("unexpected budget")
    return {"campaign": CAMPAIGN, "status": "REVIEW_REQUIRED", "checkpoint_step": 19618, "which": "teacher",
            "read_before_projection": True, "registered": PROTOCOL, "sources": sources(root),
            "references": history, "jobs": jobs, "budget": budget,
            "margin_s_per_allocation": 360, "additional_free_gib": {"scratch": 24, "work": 5},
            "cache_bytes_estimate": 3 * sum(v["cache_bytes"] for v in history["extraction_seconds"].values()),
            "wall_projections_s": {str(n): {**{str(q): timings(jobs, n, q) for q in (0, 1800, 21600)},
                                            "cap_without_queue": timings(jobs, n, field="wall_s")} for n in (1, 2, 3)}}


def verify(root=ROOT):
    plan = build(root)
    if json.loads((root / PLAN).read_bytes()) != plan:
        raise ValueError("evaluation plan, historical data or live code differs")
    return plan


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, allow_nan=False))
