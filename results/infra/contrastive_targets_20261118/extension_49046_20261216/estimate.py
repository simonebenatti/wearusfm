"""Reproduce the incremental budget from the 16 December planning snapshot."""
from pathlib import Path
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
BENCHMARK = HERE.parent / "training_proposal_20261202/estimate.json"
# sacct -X -P -j ... -o JobID,JobName,ElapsedRaw,State,ExitCode
HISTORY = {
    "C0-5000": (66101775, 5349),
    "CN-5000": (66101777, 5277),
    "CR-5000": (66101801, 5289),
    "C0-19618": (67014911, 15149),
}


def hours(gpu_seconds, checkout_seconds=0):
    return {"gpu_h": round(gpu_seconds * 4 / 3600, 6),
            "core_h": round((gpu_seconds * 32 + checkout_seconds * 4) / 3600, 6)}


def estimate():
    bench = json.loads(BENCHMARK.read_bytes())
    history = {}
    for cell, (job, elapsed) in HISTORY.items():
        raw = (HERE / "parents" / (cell + ".json")).read_bytes()
        receipt = json.loads(raw)
        if (receipt["cell"], receipt["slurm_job_id"], receipt["status"], receipt["errors"]) != (cell, str(job), "PASSED", []):
            raise ValueError(f"{cell}: invalid historical receipt")
        history[cell] = {"job": job, "elapsed_s": elapsed, "accounting": "COMPLETED 0:0",
                         "phase_receipt_sha256": hashlib.sha256(raw).hexdigest(),
                         "checkpoint": receipt["files"]["checkpoint.pt"]}
    projected = requested = benchmark = 0
    cells = {}
    for arm in ("C0", "CN", "CR"):
        reference = arm + ("-19618" if arm == "C0" else "-5000")
        rate = HISTORY[reference][1] / (14618 if arm == "C0" else 5000)
        bench_rate = bench["arms"][arm]["update_s"]
        for start, end in ((19618, 39237), (39237, 49046)):
            steps = end - start
            wall = 300 * math.ceil((1.5 * max(rate, bench_rate) * steps + 300) / 300)
            cells[f"{arm}-{end}"] = {
                "start": start, "end": end, "updates": steps, "reference": reference,
                "observed_s_per_update": rate, "benchmark_s_per_update": bench_rate,
                "projection_s": round(rate * steps, 3), "projection": hours(rate * steps),
                "wall_s": wall, "trainer_limit_s": wall - 300, "requested": hours(wall)}
            projected += rate * steps
            requested += wall
            benchmark += bench_rate * steps
    return {"scope": "contrastive-extension-20261216", "snapshot": "2026-12-16",
            "benchmark_estimate_sha256": hashlib.sha256(BENCHMARK.read_bytes()).hexdigest(),
            "old_campaign": {"verified": history, "checkout": {"job": 66101553, "elapsed_s": 21},
                             "consumed_completed": hours(sum(v[1] for v in HISTORY.values()), 21),
                             "pending": {"CN-19618": 21714, "CR-19618": 21716},
                             "pending_requested": hours(29100 + 28500)},
            "checkout": {"wall_s": 240, "cpu": 4, "mem_gib": 2},
            "cells": cells, "training_projection": hours(projected), "benchmark_projection": hours(benchmark),
            "requested": hours(requested, 240), "accounting_margin": hours(6 * 360, 360),
            "envelope": hours(requested + 6 * 360, 240 + 360)}


if __name__ == "__main__":
    print(json.dumps(estimate(), indent=2, allow_nan=False))
