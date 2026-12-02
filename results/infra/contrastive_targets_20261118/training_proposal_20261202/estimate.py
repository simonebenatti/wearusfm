"""Reproduce the training-only proposal from archived 576-update benchmarks.

Run with Python 3 and redirect stdout to estimate.json. No cluster access.
"""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path


CAMPAIGN = Path(__file__).resolve().parents[1]
BENCHMARK = CAMPAIGN / "benchmark_execution_20261121"
READOUT = CAMPAIGN / "readout_execution_20261121" / "preflight_readout.json.gz"
SACCT = BENCHMARK / "allocation.sacct.tsv"
REPORT_SHA256 = "d4300a2e31c85b39f1f36b8f3146886811d70fe9e24c2d0a9d07e683e84cd4b8"
SACCT_SHA256 = "6e832bb0b76740a04a6418dd22b9041b2102d58161cdeb5428ce9203fdf624ca"
GPU_COUNT, CPU_COUNT = 4, 32
CHECKOUT_CPUS, CHECKOUT_SECONDS = 4, 240
SCHEDULER_MARGIN_SECONDS = 360
JOBS = {"C0": "65017240", "CN": "65017310", "CR": "65020151"}


def verify(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Evidence SHA-256 differs from {expected}")
    return data


def hours(seconds, count):
    return count * seconds / 3600


def estimate():
    report_bytes = verify(gzip.decompress(READOUT.read_bytes()), REPORT_SHA256)
    report = json.loads(report_bytes)
    accounting = csv.DictReader(verify(SACCT.read_bytes(), SACCT_SHA256).decode().splitlines(), delimiter="|")
    jobs = {row["JobIDRaw"]: row for row in accounting}
    arms = {}
    total_wall, total_projection = 0, 0.0
    for arm, job_id in JOBS.items():
        evidence = report["arms"][arm]
        pins = evidence["evidence_sha256"]
        metrics = verify((BENCHMARK / arm / "metrics.jsonl").read_bytes(), pins["metrics.jsonl"])
        summary = json.loads(verify((BENCHMARK / arm / "summary.json").read_bytes(), pins["summary.json"]))
        rows = [json.loads(line) for line in metrics.splitlines()]
        if [row["step"] for row in rows] != list(range(1, 577)) or summary["stopped"] != "max_steps":
            raise ValueError(f"Incomplete benchmark for {arm}")
        if jobs[job_id]["State"] != "COMPLETED" or jobs[job_id]["ExitCode"] != "0:0":
            raise ValueError(f"Incomplete allocation for {arm}")
        # Same estimator as contrastive_benchmark_readout.measured_allocation.
        normal = [row["t_step_s"] for row in rows[8:] if "contrast_global_grad_base" not in row]
        diagnostic = [row["t_step_s"] for row in rows[8:] if "contrast_global_grad_base" in row]
        ordinary_mean = sum(normal) / len(normal)
        diagnostic_mean = sum(diagnostic) / len(diagnostic)
        cost_s = max(summary["elapsed_s"] / 576, ordinary_mean + 0.02 * max(0, diagnostic_mean - ordinary_mean))
        phases = []
        for start, end in [(0, 5000), (5000, 19618)]:
            wall_s = cost_s * (end - start)
            cap_s = 300 * math.ceil((1.5 * wall_s + 300) / 300)
            phases.append({"start_step": start, "end_step": end, "additional_updates": end - start,
                           "projected_wall_s": round(wall_s, 3), "projected_gpu_h": round(hours(wall_s, GPU_COUNT), 6),
                           "projected_core_h": round(hours(wall_s, CPU_COUNT), 6), "requested_wall_s": cap_s,
                           "requested_gpu_h": round(hours(cap_s, GPU_COUNT), 6),
                           "requested_core_h": round(hours(cap_s, CPU_COUNT), 6)})
            total_projection += wall_s
            total_wall += cap_s
        frozen = evidence["resources"]
        if ([phase["requested_wall_s"] for phase in phases] != frozen["phase_allocation_seconds"]
                or not math.isclose(cost_s, frozen["conservative_update_s"], rel_tol=1e-12)):
            raise ValueError(f"Forecast differs from the frozen readout for {arm}")
        arms[arm] = {"job_id": job_id, "benchmark_allocation_elapsed_s": int(jobs[job_id]["ElapsedRaw"]),
                     "benchmark_trainer_elapsed_s": summary["elapsed_s"], "update_s": cost_s,
                     "peak_gpu_gib": summary["gpu_max_memory_gib"], "summary_sha256": pins["summary.json"],
                     "metrics_sha256": pins["metrics.jsonl"], "phases": phases}
    training_jobs = sum(len(arm["phases"]) for arm in arms.values())
    requested_core_h = hours(total_wall, CPU_COUNT) + hours(CHECKOUT_SECONDS, CHECKOUT_CPUS)
    requested_gpu_h = hours(total_wall, GPU_COUNT)
    margin_gpu_h = hours(SCHEDULER_MARGIN_SECONDS, training_jobs * GPU_COUNT)
    margin_core_h = hours(SCHEDULER_MARGIN_SECONDS, training_jobs * CPU_COUNT + CHECKOUT_CPUS)
    return {
        "status": "PROPOSED_FOR_REVIEW", "training_approved": False,
        "evidence_commit": "f23b7cca706e0541e9e4f540f78e043abd724fb4",
        "historical_readout_status": report["status"], "readout_original_sha256": REPORT_SHA256,
        "benchmark_sacct_sha256": SACCT_SHA256,
        "method": "scripts/contrastive_benchmark_readout.py::measured_allocation",
        "training_job": {"nodes": 1, "gpus": GPU_COUNT, "cpus": CPU_COUNT, "mem_gib": 240,
                         "partition": "boost_usr_prod", "qos": "normal"},
        "shared_checkout": {"jobs": 1, "cpus": CHECKOUT_CPUS, "mem_gib": 2, "wall_s": CHECKOUT_SECONDS},
        "arms": arms,
        "training_only_point_estimate": {"gpu_h": round(hours(total_projection, GPU_COUNT), 6),
                                         "core_h": round(hours(total_projection, CPU_COUNT), 6)},
        "requested_including_checkout": {"gpu_h": round(requested_gpu_h, 6), "core_h": round(requested_core_h, 6)},
        "accounting_margin": {"seconds_each_of_seven_jobs": SCHEDULER_MARGIN_SECONDS,
                              "gpu_h": margin_gpu_h, "core_h": margin_core_h},
        "accounting_envelope": {"gpu_h": round(requested_gpu_h + margin_gpu_h, 6),
                                "core_h": round(requested_core_h + margin_core_h, 6)},
        "assumptions": [
            "One frozen checkout shared by the six allocations. Each second leg resumes its own pinned 5000 checkpoint.",
            "One neutral DDP backward per planned resume uses the per-phase reserve. Its isolated cost was not measured.",
            "32 CPU per GPU job, 4 per checkout. Local hours equal core hours if the observed billing rule still applies.",
            "360 s per allocation is an external accounting margin from the historical SLURM policy, outside requested runtime.",
            "Excludes queueing, retries, extra checkouts or qualification jobs, downstream extraction, probes and readouts.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(estimate(), indent=2))
