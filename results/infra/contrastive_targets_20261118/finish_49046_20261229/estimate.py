"""Incremental cost of five 30M continuations. Reproduce offline from pinned evidence."""
from pathlib import Path
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
SOURCES = {
    "extension_49046_20261216/estimate.json": "513494994216da14a53f558bf21b4df34497a67cc1c65d9b940dc4795d116039",
    "training_proposal_20261202/estimate.json": "0880c156947e2e364a9604d37a556af1c3df2364b5140b125748e611fce04b46",
    "c0_recovery_20261226/estimate.json": "e4e54c0cb5b29e3ece2fde18bc9021c14c191a0a6c438a303db636da29aa10c6",
    "c0_recovery_20261226/original_binding.json": "afb5457fa46322292fa03aadd1d190acefc633ae48ad782127b74c4866df70cd",
    "finish_49046_20261229/parents/C0-39237.json": "8cf9618ff3eb364c9ce070ba65eda66814d91b7adb73e29ff038888eaef56ea6",
}
# The two elapsed times for CN/CR were pending on 16/12 when the original
# estimate was written. Preserve the final accounting separately as measured.
LONG_RECORD = "e3edaf5db04cc7b6e8d8e15c8eb6ecfcc630bc6c:docs/claude_GPT_shared"
RECOVERY_RECORD = ("b2ffbd70cbac7bf6f851f88ed0868de8f4838dfe:results/infra/contrastive_targets_20261118/"
                   "extension_recovery_20261226/esito_claude_20261229/letture/contabilita.txt")
RECOVERED_CHECKPOINT = "90d1237b8ddfbfd51eece3f3f281436eaf1f3bd2d94d6a9920741b1550127805"
CELLS = ("C0-49046", "CN-39237", "CR-39237", "CN-49046", "CR-49046")


def pinned(name):
    raw = (HERE.parent / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCES[name]:
        raise ValueError(f"changed cost evidence: {name}")
    return json.loads(raw)


def hours(seconds, checkout=0):
    """Sum wall seconds before rounding. Checkout has 4 CPUs and no GPU."""
    return {"gpu_h": round(seconds * 4 / 3600, 6),
            "core_h": round((seconds * 32 + checkout * 4) / 3600, 6)}


def estimate():
    plan = pinned("extension_49046_20261216/estimate.json")
    bench = pinned("training_proposal_20261202/estimate.json")
    recovery = pinned("c0_recovery_20261226/estimate.json")
    pins = pinned("c0_recovery_20261226/original_binding.json")["parent_pins"]
    parent = "finish_49046_20261229/parents/C0-39237.json"
    receipt = pinned(parent)
    if ((receipt["cell"], receipt["slurm_job_id"], receipt["status"], receipt["errors"]) !=
            ("C0-39237", "474339", "PASSED", [])
            or receipt["observations"]["status"] != "PASSED"
            or receipt["binding"]["parent_pins"]["C0"] != pins["C0"]
            or receipt["files"]["checkpoint.pt"]["sha256"] != RECOVERED_CHECKPOINT
            or receipt["files"]["checkpoint_predecay.pt"]["sha256"] != RECOVERED_CHECKPOINT):
        raise ValueError("unexpected recovery parent")
    history = {}
    for arm, job, elapsed in (("C0", 474339, 20512), ("CN", 21714, 16435), ("CR", 21716, 17118)):
        recovered = arm == "C0"
        cell = arm + ("-39237" if recovered else "-19618")
        steps = 19619 if recovered else 14618
        if not recovered and job != plan["old_campaign"]["pending"][cell]:
            raise ValueError("unexpected 19,618 job")
        history[arm] = {
            "cell": cell, "job": job, "accounting": "COMPLETED 0:0", "elapsed_s": elapsed,
            "updates": steps, "elapsed_s_per_update": elapsed / steps,
            "receipt_sha256": SOURCES[parent] if recovered else pins[arm]["receipt"],
            "accounting_source": RECOVERY_RECORD if recovered else LONG_RECORD,
        }
    first = recovery["cells"]["C0-39237"]
    failed_rate = first["observed_s_per_update"]
    if failed_rate != 32040 / 13781 or first["reference"] != "110748":
        raise ValueError("unexpected slow comparison")
    # ElapsedRaw includes setup and archiving. Keep the larger measured benchmark
    # or observed pace for the allocation, as on 16/12. The failed run is a
    # sensitivity case only, never a forecast or an automatic budget increase.
    projected = measured = requested = updates = 0
    cells = {}
    for name in CELLS:
        arm, endpoint = name.split("-")
        end = int(endpoint)
        original = plan["cells"][name]
        start = 19618 if end == 39237 else 39237
        steps = end - start
        rate = history[arm]["elapsed_s_per_update"]
        benchmark = bench["arms"][arm]["update_s"]
        minimum = max(benchmark, rate, history["C0"]["elapsed_s_per_update"]) * steps
        wall = 300 * math.ceil((1.5 * minimum + 300) / 300)
        if ((original["start"], original["end"], original["updates"], original["benchmark_s_per_update"],
             original["wall_s"], original["trainer_limit_s"]) != (start, end, steps, benchmark, wall, wall - 300)
                or wall > 24 * 3600):
            raise ValueError(f"recalculated request differs from the original allocation: {name}")
        cells[name] = {
            "start": start, "end": end, "updates": steps, "reference": history[arm]["cell"],
            "observed_s_per_update": rate, "benchmark_s_per_update": benchmark,
            "projection_s": round(rate * steps, 3), "projection": hours(rate * steps),
            "minimum_trainer_s": math.ceil(minimum), "wall_s": wall, "trainer_limit_s": wall - 300,
            "requested": hours(wall),
            "deadline": "2027-01-05T23:30:00" if end == 49046 else "2027-01-04T23:30:00",
            "slow_projection_s": round(failed_rate * steps, 3),
            "slow_exceeds_trainer_limit_before_preparation": failed_rate * steps > wall - 300,
        }
        projected += steps * rate
        measured += steps * benchmark
        requested += wall
        updates += steps
    checkout = {**plan["checkout"], "deadline": "2027-01-03T23:30:00"}
    ck = checkout["wall_s"]
    if checkout != {**recovery["checkout"], "deadline": checkout["deadline"]} or ck != 240:
        raise ValueError("checkout request changed")
    old = recovery["previous_attempt_and_replacement"]
    used = old["failed_elapsed_s"] + history["C0"]["elapsed_s"]
    used_cpu_checkout = old["checkout_elapsed_s"] + 19
    prior_requests = plan["cells"]["C0-39237"]["wall_s"] + first["wall_s"]
    # Aggregate only the extension from 19,618 onwards. Do not charge the
    # completed 474339 a second time or recycle unused reservations.
    prior = {
        "failed_job": old["failed_job"], "failed_elapsed_s": old["failed_elapsed_s"],
        "failed_checkout": old["checkout_job"], "failed_checkout_elapsed_s": old["checkout_elapsed_s"],
        "recovery_job": 474339, "recovery_elapsed_s": history["C0"]["elapsed_s"],
        "recovery_checkout": 474182, "recovery_checkout_elapsed_s": 19,
        "accounting_source": RECOVERY_RECORD, "consumed": hours(used, used_cpu_checkout),
        "requested": hours(prior_requests, 2 * ck),
        "consumed_plus_new_request": hours(used + requested, used_cpu_checkout + ck),
        "all_requests_including_new": hours(prior_requests + requested, 3 * ck),
    }
    return {
        "scope": "contrastive-finish-20261229", "snapshot": "2026-12-29",
        "source_sha256": dict(SOURCES), "history": history, "prior_extension": prior,
        "checkout": checkout, "cells": cells, "updates": updates, "deadline_zone": "Europe/Rome",
        "training_projection": hours(projected), "benchmark_projection": hours(measured),
        "slow_sensitivity": {"reference": "110748", "s_per_update": failed_rate,
                             "uncapped_training": hours(updates * failed_rate),
                             "exceeds_limit_cells": [name for name, row in cells.items()
                                                      if row["slow_exceeds_trainer_limit_before_preparation"]]},
        "requested": hours(requested, ck), "accounting_margin": hours(360 * len(cells), 360),
        "envelope": hours(requested + 360 * len(cells), ck + 360),
    }


if __name__ == "__main__":
    print(json.dumps(estimate(), indent=2, allow_nan=False))
