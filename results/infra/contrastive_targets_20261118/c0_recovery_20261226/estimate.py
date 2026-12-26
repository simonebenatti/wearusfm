"""One replacement C0 phase from WORK at 19,618. No other arm, decay, or retry."""
from pathlib import Path
import hashlib
import json
import math


HERE = Path(__file__).resolve().parent
PROPOSAL = "c7440eace6c894e319782ae5b6287926569ab428"
SOURCES = {
    "extension_recovery_20261226/evidence.json": "9c6f8fd2a10c46008b49afc46b4ba5073a4a311b86b75e63eb12a740978a99f2",
    "extension_recovery_20261226/estimate.json": "953b0d9f8fa3307f28a8f6c6618c9ece46e5f75b3da2faaeb2a25db0a217f935",
    "extension_49046_20261216/estimate.json": "513494994216da14a53f558bf21b4df34497a67cc1c65d9b940dc4795d116039",
    "training_proposal_20261202/estimate.json": "0880c156947e2e364a9604d37a556af1c3df2364b5140b125748e611fce04b46",
}


def pinned(name):
    raw = (HERE.parent / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCES[name]:
        raise ValueError(f"recovery source changed: {name}")
    return json.loads(raw)


def hours(seconds, checkout=0):
    return {"gpu_h": round(seconds * 4 / 3600, 6),
            "core_h": round((seconds * 32 + checkout * 4) / 3600, 6)}


def estimate():
    evidence = pinned("extension_recovery_20261226/evidence.json")
    proposal = pinned("extension_recovery_20261226/estimate.json")
    original = pinned("extension_49046_20261216/estimate.json")
    benchmark = pinned("training_proposal_20261202/estimate.json")
    previous = original["cells"]["C0-39237"]
    checkout = original["checkout"]
    record = evidence["operator_record"]
    rows = {r.split("|")[0]: r.split("|") for r in evidence["lettura_leonardo_20261226.txt"]["extract"]}

    def elapsed(job, expected):
        if rows[job][1:4] != expected:
            raise ValueError(f"unexpected accounting for {job}")
        h, m, s = map(int, rows[job][4].split(":"))
        return h * 3600 + m * 60 + s

    used = elapsed("110748", ["CONTRAST-49K-C0-39237-20261216", "FAILED", "1:0"])
    used_checkout = elapsed("110551", ["CONTRAST-49K-checkout-20261216", "COMPLETED", "0:0"])
    # The observed interval starts at the first printed update. The replacement
    # instead starts at the preceding authenticated checkpoint.
    span = record["last_print"] - record["first_update"]
    observed = record["elapsed_estimate_s"] / span
    prior = benchmark["arms"]["C0"]["update_s"]
    start, end = previous["start"], previous["end"]
    steps = end - start
    projected = steps * observed
    minimum = max(observed, prior) * steps
    wall = 300 * math.ceil((1.5 * minimum + 300) / 300)
    ck = checkout["wall_s"]
    old_wall = previous["wall_s"]
    approved = proposal["19618"]
    if ((start, end, steps, wall, ck) != (19618, 39237, 19619, 69000, 240)
            or not approved["same_parent_as_original"] or wall != approved["wall_s"]
            or prior != previous["benchmark_s_per_update"] or observed != proposal["estimated_s_per_step"]
            or observed != 32040 / 13781 or wall - 300 != approved["trainer_before_preparation_s"]):
        raise ValueError("outside the C0 replacement proposal")

    cell = {"start": start, "end": end, "updates": steps, "reference": "110748",
            "observed_s_per_update": observed, "benchmark_s_per_update": prior,
            "projection_s": round(projected, 3), "projection": hours(projected),
            "minimum_trainer_s": math.ceil(minimum), "wall_s": wall, "trainer_limit_s": wall - 300,
            "requested": hours(wall)}
    # Never subtract unused time from the new request. Round only after summing
    # seconds. Both attempts have a distinct checkout. Margins are not requests.
    history = {"checkout_job": 110551, "checkout_elapsed_s": used_checkout,
               "failed_job": 110748, "failed_elapsed_s": used,
               "consumed": hours(used, used_checkout),
               "original_requests_used_ids": hours(old_wall, ck),
               "unused": hours(old_wall - used, ck - used_checkout),
               "consumed_plus_request": hours(used + wall, used_checkout + ck),
               "sum_of_requested": hours(old_wall + wall, 2 * ck)}
    return {"scope": "contrastive-c0-recovery-20261226", "snapshot": "2026-12-26",
            "proposal_commit": PROPOSAL, "source_sha256": dict(SOURCES),
            "operator_record": record["commit"], "observed_elapsed_s": record["elapsed_estimate_s"],
            "observed_update_intervals": span, "previous_attempt_and_replacement": history,
            "checkout": checkout, "cells": {"C0-39237": cell},
            "training_projection": hours(projected), "requested": hours(wall, ck),
            "accounting_margin": hours(360, 360), "envelope": hours(wall + 360, ck + 360)}


if __name__ == "__main__":
    print(json.dumps(estimate(), indent=2, allow_nan=False))
