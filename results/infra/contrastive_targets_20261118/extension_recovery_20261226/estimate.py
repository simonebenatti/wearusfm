"""Offline estimate only. No job IDs, launch commands, or release approval."""
from pathlib import Path
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent


def hours(seconds, checkout=0):
    return {"gpu_h": round(seconds / 900, 6), "local_h": round((seconds * 32 + checkout * 4) / 3600, 6)}


def estimate():
    raw = (HERE.parent / "extension_49046_20261216/estimate.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "513494994216da14a53f558bf21b4df34497a67cc1c65d9b940dc4795d116039":
        raise ValueError("unexpected approved budget")
    original = json.loads(raw)
    ev = json.loads((HERE / "evidence.json").read_bytes())
    rows = {r.split("|")[0]: r.split("|") for r in ev["lettura_leonardo_20261226.txt"]["extract"]}
    if rows["110748"][2:4] != ["FAILED", "1:0"] or rows["110551"][2:4] != ["COMPLETED", "0:0"]:
        raise ValueError("unexpected incident accounting")

    def elapsed(job):
        h, m, s = map(int, rows[job][4].split(":"))
        return h * 3600 + m * 60 + s

    old = original["cells"]["C0-39237"]["wall_s"]
    used, checkout = elapsed("110748"), elapsed("110551")
    record = ev["operator_record"]
    rate = record["elapsed_estimate_s"] / (record["last_print"] - record["first_update"])
    results = {"status": "PROPOSAL_ONLY", "consumed": hours(used, checkout),
               "original_requests_used_ids": hours(old, 240), "original_plan": original["requested"],
               "original_C0_wall_s": old, "unspent_C0_gpu_h": hours(old - used)["gpu_h"],
               "prior_s_per_step": {a: elapsed(j) / 14618 for a, j in zip(("C0", "CN", "CR"),
                                                                          ("67014911", "21714", "21716"))},
               "estimated_s_per_step": rate, "old_trainer_max_s_per_step": record["trainer_limit_s"] / 19619}

    def phase(start, end):
        projected = (end - start) * rate
        wall = math.ceil((projected * 1.5 + 300) / 300) * 300
        return {"updates": end - start, "projected_s": projected, "compute": hours(projected),
                "wall_s": wall, "trainer_before_preparation_s": wall - 300, "request": hours(wall)}

    for start in [19618, record["rolling_step_reported"]]:
        case = phase(start, 39237)
        wall = case["wall_s"]
        case.update(with_checkout=hours(wall, 240), envelope=hours(wall + 360, 600),
                    consumed_plus_request=hours(used + wall, checkout + 240),
                    sum_of_requested=hours(old + wall, 480), same_parent_as_original=start == 19618)
        results[str(start)] = case
    remaining_old = sum(c["wall_s"] for c in original["cells"].values()) - old
    pre = results["19618"]["wall_s"]
    decay = phase(39237, 49046)
    full = 3 * (pre + decay["wall_s"])
    results["sensitivity_only"] = {
        "other_five_old_requests": hours(remaining_old),
        "other_five_old_time_insufficient": [k for k, v in original["cells"].items()
                                              if k != "C0-39237" and v["updates"] * rate > v["wall_s"]],
        "sum_of_requests_if_other_five_unchanged": hours(old + pre + remaining_old, 480),
        "one_slow_decay": decay,
        "six_future_requests_one_checkout_if_slow": hours(full, 240),
        "cumulative_requests_if_slow": hours(old + full, 480),
        "consumed_plus_six_future_requests_if_slow": hours(used + full, checkout + 240)}
    return results


if __name__ == "__main__":
    print(json.dumps(estimate(), indent=2, allow_nan=False))
