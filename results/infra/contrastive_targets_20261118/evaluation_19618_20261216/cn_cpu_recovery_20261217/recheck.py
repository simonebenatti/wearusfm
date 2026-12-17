"""Recompute the 19,618-step paired pose statistics from per-person sums only.

Usage: python -B recheck.py path/to/report.json > recheck.json
No classifier results, model files, repository imports, or cluster access.
"""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


PIN = {
    "C0": "19d8ed21cd147fb2a116c6417e033b1a7399d189e34a8509d0a194409a99cd58",
    "CN": "1a0223923920c49bf4f6bbd868ec432a18cb6eb73c7d35b652ff55b379ce05ba",
    "CR": "742d049e574d7342e0652aa2ec269f81e8733e0c31049971b99061dfc0280b90",
}
MASK = "973930475e9405c1e4baa0e9570b058c6f41159fff7c2b0553ffc7d4ee6f1924"
N, B, SEED = 15, 100000, 20261116


def check(ok, field):
    if not ok:
        raise ValueError("Inconclusive: " + field)


def close(x, y, field):
    check(np.all(np.isfinite(x)) and np.allclose(x, y, atol=1e-10, rtol=0), field)


def validate(r):
    check(r["complete"] is True and r["decision_valid"] is False
          and r["descriptive_only"] is True and r["ridge_selection_resolved"] is True
          and r["checkpoint_step"] == 19618 and set(r["cells"]) == set(PIN), "scope")
    boot = r["bootstrap"]
    check((boot["replicates"], boot["seed"], boot["family_size"], boot["family_alpha"],
           boot["all_draws_retained"]) == (B, SEED, 9, .05, True), "bootstrap")
    pose = r["pose"]
    users = sorted(pose["per_user"]["C0"])
    check(len(users) == N and pose["users"] == users and pose["support_sha256"] == MASK, "users")
    errors, metrics = {}, {}
    support = None
    for a, digest in PIN.items():
        cell = r["cells"][a]
        check(cell["checkpoint_sha256"] == digest and cell["arm"] == a and cell["complete"]
              and cell["checkpoint_step"] == 19618 and cell["which"] == "teacher"
              and cell["pre_projection"] and not cell["fit"]["selection"]["boundary_unresolved"], a)
        analysis = cell["analysis"]
        check(analysis["support_sha256"] == MASK and analysis["targets_sha256"] == pose["targets_sha256"]
              and analysis["dynamic_threshold"] == 0.2574231028556824, a + " support")
        g = analysis["groups"]["dynamic"]
        rows = g["centered"]["per_user"]
        check(g["n_selected_windows"] == 8329 and sorted(rows) == users
              and sorted(g["mae_per_user"]) == users and rows == pose["per_user"][a], a + " pairing")
        counts = [(rows[u]["n_windows"], rows[u]["n_window_joints"], rows[u]["n_valid_elements"],
                   rows[u]["sums"]["vary"]) for u in users]
        if support is None:
            support = counts
        check(counts == support and sum(x[0] for x in counts) == 8327
              and sum(x[2] for x in counts) == 20119920 and all(x[3] > 0 for x in counts)
              and all(g["mae_per_user"][u]["n_valid_elements"] == rows[u]["n_valid_elements"]
                      for u in users), a + " denominators")
        sums = [rows[u]["sums"] for u in users]
        err, vary, varp, cov = (math.fsum(s[k] for s in sums) for k in ("centered", "vary", "varp", "cov"))
        errors[a] = np.asarray([s["centered"] for s in sums])
        check((errors[a] > 0).all() and varp > 0, a + " errors")
        values = {"E_dyn": err / vary, "correlation": cov / math.sqrt(varp * vary),
                  "variance_ratio": varp / vary,
                  "mae_rad": math.fsum(g["mae_per_user"][u]["error_sum_rad"] for u in users) / 20119920}
        for k, v in values.items():
            close(v, r["metrics"][a][k], a + " " + k)
        close(values["E_dyn"], pose["E_dyn"][a], a + " E_dyn")
        identity = 1 + values["variance_ratio"] - 2 * values["correlation"] * math.sqrt(values["variance_ratio"])
        close(values["E_dyn"], identity, a + " centered identity")
        metrics[a] = {**values, "identity_residual": values["E_dyn"] - identity}

    # Count multiplicities. In each paired resample the same target variance
    # divides both arms, so it cancels in the ratio of their pooled E_dyn.
    indices = np.random.Generator(np.random.PCG64(SEED)).integers(N, size=(B, N))
    header = json.dumps([indices.dtype.str, indices.shape]).encode()
    digest = hashlib.sha256(header + indices.tobytes() + b"\x00").hexdigest()
    check(digest == pose["draws_sha256"], "resampled users")
    counts = np.zeros((B, N), dtype=np.int16)
    np.add.at(counts, (np.arange(B)[:, None], indices), 1)
    draws = {a: (counts * e).sum(1) for a, e in errors.items()}
    paired = {}
    for a, b in (("CN", "C0"), ("CR", "C0"), ("CN", "CR"), ("CR", "CN")):
        name = a + "_minus_" + b
        expected = (r["reverse_head_to_head"] if a == "CR" and b == "CN" else r["contrasts"][name])["E_dyn"]
        x, y = errors[a], errors[b]
        benefit = 100 * math.fsum(y - x) / math.fsum(y)
        loo = 100 * (1 - (math.fsum(x) - x) / (math.fsum(y) - y))
        delta = 100 * (draws[b] - draws[a]) / draws[b]
        check(np.isfinite(delta).all(), name + " invalid draws")
        tails = np.percentile(delta, [2.5, 97.5, 2.5 / 9, 100 - 2.5 / 9])
        close(benefit, expected["benefit"], name + " benefit")
        close(tails, expected["ci95"] + expected["ci_simultaneous"], name + " intervals")
        paired[name] = {"benefit_percent": benefit, "ci95": tails[:2].tolist(),
                        "ci_simultaneous": tails[2:].tolist(), "improved_users": int((x < y).sum()),
                        "tied_users": int((x == y).sum()), "leave_one_out_range_percent": [loo.min(), loo.max()]}
    return {"verified": True, "users": N, "usable_windows": 8327, "valid_elements": 20119920,
            "bootstrap_draws_sha256": digest, "metrics": metrics, "paired": paired}


if __name__ == "__main__":
    raw = Path(sys.argv[1]).read_bytes()
    result = validate(json.loads(raw))
    result["source_report_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(result, indent=2, allow_nan=False))
