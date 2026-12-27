"""Paired user-level comparisons. Corrections are constant over the current window."""
import hashlib
from collections import Counter

import numpy as np


ARMS = ("native", "reset", "off", "memory")
N_BOOT = 10_000
SEED = 20261221


def describe(per_user):
    users = sorted(u for u, row in per_user.items() if row["points"] > 0)
    if not users:
        raise ValueError("empty score panel")
    draws = np.random.default_rng(SEED).integers(len(users), size=(N_BOOT, len(users)))
    scores = {a: np.array([per_user[u]["mae_deg"][a] for u in users]) for a in ARMS}
    for arm in ARMS[:-1]:
        scores["vs_" + arm] = scores["memory"] - scores[arm]
    return {"users": len(users), "draw_sha256": hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest(),
            "estimates": {k: {"mean": float(x.mean()),
                              "ci95": np.percentile(x[draws].mean(1), [2.5, 97.5]).tolist(),
                              "negative": int((x < 0.).sum())} for k, x in scores.items()}}


def decision(history):
    if history["users"] != 15:
        return "descriptive_only"
    est = history["estimates"]
    primary = est["vs_reset"]
    if primary["mean"] >= 0.30 and primary["ci95"][0] > 0:
        return "worse_than_reset"
    if primary["mean"] <= -0.30 and primary["ci95"][1] < 0:
        if all(est["vs_" + k]["ci95"][1] < 0 for k in ("native", "off")):
            return "memory_signal"
        return "reset_only_advantage"
    return "inconclusive"


def measure(data, segments, pred):
    meta = data["meta"]
    err, valid = data["error"], data["valid"]
    users = np.array([row["user"] for row in meta])
    prev = np.full(len(users), -1)
    if sorted(i for seq in segments for i in seq) != list(range(len(users))):
        raise ValueError("segment coverage")
    for seq in segments:
        prev[seq[1:]] = seq[:-1]
    hist = prev >= 0
    boundary = hist & valid[:, 0] & valid[prev.clip(min=0), -1]
    if (set(pred) != set(ARMS) or np.any(pred["native"] != 0.) or
            not np.allclose(pred["off"][~hist], pred["memory"][~hist], atol=2e-5, rtol=1e-6)):
        raise ValueError("invalid native or nonzero memory at start")
    # Errors in the estimated angle change at the last and first scored centers.
    # The two centers are 13 patches apart after crop6 (325 ms).
    panels = {"history": hist, "all": np.ones_like(hist), "boundary_325ms": boundary}
    report = {}
    for name, selected in panels.items():
        per_user = {}
        for u in sorted(set(users.tolist())):
            ii = np.flatnonzero(selected & (users == u))
            edge = name == "boundary_325ms"
            n = len(ii) if edge else int(valid[ii].sum())
            means = {}
            for arm, offset in pred.items():
                if not n:
                    continue
                if edge:
                    before = prev[ii]
                    delta = (err[ii, 0] - offset[ii]) - (err[before, -1] - offset[before])
                else:
                    delta = (err[ii] - offset[ii, None])[valid[ii]]
                means[arm] = float(np.abs(delta).mean(dtype=np.float64))
            per_user[u] = {"windows": len(ii), "points": n * 20,
                           "supported": len(ii) if edge else int(valid[ii].any(1).sum()), "mae_deg": means}
        summary = describe(per_user) if any(v["points"] for v in per_user.values()) else {"users": 0}
        report[name] = {**summary, "per_user": per_user, "windows": int(selected.sum()),
                        "points": sum(v["points"] for v in per_user.values()),
                        "supported": sum(v["supported"] for v in per_user.values())}
    report["decision"] = decision(report["history"])
    report["stages"] = dict(Counter(r["stage"] for i, r in enumerate(meta) if hist[i] and valid[i].any()))
    return report
