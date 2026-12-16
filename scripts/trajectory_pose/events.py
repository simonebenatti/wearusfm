"""Kinematic events on contiguous 25 ms patches. See trajectory_pose_protocol_20261216."""
from collections import defaultdict
import hashlib

import numpy as np
try:
    from numba import njit
except ImportError:  # CPU test environments need not install the optional accelerator.
    def njit(fn):
        return fn


CONFIG = {
    # nominal reference, estimated thresholds (degree per 50 ms), match limit, slice
    "main": (2.5, 2.5, 10, 6, 154),
    "lo": (1.5, 1.5, 10, 6, 154),
    "hi": (3.5, 3.5, 10, 6, 154),
    "pred_lo": (2.5, 1.5, 10, 6, 154),
    "tight": (2.5, 2.5, 5, 6, 154),
    "full": (2.5, 2.5, 10, 0, 160),
}
ZONES = ("core", "edge_complete", "edge_partial", "truncated")
CATEGORIES = ("matched", "missed", "false")
FIELDS = ("true", "matched", "early", "on_time", "late", "lag_ms", "abs_lag_ms", "pred", "false")
ENTRY = ("at_start_observable", "at_start_active", "after_gap_observable", "after_gap_active", "short_runs")


def nonoverlap(rows):
    by_key = defaultdict(list)
    for i, row in enumerate(rows):
        by_key[row["user"], row["stem"]].append((row["start"], i))
    keep = []
    for group in by_key.values():
        end = -1
        for start, i in sorted(group):
            if start >= end:
                keep.append(i)
                end = start + 8000
    return np.array(sorted(keep), dtype=int)


@njit
def direction(x, t, d):
    delta = x[t + 1] - x[t - 1]
    if abs(delta) < d:
        return 0
    sign = 1 if delta > 0 else -1
    if sign * (x[t + 2] - x[t]) < d:
        return 0
    for i in range(t, t + 6):
        if sign * (x[i] - x[t - 1]) >= 2. * d:
            return sign
    return 0


@njit
def detect(x, a, b, d):
    # Call only within a contiguous finite run. A 160-patch run allows at most 15 starts.
    times = np.empty(16, np.int32)
    signs = np.empty(16, np.int32)
    n = 0
    t = a + 5
    while t < b - 5:
        sign = direction(x, t, d)
        if sign:
            hi = lo = x[t-5]
            for k in range(t-4, t):
                hi = max(hi, x[k])
                lo = min(lo, x[k])
            if hi - lo <= 2.:
                times[n], signs[n] = t, sign
                n += 1
                t += 10
                continue
        t += 1
    return times[:n], signs[:n]


@njit
def match(true_t, true_s, pred_t, pred_s, limit):
    """Monotone, maximum-cardinality assignment, then minimum total absolute lag."""
    n, m = len(true_t), len(pred_t)
    truth, pred = np.full(n, -1), np.full(m, -1)
    if n == 0 or m == 0:
        return truth, pred
    # One extra pair dominates any possible lag sum (<= 15*10).
    score = np.zeros((n + 1, m + 1), dtype=np.int32)
    step = np.empty((n, m), dtype=np.int8)
    for i in range(n-1, -1, -1):
        for j in range(m-1, -1, -1):
            best, choice = score[i+1, j], 1
            if score[i, j+1] > best:
                best, choice = score[i, j+1], 2
            lag = abs(pred_t[j] - true_t[i])
            if true_s[i] == pred_s[j] and lag <= limit:
                take = 1000 - lag + score[i+1, j+1]
                if take >= best:
                    best, choice = take, 0
            score[i, j], step[i, j] = best, choice
    i, j = 0, 0
    while i < n and j < m:
        move = step[i, j]
        if move == 0:
            truth[i], pred[j] = j, i
        i += int(move != 2)
        j += int(move != 1)
    return truth, pred


@njit
def zone(t, a, b):
    # Fixed across the sensitivity runs, even with tighter matching.
    complete = a+15 <= t <= b-16
    if t < 20 or t >= 140:
        return 1 if complete else 2
    return 0 if complete else 3


@njit
def _batch(y, p, mask, d, dp, limit, lo, hi, collect):
    # arrays are (windows, joints, times)
    totals = np.zeros((y.shape[1], 4, 9), dtype=np.int64)
    entry = np.zeros(5, dtype=np.int64)
    examples = []
    for i in range(y.shape[0]):
        a = lo
        while a < hi:
            if not mask[i, a]:
                a += 1
                continue
            b = a + 1
            while b < hi and mask[i, b]:
                b += 1
            if b - a < 11:
                entry[4] += 1
            for j in range(y.shape[1]):
                ref = y[i, j]
                if b - a >= 7:
                    z = 0 if a == lo else 2
                    entry[z] += 1
                    entry[z+1] += int(direction(ref, a+1, d) != 0)
                if b - a < 11:
                    continue
                true_t, true_s = detect(ref, a, b, d)
                pred_t, pred_s = detect(p[i, j], a, b, dp)
                tm, pm = match(true_t, true_s, pred_t, pred_s, limit)
                for k, t in enumerate(true_t):
                    z = zone(t, a, b)
                    row = totals[j, z]
                    row[0] += 1
                    h = tm[k]
                    if h >= 0:
                        lag = (pred_t[h] - t) * 25
                        row[1] += 1
                        row[2 if lag < -25 else 4 if lag > 25 else 3] += 1
                        row[5] += lag
                        row[6] += abs(lag)
                    if collect and z == 0:
                        examples.append((0 if h >= 0 else 1, i, j, int(t),
                                         int(pred_t[h]) if h >= 0 else -1))
                for k, t in enumerate(pred_t):
                    z = zone(t, a, b)
                    totals[j, z, 7] += 1
                    totals[j, z, 8] += int(pm[k] < 0)
                    if collect and z == 0 and pm[k] < 0:
                        examples.append((2, i, j, -1, int(t)))
            a = b
    return totals, entry, examples


def _examples(found, indices, panel, best):
    for category, i, joint, t, tp in found:
        idx = int(indices[i])
        row = panel["rows"][idx]
        user, stem, start = row["user"], row["stem"], row["start"]
        name, kind = panel["joints"][joint], CATEGORIES[category]
        key = f"diag1|{kind}|{user}|{stem}|{start}|{name}|{t if t >= 0 else tp}"
        digest = hashlib.sha256(key.encode()).hexdigest()
        if user not in best[kind] or digest < best[kind][user]["digest"]:
            best[kind][user] = dict(row=idx, joint=joint, true_patch=t, pred_patch=tp,
                                    key=key, digest=digest, user=user)


def analyze(panel, keep):
    best = {kind: {} for kind in CATEGORIES}
    users = defaultdict(list)
    for i in keep:
        users[panel["rows"][i]["user"]].append(i)
    output = {}
    for u, ids in sorted(users.items()):
        entries = output[u] = {}
        y = np.ascontiguousarray(panel["y"][ids].transpose(0, 2, 1))
        mask = panel["valid"][ids]
        for model in ("fm", "raw", "ema"):
            p = np.ascontiguousarray(panel[model][ids].transpose(0, 2, 1))
            for variant, config in CONFIG.items():
                if variant == "full" and model != "fm":
                    continue
                collect = variant == "main" and model == "fm"
                counts, entry, found = _batch(y, p, mask, *config, collect)
                if collect:
                    _examples(found, ids, panel, best)
                sums = counts.sum(axis=(0, 1))
                assert sums[1] == sums[7] - sums[8] == sum(sums[2:5])
                by_zone = dict(zip(ZONES, counts.sum(axis=0)))
                by_zone["edge"] = by_zone["edge_complete"] + by_zone["edge_partial"]
                by_zone["all"] = sums
                if variant == "main":
                    by_zone.update(dict(zip(panel["joints"], counts[:, 0])))
                v = entries.setdefault(variant, {"entry": dict(zip(ENTRY, entry.tolist()))})
                for group, values in by_zone.items():
                    v.setdefault(group, {})[model] = dict(zip(FIELDS, values.tolist()))
    selected, used = {}, set()
    for kind in CATEGORIES:
        choices = sorted(best[kind].values(), key=lambda e: e["digest"])
        if choices:
            item = next((e for e in choices if e["user"] not in used), choices[0])
            selected[kind] = item
            used.add(item["user"])
    return output, selected
