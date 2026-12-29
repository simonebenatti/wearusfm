"""Onset detection and matching from 6c379c1a, scripts/trajectory_pose/events.py.

Only main/core is needed here. Compute the matching on each *whole* contiguous
span first, and assign zones independently at true and estimated event times.
"""

from collections import defaultdict

import numpy as np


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


def zone(t, a, b):
    # Fixed across the sensitivity runs, even with tighter matching.
    complete = a+15 <= t <= b-16
    if t < 20 or t >= 140:
        return 1 if complete else 2
    return 0 if complete else 3


def core_counts(y, p, mask):
    """Sum main/core onsets by joint on all eligible disjoint windows."""
    totals = np.zeros((y.shape[-1], 9), dtype=np.int64)
    for i, valid in enumerate(mask):
        edges = np.diff(np.r_[False, valid[6:154], False].astype(int))
        for a, b in zip(np.flatnonzero(edges == 1) + 6, np.flatnonzero(edges == -1) + 6):
            if b - a < 31:  # no fully searchable center
                continue
            for j, r in enumerate(totals):
                true_t, true_s = detect(y[i, :, j], int(a), int(b), 2.5)
                pred_t, pred_s = detect(p[i, :, j], int(a), int(b), 2.5)
                tm, pm = match(true_t, true_s, pred_t, pred_s, 10)
                for k, t in enumerate(true_t):
                    if zone(t, a, b) == 0:
                        r[0] += 1
                        if tm[k] >= 0:
                            lag = (int(pred_t[tm[k]]) - int(t)) * 25
                            r[1] += 1
                            r[2 if lag < -25 else 4 if lag > 25 else 3] += 1
                            r[5] += lag
                            r[6] += abs(lag)
                for k, t in enumerate(pred_t):
                    if zone(t, a, b) == 0:
                        r[7] += 1
                        r[8] += int(pm[k] < 0)
    return totals
