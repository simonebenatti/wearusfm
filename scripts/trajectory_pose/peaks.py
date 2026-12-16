"""Paired excursion and extremum timing on pre-existing pose trajectories."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


MODELS = ("fm", "raw", "ema")
GROUPS = ("main", "slow", "fast", "sens5", "sens15")
AMPLITUDE = ("bias_max", "bias_min", "bias_mean", "range_y", "range_sync",
             "range_free", "abs_range_error")
TIMING = tuple(f"{sign}_{field}" for sign in ("max", "min")
               for field in ("eligible", "detected", "lag_ms", "abs_lag_ms"))
RADIUS = 8
PATCH_MS = 25


def _empty(groups):
    return {
        group: {
            model: dict(n=0, **dict.fromkeys(AMPLITUDE, 0.),
                        **({} if group in ("sens5", "sens15") else dict.fromkeys(TIMING, 0)))
            for model in MODELS
        } for group in groups
    }


def _timing(y, p, ref_pos, main, sign):
    """One local comparison per true extremum, with an explicit missing count.

    The horizon is fixed around the true peak. A prediction at its very
    boundary is censored, not a measured delay of exactly 200 ms. Minima
    are evaluated as maxima of the negated curve. Ties use the first index.
    """
    out = np.zeros((len(y), 4), dtype=np.int64)
    idx = np.flatnonzero(main & (ref_pos >= RADIUS) & (ref_pos < y.shape[1] - RADIUS))
    offsets = np.arange(-RADIUS, RADIUS + 1)
    times = ref_pos[idx, None] + offsets
    ref = sign * y[idx[:, None], times]
    top = ref[:, RADIUS]
    eligible = ((top - ref[:, :RADIUS].min(axis=1) >= 5.)
                & (top - ref[:, RADIUS + 1:].min(axis=1) >= 5.))
    idx = idx[eligible]
    out[idx, 0] = 1
    pred = sign * p[idx[:, None], times[eligible]]
    peak = pred.argmax(axis=1)
    top = pred[np.arange(len(idx)), peak]
    cols = np.arange(len(offsets))
    left = np.where(cols <= peak[:, None], pred, np.inf).min(axis=1)
    right = np.where(cols >= peak[:, None], pred, np.inf).min(axis=1)
    detected = ((peak > 0) & (peak < 2 * RADIUS)
                & (top - left >= 2.) & (top - right >= 2.))
    lag = (peak[detected] - RADIUS) * PATCH_MS
    out[idx[detected], 1] = 1
    out[idx[detected], 2] = lag
    out[idx[detected], 3] = np.abs(lag)
    return out


def _chunk(panel, windows, output):
    # Four disjoint 900 ms blocks lie wholly within the 6:154 comparison.
    complete = panel["valid"][windows, 8:152].reshape(-1, 4, 36).all(axis=2)
    if not complete.any():
        return

    def blocks(name):
        x = panel[name][windows, 8:152].reshape(len(windows), 4, 36, -1)[complete]
        if not np.isfinite(x).all():
            raise ValueError(f"{name}: non-finite value on common valid support")
        return x.transpose(0, 2, 1).reshape(-1, 36).astype(np.float64, copy=False)

    y = blocks("y")
    row = np.arange(len(y))
    high, low = y.argmax(axis=1), y.argmin(axis=1)
    excursion = y[row, high] - y[row, low]
    main = excursion >= 10.
    fast = np.abs(y[:, 4:] - y[:, :-4]).max(axis=1) >= 15.  # 150 degrees/s over 100 ms
    groups = dict(main=main, fast=main & fast, slow=main & ~fast,
                  sens5=excursion >= 5., sens15=excursion >= 15.)
    joint = row % len(panel["joints"])
    groups.update({name: main & (joint == i) for i, name in enumerate(panel["joints"])})
    indices = {key: np.flatnonzero(mask) for key, mask in groups.items() if mask.any()}
    for model in MODELS:
        p = blocks(model)
        sync = p[row, high] - p[row, low]
        values = np.column_stack((
            p[row, high] - y[row, high], p[row, low] - y[row, low],
            (p - y).mean(axis=1), excursion, sync, np.ptp(p, axis=1),
            np.abs(sync - excursion),
        ))
        timing = np.column_stack((_timing(y, p, high, main, 1), _timing(y, p, low, main, -1)))
        for group, idx in indices.items():
            s = output[group][model]
            s["n"] += int(len(idx))
            for field, value in zip(AMPLITUDE, values[idx].sum(axis=0)):
                s[field] += float(value)
            if group not in ("sens5", "sens15"):
                for field, value in zip(TIMING, timing[idx].sum(axis=0)):
                    s[field] += int(value)


def analyze(panel, keep):
    """Return additive sums per user, group and model. All angles in degrees.

    n counts fully observed joint-blocks passing the reference range criterion.
    bias_max, bias_min use the prediction minus reference at true extrema.
    bias_mean sums the signed error of the block means. range_sync is the
    signed predicted difference at true extrema. range_free is the largest
    excursion in the block regardless of order. abs_range_error sums
    |range_sync - range_y|. Divide each sum by n to obtain the block mean.

    max_eligible and min_eligible are reference counts for timing. Divide
    *_detected by *_eligible for coverage and the lag sums (lag_ms,
    abs_lag_ms) by *_detected. Positive lag means late. Timing is defined
    only in the main population and its subdivisions. Zero denominators
    mean no estimate. The protocol caller supplies disjoint window indices.
    """
    rows = panel["rows"]
    joints = tuple(panel["joints"])
    groups = GROUPS + joints
    shape = (len(rows), 160, len(joints))
    if (len(set(groups)) != len(groups) or not joints or panel["valid"].shape != shape[:2]
            or panel["valid"].dtype != bool
            or any(panel[name].shape != shape for name in ("y", *MODELS))):
        raise ValueError("Invalid panel or joint names")
    keep = np.asarray(keep)
    if keep.ndim != 1 or (keep.size and (keep.dtype.kind not in "iu" or np.any(keep >= len(rows))
                                        or np.any(keep < 0) or np.any(keep[1:] <= keep[:-1]))):
        raise ValueError("Expected sorted, unique retained window indices")
    selected = defaultdict(list)
    for i in keep:
        selected[rows[i]["user"]].append(i)
    out = {user: _empty(groups) for user in sorted({r["user"] for r in rows})}
    for user, indices in selected.items():
        for i in range(0, len(indices), 128):
            _chunk(panel, np.asarray(indices[i:i + 128]), out[user])
    return out
