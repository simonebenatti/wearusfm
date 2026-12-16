"""Descriptive boundary and stability diagnostics in degrees on archived poses.

The unit of aggregation is a participant. Counts and additive sums, rather
than means, allow paired resampling without re-reading trajectories. No
prediction is used to select a sample, a matching window or a rest block.
"""
from collections import defaultdict

import numpy as np


MODELS = ("fm", "raw", "ema")
BANDS = {"first6": (0, 6), "next14": (6, 20), "middle120": (20, 140),
         "prev14": (140, 154), "last6": (154, 160)}
PATCH = np.arange(160)
DIST = np.minimum(PATCH, 159 - PATCH)


def _empty():
    return {
        "bands": {
            band: {m: dict(n=0, abs=0.) for m in (("fm",) if band in ("first6", "last6") else MODELS)}
            for band in BANDS
        },
        "pairs": {
            band: dict(candidate_times=0, mask_mismatch=0, both_invalid=0,
                       target_mismatch=0, matched_times=0,
                       **{m: dict(n=0, edge_abs=0., interior_abs=0.) for m in models})
            for band, models in (("outer6", ("fm",)), ("inner14", MODELS))
        },
        "blocks": {
            group: {m: dict(n=0, abs_bias=0., y_ss=0., p_ss=0., err_ss=0., err_diff_ss=0.)
                    for m in MODELS}
            for group in ("rest", "moving")
        },
    }


def _finite(x):
    if not np.isfinite(x).all():
        raise ValueError("Non-finite angle on required support")
    return x.astype(np.float64, copy=False)


def _centered_ss(x):
    residual = x - x.mean(axis=-1, keepdims=True)
    return float(np.sum(residual * residual))


def _kept(panel, rows, out):
    # No interpolation of mask gaps. 6:146 gives fourteen disjoint blocks.
    valid = panel["valid"][rows]
    whole = valid[:, 6:146].reshape(-1, 14, 10).all(axis=-1)

    def blocks(a):
        x = a[rows, 6:146].reshape(len(rows), 14, 10, -1)
        return _finite(x[whole].transpose(0, 2, 1))

    y = blocks(panel["y"])
    ranges = np.ptp(y, axis=-1)
    for m in MODELS:
        p = blocks(panel[m])
        for group, select in (("rest", ranges <= 2.), ("moving", ranges >= 10.)):
            if not select.any():
                continue
            ref, pred = y[select], p[select]
            err = pred - ref
            s = out["blocks"][group][m]
            s["n"] += int(len(ref))
            s["abs_bias"] += float(np.abs(err.mean(axis=-1)).sum())
            s["y_ss"] += _centered_ss(ref)
            s["p_ss"] += _centered_ss(pred)
            s["err_ss"] += _centered_ss(err)
            s["err_diff_ss"] += _centered_ss(np.diff(err, axis=-1))

    for band, (lo, hi) in BANDS.items():
        mask = valid[:, lo:hi]
        ref = _finite(panel["y"][rows, lo:hi][mask])
        for m, s in out["bands"][band].items():
            pred = _finite(panel[m][rows, lo:hi][mask])
            s["n"] += int(ref.size)
            s["abs"] += float(np.abs(pred - ref).sum())


def _unique_view(rows, starts, edge):
    """Choose one row and patch per exact 50-sample interval in a recording."""
    columns = PATCH[DIST < 20] if edge else PATCH[DIST >= 20]
    patch = np.tile(columns, len(rows))
    start = np.repeat(starts, len(columns))
    absolute = start + 50 * patch
    rank = DIST[patch] if edge else -DIST[patch]
    # Lower rank first. For equal rank, earliest window regardless of row order.
    order = np.lexsort((start, rank, absolute))
    pick = order[np.r_[True, np.diff(absolute[order]) != 0]]
    return absolute[pick], rows[pick // len(columns)], patch[pick]


def _paired(panel, rows, starts, out):
    edge_t, edge_row, edge_j = _unique_view(rows, starts, True)
    inner_t, inner_row, inner_j = _unique_view(rows, starts, False)
    _, a, b = np.intersect1d(edge_t, inner_t, assume_unique=True, return_indices=True)
    for band, choose, models in (("outer6", DIST[edge_j[a]] < 6, ("fm",)),
                                 ("inner14", DIST[edge_j[a]] >= 6, MODELS)):
        if not choose.any():
            continue
        i, j = a[choose], b[choose]
        e, h = (edge_row[i], edge_j[i]), (inner_row[j], inner_j[j])
        ev, hv = panel["valid"][e], panel["valid"][h]
        both = ev & hv
        ye, yh = _finite(panel["y"][e][both]), _finite(panel["y"][h][both])
        same = np.all(ye == yh, axis=1)
        s = out["pairs"][band]
        s["candidate_times"] += int(len(ev))
        s["mask_mismatch"] += int(np.count_nonzero(ev != hv))
        s["both_invalid"] += int(np.count_nonzero(~ev & ~hv))
        s["target_mismatch"] += int(np.count_nonzero(~same))
        s["matched_times"] += int(np.count_nonzero(same))
        # A disagreement excludes that entire instant. Do not retry a different
        # window, and never count TEMPONet on patches outside its stored crop.
        ref = ye[same]
        for m in models:
            p = panel[m]
            s[m]["n"] += int(ref.size)
            s[m]["edge_abs"] += float(np.abs(_finite(p[e][both][same]) - ref).sum())
            s[m]["interior_abs"] += float(np.abs(_finite(p[h][both][same]) - ref).sum())


def analyze(panel, keep):
    """Return {user: {bands, pairs, blocks}} on a 160-patch, 2 kHz panel.

    bands[band][model] has n joint samples and summed absolute error abs.
    pairs[outer6|inner14] counts unique times before and after matching.
    Its [model] has n joint pairs, edge_abs and interior_abs on that same
    support. Only FM covers first6, last6 and outer6. The other models use
    exactly the FM support inside [6,154).

    blocks[rest|moving][model] has n joint-blocks, summed absolute mean
    error per block abs_bias and sums of squares after within-block centering.
    Divide y_ss, p_ss, err_ss by 10*n and err_diff_ss by 9*n before taking
    square roots. The latter is in degrees per 25 ms step. Keep empty groups
    as counts of zero, never as estimates of zero error.
    """
    rows = panel["rows"]
    shape = (len(rows), 160, len(panel["joints"]))
    if (panel["valid"].shape != shape[:2] or panel["valid"].dtype != bool
            or any(panel[m].shape != shape for m in ("y", *MODELS))):
        raise ValueError("Incompatible panel geometry")
    keep = np.asarray(keep)
    if keep.ndim != 1 or (keep.size and (keep.dtype.kind not in "iu" or np.any(keep >= len(rows))
                                        or np.any(keep < 0) or np.any(keep[1:] <= keep[:-1]))):
        raise ValueError("keep must be sorted, unique row indices")
    selected = set(keep.tolist())
    recordings = defaultdict(list)
    by_user = defaultdict(list)
    for i, row in enumerate(rows):
        if row.get("fs", 2000) != 2000 or row.get("n_patches", 160) != 160:
            raise ValueError("Expected 160 patches at 2 kHz")
        user = row["user"]
        recordings[user, row["stem"], row.get("recording")].append(i)
        if i in selected:
            by_user[user].append(i)
    result = {u: _empty() for u in sorted({r["user"] for r in rows})}
    for (user, _, _), indices in recordings.items():
        starts = np.array([rows[i]["start"] for i in indices])
        if starts.dtype.kind not in "iu" or len(set(starts)) != len(indices):
            raise ValueError("Expected unique integer recording offsets")
        chosen_starts = sorted(int(s) for i, s in zip(indices, starts) if i in selected)
        if np.any(np.diff(chosen_starts) < 8000):
            raise ValueError("Kept windows overlap within recording")
        if len(indices) >= 2:
            _paired(panel, np.asarray(indices), starts, result[user])
    for user, indices in by_user.items():
        for i in range(0, len(indices), 96):
            _kept(panel, np.asarray(indices[i:i + 96]), result[user])
    return result
