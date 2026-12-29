"""Descriptive DELTA vs C0, frozen native EMA PoseHeads at 19,618.

Both input file hashes must have been verified by the campaign driver. Each
side is also checked against the *same* independently frozen CE19 target
signature. Only pose arrays and metadata are accessed, never the latents.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import analysis_events as events
from . import analysis_peaks as peaks


# CE19 control/C0-pose/metadata/val.npz.provenance.json, also independently
# reproduced in RealPose at 6c379c1a, preflight/manifest.json.
N = 18548
STATS = "757f2aeebf688063747d50e55d983dd6b3c4cea268ce43d2bae06f3e99524a7e"
META = "960c8328c8ef972643eec0a59676ec408ed5826a4de62ea80885a47eaa93280a"
ARRAYS = "c907b85bca262312c6a1e8ec8148225431e78133f8293fd220018c11a27f7cad"
CENTRAL = "973930475e9405c1e4baa0e9570b058c6f41159fff7c2b0553ffc7d4ee6f1924"
CHECKPOINTS = {"C0": "19d8ed21cd147fb2a116c6417e033b1a7399d189e34a8509d0a194409a99cd58",
               "DELTA": "3f85ff17e8a5c5444da24391a3e50c8ab59935f91dca9f389366e5335548830e"}
ARCHIVE = "/leonardo_work/IscrB_WearUsFM/wearusfm_runs/archive/"
CK_PATHS = {"C0": ARCHIVE + "contrastive_targets_long_20261203/C0/19618/checkpoint.pt",
            "DELTA": ARCHIVE + "backbone_delta_20261217/train-start/checkpoint.pt"}
CROP = slice(6, 154)
THRESHOLD = 0.2574231028556824
JOINTS = ("THUMB_CMC_FE", "THUMB_CMC_AA", "THUMB_MCP_FE", "THUMB_IP_FE",
          *(f"{finger}_{motion}" for finger in ("INDEX", "MIDDLE", "RING", "PINKY")
            for motion in ("MCP_AA", "MCP_FE", "PIP_FE", "DIP_FE")))
EVENT_FIELDS = ("true", "matched", "early", "on_time", "late", "lag_ms", "abs_lag_ms", "pred", "false")
# Fixed target-only counts from the RealPose and trajectory_pose analyses.
SUPPORT = {"windows": N, "valid_windows": 16647, "valid_elements": 41195100,
           "dynamic_windows": 8329, "centered_windows": 8327, "centered_elements": 20119920,
           "rest_n": 1186556, "moving_n": 1023060, "core_true": 499202, "main_n": 547666}


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _array_hash(*arrays):
    # Same serialization as pose_temporal_readout.arrays_hash.
    h = hashlib.sha256()
    for x in arrays:
        h.update(json.dumps([x.dtype.str, x.shape]).encode())
        h.update(memoryview(np.ascontiguousarray(x)).cast("B"))
    return h.hexdigest()


def _metadata_hash(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _load(path, arm):
    with np.load(path, allow_pickle=False) as z:
        cfg = json.loads(str(z["config_json"]))
        # The original CE19 files attach checkpoint SHA/step in a sidecar.
        _require(cfg.get("checkpoint") == CK_PATHS[arm] and cfg.get("checkpoint_step", 19618) == 19618 and
                 cfg.get("checkpoint_sha256", CHECKPOINTS[arm]) == CHECKPOINTS[arm] and
                 all(cfg[k] == v for k, v in dict(which="teacher", split="val", n_windows=10,
                     window_s=4., seed=20261026, pose_stats_sha256=STATS,
                     checkpoint_pose_stats_sha256=STATS, per_side=False).items()), "teacher, step or stats")
        _require(z["has_head"].item() is True and z["dim"].item() == 384 and z["n_recordings"].item() == 1950,
                 "missing native head, dimension or recording count")
        rows = json.loads(str(z["meta_json"]))
        _require(_metadata_hash(rows) == META and len(rows) == N, "ordered CE19 window keys")
        _require(len({r["user"] for r in rows}) == 15 and
                 len({(r["user"], r["stem"], r["start"]) for r in rows}) == N and
                 all(r["n_patches"] == 160 and r["fs"] == 2000 and r["start"] % 400 == 0 for r in rows),
                 "user set or time grid")
        # CE19 has no separate padding vector, all 160 centers are real.
        if "key_time_valid" in z:
            valid = z["key_time_valid"]
            _require(valid.shape == (N, 160) and valid.dtype == bool and valid.all(), "padded input time")
        y, mask, sd, pv, pred = (z[k] for k in ("target", "mask", "std", "pose_var", "pred"))
    _require(y.shape == mask.shape == pred.shape == (N, 160, 20) and mask.dtype == bool and
             sd.shape == (N, 20) and pv.shape == (N,) and
             all(x.dtype == np.float32 for x in (y, sd, pv, pred)), "shape or precision")
    _require(np.all(mask == mask[:, :, :1]) and np.isfinite(y[mask]).all() and np.isfinite(pred).all()
             and np.isfinite(sd).all() and (sd > 0).all() and (sd == sd[0]).all()
             and not np.isinf(pv).any() and not (pv < 0).any(), "nonfinite values, scales or joint support")
    _require(_array_hash(y, mask, sd, pv) == ARRAYS and _array_hash(mask[:, CROP]) == CENTRAL,
             "CE19 target/support mismatch")
    return rows, y, mask[:, :, 0].copy(), sd[0].copy(), np.isfinite(pv) & (pv >= THRESHOLD), pred


def _pose(y, pred, valid, dynamic):
    """Standardized, signed angles. Use all valid times, no interpolation."""
    y, pred, valid = y[:, CROP], pred[:, CROP], valid[:, CROP]
    n = valid.sum(axis=1)
    use = dynamic & (n >= 2)
    selected = valid[use, :, None]

    def center(x):
        values = np.where(selected, x[use], 0.)
        means = values.sum(axis=1) / n[use, None]
        return np.where(selected, values - means[:, None], 0.)

    a, b = center(y), center(pred)
    denom = int(valid.sum() * y.shape[-1])
    _require(denom > 0, "no valid angles in participant")
    return dict(windows=len(y), valid_windows=int((n > 0).sum()), valid_elements=denom,
                dynamic_windows=int(dynamic.sum()), centered_windows=int(use.sum()),
                centered_elements=int(n[use].sum() * y.shape[-1]),
                sse=float(((b-a)**2).sum()), vary=float((a*a).sum()),
                varp=float((b*b).sum()), cov=float((a*b).sum()))


def _blocks(y, pred, valid):
    """Disjoint 10-patch blocks, summed by joint as in 6c379c1a context._kept."""
    whole = valid[:, 6:146].reshape(-1, 14, 10).all(axis=2)

    def series(x):
        return x[:, 6:146].reshape(len(x), 14, 10, -1)[whole].transpose(0, 2, 1)

    a, b = series(y), series(pred)
    excursion = np.ptp(a, axis=2)
    out = {}
    for label, good in (("rest", excursion <= 2), ("moving", excursion >= 10)):
        truth, estimate = a[good], b[good]
        out[label + "_n"] = len(truth)
        out[label + "_abs_bias"] = float(np.abs((estimate-truth).mean(axis=-1)).sum())
        for name, x in (("true", truth), ("pred", estimate), ("error", estimate-truth)):
            out[f"{label}_{name}_ss"] = float(((x - x.mean(axis=-1, keepdims=True))**2).sum())
    return out


def _person(y, valid, sd, dynamic, predictions, indices):
    """Per-user additive sums. Degrees are relative to the common train mean.

    The constant joint offsets cancel in differences, extrema, lags and RMS.
    E_dyn and its decomposition use standardized values before scaling.
    """
    y = y[indices].astype(np.float64)
    valid = valid[indices]
    panel = dict(valid=valid, joints=JOINTS, y=np.rad2deg(y*sd))
    sums, by_joint = {}, {}
    for name in peaks.MODELS:
        p = predictions[name][indices].astype(np.float64)
        total = sums[name] = _pose(y, p, valid, dynamic[indices])
        q = panel[name] = np.rad2deg(p*sd)
        total["abs_deg"] = float(np.abs((q[:, CROP]-panel["y"][:, CROP])[valid[:, CROP]]).sum())
        total["mae_user"] = total["abs_deg"] / total["valid_elements"]
        total.update(_blocks(panel["y"], q, valid))
        counts = events.core_counts(panel["y"], q, valid)
        total.update(zip(("core_"+k for k in EVENT_FIELDS), counts.sum(axis=0).tolist()))
        total["core_missed"] = total["core_true"] - total["core_matched"]
        by_joint[name] = {key: {"core": dict(zip(EVENT_FIELDS, row.tolist()))}
                          for key, row in zip(JOINTS, counts)}
    data = peaks._empty(peaks.GROUPS + JOINTS)
    for start in range(0, len(y), 128):
        peaks._chunk(panel, np.arange(start, min(start+128, len(y))), data)
    for name in peaks.MODELS:
        for key in JOINTS:
            by_joint[name][key]["peaks"] = data[key][name]
        for group in peaks.GROUPS:
            sums[name].update({group+"_"+k: v for k, v in data[group][name].items()})
    return sums, by_joint


def _ratio(x, y):
    return np.divide(x, y, where=y > 0, out=np.full_like(x, np.nan, dtype=float))


def _metrics(s):
    """For every row (total, bootstrap or single user) rebuild each ratio."""
    r = _ratio(s["varp"], s["vary"])
    rho = _ratio(s["cov"], np.sqrt(s["varp"] * s["vary"]))
    out = dict(E_dyn=_ratio(s["sse"], s["vary"]), rho=rho, r=r, amplitude_term=(np.sqrt(r)-rho)**2,
               mae_deg=_ratio(s["mae_user"], s["user_weight"]),
               missed_pct=100*_ratio(s["core_missed"], s["core_true"]),
               false_pct=100*_ratio(s["core_false"], s["core_pred"]))
    for key in ("lag_ms", "abs_lag_ms"):
        out[key] = _ratio(s["core_"+key], s["core_matched"])
    for label in ("rest_", "moving_"):
        n = s[label+"n"]
        out[label+"level_mae_deg"] = _ratio(s[label+"abs_bias"], n)
        for key in ("true", "pred", "error"):
            out[label+key+"_rms_deg"] = np.sqrt(_ratio(s[label+key+"_ss"], 10*n))
    for group in peaks.GROUPS:
        prefix = group+"_"
        for key in peaks.AMPLITUDE:
            out[prefix+key+"_deg"] = _ratio(s[prefix+key], s[prefix+"n"])
        for key in ("sync", "free"):
            out[prefix+key+"_pct"] = 100*_ratio(s[prefix+"range_"+key], s[prefix+"range_y"])
        for extremum in ("max_", "min_"):
            tag = prefix + extremum
            out[tag+"coverage_pct"] = 100*_ratio(s[tag+"detected"], s[tag+"eligible"])
            for key in ("lag_ms", "abs_lag_ms"):
                out[tag+key] = _ratio(s[tag+key], s[tag+"detected"])
    return out


def _number(x):
    return float(x) if np.isfinite(x) else None


def _interval(values):
    draws = values[1:]
    bad = int(np.count_nonzero(~np.isfinite(draws)))
    result = dict(point=_number(values[0]), undefined_draws=bad, ci95=None, mc_error=None)
    if bad == 0 and result["point"] is not None:
        _require(len(draws) == 2000, "required paired draws")
        ordered = np.sort(draws)
        result["ci95"] = np.percentile(ordered, [2.5, 97.5]).tolist()
        result["mc_error"] = [float((ordered[b]-ordered[a])/2) for a, b in ((43, 57), (1943, 1957))]
    return result


def _bootstrap(users):
    # Same convention as 6c379c1a scripts/trajectory_pose/summarize.py.
    draws = np.random.default_rng(20261102).integers(len(users), size=(2000, len(users)), dtype=np.int64)
    digest = _array_hash(draws)
    weights = np.vstack([np.ones(len(users)), *(np.bincount(r, minlength=len(users)) for r in draws)])
    return weights, dict(users=users, sha256=digest, seed=20261102, draws=2000)


def _summarize(sums):
    users = sorted(sums)
    weights, info = _bootstrap(users)
    by_user = {u: {} for u in users}
    estimates, numeric, totals = {}, {}, {}
    for arm in peaks.MODELS:
        additive = {k: np.array([sums[u][arm][k] for u in users]) for k in sums[users[0]][arm]}
        totals[arm] = {k: v.sum().item() for k, v in additive.items()}
        _require(all(totals[arm][k] == n for k, n in SUPPORT.items()), f"historical denominators {arm}")
        additive["user_weight"] = np.ones(len(users))
        for key, values in _metrics(additive).items():
            for u, v in zip(users, values):
                by_user[u].setdefault(arm, {})[key] = _number(v)
        combined = {k: weights @ v for k, v in additive.items()}
        numeric[arm] = _metrics(combined)
        estimates[arm] = {k: _interval(v) for k, v in numeric[arm].items()}
    ref, alt = numeric["C0"], numeric["DELTA"]
    paired = {k: _interval(alt[k]-ref[k]) for k in ref}
    reduction = _interval(100*(1-_ratio(alt["E_dyn"], ref["E_dyn"])))
    return dict(bootstrap=info, levels=estimates, delta_minus_c0=paired, E_dyn_reduction_pct=reduction,
                total_sums=totals, per_user=by_user, per_user_sums=sums)


def analyze(c0: Path, delta: Path) -> dict:
    """Compare two pinned CE19-format validation NPZs with no training or selection."""
    rows, y, valid, sd, dynamic, ref = _load(c0, "C0")
    alt_rows, _, _, _, _, candidate = _load(delta, "DELTA")
    # Target, mask, pose_var and std match byte-for-byte through the frozen
    # digest on both sides. A difference of ordered rows also fails directly.
    _require(rows == alt_rows, "unequal row metadata")
    _require(np.array_equal(events.nonoverlap(rows), np.arange(N)), "expected disjoint frozen windows")
    predictions = {"C0": ref, "DELTA": candidate}
    users = np.array([r["user"] for r in rows])
    sums, by_joint = {}, {}
    for user in sorted(set(users.tolist())):
        sums[user], by_joint[user] = _person(y, valid, sd, dynamic, predictions, np.flatnonzero(users == user))
    result = _summarize(sums)
    result.update(step=19618, status="descriptive_only", reader="teacher_native_pose_head",
                  support=dict(metadata=META, arrays=ARRAYS, central_mask=CENTRAL,
                               pose_stats_sha256=STATS, crop=[6, 154], threshold=THRESHOLD,
                               onset="main/core", joints=JOINTS),
                  joint_sums_by_user=by_joint)
    json.dumps(result, allow_nan=False)
    return result
