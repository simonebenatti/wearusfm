"""Prespecified P4 paired contrasts. See docs/decisioni.md, 2026-12-21.

Only the already locked candidate can be promoted. All predictions and targets
are in radians, in exactly the same order as the archived validation panel.
"""
import hashlib

import numpy as np

from scripts import pose_dynamics as history


MODELS = ("teacher", "mse", "l1")
CROP = slice(6, 154)
THRESHOLD = 0.2574231028556824
SEED = 20261221
DRAWS = 10_000


def _interval(samples):
    """The first entry is the estimate. Never drop a failed bootstrap draw."""
    point, draws = samples[0], samples[1:]
    invalid = int((~np.isfinite(draws)).sum())
    evaluable = bool(np.isfinite(point)) and invalid == 0
    return dict(point=float(point) if np.isfinite(point) else None,
                ci95=np.percentile(draws, (2.5, 97.5)).tolist() if evaluable else None,
                invalid_replicates=invalid, evaluable=evaluable)


def _ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def _verdict(delta, gain):
    """Keep the two outcomes separate, including strict CI boundaries."""
    d = delta["point"]
    lo, hi = delta["ci95"]
    if d <= -0.30 and hi < 0:
        mae = "practical_benefit"
    elif d >= 0.30 and lo > 0:
        mae = "practical_harm"
    elif abs(d) < 0.30 and (hi < 0 or lo > 0):
        mae = "small_resolved"
    else:
        mae = "inconclusive"

    if not gain["evaluable"]:
        movement = "not_evaluable"
    elif gain["ci95"][0] > -2:
        movement = "non_inferior"
    elif gain["ci95"][1] < -2:
        movement = "worse_beyond_margin"
    else:
        movement = "non_inferiority_not_shown"
    return dict(mae_decision=mae, dynamics_decision=movement,
                ci_supports_benefit_margin=hi <= -0.30,
                ci_supports_harm_margin=lo >= 0.30,
                evaluable=gain["evaluable"])


def _accumulate(y, predictions, valid, users, pose_var, std):
    """MAE includes singleton crops. Centering uses the historical minimum of two."""
    valid = valid[:, CROP]
    dynamic = np.isfinite(pose_var) & (pose_var >= THRESHOLD)
    people = sorted(set(users.tolist()))
    if len(people) != 15:
        raise ValueError("P4 needs all 15 validation users")
    fields = ("centered", "vary")
    moments = {m: {u: history.empty_sums(fields) for u in people} for m in MODELS}
    errors = {m: np.empty(len(y)) for m in MODELS}
    level_errors = {m: np.empty(len(y)) for m in MODELS}
    # Avoid materializing multiple float64 copies of all 18,548 windows.
    for start in range(0, len(y), 64):
        s = slice(start, start + 64)
        mask = np.broadcast_to(valid[s, :, None], (len(valid[s]), 148, 20))
        target = np.where(mask, y[s, CROP], 0).astype(np.float64)
        dyn = dynamic[s]
        for model in MODELS:
            pred = np.where(mask, predictions[model][s, CROP], 0).astype(np.float64)
            residual = pred - target
            errors[model][s] = np.abs(residual).sum(axis=(1, 2))
            # P2 perfect_shape_at_original_level: n * abs(mean) = abs(sum)
            # for each window and joint. Opposite biases cannot cancel across them.
            level_errors[model][s] = np.abs(residual.sum(axis=1)).sum(axis=1)
            if dyn.any():
                # Per-joint train means cancel exactly under temporal centering.
                batch = history.window_joint_moments(pred[dyn] / std, target[dyn] / std, mask[dyn])
                history.accumulate(moments[model], batch, users[s][dyn],
                                   np.ones(dyn.sum(), bool), 2, fields)
    per_user = {}
    for u in people:
        take = users == u
        elements = int(valid[take].sum() * 20)
        if not elements:
            raise ValueError(f"{u} has no valid support")
        mae = {m: float(np.rad2deg(errors[m][take].sum() / elements)) for m in MODELS}
        level = {m: float(np.rad2deg(level_errors[m][take].sum() / elements)) for m in MODELS}
        if not all(np.isfinite(v) for v in mae.values()):
            raise ValueError(f"nonfinite prediction or target on common support for {u}")
        base = moments["teacher"][u]
        per_user[u] = dict(elements=elements, supported_windows=int(valid[take].any(axis=1).sum()),
                           mae_deg=mae, level_mae_deg=level, dynamic_windows=base["n_windows"],
                           dynamic_elements=base["n_valid_elements"], target_ss=base["sums"]["vary"],
                           centered_error_ss={m: moments[m][u]["sums"]["centered"] for m in MODELS})
    return per_user


def evaluate(y, predictions, valid, users, pose_var, std, selected):
    """Compare the locked primary, its rival, and L1 versus MSE on identical rows.

    The caller checks panel identity and provenance before passing aligned rows.
    All masks, IDs, train standard deviations and dynamic flags are shared.
    """
    if selected not in ("mse", "l1") or set(predictions) != set(MODELS):
        raise ValueError("expected locked candidate and exactly teacher, mse, l1")
    y, valid, users, pose_var, std = map(np.asarray, (y, valid, users, pose_var, std))
    predictions = {k: np.asarray(v) for k, v in predictions.items()}
    if (y.ndim != 3 or y.shape[1:] != (160, 20) or valid.shape != y.shape[:2] or
            valid.dtype != bool or any(a.shape != y.shape or a.dtype.kind != "f"
                                       for a in (y, *predictions.values()))):
        raise ValueError("expected floating [N,160,20] and common boolean [N,160] support")
    if users.shape != y.shape[:1] or not all(isinstance(u, str) and u for u in users):
        raise ValueError("expected one user ID per window")
    if (pose_var.shape != users.shape or np.isinf(pose_var).any() or (pose_var < 0).any()
            or std.shape != (20,) or not np.isfinite(std).all() or (std <= 0).any()):
        raise ValueError("invalid pose variance or training scale")

    rows = _accumulate(y, predictions, valid, users, pose_var, std.astype(np.float64))
    n = len(rows)
    draws = np.random.Generator(np.random.PCG64(SEED)).integers(n, size=(DRAWS, n))
    index = np.vstack([np.arange(n), draws])
    meta = dict(users=list(rows), seed=SEED, draws=DRAWS, unit="user",
                draw_sha256=hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest())

    # Pool squared sums afresh for each draw. MAE instead assigns equal weight
    # to the user means, regardless of the user-specific support size.
    vary = np.array([r["target_ss"] for r in rows.values()])[index].sum(axis=1)
    mae, energy, levels = {}, {}, {}
    for m in MODELS:
        mae[m] = np.array([r["mae_deg"][m] for r in rows.values()])
        level = np.array([r["level_mae_deg"][m] for r in rows.values()])
        sse = np.array([r["centered_error_ss"][m] for r in rows.values()])[index].sum(axis=1)
        energy[m] = _ratio(sse, vary)
        levels[m] = dict(mae_deg=_interval(mae[m][index].mean(axis=1)), E_dyn=_interval(energy[m]),
                         level_mae_deg=_interval(level[index].mean(axis=1)))

    primary = selected + "_minus_teacher"
    comparisons = {}
    for m, ref in (("l1", "teacher"), ("mse", "teacher"), ("l1", "mse")):
        name = f"{m}_minus_{ref}"
        delta = _interval((mae[m] - mae[ref])[index].mean(axis=1))
        gain = _interval(100 * (1 - _ratio(energy[m], energy[ref])))
        comparisons[name] = dict(primary=name == primary, delta_mae_deg=delta, G_percent=gain,
                                 **_verdict(delta, gain))
    chosen = comparisons[primary]
    promote = (chosen["mae_decision"] == "practical_benefit" and
               chosen["dynamics_decision"] == "non_inferior")
    return dict(primary=primary, selected=selected, promote=promote, levels=levels,
                comparisons=comparisons, per_user=rows, bootstrap=meta, crop=[6, 154],
                pose_var_threshold=THRESHOLD)
