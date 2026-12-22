"""Counterfactual diagnostics for A. No corrected output is a usable prediction in A."""
from collections import defaultdict
import hashlib

import numpy as np

from scripts.trajectory_pose.events import nonoverlap
from scripts.trajectory_pose.panel import CROP
from .p1 import DRAWS, SEED


def verdict(kind, bands, users):
    """Intervals are paired on the participants supported by this particular control."""
    required = {"window": ("corrected",), "cross4": ("corrected", "delta_fm"),
                "initial": ("corrected", "delta_fm", "delta_hold")}.get(kind)
    if users != 15 or not bands or required is None:
        return "descriptive_only"
    intervals = [np.asarray(bands.get(k), dtype=float) for k in required]
    if any(v.shape != (2,) or not np.isfinite(v).all() or v[0] > v[1] for v in intervals):
        return "descriptive_only"
    lo, hi = bands["corrected"]
    if kind == "window":
        if lo > 10:
            return "translation_insufficient"
        if hi <= 10:
            return "investigate_level_from_emg"
    elif kind == "cross4":
        if lo > 12:
            return "far_in_B"
        if hi <= 10.5 and bands["delta_fm"][1] < 0:
            return "promising_in_B"
    elif kind == "initial":
        if lo > 11:
            return "far_in_C"
        if hi <= 10 and bands["delta_fm"][1] < 0 and bands["delta_hold"][1] < 0:
            return "promising_in_C"
    return "uncertain"


def _summary(kind, users, count, **errors):
    """One absolute-error sum and element count per window on identical support."""
    per_user = {}
    for u in sorted(set(users)):
        take = users == u
        n = int(count[take].sum())
        if n:
            per_user[str(u)] = dict(elements=n, windows=int(np.count_nonzero(count[take])),
                                    mae={k: float(a[take].sum() / n) for k, a in errors.items()})
    n = len(per_user)
    out = dict(users=n, elements=int(count.sum()), per_user=per_user,
               omitted_users=sorted(set(users.tolist()) - set(per_user)),
               decision="descriptive_only", macro_deg={}, ci95_deg={})
    if not n:
        return out
    data = {k: np.array([r["mae"][k] for r in per_user.values()]) for k in errors}
    data["delta_fm"] = data["corrected"] - data["fm"]
    if "hold" in errors:
        data["delta_hold"] = data["corrected"] - data["hold"]
    out["macro_deg"] = {k: float(a.mean()) for k, a in data.items()}
    if n >= 2:
        idx = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
        out["draw_sha256"] = hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest()
        out["ci95_deg"] = {k: np.percentile(a[idx].mean(axis=1), [2.5, 97.5]).tolist()
                           for k, a in data.items()}
        out["decision"] = verdict(kind, out["ci95_deg"], n)
    return out


def _b_groups(rows, full, k, cross):
    """Choose calibration by identity and support only. Never pool hands or sessions."""
    grouped = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        grouped[row["user"], row["side"]][row["session"]].append(i)
    for (user, side), sessions in sorted(grouped.items()):
        sources = [min(sessions)] if cross else sorted(sessions)
        for session in sources:
            order = sorted(sessions[session], key=lambda i: (rows[i]["stem"], rows[i]["start"]))
            fit = [i for i in order if full[i]][:k]
            if len(fit) != k:
                yield user, side, session, [], []
                continue
            if cross:
                score = [i for s in sorted(sessions) if s != session for i in sessions[s]]
            else:
                stems = {rows[i]["stem"] for i in fit}
                score = [i for i in order if rows[i]["stem"] not in stems]
            yield user, side, session, fit, score


def _b(rows, users, valid, y, fm, k, cross):
    count = np.zeros(len(rows), dtype=int)
    raw, corrected = np.zeros((2, len(rows)))
    groups = []
    for user, side, session, fit, score in _b_groups(rows, valid.all(axis=1), k, cross):
        groups.append(dict(user=user, side=side, session=session, fit_rows=fit,
                           score_windows=len(score), supported_windows=int(valid[score].any(axis=1).sum())))
        if not score:
            continue
        d = np.median(y[fit] - fm[fit], axis=(0, 1))
        for start in range(0, len(score), 128):
            ii = score[start:start + 128]
            mask = valid[ii, :, None]
            res = y[ii] - fm[ii]
            count[ii] = valid[ii].sum(axis=1) * y.shape[-1]
            raw[ii] = np.abs(res).sum(axis=(1, 2), where=mask)
            corrected[ii] = np.abs(res - d).sum(axis=(1, 2), where=mask)
    result = _summary("cross4" if cross and k == 4 else "other", users, count,
                      fm=raw, corrected=corrected)
    result.update(k=k, label_seconds_per_fitted_side_session=k * 3.7, calibration=groups)
    return result


def _partition(rows, n, mu, ss):
    """Nested sum of squares. Each node uses all valid times, then users weigh equally."""
    keys = ("user", "side", "session", "stem")
    users = defaultdict(list)
    for i in np.flatnonzero(n):
        users[rows[i]["user"]].append(i)
    result, means = {}, []
    for user, indices in sorted(users.items()):
        means.append(np.average(mu[indices], weights=n[indices], axis=0))
        parts = {}
        last = 0.
        for depth, name in enumerate(keys, 1):
            groups = defaultdict(list)
            for i in indices:
                groups[tuple(rows[i][k] for k in keys[:depth])].append(i)
            total = 0.
            for ii in groups.values():
                summed = (mu[ii] * n[ii, None]).sum(axis=0)
                total += float(summed @ summed / n[ii].sum())
            parts[name] = total - last
            last = total
        window = float((mu[indices]**2 * n[indices, None]).sum())
        parts["window"] = window - last
        parts["time"] = float(ss[indices].sum()) - window
        denom = float(n[indices].sum() * mu.shape[1])
        if min(parts.values()) < -1e-8 * max(1., ss[indices].sum()):
            raise ValueError("invalid nesting in error decomposition")
        result[user] = {k: max(0., v) / denom for k, v in parts.items()}
    macro = {k: float(np.mean([item[k] for item in result.values()])) for k in (*keys, "window", "time")}
    # Split the user-level second moment across users, with equal user weights.
    # For one user taken alone it still includes the common bias.
    second_moment = macro.pop("user")
    macro["common_bias"] = float(np.mean(np.mean(means, axis=0)**2))
    macro["between_users"] = float(np.mean(np.var(means, axis=0)))
    if not np.isclose(second_moment, macro["common_bias"] + macro["between_users"]):
        raise ValueError("unbalanced subject decomposition")
    return dict(per_user_deg2=result, macro_deg2=macro, total_macro_deg2=sum(macro.values()))


def analyze(panel):
    rows = panel["rows"]
    if len(nonoverlap(rows)) != len(rows):
        raise ValueError("overlapping or duplicate inputs")
    users = np.array([r["user"] for r in rows])
    valid = panel["valid"][:, CROP]
    y, fm = (panel[k][:, CROP] for k in ("y", "fm"))
    size, _, joints = y.shape
    n = valid.sum(axis=1)
    if not n.any():
        raise ValueError("no valid targets")
    raw, oracle, level, ss = np.zeros((4, size))
    mu = np.zeros((size, joints))
    # C comparisons: a single observation, ten observations, and matched one on the latter suffix.
    variants = {"one": (1, 1), "ten": (10, 10), "one_matched": (1, 10)}
    suffix = {key: np.zeros((4, size)) for key in variants}
    max_shift_error = 0.
    ii = np.flatnonzero(n)
    for start in range(0, len(ii), 128):
        b = ii[start:start + 128]
        mask = valid[b, :, None]
        res = np.where(mask, y[b] - fm[b], np.nan)
        if not np.all(np.isfinite(res) == mask):
            raise ValueError("nonfinite valid residual")
        raw[b] = np.nansum(np.abs(res), axis=(1, 2))
        ss[b] = np.nansum(res**2, axis=(1, 2))
        mu[b] = np.nanmean(res, axis=1)
        level[b] = np.abs(mu[b]).sum(axis=1) * n[b]
        shifted = res - np.nanmedian(res, axis=1)[:, None, :]
        oracle[b] = np.nansum(np.abs(shifted), axis=(1, 2))
        if np.any(oracle[b] > raw[b] + 1e-8):
            raise ValueError("median did not minimize absolute error")
        delta = (res - mu[b, None, :]) - (shifted - np.nanmean(shifted, axis=1)[:, None, :])
        max_shift_error = max(max_shift_error, float(np.nanmax(np.abs(delta))))
        for key, (prefix, begin) in variants.items():
            ok = valid[b, :begin].all(axis=1)
            if not ok.any():
                continue
            dest = b[ok]
            off = np.median(res[ok, :prefix], axis=1)
            selected = valid[dest, begin:, None]
            r = res[ok, begin:]
            held = y[dest, begin:] - y[dest, :1]
            suffix[key][0, dest] = selected.sum(axis=(1, 2)) * joints
            for col, err in enumerate((r, r - off[:, None, :], held), 1):
                suffix[key][col, dest] = np.abs(err).sum(axis=(1, 2), where=selected)
    if max_shift_error > 1e-9:
        raise ValueError("offset changed centered residuals")
    return dict(
        split="val", units="degrees", model="fm", regime="A",
        window_oracle=_summary("window", users, n * joints, fm=raw, corrected=oracle,
                               perfect_shape_at_original_level=level),
        offset_centered_max_error_deg=max_shift_error,
        mse_hierarchy=_partition(rows, n, mu, ss),
        B={name: {str(k): _b(rows, users, valid, y, fm, k, cross) for k in (1, 2, 4, 8)}
           for name, cross in (("other_session", True), ("same_session_other_recording", False))},
        C={key: _summary("initial" if key == "one" else "other", users, count,
                         fm=ref, corrected=corrected, hold=held)
           for key, (count, ref, corrected, held) in suffix.items()})
