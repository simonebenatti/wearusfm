"""Descriptive P1 on the paired development panel. All angles are in degrees."""
import numpy as np

from scripts.trajectory_pose.panel import CROP


MODELS = ("fm", "raw", "ema", "train_mean", "fm_raw_half")
CONDITIONS = ("User", "User-Stage")
SEED = 20261221
DRAWS = 10_000


def _absolute_sums(panel, mean):
    """Reduce within each window before slicing the panel by user, stage or joint."""
    n, joints = len(panel["rows"]), len(panel["joints"])
    sums = np.empty((n, joints, len(MODELS)), dtype=np.float64)
    for start in range(0, n, 128):
        batch = slice(start, start + 128)
        mask = panel["valid"][batch, CROP, None]
        y, fm, raw, ema = (panel[k][batch, CROP] for k in ("y", "fm", "raw", "ema"))
        for i, pred in enumerate((fm, raw, ema, mean, (fm + raw) * 0.5)):
            err = np.abs(pred - y)
            sums[batch, :, i] = np.sum(err, axis=1, where=mask, dtype=np.float64)
    if not np.isfinite(sums).all():
        raise ValueError("nonfinite target or prediction on valid support")
    return sums


def _estimates(sums, counts):
    """Use one set of participant resamples for all systems and both estimands."""
    n = len(counts)
    result = {m: dict(macro_deg=None, pooled_deg=None, macro_ci95_deg=None,
                      pooled_ci95_deg=None) for m in MODELS}
    if n == 0:
        return result
    means = sums / counts[:, None]
    for i, model in enumerate(MODELS):
        result[model].update(macro_deg=float(means[:, i].mean()),
                             pooled_deg=float(sums[:, i].sum() / counts.sum()))
    if n >= 2:
        idx = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
        macro = means[idx].mean(axis=1)
        pooled = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)[:, None]
        for key, draws in (("macro_ci95_deg", macro), ("pooled_ci95_deg", pooled)):
            bands = np.percentile(draws, (2.5, 97.5), axis=0)
            for i, model in enumerate(MODELS):
                result[model][key] = bands[:, i].tolist()
    return result


def _describe(users, select, patches, sums, n_joints):
    per_user, totals, counts = {}, [], []
    for user in np.unique(users):
        take = select & (users == user)
        valid = int(patches[take].sum())
        elements = valid * n_joints
        errors = sums[take].sum(axis=0)
        if elements:
            totals.append(errors)
            counts.append(elements)
        per_user[str(user)] = dict(
            windows=int(take.sum()), supported_windows=int((patches[take] > 0).sum()),
            valid_patches=valid, elements=elements,
            mae_deg={m: float(errors[i] / elements) if elements else None
                     for i, m in enumerate(MODELS)},
        )
    return dict(
        status="ok" if len(counts) >= 2 else ("single_user" if counts else "no_support"),
        users=len(counts), windows=int(select.sum()),
        supported_windows=int((patches[select] > 0).sum()),
        valid_patches=int(patches[select].sum()), elements=sum(counts),
        per_user=per_user, models=_estimates(np.asarray(totals), np.asarray(counts)),
    )


def analyze(panel, condition, mean_deg):
    """Summarize panel.load output using matched CSV conditions and train means."""
    rows, joints = panel["rows"], panel["joints"]
    n, j = len(rows), len(joints)
    condition = np.asarray(condition)
    mean = np.asarray(mean_deg, dtype=np.float64)
    if condition.shape != (n,) or not np.isin(condition, CONDITIONS).all():
        raise ValueError("condition must be User or User-Stage for every row")
    if not j or len(set(joints)) != j or mean.shape != (j,) or not np.isfinite(mean).all():
        raise ValueError("expected one finite train mean per distinct joint")
    if (panel["valid"].shape != (n, 160) or panel["valid"].dtype != bool or
            any(panel[k].shape != (n, 160, j) for k in ("y", "fm", "raw", "ema"))):
        raise ValueError("invalid paired panel dimensions or mask")
    users = np.array([r["user"] for r in rows])
    stages = np.array([r["stage"] for r in rows])
    patches = panel["valid"][:, CROP].sum(axis=1)
    sums = _absolute_sums(panel, mean)
    all_joints = sums.sum(axis=1)
    full = np.ones(n, dtype=bool)

    def describe(select):
        return _describe(users, select, patches, all_joints, j)

    overall = describe(full)
    split = {c: describe(condition == c) for c in CONDITIONS}
    per_stage = {str(s): describe(stages == s) for s in np.unique(stages)}
    for group in (*split.values(), *per_stage.values()):
        # Conditioning and macro-averaging do not commute. Compute the share
        # relative to the original full macro panel, including zero-share users.
        fractions = [group["per_user"][u]["elements"] / row["elements"]
                     for u, row in overall["per_user"].items() if row["elements"]]
        group["weight_in_full_macro"] = float(np.mean(fractions)) if fractions else None

    return dict(
        descriptive_only=True, split="val", units="degrees", crop=[CROP.start, CROP.stop],
        bootstrap=dict(unit="supported_user", draws=DRAWS, seed=SEED,
                       percentiles=[2.5, 97.5], min_users=2),
        train_median=dict(status="unavailable", reason="absent_from_pinned_train_statistics"),
        all=overall, by_condition=split,
        by_stage=per_stage,
        by_joint={str(name): _describe(users, full, patches, sums[:, i, :], 1)
                  for i, name in enumerate(joints)},
    )
