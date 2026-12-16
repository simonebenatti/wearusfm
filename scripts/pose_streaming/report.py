"""Deadline accounting and paired trajectory measures. All times are milliseconds."""
import numpy as np

from trajectory_pose.events import detect


CENTERS = (np.arange(6, 154) + .5) * 25


def delivery_ms(service):
    free = 0.
    done = []
    for j, elapsed in enumerate(service):
        free = max(free, (j+1)*25.) + elapsed
        done.append(free)
    return np.array(done)


def at_deadline(outputs, done, delay, offset):
    patch = np.arange(6, 154)
    j = patch + offset
    latest = np.minimum(j, np.searchsorted(done, CENTERS+delay, side="right")-1)
    held = np.full((len(j), outputs.shape[-1]), np.nan)
    usable = latest >= offset
    held[usable] = outputs[latest[usable]]
    age = np.where(usable, 25.*(j-latest), np.nan)
    return held, age, done[j]-CENTERS


def finite_mean(values):
    x = np.asarray(values, dtype=float)
    valid = np.isfinite(x)
    return float(x[valid].mean()) if valid.any() else None


def scores(y, p, mask, dynamic):
    valid = mask & np.isfinite(p).all(axis=2)
    e = np.where(valid[:, :, None], p-y, 0)
    count = valid.sum()
    report = {"coverage": float(count/mask.sum()) if mask.any() else None,
              "mae_deg": float(np.abs(e).sum()/(count*y.shape[2])) if count else None}
    energy, n_dynamic, amp_y, amp_p, quiet_sq, n_quiet = 0., 0, 0., 0., 0., 0
    for i, ok in enumerate(valid):
        if dynamic[i] and ok.sum() >= 2:
            err = e[i, ok]
            energy += np.square(err-err.mean(axis=0)).sum()
            n_dynamic += err.size
        for width in (36, 10):
            for a in range(0, len(ok)-width+1, width):
                seg = slice(a, a+width)
                if not ok[seg].all():
                    continue
                truth = np.ptp(y[i, seg], axis=0)
                if width == 36:
                    moving = truth >= 10.
                    amp_y += truth[moving].sum()
                    amp_p += np.ptp(p[i, seg], axis=0)[moving].sum()
                else:
                    still = truth <= 2.
                    quiet_sq += p[i, seg].var(axis=0)[still].sum()
                    n_quiet += still.sum()
    report.update(centered_dynamic_rmse_deg=float(np.sqrt(energy/n_dynamic)) if n_dynamic else None,
                  excursion_ratio=float(amp_p/amp_y) if amp_y else None,
                  quiet_rms_deg=float(np.sqrt(quiet_sq/n_quiet)) if n_quiet else None)
    r2 = []
    if count > 1:
        target = y[valid]
        den = np.square(target-target.mean(axis=0)).sum(axis=0)
        variable = den > np.finfo(float).eps * count
        r2 = 1 - np.square(e[valid]).sum(axis=0)[variable]/den[variable]
    return dict(report, r2_mean_joints=finite_mean(r2), r2_defined_joints=len(r2))


def alarms(x):
    found = []
    j = 6
    while j < len(x):
        d1, d2 = x[j-1]-x[j-2], x[j]-x[j-1]
        if np.ptp(x[j-6:j-1]) <= 2 and d1*d2 > 0 and abs(d1+d2) >= 2.5:
            found.append((j, int(np.sign(d2))))
            j += 10
        else:
            j += 1
    return found


def onset_counts(y, output, mask, delivered, delay):
    totals = dict(reference=0, matched=0, alerts=0, early_unmatched=0)
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    for a, b in edges:
        if b-a < 11:
            continue
        for k in range(y.shape[1]):
            times, signs = detect(y[:, k], int(a), int(b), 2.5)
            remaining = list(zip(times.tolist(), signs.tolist()))
            totals["reference"] += len(remaining)
            for local, sign in alarms(output[a:b, k]):
                t = delivered[a+local]
                totals["alerts"] += 1
                for idx, (ref, direction) in enumerate(remaining):
                    if sign == direction and 0 <= t-CENTERS[ref] <= delay:
                        totals["matched"] += 1
                        remaining.pop(idx)
                        break
                else:
                    totals["early_unmatched"] += int(any(s == sign and 0 < CENTERS[r]-t <= delay for r,s in remaining))
    return totals


def summarize(windows, y, offline, mask, seq, service):
    users = np.array([w["user"] for w in windows])
    dynamic = np.array([w["dynamic"] for w in windows])
    all_users = np.unique(users)
    done = np.array([delivery_ms(row) for row in service])
    report = {"n_windows":len(windows), "n_users":len(all_users), "dynamic_windows":int(dynamic.sum()),
              "service_ms_p50_p95_max":np.quantile(service, [.5, .95, 1]).tolist(), "systems":{}}
    for name in ("offline", "50", "100"):
        estimates = offline
        exact = None
        info = {}
        if name != "offline":
            delay = int(name)
            arm = int(delay == 100)
            offset = 2*arm
            results = [at_deadline(p[:, arm], d, delay, offset) for p,d in zip(seq,done)]
            estimates, ages, lags = map(np.stack, zip(*results))
            counts = dict(reference=0, matched=0, alerts=0, early_unmatched=0)
            j = np.arange(6, 154) + offset
            exact = seq[:,j,arm]
            for i in range(len(y)):
                one = onset_counts(y[i], seq[i,j,arm], mask[i], done[i,j], delay)
                for key in counts:
                    counts[key] += one[key]
            counts["missed"] = counts["reference"]-counts["matched"]
            counts["unmatched_alerts"] = counts["alerts"]-counts["matched"]
            info.update(exact_on_time_fraction=float(np.mean(lags <= delay)),
                        exact_latency_ms_p50_p95_max=np.quantile(lags, [.5,.95,1]).tolist(),
                        held_age_ms_mean=finite_mean(ages), onsets=counts)
        per_user = {str(u): scores(y[users==u], estimates[users==u], mask[users==u], dynamic[users==u])
                    for u in all_users}
        if exact is not None:
            info["exact_timestamp_regardless_of_deadline"] = {
                str(u): scores(y[users==u], exact[users==u], mask[users==u], dynamic[users==u])
                for u in all_users}
        macro = {key:finite_mean([v[key] for v in per_user.values()]) for key in
                 ("coverage","mae_deg","centered_dynamic_rmse_deg","excursion_ratio","quiet_rms_deg","r2_mean_joints")}
        report["systems"][name] = dict(info, macro_users=macro, per_user=per_user)
    differences = []
    for u in all_users:
        e50 = report["systems"]["50"]["per_user"][str(u)]["mae_deg"]
        e100 = report["systems"]["100"]["per_user"][str(u)]["mae_deg"]
        if e50 is not None and e100 is not None:
            differences.append(e100-e50)
    if differences:
        draws = np.random.default_rng(20261216).choice(differences, (2000, len(differences)), replace=True)
        report["paired_100_minus_50_mae_deg"] = dict(mean=float(np.mean(differences)), n_users=len(differences),
                ci95_users=np.quantile(draws.mean(1), [.025,.975]).tolist())
    return report
