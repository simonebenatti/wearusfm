"""Paired participant bootstrap from additive joint, block and event statistics."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def bootstrap(n):
    draws = np.random.default_rng(20261102).integers(n, size=(2000, n))
    digest = hashlib.sha256(json.dumps([draws.dtype.str, draws.shape]).encode() + draws.tobytes()).hexdigest()
    weights = np.vstack([np.ones(n), *(np.bincount(r, minlength=n) for r in draws)])
    return weights, digest


def interval(z):
    invalid = int((~np.isfinite(z[1:])).sum())
    bounds = [None, None] if invalid else np.percentile(z[1:], [2.5, 97.5]).tolist()
    return [float(z[0]) if np.isfinite(z[0]) else None, *bounds, invalid]


def metrics(section, s):
    def ratio(a, b, scale=1.):
        x = s[a] if isinstance(a, str) else a
        return np.divide(x * scale, s[b], where=s[b] > 0, out=np.full_like(x, np.nan, dtype=float))
    if section == "events":
        return dict(recall=ratio("matched", "true", 100), missed=ratio(s["true"]-s["matched"], "true", 100),
                    false_pct=ratio("false", "pred", 100),
                    **{k:ratio(k, "matched", 100 if k in ("early", "on_time", "late") else 1)
                       for k in ("early", "on_time", "late", "lag_ms", "abs_lag_ms")})
    if section == "entry":
        return {k:ratio(k+"_active", k+"_observable", 100) for k in ("at_start", "after_gap")}
    if section == "peaks":
        result = {k:ratio(k, "n") for k in ("bias_max", "bias_min", "bias_mean", "range_y",
                                            "range_sync", "range_free", "abs_range_error")}
        result.update(sync_pct=ratio("range_sync", "range_y", 100), free_pct=ratio("range_free", "range_y", 100))
        if "max_eligible" in s:
            for sign in ("max_", "min_"):
                result[sign+"coverage"] = ratio(sign+"detected", sign+"eligible", 100)
                for k in ("lag_ms", "abs_lag_ms"):
                    result[sign+k] = ratio(sign+k, sign+"detected")
        return result
    if section == "bands":
        return dict(mae=ratio("abs", "n"))
    if section == "pairs":
        return dict(edge=ratio("edge_abs", "n"), central=ratio("interior_abs", "n"),
                    delta=ratio(s["edge_abs"]-s["interior_abs"], "n"))
    if section == "blocks":
        return dict(abs_bias=ratio("abs_bias", "n"), **{
            k[:-3] + "_rms":np.sqrt(ratio(k, "n", 1/(9 if k=="err_diff_ss" else 10)))
            for k in ("y_ss", "p_ss", "err_ss", "err_diff_ss")})
    raise ValueError(section)


def grouped(ev, peak, context):
    for variant, zones in ev.items():
        for zone, data in zones.items():
            if zone == "entry":
                yield ("entry", variant, zone, "y"), data
            else:
                for m, s in data.items():
                    yield ("events", variant, zone, m), s
    for g, models in peak.items():
        for m, s in models.items():
            yield ("peaks", "fixed", g, m), s
    for section, groups in context.items():
        for g, data in groups.items():
            for m, s in data.items():
                if isinstance(s, dict):
                    yield (section, "fixed", g, m), s


def breakdown(out, users, ev, pk):
    """Compact table. Unlike the bootstrap table, each subject row is a point estimate."""
    joints = json.loads((out / "audit.json").read_text())["joints"]
    def totals(data, ids, *keys):
        items = []
        for u in ids:
            row = data[u]
            for key in keys:
                row = row[key]
            items.append(row)
        return {key:np.array([sum(v[key] for v in items)], dtype=float) for key in items[0]}
    with (out / "breakdown.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["unit","id","model","true","matched","pred","false","recall_pct","false_pct",
                         "lag_ms","abs_lag_ms","blocks","range_y","range_sync","range_free","sync_pct",
                         "free_pct","bias_max","bias_min"])
        for unit, names in (("subject", users), ("joint", joints)):
            for label in names:
                ids = [label] if unit=="subject" else users
                for m in ("fm", "raw", "ema"):
                    a = totals(ev, ids, "main", "core" if unit=="subject" else label, m)
                    b = totals(pk, ids, "main" if unit=="subject" else label, m)
                    e, p = metrics("events", a), metrics("peaks", b)
                    def values(d, names):
                        return [d[k][0] if np.isfinite(d[k][0]) else None for k in names.split()]
                    writer.writerow([unit, label, m, *values(a, "true matched pred false"),
                                     *values(e, "recall false_pct lag_ms abs_lag_ms"), int(b["n"][0]),
                                     *values(p, "range_y range_sync range_free sync_pct free_pct bias_max bias_min")])


def main(out):
    ev, pk, ct = [json.loads((out / (name+".json")).read_text()) for name in ("events", "peaks", "context")]
    users = sorted(ev)
    assert len(users)==15 and users == sorted(pk) == sorted(ct)
    breakdown(out, users, ev, pk)
    weights, digest = bootstrap(len(users))
    assert digest == "e22f0e59a61db86368251496547f7c4708f3be55545773a3156fe5980f68021e"
    seq = [dict(grouped(ev[u], pk[u], ct[u])) for u in users]
    assert all(v.keys() == seq[0].keys() for v in seq)
    header = ["section", "setting", "group", "model", "metric", "value", "low95", "high95", "undefined_draws"]
    reference = {}
    def order(k):
        return k[:3] + (k[3] != "fm", k[3])
    with (out / "estimates.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(header)
        for key in sorted(seq[0], key=order):
            sums = {field:weights @ np.array([v[key][field] for v in seq]) for field in seq[0][key]}
            for metric, x in sums.items():
                if metric in {"true","matched","false","pred","n","at_start_active","at_start_observable",
                              "after_gap_active","after_gap_observable","short_runs","max_eligible","min_eligible",
                              "max_detected","min_detected"}:
                    writer.writerow([*key, "n_"+metric if metric!="n" else "n", int(x[0]), "", "", "NA"])
            values = metrics(key[0], sums)
            if key[3] == "fm":
                reference[key[:3]] = values
            for metric, v in values.items():
                writer.writerow([*key, metric, *interval(v)])
                if key[3] in ("raw", "ema"):
                    writer.writerow([*key, "minus_fm_"+metric, *interval(v-reference[key[:3]][metric])])
    print("Paired bootstrap:", len(users), digest)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
