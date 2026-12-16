"""Paired offline pose comparison on the frozen emg2pose development panel."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

# Reuse the same evaluator from the archived 49046 comparison.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pose_dynamics as D
from real_pose_paired import geometry as G

THRESHOLD = 0.2574231028556824
SEED = 20261102
N_BOOT = 2000
BATCH = 64
MODELS = ("fm", "raw", "ema")
FIELDS = ("centered", "vary", "varp", "cov")
GROUPS = ("all", "dynamic")
LABELS = {
    "fm": "WearUsFM 30M",
    "raw": "TEMPONet grezza",
    "ema": "TEMPONet EMA",
}


def select_traces(metadata, dynamic, crop_mask, joint_idx=6):
    """Freeze examples using only the archived metadata, variance and crop mask."""
    if crop_mask.ndim == 3:
        crop_mask = crop_mask[:, :, joint_idx]
    D.require(crop_mask.shape == (len(metadata), 148) and crop_mask.dtype == np.bool_,
              "trace selection needs the boolean 148-patch crop")
    counts = np.sum(crop_mask, axis=1)
    eligible = np.flatnonzero(dynamic & (counts >= 100))
    choices = {}
    for i in eligible:
        row = metadata[i]
        user, stem, start = row["user"], row["stem"], int(row["start"])
        user_key = f"realpose-v1|user|{user}"
        key = f"realpose-v1|window|{user}|{stem}|{start}"
        candidate = dict(row=int(i), user=user, stem=stem, start=start,
                         user_hash_input=user_key, user_sha256=hashlib.sha256(user_key.encode()).hexdigest(),
                         window_hash_input=key, window_sha256=hashlib.sha256(key.encode()).hexdigest(),
                         valid_patches=int(counts[i]))
        ranking = (candidate["window_sha256"], key)
        if user not in choices or ranking < choices[user][0]:
            choices[user] = (ranking, candidate)
    return sorted((entry for _, entry in choices.values()), key=lambda e: (e["user_sha256"], e["user"]))[:3]


def support_mask(mask, shape):
    if mask.ndim == 2:
        mask = mask[:, :, None]
    D.require(mask.dtype == np.bool_, "non-boolean support")
    return np.broadcast_to(mask, shape)


def check_finite(values, mask, rows, model):
    invalid = mask & ~np.isfinite(values)
    if invalid.any():
        i, p, k = (int(x) for x in np.argwhere(invalid)[0])
        key = rows[i]
        raise ValueError(f"{model}: nonfinite on support user={key['user']} stem={key['stem']} "
                         f"start={key['start']} p={p+6} joint={k}; {invalid.sum()} invalid in batch")


def group_counts(users, rows, pose_var, support, n_joints, block_bits=None):
    """Counts before and after the common validity filters, including empty windows."""
    counts = []
    block_counts = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)
    for user in users:
        indices = np.flatnonzero(np.array([row["user"] == user for row in rows]))
        flags = pose_var[indices]
        for group in GROUPS:
            take = indices if group == "all" else indices[np.isfinite(flags) & (flags >= THRESHOLD)]
            mask = support_mask(support[take], (len(take), support.shape[1], n_joints))
            n = mask.sum(axis=1)
            eligible = n >= 2
            row = dict(user=user, group=group, selected_windows=len(take),
                       undefined_pose_var=int(np.isnan(pose_var[take]).sum()),
                       possible_elements=int(mask.size), supported_windows=int((n > 0).any(1).sum()),
                       mae_cells=int((n > 0).sum()), valid_elements=int(n.sum()),
                       centered_windows=int(eligible.any(1).sum()), centered_cells=int(eligible.sum()),
                       centered_elements=int(n[eligible].sum()))
            if block_bits is not None:
                # The historical starts are multiples of 400, giving five potential blocks per patch.
                row["potential_crop_blocks"] = len(take) * support.shape[1] * 5
                row["valid_crop_blocks"] = int(block_counts[block_bits[take]].sum())
            counts.append(row)
    return counts


def accumulate_panel(rows, pose_var, support, target, fm, raw_rad, ema_rad, mu, sd, batch=BATCH):
    """Pool within-window moments using the historical float64 implementation."""
    D.require(target.shape == fm.shape == raw_rad.shape == ema_rad.shape and len(target) == len(rows),
              "prediction/target shapes or row counts differ")
    D.require(mu.shape == sd.shape == (target.shape[2],) and np.isfinite(mu).all()
              and np.isfinite(sd).all() and (sd > 0).all(), "invalid train statistics")
    users = np.array([row["user"] for row in rows])
    mu, sd = mu.astype(np.float64), sd.astype(np.float64)
    acc = {model: {user: D.empty_sums(FIELDS) for user in sorted(set(users.tolist()))} for model in MODELS}
    mae = {model: {group: {user: 0.0 for user in acc[model]} for group in GROUPS} for model in MODELS}
    dynamic = np.isfinite(pose_var) & (pose_var >= THRESHOLD)
    for offset in range(0, len(rows), batch):
        sl = slice(offset, offset + batch)
        y = target[sl].astype(np.float64)
        mask = support_mask(support[sl], y.shape)
        check_finite(y, mask, rows[sl], "target")
        y_rad = mu + sd * y
        selected = dynamic[sl]
        predictions = (fm[sl], raw_rad[sl], ema_rad[sl])
        for model, p in zip(MODELS, predictions):
            check_finite(p, mask, rows[sl], model)
            p_rad = mu + sd * p if model == "fm" else p
            errors = np.where(mask, np.abs(p_rad - y_rad), 0).sum(axis=(1, 2))
            for user in sorted(set(users[sl].tolist())):
                for_user = users[sl] == user
                mae[model]["all"][user] += float(errors[for_user].sum())
                mae[model]["dynamic"][user] += float(errors[for_user & selected].sum())
            if selected.any():
                z = p[selected] if model == "fm" else (p[selected] - mu) / sd
                moments = D.window_joint_moments(z, y[selected], mask[selected])
                D.accumulate(acc[model], moments, users[sl][selected], np.ones(len(z), bool), 2, FIELDS)
    for user, base in acc["fm"].items():
        for model in ("raw", "ema"):
            alt = acc[model][user]
            for field in ("n_windows", "n_window_joints", "n_valid_elements"):
                D.require(alt[field] == base[field], f"{user}/{model}: centered counts differ")
            D.require(alt["sums"]["vary"] == base["sums"]["vary"], f"{user}/{model}: target denominator differs")
    return acc, mae


def interval(sample):
    """The first row is the point estimate, followed by every bootstrap draw."""
    point, draws = sample[0], sample[1:]
    invalid = int((~np.isfinite(draws)).sum())
    evaluable = bool(np.isfinite(point)) and invalid == 0
    return dict(point=float(point) if np.isfinite(point) else None,
                ci95=np.percentile(draws, [2.5, 97.5]).tolist() if evaluable else None,
                invalid_replicates=invalid, evaluable=evaluable)


def verdict(gain):
    ci = gain["ci95"]
    if ci is None:
        return "non_valutabile"
    lo, hi = ci
    value = gain["point"]
    if value >= 2 and lo > 0:
        return "vantaggio_pratico_FM"
    if value <= -2 and hi < 0:
        return "vantaggio_pratico_TEMPONet"
    if abs(value) < 2 and (lo > 0 or hi < 0):
        return "differenza_piccola_direzione_risolta"
    return "inconclusivo"


def safe_ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        result = a / b
    return np.where(b > 0, result, np.nan)


def estimates(acc, errors, counts, seed=SEED, n_boot=N_BOOT):
    """Draw rows once for every level, group and statistic."""
    users = sorted(acc["fm"])
    draws = np.random.default_rng(seed).integers(0, len(users), (n_boot, len(users)), dtype=np.int64)
    index = np.vstack([np.arange(len(users)), draws])
    # Match the historical arrays_hash format, with an explicit dtype and shape.
    digest = hashlib.sha256(json.dumps([draws.dtype.str, draws.shape]).encode())
    digest.update(memoryview(np.ascontiguousarray(draws)).cast("B"))
    count = {(c["group"], c["user"]): c for c in counts}
    samples = {}
    per_user = {u: dict(user=u) for u in users}
    for model in MODELS:
        sums = {}
        for field in FIELDS:
            values = np.array([acc[model][u]["sums"][field] for u in users])
            sums[field] = values[index].sum(axis=1)
        s = dict(E_dyn=safe_ratio(sums["centered"], sums["vary"]),
                 rho=safe_ratio(sums["cov"], np.sqrt(sums["varp"] * sums["vary"])),
                 r=safe_ratio(sums["varp"], sums["vary"]))
        for group in GROUPS:
            n = np.array([count[group, u]["valid_elements"] for u in users])
            abs_rad = np.array([errors[model][group][u] for u in users])
            per_user_mae = np.rad2deg(safe_ratio(abs_rad, n))
            s[f"mae_{group}_deg"] = np.mean(per_user_mae[index], axis=1)
            s[f"pooled_mae_{group}_rad"] = safe_ratio(abs_rad[index].sum(axis=1), n[index].sum(axis=1))
            for i, u in enumerate(users):
                per_user[u][f"{group}_windows"] = count[group, u]["supported_windows"]
                per_user[u][f"{group}_elements"] = int(n[i])
                val = per_user_mae[i]
                per_user[u][f"{model}_{group}_deg"] = float(val) if np.isfinite(val) else None
        samples[model] = s
    contrasts = {}
    for model in ("raw", "ema"):
        fm, temp = samples["fm"], samples[model]
        metrics = {name + "_TEMP_minus_FM": interval(temp[name] - values) for name, values in fm.items()}
        gain = interval(100 * (1 - safe_ratio(fm["E_dyn"], temp["E_dyn"])))
        metrics["G_percent"] = gain
        metrics["reading"] = verdict(gain)
        contrasts[model] = metrics
        for record in per_user.values():
            for group in GROUPS:
                a, b = record[f"{model}_{group}_deg"], record[f"fm_{group}_deg"]
                record[f"delta_{model}_minus_fm_{group}_deg"] = a - b if a is not None and b is not None else None
    return dict(levels={m: {k: interval(v) for k, v in metrics.items()} for m, metrics in samples.items()},
                comparisons=contrasts, per_user=list(per_user.values()),
                bootstrap=dict(users=users, seed=seed, replicates=n_boot, indices_sha256=digest.hexdigest(),
                               hash_format="SHA256(JSON [dtype.str, shape] UTF8 + C contiguous bytes)"))


def diagnoses(result):
    notes = []
    for model in ("raw", "ema"):
        c = result["comparisons"][model]
        g = c["G_percent"]["point"]
        d = c["mae_all_deg_TEMP_minus_FM"]
        rho_ci = c["rho_TEMP_minus_FM"]["ci95"]
        prefix = LABELS[model] + ". "
        favored = "WearUsFM" if g is not None and g > 0 else "TEMPONet"
        if g is not None and g != 0 and d["point"] is not None and g * d["point"] < 0:
            notes.append(prefix + f"Le stime puntuali indicano E_dyn minore e maggiore errore di postura per {favored}.")
        if g is not None and rho_ci and ((g > 0 and rho_ci[0] > 0) or (g < 0 and rho_ci[1] < 0)):
            notes.append(prefix + f"{favored} ha errore centrato minore, correlazione con il movimento minore. "
                         "L’IC95% della differenza appaiata di correlazione sostiene il compromesso.")
        if c["reading"] == "inconclusivo" and d["ci95"] and (d["ci95"][0] > 0 or d["ci95"][1] < 0):
            lower = "WearUsFM" if d["ci95"][0] > 0 else "TEMPONet"
            notes.append(prefix + f"G è inconclusivo. Il MAE favorisce {lower} sull’intero IC95% di Δ°.")
    for model in MODELS:
        e = result["levels"][model]["E_dyn"]["point"]
        if e is not None and e >= 1:
            notes.append(f"{LABELS[model]} ha E_dyn ≥ 1, pari o peggiore del riferimento costante.")
    if result["comparisons"]["raw"]["reading"] != result["comparisons"]["ema"]["reading"]:
        notes.append("La categoria di G cambia con l’EMA. L’esito primario è quello di TEMPONet grezza.")
    return notes


def write_figures(out, result, traces, target, fm, raw_rad, support, mean, sd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#20242a", "#2166ac", "#c84e14")
    if traces:
        fig, axes = plt.subplots(len(traces), 1, figsize=(9, 2.4 * len(traces) + 1),
                                 sharex=True, sharey=True, squeeze=False, layout="constrained")
        k = 6  # frozen INDEX_PIP_FE in the common joint order
        time_s = (50 * np.arange(6, 154) + 25) / 2000
        for trace, ax in zip(traces, axes.flat):
            i = trace["row"]
            mask = support[i] if support.ndim == 2 else support[i, :, k]
            series = (target[i, :, k].astype(np.float64) * sd[k] + mean[k],
                      fm[i, :, k] * sd[k] + mean[k], raw_rad[i, :, k])
            for values, label, c in zip(series, ("Posa reale", LABELS["fm"], LABELS["raw"]), colors):
                ax.plot(time_s, np.where(mask, np.rad2deg(values), np.nan), color=c, lw=1.6, label=label)
            ax.set_title(f"{trace['user']}  ·  {trace['stem']}  ·  s = {trace['start']}", loc="left", fontsize=9)
            ax.set_ylabel("Angolo (°)")
            ax.grid(axis="y", alpha=.2)
        axes[0, 0].legend(loc="best", ncols=3, fontsize=8)
        axes[-1, 0].set_xlabel("Tempo dal primo campione della finestra (s)")
        fig.suptitle("INDEX_PIP_FE nelle finestre dinamiche prespecificate")
        fig.savefig(out / "trace.png", dpi=150)
        plt.close(fig)
    people = result["per_user"]
    fig, ax = plt.subplots(figsize=(7, max(3.5, len(people) * .35 + 1)), layout="constrained")
    for i, u in enumerate(people):
        a, b = u["fm_all_deg"], u["raw_all_deg"]
        ax.plot([a, b], [i, i], lw=1.4, color="#888888")
        ax.scatter([a], [i], color=colors[1], marker="o", zorder=3, label=LABELS["fm"] if i == 0 else None)
        ax.scatter([b], [i], color=colors[2], marker="x", zorder=3, label=LABELS["raw"] if i == 0 else None)
    ax.set_yticks(range(len(people)), [u["user"] for u in people])
    ax.invert_yaxis()
    ax.set_xlabel("Errore assoluto medio (°) su tutte le finestre valide")
    ax.set_title("MAE appaiato per utente")
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="best", fontsize=9)
    fig.savefig(out / "mae_by_user.png", dpi=150)
    plt.close(fig)


def fmt(metric):
    if metric["point"] is None:
        return "non valutabile"
    if metric["ci95"] is None:
        return f"{metric['point']:.4f} [IC non valutabile, {metric['invalid_replicates']} repliche indefinite]"
    lo, hi = metric["ci95"]
    return f"{metric['point']:.4f} [{lo:.4f}, {hi:.4f}]"


def report(out, result, traces):
    raw = result["comparisons"]["raw"]
    sensitivity = result["comparisons"]["ema"]
    levels = result["levels"]
    lines = ["# WearUsFM e TEMPONet sulla posa reale", "",
             "Validazione di sviluppo emg2pose, ricostruzione offline sui medesimi 15 utenti. "
             "WearUsFM 30M teacher a 49.046 passi (seme 0) osserva 4 s bidirezionali. "
             "TEMPONet L1 all’epoca 19 (seme 0) usa i 128 ms che terminano all’ultimo campione di ciascun blocco. "
             "Il crop comune contiene fino a 148 patch da 25 ms per finestra.", "",
             f"**Esito primario** · {raw['reading'].replace('_', ' ')}. "
             f"G = {fmt(raw['G_percent'])}% e Δ° = {fmt(raw['mae_all_deg_TEMP_minus_FM'])}°. "
             "Valori positivi favoriscono WearUsFM per entrambi i contrasti.",
             "", *result["interpretation"], "", "## Livelli e differenze appaiate", "",
             "Intervalli percentili al 95% da 2.000 repliche con rimpiazzo dei medesimi 15 utenti (seme 20261102). "
             "E_dyn, correlazione e rapporto di varianza usano le celle dinamiche con almeno due tempi validi. "
             "Il MAE in gradi pesa i 15 utenti allo stesso modo e comprende le celle con un singolo tempo valido.", "",
             "| Indicatore [IC95%] | WearUsFM | TEMPONet grezza | Grezza − FM | TEMPONet EMA | EMA − FM |",
             "|---|---:|---:|---:|---:|---:|"]
    for key, label in (("E_dyn", "E_dyn"), ("rho", "Correlazione centrata ρ"), ("r", "Rapporto di varianza r"),
                       ("mae_all_deg", "MAE tutte (°)"), ("mae_dynamic_deg", "MAE dinamiche (°)"),
                       ("pooled_mae_all_rad", "MAE pooled, tutte (rad)")):
        row = [label, fmt(levels["fm"][key]), fmt(levels["raw"][key]), fmt(raw[key + "_TEMP_minus_FM"]),
               fmt(levels["ema"][key]), fmt(sensitivity[key + "_TEMP_minus_FM"])]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", f"**Sensibilità EMA** · G = {fmt(sensitivity['G_percent'])}%, "
              f"categoria {sensitivity['reading'].replace('_', ' ')}. "
              "Gli α per giunto sono quelli pubblicati per le finestre ufficiali da 5 s. "
              "Ogni finestra di 4 s riavvia l’EMA prima del crop. Al primo blocco valutato il peso iniziale vale α⁵.",
              "", "Sulle dinamiche vale E_dyn = 1 + r − 2ρ√r. "
              "A correlazione positiva fissata, r = ρ² minimizza E_dyn. La soglia pratica del 2% si applica "
              "alla stima puntuale di G. L’IC descrive la precisione della stima su questo pannello.",
              "", "## Supporto e traiettorie", "",
              "La tabella individuale comprende finestre con almeno un elemento valido, elementi validi, "
              "livelli e differenze appaiate per ciascun utente e gruppo. "
              "La tabella dei conteggi include anche le finestre selezionate senza supporto. "
              "[MAE individuali](per_user.csv) · [Conteggi](counts.csv)", "",
              "![MAE appaiato sui 15 utenti](mae_by_user.png)", ""]
    least = next(u for u in result["per_user"] if u["user"] == "ab228f34a5")
    lines.append(f"L’utente ab228f34a5 contribuisce {least['all_elements']} elementi validi, "
                 f"di cui {least['dynamic_elements']} dinamici, e riceve peso 1/15 nel MAE medio.")
    if traces:
        lines.extend(["", f"Finestre dinamiche eleggibili scelte su {len(traces)} utenti distinti. "
                      "Le curve si interrompono sui tempi mancanti. Identità e hash sono nella selezione congelata.",
                      "", "![Angoli INDEX_PIP_FE sulla stessa scala](trace.png)"])
    else:
        lines.extend(["", "Nessun utente ha una finestra dinamica con almeno 100 patch valide del giunto nel crop."])
    lines += ["", "## Limiti di interpretazione", "",
              "La dose di 49.046 passi è stata selezionata leggendo E_dyn su questo pannello. "
              "Anche gli α dell’EMA sono stati scelti su questi utenti. L’obiettivo quadratico standardizzato "
              "del FM sulle patch da 25 ms e la L1 standardizzata di TEMPONet sui blocchi da 5 ms "
              "assegnano pesi diversi agli errori. "
              "Gli intervalli sono condizionati ai checkpoint e ai 15 utenti di sviluppo, con un seme per sistema.",
              "", "La valutazione TEMPONet firmata usava l’EMA come lettura principale. "
              "Le precedenti medie fra utenti erano circa 14,16° per il FM su questo pannello e 15,39° "
              "per TEMPONet grezza sulle finestre ufficiali. Il valore pooled a 50 Hz era 15,63°. "
              "Qui i due sistemi condividono 18.548 finestre di 4 s su 1.923 registrazioni e target a 25 ms. "
              "La valutazione ufficiale TEMPONet usava 12.468 finestre di 5 s su 1.609 registrazioni e target a 200 Hz.",
              ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(preflight, inference, out):
    manifest_path = preflight / "manifest.json"
    manifest_pin = G.file_pin(manifest_path)
    manifest_sha = manifest_pin["sha256"]
    manifest = read_json(manifest_path)
    receipt_path = inference / "inference.json"
    receipt_pin = G.file_pin(receipt_path)
    receipt = read_json(receipt_path)
    D.require(manifest["schema"] == "real_pose_paired.v1" and manifest["status"] == "passed"
              and manifest["joints"][6] == "INDEX_PIP_FE", "incomplete parity or unexpected joint order")
    D.require(receipt["schema"] == "real_pose_paired.inference.v1" and receipt["stage"] == "infer"
              and receipt["status"] == "passed" and receipt["units"] == "radians"
              and receipt["axes"] == ["cache_window", "patch_6_to_153", "ingest_joint"]
              and receipt["manifest_sha256"] == manifest_sha, "incomplete or incompatible inference receipt")
    input_pins = [manifest_pin, receipt_pin]
    rows = manifest["rows"]
    users = sorted({r["user"] for r in rows})
    D.require(len(rows) == 18548 and len(users) == 15, "expected 18548 windows from 15 development users")
    datasets = {}
    for directory, provenance, keys in [(preflight, manifest, ("target", "fm", "support", "pose_var", "mean", "std", "blocks")),
                                        (inference, receipt, ("raw_rad", "ema_rad"))]:
        for k in keys:
            name = k + ".npy"
            path = directory / name
            input_pins.append(G.file_pin(path, provenance["artifacts"][name]))
            datasets[k] = np.load(path, mmap_mode="r", allow_pickle=False)
    pose_var, support = datasets["pose_var"], datasets["support"]
    shape = (18548, 148, 20)
    D.require(all(datasets[k].shape == shape for k in ("fm", "target", "raw_rad", "ema_rad")), "unexpected panel geometry")
    D.require(all(datasets[k].dtype == np.float64 for k in ("fm", "raw_rad", "ema_rad"))
              and datasets["target"].dtype == np.float32, "unexpected model or target precision")
    D.require(support.shape == shape[:2] and datasets["blocks"].shape == shape[:2] and
              pose_var.shape == shape[:1], "unexpected support or flag geometry")
    trace_path = preflight / "trace_selection.json"
    input_pins.append(G.file_pin(trace_path, manifest["artifacts"][trace_path.name]))
    traces = read_json(trace_path)
    D.require(traces == select_traces(rows, np.isfinite(pose_var) & (pose_var >= THRESHOLD), support),
              "frozen example keys differ")
    counts = group_counts(users, rows, pose_var, support, 20, datasets["blocks"])
    all_counts = [c for c in counts if c["group"] == "all"]
    dyn = [c for c in counts if c["group"] == "dynamic"]
    D.require(sum(c["valid_elements"] for c in all_counts) == 41195100, "all-elements count differs")
    D.require([sum(c[k] for c in dyn) for k in ("selected_windows", "centered_windows", "centered_cells", "centered_elements")]
              == [8329, 8327, 166540, 20119920], "dynamic support differs")
    acc, errors = accumulate_panel(rows, pose_var, support, datasets["target"], datasets["fm"],
                                   datasets["raw_rad"], datasets["ema_rad"], datasets["mean"], datasets["std"])
    result = estimates(acc, errors, counts)
    D.require(abs(result["levels"]["fm"]["E_dyn"]["point"] - 0.7786289843513977) <= 1e-12
              and abs(result["levels"]["fm"]["pooled_mae_all_rad"]["point"] - 0.24289918836129762) <= 1e-7,
              "final FM parity differs")
    result["interpretation"] = diagnoses(result)
    result["manifest_sha256"] = manifest_sha
    result["inference_receipt_sha256"] = receipt_pin["sha256"]
    result["trace_selection"] = traces
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "analysis"
        staging.mkdir()
        dump(staging / "results.json", result)
        dump(staging / "accumulators.json", dict(centered=acc, absolute_error_sums_rad=errors))
        write_csv(staging / "per_user.csv", result["per_user"])
        write_csv(staging / "counts.csv", counts)
        write_figures(staging, result, traces, datasets["target"], datasets["fm"], datasets["raw_rad"], support,
                      datasets["mean"], datasets["std"])
        report(staging, result, traces)
        dump(staging / "analysis.json", dict(manifest_sha256=manifest_sha,
             inference_receipt_sha256=result["inference_receipt_sha256"],
             artifacts={p.name: {"sha256": D.file_sha256(p), "bytes": p.stat().st_size} for p in sorted(staging.iterdir())}))
        for pin in input_pins:
            G.check_pin(pin, content=False)
        os.rename(staging, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preflight", "inference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    analyze(args.preflight, args.inference, args.out)


if __name__ == "__main__":
    main()
