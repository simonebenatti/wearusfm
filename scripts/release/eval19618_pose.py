"""19,618 only: frozen teacher ridge, independent pose report, joint cross-check.

Reuse the tokenizer reader and its original splits. The historical T100-G
sufficient statistics and inspected targets are in Git. Neither a reference
cache nor a classifier is needed to read the paired pose result.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import tokenizer_pose_readout as Q
from logsquare_pose_readout import required_ridge_seconds


ROOT = Path(__file__).resolve().parents[2]
STEP = 19618
HISTORICAL = "T100-G"
HISTORY = ROOT / "results/infra/tokenizer_evaluation_20261103"
PLAN = HISTORY / "pose_readout_plan_19618.json"
REFERENCE = HISTORY / "cpu_19618/final/report.json"
PINS = {
    "plan": "7a469c694637b870280ce6fcc8f9dcac1181e6b16644bc0042d1f942dc206e49",
    "report": "e1011f7a91645ce07399654950a7230084e8d22dbf248cca277e76e487f2e446",
    "checkpoint": "a31c895061c1f273eaac2d796fc00cf76cffa4318b521a20be4d6ba65b63a056",
    "source": "b315dadfedc09c522deeb56af829d34ebc04f4b4",
    "comparator": "108edc8dd00374eb6d8022d32cc6c5e5c83debc320f33decf72f6e0a3cf4242f",
}
ARMS = ("C0", "CN", "CR")
SCHEMA = "contrastive-rms100-fast125-pose-19618-v1"
RIDGE_WALL = 2700
require = Q.require
sha = Q.D.file_sha256


def _head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _pin(path):
    return {"path": str(path), "sha256": sha(path)}


def history():
    """Only import immutable statistics, never historical predictions or model inputs."""
    require(sha(PLAN) == PINS["plan"] and sha(REFERENCE) == PINS["report"]
            and sha(ROOT / "scripts/contrastive_compare.py") == PINS["comparator"], "changed pose reference")
    plan, old = Q.read_json(PLAN), Q.read_json(REFERENCE)
    Q.validate_plan(plan)
    cell = old["cells"][HISTORICAL]
    require(old["protocol"] == Q.PROTOCOL and old["complete"] is True and old["status"] == "completed"
            and old["step"] == plan["step"] == STEP and old["recipe"] == plan["recipe"]
            and old["runtime"]["code_sha"] == PINS["source"] and old["runtime"]["sources"] == plan["sources"]
            and old["plan_sha256"] == PINS["plan"] and old["input_pins"] == plan["caches"]
            and cell["which"] == "teacher" and cell["checkpoint_step"] == STEP and cell["complete"] is True
            and cell["checkpoint_sha256"] == PINS["checkpoint"]
            and cell["fit"]["selection"]["fold_users"] == plan["fold_users"]
            and cell["fit"]["selection"]["boundary_unresolved"] is False, "wrong T100-G reader or dose")
    reference = {split: old["inspections"][HISTORICAL + "/" + split] for split in ("train", "val")}
    for split, record in reference.items():
        pin = plan["caches"][HISTORICAL][split]
        require(record["checkpoint_sha256"] == pin["checkpoint_sha256"] == PINS["checkpoint"]
                and record["cache_sha256"] == pin["sha256"], "reference cache identity changed")
    require(reference["train"]["users"] == sorted(sum(plan["fold_users"], []))
            and set(reference["train"]["users"]).isdisjoint(reference["val"]["users"])
            and cell["fit"]["fit_support_sha256"] == reference["train"]["targets"]["central_mask"]
            and cell["analysis"]["targets_sha256"] == reference["val"]["targets"], "invalid T100-G split")
    return old, reference


def _numeric(runtime, old):
    expected = old["runtime"]
    # Imports of other readers may also load SciPy's private BLAS. The actual
    # NumPy/Torch pools of the 8-thread historical fit must all be present.
    require(all(runtime[k] == expected[k] for k in ("versions", "threads", "torch_threads", "sources"))
            and all(pool in runtime["threadpools"] for pool in expected["threadpools"])
            and all(pool["num_threads"] == 8 for pool in runtime["threadpools"]),
            "ridge numerical runtime differs from T100-G")


def _inspect(pin, split, code, reference):
    path = Path(pin["path"])
    with np.load(path, allow_pickle=False) as z:
        cfg = json.loads(str(z["config_json"]))
        require(int(z["dim"]) == 384 and bool(z["has_head"]), "wrong encoder cache")
    expected = {"which": "teacher", "split": split, "code_sha": code,
                "pose_stats_sha256": Q.E.STATS_SHA, "checkpoint_pose_stats_sha256": Q.E.STATS_SHA,
                "n_windows": 10, "window_s": 4., "seed": 20261026, "per_side": False}
    require(all(cfg.get(k) == v for k, v in expected.items()), "pose cache selection changed")
    data = Q.read_targets(path)
    require(data["target"].shape[1:] == (160, 20)
            and Q.check_selection(data, Q.SELECTION[split]) == reference["users"]
            and Q.target_signature(data) == reference["targets"], "T100-G targets, users or crop6 mismatch")
    return data


def _inputs(extraction, arm, checkpoint, code, refs):
    from release.eval19618_extract import validate_receipt

    path = Path(extraction) / "receipt.json"
    states = Q.verify_file(path, sha(path))
    outputs = validate_receipt(Path(extraction), arm, "pose", checkpoint, code)
    require(set(outputs) == {"train", "val"}, "incomplete pose split")
    for split, output in outputs.items():
        states.update(Q.verify_file(output["path"], output["sha256"], output["bytes"]))
        _inspect(output, split, code, refs[split])
    return {"receipt": _pin(path), "caches": outputs}, states


def _ridge(train, folds):
    # Same grouped statistics, folds, solver and tie-break as Q.fit_reader.
    # Protocol v2 retains estimates when the last alpha is still at the grid
    # boundary. C.compare then withholds the interpretation for ALL endpoints.
    start = perf_counter()
    parts, dim, joints = Q.grouped_stats(train)
    stat_s = perf_counter() - start
    require([sorted(parts)[::2], sorted(parts)[1::2]] == folds, "training folds changed")
    start = perf_counter()
    selection = Q.E.cross_validate(parts, dim, joints)
    weights, bias = Q.E.prepare_solver(Q.E.merge_stats(list(parts.values()), joints), dim, joints)(selection["alpha"])
    return weights, bias, {"selection": selection, "n_features": dim, "n_users": len(parts),
                           "statistics_seconds": stat_s, "selection_refit_seconds": perf_counter() - start,
                           "fit_support_sha256": Q.arrays_hash(train["central_mask"]),
                           "coefficients_sha256": Q.arrays_hash(weights, bias)}


def _gate(validation_s, timings, elapsed_s, wall_s):
    require(type(wall_s) is int and 0 < wall_s <= RIDGE_WALL and math.isfinite(elapsed_s)
            and elapsed_s >= validation_s, "invalid pose budget")
    seconds = required_ridge_seconds(validation_s, timings["statistics_seconds"], timings["three_eigensystems_seconds"])
    return {"validation_s": validation_s, "train_only": timings, "elapsed_s": elapsed_s,
            "required_remaining_s": seconds, "wall_s": wall_s, "passed": elapsed_s + seconds <= wall_s}


def _verify_cell(cell, arm, checkpoint, old, refs):
    require(arm in ARMS and Q._digest(checkpoint) and checkpoint != PINS["checkpoint"]
            and cell["complete"] is True and cell["arm"] == arm and cell["checkpoint_step"] == STEP
            and cell["which"] == "teacher" and cell["pre_projection"] is True
            and cell["checkpoint_sha256"] == checkpoint, "mixed teacher, arm or checkpoint")
    fit, analysis = cell["fit"], cell["analysis"]
    require(fit["n_features"] == 384 and fit["n_users"] == 40
            and fit["fit_support_sha256"] == refs["train"]["targets"]["central_mask"]
            and analysis["targets_sha256"] == refs["val"]["targets"]
            and analysis["support_sha256"] == refs["val"]["targets"]["central_mask"]
            and analysis["dynamic_threshold"] == Q.THRESHOLD, "pose support differs from history")
    selection = fit["selection"]
    scores = {v["alpha"]: v["mse"] for v in selection["grid"]}
    require(all(math.isfinite(x) and x >= 0 for x in scores.values()), "invalid CV scores")
    replay = Q.E.choose_alpha(lambda a: scores.get(a, float("nan")))
    reference = old["cells"][HISTORICAL]
    require(selection == {**replay, "fold_users": reference["fit"]["selection"]["fold_users"]},
            "different CV grid, folds, boundary or selection")
    require(set(analysis["groups"]) == {"dynamic", "all", "static"}, "pose groups differ")
    for name, group in analysis["groups"].items():
        original = reference["analysis"]["groups"][name]
        rows = group["centered"]["per_user"]
        base = original["centered"]["per_user"]
        require(group["n_selected_windows"] == original["n_selected_windows"] and set(rows) == set(base)
                and set(group["mae_per_user"]) == set(original["mae_per_user"]), "unpaired pose windows/users")
        for user, row in rows.items():
            require(all(row[k] == base[user][k] for k in ("n_windows", "n_window_joints", "n_valid_elements"))
                    and row["sums"]["vary"] == base[user]["sums"]["vary"], "unpaired pose denominator")
        for user, row in group["mae_per_user"].items():
            require(row["n_valid_elements"] == original["mae_per_user"][user]["n_valid_elements"],
                    "unpaired MAE support")


def fit(arm, extraction, checkpoint_sha256, out, *, wall_s):
    """One arm; no validation inputs reach benchmark, CV or parameter fitting."""
    start = perf_counter()
    require(arm in ARMS and Q._digest(checkpoint_sha256) and checkpoint_sha256 != PINS["checkpoint"],
            "invalid pose fit arm or checkpoint")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    old, refs = history()
    code = _head()
    inputs, states = _inputs(extraction, arm, checkpoint_sha256, code, refs)
    validation_s = perf_counter() - start
    runtime = Q.runtime_identity(code)
    _numeric(runtime, old)
    train = Q.read_data(inputs["caches"]["train"])
    timings = Q.benchmark_train(train)
    gate = _gate(validation_s, timings, perf_counter() - start, wall_s)
    _write(out / "timing.json", gate)
    require(gate["passed"], "ridge timing exceeds allocation")
    w, b, fitted = _ridge(train, old["cells"][HISTORICAL]["fit"]["selection"]["fold_users"])
    del train
    val = Q.read_data(inputs["caches"]["val"])
    predicted = Q.predict(val["lat"], val["lengths"], w, b)
    coeff, pred = out / "coefficients.npz", out / "predictions.npy"
    with coeff.open("xb") as stream:
        np.savez_compressed(stream, weights=w, bias=b)
    with pred.open("xb") as stream:
        np.save(stream, predicted, allow_pickle=False)
    cell = {"complete": True, "arm": arm, "which": "teacher", "pre_projection": True,
            "checkpoint_step": STEP, "checkpoint_sha256": checkpoint_sha256,
            "fit": fitted, "analysis": Q.summarize(val, predicted),
            "coefficients": _pin(coeff), "predictions": _pin(pred)}
    _verify_cell(cell, arm, checkpoint_sha256, old, refs)
    require(states == {p: Q.T.file_state(p) for p in states}, "extracted pose input changed during fit")
    _numeric(Q.runtime_identity(code), old)
    _write(out / "report.json", {"schema": SCHEMA, "history": PINS, "inputs": inputs,
                                  "runtime": runtime, "gate": gate, "cell": cell})
    return {"arm": arm, "checkpoint_sha256": checkpoint_sha256, "report": _pin(out / "report.json"),
            "ridge_selection_resolved": not fitted["selection"]["boundary_unresolved"]}


def _load_fit(folder, arm, checkpoint, old, refs, code):
    folder = Path(folder)
    path = folder / "report.json"
    record = Q.read_json(path)
    require(record["schema"] == SCHEMA and record["history"] == PINS and record["runtime"]["code_sha"] == code,
            "foreign pose fit")
    _numeric(record["runtime"], old)
    gate = Q.read_json(folder / "timing.json")
    require(gate == record["gate"] == _gate(gate["validation_s"], gate["train_only"], gate["elapsed_s"], gate["wall_s"])
            and gate["passed"] is True, "invalid ridge timing gate")
    cell = record["cell"]
    _verify_cell(cell, arm, checkpoint, old, refs)
    coeff, pred = folder / "coefficients.npz", folder / "predictions.npy"
    require(cell["coefficients"] == _pin(coeff) and cell["predictions"] == _pin(pred), "ridge files changed")
    with np.load(coeff, allow_pickle=False) as z:
        w, b = z["weights"], z["bias"]
        require(w.shape == (384, 20) and b.shape == (20,) and w.dtype == b.dtype == np.float64
                and Q.arrays_hash(w, b) == cell["fit"]["coefficients_sha256"], "ridge coefficients differ")
    val = record["inputs"]["caches"]["val"]
    states = Q.verify_file(val["path"], val["sha256"], val["bytes"])
    targets = _inspect(val, "val", code, refs["val"])
    yhat = np.load(pred, mmap_mode="r", allow_pickle=False)
    require(yhat.dtype == np.float64 and np.isfinite(yhat).all()
            and Q.summarize(targets, yhat) == cell["analysis"], "replayed pose statistics differ")
    require(states == {p: Q.T.file_state(p) for p in states}, "validation data changed during readout")
    return cell, _pin(path)


def _metrics(cell):
    g = cell["analysis"]["groups"]["dynamic"]
    m = g["centered"]
    return {"E_dyn": m["centered_mse_ratio"], "correlation": m["pooled_centered_correlation"],
            "variance_ratio": m["variance_ratio"], "mae_rad": g["mae_rad"],
            "level_mse": m["means"]["mean_error"], "dynamic_mse": m["means"]["centered"],
            "alpha": cell["fit"]["selection"]["alpha"], "users": m["n_users"],
            "windows": m["n_windows"], "valid_elements": m["n_valid_elements"]}


def _summary(cells, old):
    import contrastive_compare as C

    require((C.N_BOOT, C.SEED, C.FAMILY_SIZE, C.ALPHA, C.ARMS) == (100_000, 20261116, 9, .05, ARMS),
            "different statistical protocol")
    point, draws, pose = C.pose_statistics(cells, STEP, C.N_BOOT, C.SEED)
    def paired(first, second):
        i, j = ARMS.index(first), ARMS.index(second)
        return {"benefit": float(100 * (1 - point[i] / point[j])), "unit": "relative_error_reduction_percent",
                **C.intervals(100 * (1 - draws[:, i] / draws[:, j]))}

    # T100-G is a fourth, descriptive reference. Keep it outside the family.
    historical = old["cells"][HISTORICAL]
    rows = historical["analysis"]["groups"]["dynamic"]["centered"]["per_user"]
    users = pose["users"]
    indices = np.random.default_rng(C.SEED).integers(0, len(users), (C.N_BOOT, len(users)))
    require(C.DA.fingerprint(indices) == pose["draws_sha256"], "unpaired historical bootstrap")
    err, den = (np.array([rows[u]["sums"][key] for u in users]) for key in ("centered", "vary"))
    history_draws = err[indices].sum(1) / den[indices].sum(1)
    require(np.isfinite(history_draws).all() and (history_draws > 0).all(), "invalid historical resample")
    h = {"role": "descriptive_only_different_targets_and_infrastructure",
         "benefit": float(100 * (1 - point[0] / (err.sum() / den.sum()))), "unit": "relative_error_reduction_percent",
         "ci95": np.quantile(100 * (1 - draws[:, 0] / history_draws), [.025, .975]).tolist()}
    resolved = all(cell["fit"]["selection"]["boundary_unresolved"] is False for cell in cells.values())
    return {"schema": SCHEMA, "history": PINS, "checkpoint_step": STEP, "which": "teacher", "pre_projection": True,
            "complete": True, "descriptive_only": True, "decision_valid": False, "ridge_selection_resolved": resolved,
            "reading": "pose_only_pending_joint_report" if resolved else "interpretation_withheld",
            "bootstrap": {"replicates": C.N_BOOT, "seed": C.SEED, "family_size": C.FAMILY_SIZE,
                          "family_alpha": C.ALPHA, "nominal_simultaneous_confidence": C.SIMULTANEOUS_LEVEL,
                          "all_draws_retained": True},
            "pose": pose, "metrics": {arm: _metrics(c) for arm, c in {**cells, HISTORICAL: historical}.items()},
            "contrasts": {a + "_minus_" + b: {"E_dyn": paired(a, b)} for a, b in C.PAIRS},
            "reverse_head_to_head": {"E_dyn": paired("CR", "CN")}, "C0_minus_T100-G": h}


def _markdown(result):
    def fmt(x):
        return "n.d." if x is None else f"{x:.6f}".replace(".", ",")

    def ci(pair):
        return "[" + " … ".join(map(fmt, pair)) + "]"

    lines = ["# Posa a 19.618 · rapporto descrittivo", "",
             "Teacher congelato prima del proiettore. Ridge istantanea sulla media dei 64 latenti. "
             "La selezione di α usa solo i 40 utenti di training. Le misure seguenti riguardano le finestre dinamiche.",
             "", "| Braccio | E_dyn ↓ | Correlazione centrata | Var. predetta / reale | MAE (rad) | MSE livello | MSE dinamica | α |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in (*ARMS, HISTORICAL):
        row = result["metrics"][arm]
        values = [row[k] for k in ("E_dyn", "correlation", "variance_ratio", "mae_rad", "level_mse", "dynamic_mse", "alpha")]
        lines.append("| " + arm + " | " + " | ".join(map(fmt, values)) + " |")
    lines += ["", f"Supporto condiviso di {row['users']} utenti e {row['windows']} finestre. "
              "E_dyn divide la somma degli errori quadratici centrati per la somma della variabilità dei bersagli. "
              "MSE di livello e dinamica sono sulle variabili standardizzate.",
              "", "## Riduzione relativa di E_dyn (%)", "",
              "Un valore positivo favorisce il primo braccio. Per ogni replica si usa il denominatore del secondo braccio.",
              "", "| Coppia | Stima (%) | IC 95% | IC simultaneo nominale 99,444% |", "|---|---:|---:|---:|"]
    pairs = {k: v["E_dyn"] for k, v in result["contrasts"].items()}
    pairs["C0_minus_T100-G"] = result["C0_minus_T100-G"]
    for name, row in pairs.items():
        simultaneous = ci(row["ci_simultaneous"]) if "ci_simultaneous" in row else "—"
        lines.append(f"| {name.replace('_minus_', ' − ')} | {fmt(row['benefit'])} | {ci(row['ci95'])} | {simultaneous} |")
    lines += ["", "Bootstrap appaiato per utente, 100.000 repliche, seme 20261116. "
              "I tre contrasti prespecificati conservano la famiglia di nove confronti. "
              "C0 contro T100-G storico è descrittivo. Con RMS e spettro rapido cambiati insieme all’infrastruttura, "
              "la differenza non identifica l’effetto di un singolo fattore.",
              "", "Un seme di training per braccio e dati di sviluppo già osservati. "
              "Gli intervalli riguardano gli utenti a checkpoint fissi. La posa è già supervisionata nel training. "
              "Ogni decisione attende il rapporto congiunto con P1 ed EPN612."]
    if not result["ridge_selection_resolved"]:
        lines += ["", "**Interpretazione sospesa.** Selezione ridge ancora al bordo per " +
                  ", ".join(a for a in ARMS if result["cells"][a]["fit"]["selection"]["boundary_unresolved"]) + "."]
    return "\n".join(lines) + "\n"


def _grid(checkpoints):
    require(set(checkpoints) == set(ARMS) and all(Q._digest(v) and v != PINS["checkpoint"] for v in checkpoints.values())
            and len(set(checkpoints.values())) == 3, "three distinct 19,618 checkpoints required")


def report(fits, checkpoints, out):
    """Produce the independent, descriptive report without reading any classifier."""
    _grid(checkpoints)
    require(set(fits) == set(ARMS), "incomplete ridge grid")
    old, refs = history()
    code = _head()
    cells, pins = {}, {}
    for arm in ARMS:
        cells[arm], pins[arm] = _load_fit(fits[arm], arm, checkpoints[arm], old, refs, code)
    result = {**_summary(cells, old), "cells": cells, "fit_reports": pins, "code_sha": code}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.md").write_text(_markdown(result), encoding="utf-8")
    _write(out / "report.json", result)
    return {"report": _pin(out / "report.json"), "markdown": _pin(out / "report.md"), "reading": result["reading"]}


def verify_report(path, checkpoints):
    """Replay the bootstrap and all reported estimates from pinned sufficient statistics."""
    path = Path(path)
    result = Q.read_json(path / "report.json" if path.is_dir() else path)
    _grid(checkpoints)
    old, refs = history()
    require(result["code_sha"] == _head(), "pose report belongs to a different deployment")
    for arm in ARMS:
        _verify_cell(result["cells"][arm], arm, checkpoints[arm], old, refs)
    expected = _summary(result["cells"], old)
    require(all(result[k] == v for k, v in expected.items()), "pose statistics or bootstrap changed")
    return result


def check_joint(standalone, joint):
    """Only the joint reader may produce decision flags."""
    require(joint["checkpoint_step"] == STEP and joint["which"] == "teacher"
            and joint["pose"] == standalone["pose"]
            and joint["ridge_selection_resolved"] == standalone["ridge_selection_resolved"]
            and all(joint["bootstrap"][k] == v for k, v in standalone["bootstrap"].items()),
            "joint pose bootstrap, checkpoint or selection differs")
    for key in ("contrasts", "reverse_head_to_head"):
        pairs = standalone[key] if key == "contrasts" else {"direct": standalone[key]}
        for name, item in pairs.items():
            other = joint[key][name] if key == "contrasts" else joint[key]
            require(all(other["E_dyn"][k] == v for k, v in item["E_dyn"].items()),
                    "joint and standalone E_dyn differ")
