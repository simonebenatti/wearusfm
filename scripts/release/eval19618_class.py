"""Converged pool768 probes and paired RMS100/fast125 readout, only at 19,618.

All inputs to the frozen comparator are saved together. The descriptive
T100-G contrast reuses its archived fold support and paired sufficient counts.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import tokenizer_probe as T
import logsquare_probe as legacy
import contrastive_compare as C

require = T.require
SHARDS = legacy.SHARDS
FIELDS = ("row", "y", "pred", "s", "fold")
SUPPORT = ("row", "y", "s", "fold")
HISTORY = ROOT / "results/infra/tokenizer_evaluation_20261103"
HISTORICAL = HISTORY / "probe_cpu_19618"
PLAN_SHA = "dac83e0d3206da9f0c9c9cd3290cc1e7430fa40d496ba73bb01915cc0b573010"
COUNTS_SHA = "20e899455889b37fe12747acbbba688f204bdcb29bf480a270f8fc748a1128e4"
RESOURCE_SHA = "2b92e1fdbadd6ba2a86e32f0fbaccb295f1b3bf83fce7f02f4b9251f72da18fc"
NUMERIC_SHA = "07b776bafeacb0facc809e24f27f5fc34979bf7dd09e1ee0aa132cd22d945908"
SCIENCE_SHA = "b03c0bc679f7247d703635d7065c9fc7bda4a292f2c8c106e29004e0527e021a"
PROTOCOL = "contrastive-19618-pool768-v1"


def _pinned(path, sha):
    require(T.sha(path) == sha, f"changed reference: {path}")
    return json.loads(path.read_bytes())


def historical():
    """Only channel_readout changed, in an unused probe path. Check its recipe and new bytes explicitly."""
    plan = _pinned(HISTORY / "probe_plan_19618.json", PLAN_SHA)
    sources = {**plan["sources"], "scripts/channel_readout.py":
               "9d46e1a17c4eb682b788ec7ca52b694ffdbb0693abe6facf4c56056b9538c39b"}
    T.validate_plan({**plan, "sources": sources})
    require(T.sha(legacy.__file__) == "75243209d584f5c26e65b0d8950e6ae97ea4e6fb46a906f379440271eaef7f67"
            and T.sha(C.__file__) == "108edc8dd00374eb6d8022d32cc6c5e5c83debc320f33decf72f6e0a3cf4242f"
            and T.TASKS == C.TASKS and T.C_GRID == C.C_GRID and T.WEIGHTS == C.WEIGHTS,
            "changed statistical or numerical reader")
    evidence = _pinned(HISTORICAL / "resources_fit_aggregate.json", RESOURCE_SHA)
    for shard in SHARDS:
        rows = [r for r in evidence["jobs"] if r["stage"] == "fit-shard" and
                r["logical_id"].endswith("-" + shard + "-20261104")]
        cap = 1800 if shard in ("db3", "db6") else 3600
        require(len(rows) == 3 and all(r["state"] == "COMPLETED" and r["exit_code"] == "0:0"
                and r["cpus"] == 8 and 0 < r["elapsed_seconds"] <= cap
                and 0 < r["batch_max_rss_KiB"] <= 30*1024**2 for r in rows), "invalid historical fit gate")
    history = _pinned(HISTORICAL / "final/comparison.json", COUNTS_SHA)
    require(history["step"] == 19618 and history["complete"] is True and history["recipe"] == T.recipe()
            and history["plan_sha256"] == PLAN_SHA and history["plan_content_sha256"] == T.jhash(plan),
            "historical comparison provenance mismatch")
    datasets = {}
    for task, members in C.TASKS.items():
        path = HISTORICAL / "completed_aggregates/T100-G" / f"{task}.json"
        pin, = [r for r in history["reports"] if r["path"].endswith(f"/T100-G/{task}.json")]
        report = _pinned(path, pin["sha256"])
        audit = path.with_suffix(".audit.jsonl")
        require(T.sha(audit) == report["audit_sha256"], "changed historical solver audit")
        records = [json.loads(r) for r in audit.read_text().splitlines()]
        require(report["complete"] is True and report["arm"] == "T100-G" and report["task"] == task
                and report["step"] == 19618 and set(report["datasets"]) == set(members)
                and report["recipe"] == T.recipe() and report["plan_sha256"] == PLAN_SHA
                and report["numeric_sha256"] == T.jhash(report["numeric_context"]) == NUMERIC_SHA
                and T.audit_summary(records) == report["audit_summary"] == history["fit_audit"]["T100-G/"+task]
                and len(records) == 28*len(members) and report["audit_summary"]["converged_by_criterion"] is True,
                "historical fit context or convergence differs")
        datasets.update(report["datasets"])
    return plan, datasets, history


def caches_for(arm, p1_dir, p2_dir, checkpoint_sha256):
    from release.eval19618_extract import validate_receipt

    require(arm in C.ARMS and T.digest(checkpoint_sha256), "invalid arm or checkpoint")
    pins = {}
    for task, folder in (("p1", p1_dir), ("p2", p2_dir)):
        if folder is None:
            continue
        path = Path(folder) / "receipt.json"
        receipt = json.loads(path.read_bytes())
        code = receipt["code_sha"]
        outputs = validate_receipt(Path(folder), arm, task, checkpoint_sha256, code)
        require(receipt["plan_sha256"] == SCIENCE_SHA and receipt["pre_projection"] is True
                and set(outputs) == set(C.TASKS[task]), "wrong extraction recipe or coverage")
        for ds, row in outputs.items():
            meta = _pinned(Path(row["provenance_path"]), row["provenance_sha256"])
            pins[ds] = {**row, "checkpoint_sha256": checkpoint_sha256,
                        "receipt_path": str(path), "receipt_sha256": T.sha(path),
                        "extraction_code_sha": code, "extraction_plan_sha256": SCIENCE_SHA,
                        **{k: meta[k] for k in ("input_sha256", "splits_sha256", "extraction_recipe")}}
    require(bool(pins), "missing classification caches")
    return pins


def _plan(arm, task, caches, deployment_sha, historical_plan):
    require(arm in C.ARMS and task in C.TASKS and T.digest(deployment_sha, 40), "invalid arm/task or code")
    members = C.TASKS[task]
    require(set(members) <= set(caches) <= set(C.DATASETS), "incomplete task or unexpected dataset")
    checkpoints = set()
    for ds in members:
        pin = caches[ds]
        require(pin["extraction_code_sha"] == deployment_sha and pin["extraction_plan_sha256"] == SCIENCE_SHA
                and T.digest(pin["checkpoint_sha256"]) and all(pin[key] == historical_plan["datasets"][ds][key]
                    for key in ("input_sha256", "splits_sha256", "extraction_recipe")), "cache provenance differs")
        checkpoints.add(pin["checkpoint_sha256"])
    require(len(checkpoints) == 1 and not checkpoints.intersection(
        old[ds]["checkpoint_sha256"] for old in historical_plan["caches"].values() for ds in members),
        "mixed or reused historical checkpoint")
    return {"protocol": PROTOCOL, "arm": arm, "task": task, "step": 19618, "which": "teacher",
            "pre_projection": True, "code_sha": deployment_sha, "reference_plan": PLAN_SHA,
            "science_sha256": SCIENCE_SHA, "expected_numeric_sha256": NUMERIC_SHA,
            "recipe": {k: v for k, v in T.recipe().items() if k != "bootstrap"},
            "datasets": {ds: historical_plan["datasets"][ds] for ds in members},
            "caches": {arm: {ds: caches[ds] for ds in members}}}


def _support(y, subjects, roles, reference):
    """Use exactly the historical train-class filter, subject split and held row order."""
    rows, folds = [], []
    for f, role in enumerate(roles):
        mt, mv, mh = (np.isin(subjects, role[k]) for k in ("train", "val", "held"))
        kv, kh = T.P1.keep_train_classes(y[mt], y[mv], y[mh])
        fr = reference["folds"][f]
        require(fr["fold"] == f and T.jhash(role) == fr["roles_sha256"]
                and (int(mt.sum()), int(kv.sum()), int(kh.sum())) == (fr["n_train"], fr["n_val"], fr["n_held"]),
                "fold allocation or historical timing proxy differs")
        rows.append(np.flatnonzero(mh)[kh])
        folds.append(np.full(len(rows[-1]), f, dtype=np.int64))
    row = np.concatenate(rows)
    require(T.DA.fingerprint(row, y[row], subjects[row], np.concatenate(folds)) == reference["identity_sha256"],
            "OOF target, fold or sample order differs from T100-G")


def _audit_rows(records):
    for r in records:
        iterations = r["n_iter_all"]
        warnings = sum(w["category"] == "ConvergenceWarning" for w in r["warnings"])
        require(iterations and all(type(n) is int and 0 < n <= T.MAX_ITER for n in iterations)
                and max(iterations) == r["n_iter"] and r["reached_limit"] is (max(iterations) == T.MAX_ITER)
                and r["convergence_warnings"] == warnings and r["scale"] is True
                and r["anomalous_stop"] is bool(warnings and not r["reached_limit"])
                and r["converged_by_criterion"] is (not warnings and not r["reached_limit"])
                and r["exception"] is None, "invalid solver evidence")


def _fit(arm, shard, caches, out, deployment_sha):
    old, targets, _ = historical()
    task, datasets, folds = SHARDS[shard]
    plan = _plan(arm, task, caches, deployment_sha, old)
    numeric = T.numeric_context()
    require(T.jhash(numeric) == NUMERIC_SHA, "different fit runtime from T100-G")
    out = Path(out)
    T.fresh(out)
    out.mkdir(parents=True)
    records, arrays, reports = T.AuditLog(out / "audit_progress.jsonl"), {}, {}
    try:
        for ds in datasets:
            x, y, subjects = T.load_cache(plan, arm, ds)
            roles = T.CP.fold_roles(plan["datasets"][ds]["subjects"])
            _support(y, subjects, roles, targets[ds])
            identity = {"arm": arm, "task": task, "dataset": ds, "checkpoint_sha256": caches[ds]["checkpoint_sha256"],
                        "cache_sha256": caches[ds]["sha256"], "code_sha": deployment_sha, "plan_sha256": T.jhash(plan)}
            fitted = [T.fit_fold(x, y, subjects, roles, f, records, identity) for f in folds]
            reports[ds] = {"folds": [r["report"] for r in fitted]}
            arrays.update({ds+"_"+k: np.concatenate([r[k] for r in fitted]) for k in FIELDS})
            del x
            T.load_cache(plan, arm, ds, features=False)
        require(T.numeric_context() == numeric and len(records) == len(folds)*len(datasets)*7,
                "fit count or runtime changed")
        _audit_rows(records)
        np.savez(out / "shard.oof.npz", **arrays)
        with (out / "audit.jsonl").open("x") as stream:
            for record in records:
                stream.write(json.dumps(record, allow_nan=False)+"\n")
        report = {"complete": True, "shard": shard, "datasets": reports, "plan": plan, "plan_sha256": T.jhash(plan),
                  "numeric_context": numeric, "audit_summary": T.audit_summary(records),
                  "audit_sha256": T.sha(out / "audit.jsonl"), "oof_sha256": T.sha(out / "shard.oof.npz")}
        T.write_json(out / "shard.json", report)
    except BaseException as exc:
        T.write_json(out / "failed.json", {"complete": False, "error": f"{type(exc).__name__}: {exc}"})
        raise


def run_shard(arm, shard, caches, out, deployment_sha):
    # Use the same import and BLAS/OpenMP context as the historical probes.
    # In particular, do not inherit torch's extra OpenMP library from the controller.
    request = dict(arm=arm, shard=shard, caches=caches, out=str(out), deployment_sha=deployment_sha)
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve())], check=True,
                   text=True, input=json.dumps(request, allow_nan=False))
    return json.loads((Path(out) / "shard.json").read_bytes())


def _read_shard(path, shard, plan):
    path = Path(path)
    audit, oof = path.parent / "audit.jsonl", path.parent / "shard.oof.npz"
    report = json.loads(path.read_bytes())
    task, datasets, folds = SHARDS[shard]
    require(path.name == "shard.json" and not (path.parent / "failed.json").exists()
            and report["complete"] is True and report["shard"] == shard and set(report["datasets"]) == set(datasets)
            and T.jhash(report["plan"]) == report["plan_sha256"] == T.jhash(plan)
            and T.jhash(report["numeric_context"]) == NUMERIC_SHA
            and T.sha(audit) == report["audit_sha256"] and T.sha(oof) == report["oof_sha256"],
            "shard inputs, identity or output hash mismatch")
    records = [json.loads(line) for line in audit.read_text().splitlines()]
    _audit_rows(records)
    require(len(records) == len(folds)*len(datasets)*7 and T.audit_summary(records) == report["audit_summary"]
            and all(r["dataset"] in datasets and r["fold"] in folds and r["task"] == task for r in records),
            "shard audit coverage or summary mismatch")
    with np.load(oof, allow_pickle=False) as z:
        require(set(z.files) == {ds+"_"+k for ds in datasets for k in FIELDS}, "wrong OOF grid")
        values = {k: z[k] for k in z.files}
    for ds in datasets:
        require([r["fold"] for r in report["datasets"][ds]["folds"]] == folds
                and set(values[ds+"_fold"]) == set(folds), "wrong OOF fold assignment")
    return report["datasets"], records, values


def _aggregate(arm, task, shards, caches, code, old, targets):
    plan = _plan(arm, task, caches, code, old)
    loaded = [_read_shard(shards[k], k, plan) for k, (t, _, _) in SHARDS.items() if task == t]
    records = [r for _, rows, _ in loaded for r in rows]
    arrays, reports = {}, {}
    for ds in C.TASKS[task]:
        chunks = [(stats[ds]["folds"], oof) for stats, _, oof in loaded if ds in stats]
        a = {k: np.concatenate([v[ds+"_"+k] for _, v in chunks]) for k in FIELDS}
        C.validate_oof(a)
        roles = T.CP.fold_roles(plan["datasets"][ds]["subjects"])
        _, y, subjects = T.load_cache(plan, arm, ds, features=False)
        _support(y, subjects, roles, targets[ds])
        fingerprint = T.DA.fingerprint(*(a[k] for k in SUPPORT))
        require(fingerprint == targets[ds]["identity_sha256"], "OOF rows, labels, subjects or folds changed")
        folds = [fr for rows, _ in chunks for fr in rows]
        for fr in folds:
            hist = targets[ds]["folds"][fr["fold"]]
            require(all(fr[k] == hist[k] for k in ("n_train", "n_val", "n_held")), "reported view size differs")
        reports[ds] = {"folds": folds, "balanced_accuracy": T.scored(a["y"], a["pred"])[0],
                       "n_oof_windows": len(a["row"]), "n_oof_subjects": len(set(a["s"])), "identity_sha256": fingerprint}
        arrays.update({ds+"_"+k: a[k] for k in FIELDS})
    info = {"arm": arm, "task": task, "step": 19618, "plan_sha256": T.jhash(plan), "code_sha": code,
            "datasets": reports, "audit_summary": T.audit_summary(records), "numeric_sha256": NUMERIC_SHA,
            "weights": dict(zip(C.TASKS[task], C.WEIGHTS[task])),
            "balanced_accuracy": float(np.dot(C.WEIGHTS[task], [reports[d]["balanced_accuracy"] for d in C.TASKS[task]]))}
    # Recompute the solver settings, role and scaler pins, C selection, refit,
    # held predictions' scores, fold coverage, and cache/checkpoint identity.
    legacy.verify_aggregate(info, arrays, records, plan)
    return info, arrays, records


def _historical_contrast(joint, history):
    """Paired conditional 95% CIs, outside the nine primary contrasts.

    The frozen T100-G counts suffice. The caller checked the row/y/subject/fold
    fingerprint, and the draw hashes below tie all resamples to the joint result.
    """
    rng = np.random.default_rng(C.SEED)
    values, points = {}, {}
    for ds in sorted(C.DATASETS):
        ref = history["datasets"][ds]
        observed = joint["datasets"][ds]
        current = observed["paired_counts"]["C0"]
        archived = ref["paired_counts"]["T100-G"]
        users, den, now = T.DA._arrays(current)
        old_users, old_den, old = T.DA._arrays(archived)
        require(current["classes"] == archived["classes"] and users == old_users and np.array_equal(den, old_den),
                "historical subject/class counts differ")
        draws = rng.integers(0, len(users), (C.N_BOOT, len(users)))
        require(T.DA.fingerprint(draws) == observed["draws_sha256"], "historical pairing uses different draws")
        points[ds] = np.array([T.DA.bacc(den, correct) for correct in (now, old)])
        require(points[ds][0] == observed["balanced_accuracy"]["C0"]
                and points[ds][1] == ref["cells"]["T100-G"]["balanced_accuracy"], "score differs from counts")
        scores = np.empty((C.N_BOOT, 2), dtype=np.float64)
        for start in range(0, C.N_BOOT, 256):
            sample = draws[start:start+256]
            denom = den[sample].sum(1)
            mask = denom > 0
            included = mask.sum(1)
            require((included > 0).all(), "empty target draw")
            for j, correct in enumerate((now, old)):
                ratios = np.divide(correct[sample].sum(1), denom, out=np.zeros_like(denom), where=mask)
                scores[start:start+len(sample), j] = ratios.sum(1)/included
        values[ds] = scores
    for task, datasets in C.TASKS.items():
        for table in (points, values):
            table[task] = sum(w*table[ds] for ds, w in zip(datasets, C.WEIGHTS[task]))
    return {key: {"balanced_accuracy": {"C0": float(p[0]), "T100-G": float(p[1])},
                  "benefit": float(100*(p[0]-p[1])), "unit": "percentage_points",
                  "ci95": np.quantile(100*(values[key][:, 0]-values[key][:, 1]), [.025, .975]).tolist()}
            for key, p in points.items()}


def _pin(path, base):
    return {"path": str(path.relative_to(base)), "sha256": T.sha(path)}


def _markdown(result):
    lines = ["# Confronto a 19.618 · Teacher prima del proiettore", "",
             f"Esito registrato `{result['reading']}`. Fit verificati {result['fit_audit']['fits']}, "
             f"irrisolti {len(result['fit_audit']['unresolved'])}. "
             f"Selezione ridge risolta per tutti i bracci {'sì' if result['ridge_selection_resolved'] else 'no'}.",
             "", "| Misura | C0 | CN | CR | T100-G |", "|---|---:|---:|---:|"]
    history = result["C0_minus_T100-G"]
    for key in (*C.PRIMARY_ENDPOINTS, *C.DESCRIPTIVE_ENDPOINTS):
        if key == "E_dyn":
            scores = {**result["pose"][key], "T100-G": history["historical_E_dyn"]}
            label = "E_dyn ↓"
        else:
            datasets = C.TASKS.get(key, (key,))
            scores = {arm: 100*sum(w*result["datasets"][ds]["balanced_accuracy"][arm]
                      for ds, w in zip(datasets, C.WEIGHTS.get(key, (1.,)))) for arm in C.ARMS}
            scores["T100-G"] = 100*history[key]["balanced_accuracy"]["T100-G"]
            label = key + " (%) ↑"
        lines.append("| " + label + " | " + " | ".join(f"{scores[a]:.4f}" for a in (*C.ARMS, "T100-G")) + " |")
    lines += ["", "Un segno positivo favorisce il primo braccio. E_dyn è la riduzione relativa dell’errore (%). "
              "La classificazione è in punti percentuali di accuratezza bilanciata.",
              "", "| Coppia | Misura | Beneficio | IC 95% | IC simultaneo nominale 99,444% |",
              "|---|---|---:|---:|---:|"]
    def fmt(ci):
        return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
    for pair, fields in {**result["contrasts"], "C0_minus_T100-G": history}.items():
        for key in (*C.PRIMARY_ENDPOINTS, *C.DESCRIPTIVE_ENDPOINTS):
            row = fields[key] if key in fields else fields["descriptive"][key]
            simultaneous = fmt(row["ci_simultaneous"]) if "ci_simultaneous" in row else "—"
            lines.append(f"| {pair.replace('_minus_', ' − ')} | {key} | {row['benefit']:+.3f} | "
                         f"{fmt(row['ci95'])} | {simultaneous} |")
    lines += ["", "Le misure primarie sono E_dyn, P1 ed EPN612. UCI e P2 sono descrittive. "
              "Il confronto con T100-G è descrittivo perché cambiano anche le finestre di RMS e spettro rapido.",
              "", "Bootstrap appaiato di utenti o soggetti, 100.000 repliche con seme 20261116. "
              "Gli intervalli sono condizionati a checkpoint e lettori su dati di sviluppo, con un solo seme di training. "
              "La posa è supervisionata e P1 include soggetti presenti nel pretraining. "
              "Il report JSON riporta le soglie, le verifiche di confine e il confronto diretto inverso."]
    return "\n".join(lines)+"\n"


def compare(shards, caches, pose_report, out, deployment_sha):
    """Verify all 15 shards, save replay inputs and apply exactly the registered comparator."""
    from release.eval19618_pose import verify_report, check_joint

    require(set(shards) == set(caches) == set(C.ARMS) and all(set(shards[a]) == set(SHARDS)
            and set(caches[a]) == set(C.DATASETS) for a in C.ARMS), "incomplete three-arm grid")
    checkpoints = {}
    for arm in C.ARMS:
        keys = {p["checkpoint_sha256"] for p in caches[arm].values()}
        require(len(keys) == 1, "mixed task checkpoints")
        checkpoints[arm] = keys.pop()
    require(len(set(checkpoints.values())) == 3, "duplicate arm checkpoint")
    path = Path(pose_report)
    if path.is_dir():
        path = path / "report.json"
    pose_sha = T.sha(path)
    standalone = verify_report(path, checkpoints)
    require(standalone["code_sha"] == deployment_sha, "pose deployment differs")
    plan, targets, history = historical()
    require(standalone["history"]["checkpoint"] == plan["caches"]["T100-G"]["epn612"]["checkpoint_sha256"]
            and all(standalone["cells"][a]["checkpoint_sha256"] == checkpoints[a] for a in C.ARMS),
            "historical or current pose checkpoint mismatch")
    out = Path(out)
    T.fresh(out)
    out.mkdir(parents=True)
    manifest = {"protocol": C.PROTOCOL, "step": 19618, "which": "teacher", "classification": {}, "pose": {}}
    shard_pins = {}
    for arm in C.ARMS:
        directory = out / arm
        directory.mkdir()
        shard_pins[arm] = {shard: T.sha(p) for shard, p in shards[arm].items()}
        T.write_json(directory / "pose.json", standalone["cells"][arm])
        manifest["pose"][arm] = _pin(directory / "pose.json", out)
        manifest["classification"][arm] = {}
        for task in C.TASKS:
            info, arrays, records = _aggregate(arm, task, shards[arm], caches[arm], deployment_sha, plan, targets)
            audit, oof = directory / f"{task}.audit.jsonl", directory / f"{task}.oof.npz"
            with audit.open("x") as stream:
                for record in records:
                    stream.write(json.dumps(record, allow_nan=False)+"\n")
            np.savez(oof, **arrays)
            pins = {"audit": _pin(audit, out), "oof": _pin(oof, out)}
            T.write_json(directory / f"{task}.json", {**info, **pins})
            manifest["classification"][arm][task] = pins
    T.write_json(out / "manifest.json", manifest)
    joint = C.from_manifest(out / "manifest.json")
    check_joint(standalone, joint)
    require(T.sha(path) == pose_sha and all(T.sha(p) == shard_pins[a][k] for a in C.ARMS
            for k, p in shards[a].items()), "inputs changed during comparison")
    joint.update(code_sha=deployment_sha, pose_report_sha256=pose_sha, shard_sha256=shard_pins,
                 checkpoint_sha256=checkpoints, science_sha256=SCIENCE_SHA)
    joint["C0_minus_T100-G"] = {
        "role": "descriptive_only: target windows also changed; no single-factor attribution",
        "classification_counts_sha256": COUNTS_SHA, "reference_probe_plan_sha256": PLAN_SHA,
        "checkpoint_sha256": plan["caches"]["T100-G"]["epn612"]["checkpoint_sha256"],
        "E_dyn": standalone["C0_minus_T100-G"], "historical_E_dyn": standalone["metrics"]["T100-G"]["E_dyn"],
        **_historical_contrast(joint, history)}
    (out / "report.md").write_text(_markdown(joint), encoding="utf-8")
    T.write_json(out / "report.json", joint)
    return joint


if __name__ == "__main__":
    _fit(**json.load(sys.stdin))
