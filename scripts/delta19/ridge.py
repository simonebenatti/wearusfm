"""Secondary, descriptive 19,618-step paired ridge on frozen teachers.

The launcher authenticates the DELTA extraction and both NPZ digests before
calling run(). Reuse the successful Leonardo C0 fit, not the CN/Mac recovery.
No validation features, predictions or scores enter alpha selection.
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from release import eval19618_pose as P

Q, require = P.Q, P.require
BASE = P.ROOT / "results/infra/contrastive_targets_20261118/evaluation_19618_20261216/pose_execution_20261216"
RECEIPT_SHA = "9c02dd69b40fe1766bc5fce199a0688c302adb00faafdeb9ecf0359b04707edc"
DELTA_SHA = "3f85ff17e8a5c5444da24391a3e50c8ab59935f91dca9f389366e5335548830e"
DELTA_PATH = "/leonardo_work/IscrB_WearUsFM/wearusfm_runs/archive/backbone_delta_20261217/train-start/checkpoint.pt"


def _control(old, refs):
    receipt = BASE / "control/C0-ridge/passed.json"
    Q.verify_file(receipt, RECEIPT_SHA)
    proof = Q.read_json(receipt)
    report = BASE / "analysis/C0-ridge/report.json"
    pin = proof["outputs"]["report.json"]
    Q.verify_file(report, pin["sha256"], pin["bytes"])
    record = Q.read_json(report)
    require(proof["status"] == "PASSED" and proof["slurm_job_id"] == "110549"
            and record["schema"] == P.SCHEMA and record["history"] == P.PINS
            and record["runtime"]["code_sha"] == proof["binding"]["deployment"]
            and record["gate"]["passed"] is True, "wrong historical C0 ridge")
    P._numeric(record["runtime"], old)
    cell = record["cell"]
    P._verify_cell(cell, "C0", proof["binding"]["parents"]["C0"]["checkpoint.pt"], old, refs)
    require(not cell["fit"]["selection"]["boundary_unresolved"], "unresolved C0 selection")
    return cell, pin


def _candidate(path, split, code, reference):
    state = Q.T.file_state(path)
    pin = {**P._pin(path), "bytes": state[2]}
    with np.load(path, allow_pickle=False) as archive:
        cfg = json.loads(str(archive["config_json"]))
    # The historical schema stores a path. Reject conflicting optional metadata.
    require(cfg.get("checkpoint") == DELTA_PATH and cfg.get("checkpoint_step", P.STEP) == P.STEP
            and cfg.get("checkpoint_sha256", DELTA_SHA) == DELTA_SHA, "wrong DELTA checkpoint")
    P._inspect(pin, split, code, reference)
    require(state == Q.T.file_state(path), "cache changed during inspection")
    return pin, state


def _paired(c0, delta):
    """Same ordered users and draws as the DELTA comparison, independent of other arms."""
    control, candidate = c0["analysis"], delta["analysis"]
    require(delta["arm"] == "DELTA" and delta["checkpoint_step"] == P.STEP and delta["which"] == "teacher"
            and delta["checkpoint_sha256"] == DELTA_SHA and delta["pre_projection"] is True
            and delta["complete"] is True, "wrong DELTA teacher")
    fit = delta["fit"]
    require(all(fit[k] == c0["fit"][k] for k in ("fit_support_sha256", "n_features", "n_users"))
            and fit["selection"]["fold_users"] == c0["fit"]["selection"]["fold_users"],
            "ridge train support or folds differ")
    require(all(control[k] == candidate[k] for k in ("targets_sha256", "support_sha256", "dynamic_threshold")),
            "ridge targets, crop or threshold differ")
    a, b = [v["groups"]["dynamic"]["centered"]["per_user"] for v in (control, candidate)]
    users = sorted(a)
    require(len(users) == 15 and users == sorted(b), "unpaired validation users")
    for u in users:
        require(all(a[u][k] == b[u][k] for k in ("n_windows", "n_window_joints", "n_valid_elements"))
                and a[u]["sums"]["vary"] == b[u]["sums"]["vary"], "unpaired validation support")

    error = np.array([[v[u]["sums"]["centered"] for u in users] for v in (a, b)])
    variance = np.array([a[u]["sums"]["vary"] for u in users])
    require(np.isfinite(error).all() and (error >= 0).all() and np.isfinite(variance).all()
            and (variance >= 0).all() and variance.sum() > 0, "invalid pooled terms")
    metrics = {cell["arm"]: P._metrics(cell) for cell in (c0, delta)}
    require(np.allclose(error.sum(1) / variance.sum(), [metrics[k]["E_dyn"] for k in ("C0", "DELTA")],
                        rtol=1e-12, atol=1e-12), "inconsistent pooled E_dyn")
    draws = np.random.default_rng(Q.SEED).integers(0, 15, (Q.N_BOOT, 15))
    numerator = error[:, draws].sum(2)
    denominator = variance[draws].sum(1)
    invalid = int(np.sum((denominator <= 0) | (numerator[0] <= 0)))
    resolved = not fit["selection"]["boundary_unresolved"]
    result = {"descriptive_only": True, "decision_valid": False, "metrics": metrics,
              "ridge_selection_resolved": resolved, "users": users, "benefit_pct": None, "ci95_pct": None,
              "bootstrap": {"seed": Q.SEED, "replicates": Q.N_BOOT, "invalid": invalid,
                            "draws_sha256": Q.arrays_hash(draws)}}
    if not invalid and resolved:
        edyn = numerator / denominator
        result["benefit_pct"] = 100 * (1 - metrics["DELTA"]["E_dyn"] / metrics["C0"]["E_dyn"])
        result["ci95_pct"] = np.percentile(100 * (1 - edyn[1] / edyn[0]), [2.5, 97.5]).tolist()
    return result


def run(train: Path, val: Path, out: Path) -> dict:
    start = perf_counter()
    require(out.is_dir() and not any(out.iterdir()), "ridge output must be an empty directory")
    old, refs = P.history()
    c0, reference = _control(old, refs)
    code = P._head()
    runtime = Q.runtime_identity(code)
    P._numeric(runtime, old)
    pins, states = {}, {}
    for split, path in (("train", train), ("val", val)):
        pins[split], states[split] = _candidate(path, split, code, refs[split])
    validation_s = perf_counter() - start
    data = Q.read_data(pins["train"])
    timings = Q.benchmark_train(data)
    gate = P._gate(validation_s, timings, perf_counter() - start, P.RIDGE_WALL)
    P._write(out / "timing.json", gate)
    require(gate["passed"], "ridge timing exceeds allocation")
    w, b, fit = P._ridge(data, c0["fit"]["selection"]["fold_users"])
    del data

    held = Q.read_data(pins["val"])
    predicted = Q.predict(held.pop("lat"), held["lengths"], w, b)
    delta = {"arm": "DELTA", "complete": True, "checkpoint_step": P.STEP, "checkpoint_sha256": DELTA_SHA,
             "pre_projection": True, "which": "teacher", "fit": fit, "analysis": Q.summarize(held, predicted)}
    contrast = _paired(c0, delta)
    P._numeric(Q.runtime_identity(code), old)
    for split, path in (("train", train), ("val", val)):
        require(Q.T.file_state(path) == states[split] and P.sha(path) == pins[split]["sha256"]
                and Q.T.file_state(path) == states[split], "cache changed during fit")
    with (out / "coefficients.npz").open("xb") as f:
        np.savez_compressed(f, weights=w, bias=b)
    with (out / "predictions.npy").open("xb") as f:
        np.save(f, predicted, allow_pickle=False)
    products = {p.name: {"sha256": P.sha(p), "bytes": p.stat().st_size}
                for p in (out / "timing.json", out / "coefficients.npz", out / "predictions.npy")}
    return {"schema": "delta19-secondary-ridge-v1", "C0_receipt_sha256": RECEIPT_SHA, "C0_report": reference,
            "inputs": pins, "runtime": runtime, "gate": gate, "cell": delta, "comparison": contrast,
            "outputs": products}
