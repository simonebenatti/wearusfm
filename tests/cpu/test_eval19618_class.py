"""Real fits, replay and rejection tests for the three-arm evaluation at 19,618."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from release import eval19618_class as M
from release import eval19618_pose as P

T, C = M.T, M.C
CODE = "c"*40
CHECKPOINTS = {arm: str(i+1)*64 for i, arm in enumerate(C.ARMS)}


def test_archived_reader_and_subject_class_support(monkeypatch):
    old, targets, history = M.historical()
    assert set(targets) == set(C.DATASETS)
    assert all(r["checkpoint_sha256"] == P.PINS["checkpoint"] for r in old["caches"]["T100-G"].values())
    # Exercise all archived subject/class tables with fewer draws here only.
    monkeypatch.setattr(C, "N_BOOT", 64)
    rng = np.random.default_rng(C.SEED)
    current = {"datasets": {}}
    for ds in sorted(C.DATASETS):
        ref = history["datasets"][ds]
        counts = ref["paired_counts"]["T100-G"]
        n = len(counts["subjects"])
        draws = rng.integers(0, n, size=(C.N_BOOT, n))
        current["datasets"][ds] = {"draws_sha256": T.DA.fingerprint(draws),
                                   "balanced_accuracy": {"C0": ref["cells"]["T100-G"]["balanced_accuracy"]},
                                   "paired_counts": {"C0": deepcopy(counts)}}
    zero = M._historical_contrast(current, history)
    assert all(row["benefit"] == 0 and row["ci95"] == [0, 0] for row in zero.values())
    current["datasets"]["epn612"]["draws_sha256"] = "0"*64
    with pytest.raises(ValueError, match="different draws"):
        M._historical_contrast(current, history)
    current["datasets"]["epn612"]["paired_counts"]["C0"]["classes"].reverse()
    with pytest.raises(ValueError, match="class counts differ"):
        M._historical_contrast(current, history)
    monkeypatch.setattr(M, "COUNTS_SHA", "0"*64)
    with pytest.raises(ValueError, match="changed reference"):
        M.historical()


def _reference(y, subjects, roles):
    rows, folds, reference = [], [], []
    for f, role in enumerate(roles):
        mt, mv, mh = (np.isin(subjects, role[k]) for k in ("train", "val", "held"))
        reference.append({"fold": f, "roles_sha256": T.jhash(role), "n_train": int(mt.sum()),
                          "n_val": int(mv.sum()), "n_held": int(mh.sum())})
        rows.append(np.flatnonzero(mh))
        folds.append(np.full(int(mh.sum()), f, dtype=np.int64))
    row = np.concatenate(rows)
    return {"folds": reference, "identity_sha256": T.DA.fingerprint(row, y[row], subjects[row], np.concatenate(folds))}


@pytest.fixture
def grid(tmp_path, monkeypatch):
    old = {"datasets": {}, "caches": {"T100-G": {d: {"checkpoint_sha256": P.PINS["checkpoint"]} for d in C.DATASETS}}}
    targets, history, pins = {}, {"datasets": {}}, {}
    # Substitute only synthetic extraction attestations. T.load_cache verifies
    # every NPZ, its provenance, receipt, teacher/checkpoint and split.
    def validated(folder, arm, task, checkpoint, code):
        receipt = json.loads((folder/"receipt.json").read_bytes())
        assert (receipt["arm"], receipt["checkpoint_sha256"], receipt["code_sha"]) == (arm, checkpoint, code)
        return receipt["outputs"]
    monkeypatch.setitem(sys.modules, "release.eval19618_extract", SimpleNamespace(validate_receipt=validated))
    rng = np.random.default_rng(42)
    all_p2 = [f"p{i:02}" for i in range(24)]
    for arm, checkpoint in CHECKPOINTS.items():
        for task, datasets in C.TASKS.items():
            folder = tmp_path / arm / task
            folder.mkdir(parents=True)
            selected = [f"s{i}" for i in range(8)] if task == "p1" else T.CP.p2_internal_subjects(all_p2)
            common = {"arm": arm, "which": "teacher", "checkpoint_step": 19618, "checkpoint_sha256": checkpoint,
                      "postload_recipe_passed": True, "pre_projection": True, "code_sha": CODE}
            outputs = {}
            for ds in datasets:
                meta = {"input_sha256": T.jhash(ds), "extraction_recipe": T.CR.recipe(task),
                        "splits_sha256": "d"*64 if task == "p1" else T.CP.P2_SPLITS_SHA256}
                roles = T.CP.fold_roles(selected)
                old["datasets"][ds] = {"task": task, "subjects": selected, "roles_sha256": T.jhash(roles), **meta}
                s = np.repeat(np.asarray(selected), 6)
                y = np.tile([0, 1, 1, 0, 1, 0], len(selected))
                x = np.zeros((len(y), 768), dtype=np.float32)
                x[:, :4] = rng.normal(size=(len(y), 4))
                x[:, 0] += 1.5*y
                if ds == "epn612":
                    y = np.where(y == 0, "rest", "gesture")
                targets[ds] = _reference(y, s, roles)
                history["datasets"][ds] = {"paired_counts": {"T100-G": T.DA.subject_counts(y, y, s)},
                                           "cells": {"T100-G": {"balanced_accuracy": 1.0}}}
                cache, pp = folder/f"{ds}.npz", folder/f"{ds}.npz.provenance.json"
                np.savez(cache, x_pool=x, y=y, s=s, subjects=selected, all_subjects=all_p2, protocol=T.CR.PROTOCOL,
                         feature_set="channel_readout", task=task, encoder_dim=384, checkpoint_sha256=checkpoint,
                         code_sha=CODE, **{**meta, "extraction_recipe": json.dumps(meta["extraction_recipe"])})
                T.write_json(pp, {**common, **meta, "cache_sha256": T.sha(cache)})
                outputs[ds] = {"path": str(cache), "sha256": T.sha(cache), "provenance_path": str(pp),
                               "provenance_sha256": T.sha(pp)}
            T.write_json(folder/"receipt.json", {**common, "complete": True, "checkpoint_unchanged": True,
                                                "plan_sha256": M.SCIENCE_SHA, "outputs": outputs})
        pins[arm] = M.caches_for(arm, tmp_path/arm/"p1", tmp_path/arm/"p2", checkpoint)
    monkeypatch.setattr(M, "historical", lambda: (old, targets, history))
    monkeypatch.setattr(M, "NUMERIC_SHA", T.jhash(T.numeric_context()))
    return pins


def test_cache_pins_and_historical_guards(grid, tmp_path, monkeypatch):
    old, targets, _ = M.historical()
    pins = M.caches_for("CN", None, tmp_path/"CN/p2", CHECKPOINTS["CN"])
    assert pins == {ds: grid["CN"][ds] for ds in C.TASKS["p2"]}
    with pytest.raises(ValueError, match="cache provenance"):
        M._plan("CN", "p2", pins, "e"*40, old)
    with pytest.raises(ValueError, match="incomplete task"):
        M._plan("CN", "p1", pins, CODE, old)
    bad = deepcopy(pins)
    bad["epn612"]["checkpoint_sha256"] = CHECKPOINTS["CR"]
    with pytest.raises(ValueError, match="mixed"):
        M._plan("CN", "p2", bad, CODE, old)
    with monkeypatch.context() as mp:
        mp.setattr(M, "NUMERIC_SHA", "0"*64)
        with pytest.raises(ValueError, match="different fit runtime"):
            M._fit("CN", "p2", pins, tmp_path/"runtime", CODE)
    targets["epn612"]["identity_sha256"] = "b"*64
    with pytest.raises(ValueError, match="sample order differs"):
        M._fit("CN", "p2", pins, tmp_path/"support", CODE)
    assert (tmp_path/"support/failed.json").exists()
    targets["epn612"]["folds"][0]["n_val"] += 1
    with pytest.raises(ValueError, match="fold allocation"):
        M._fit("CN", "p2", pins, tmp_path/"sizes", CODE)
    pins["epn612"]["receipt_sha256"] = "c"*64
    with pytest.raises(ValueError, match="input hash mismatch"):
        M._fit("CN", "p2", pins, tmp_path/"untrusted", CODE)


def test_three_arm_replay_and_unresolved_fit(grid, tmp_path, monkeypatch):
    # Historical pose cells copied only as test data. Exercise the actual early
    # report verifier, the joint comparator and its full 100,000 paired draws.
    monkeypatch.setattr(P, "_head", lambda: CODE)
    history, _ = P.history()
    cells = {arm: {**history["cells"]["T100-G"], "arm": arm, "checkpoint_sha256": checkpoint,
                   "pre_projection": True} for arm, checkpoint in CHECKPOINTS.items()}
    pose = {**P._summary(cells, history), "cells": cells, "code_sha": CODE}
    T.write_json(tmp_path/"report.json", pose)
    shards = {}
    for arm in C.ARMS:
        shards[arm] = {}
        for shard, (task, _, _) in M.SHARDS.items():
            path = tmp_path/"shards"/arm/shard
            pins = {ds: grid[arm][ds] for ds in C.TASKS[task]}
            M._fit(arm, shard, pins, path, CODE)
            shards[arm][shard] = path/"shard.json"
    out = tmp_path/"joint"
    result = M.compare(shards, grid, tmp_path, out, CODE)
    assert result["fit_audit"] == {"complete": True, "fits": 420, "converged": True, "unresolved": []}
    assert result["decision_valid"] and result["bootstrap"]["family_size"] == 9
    assert result["decision_endpoints"] == ["E_dyn", "p1", "epn612"]
    assert result["descriptive_endpoints"] == ["p2", "uci_emg"]
    assert set(result["contrasts"]) == {"CN_minus_C0", "CR_minus_C0", "CN_minus_CR"}
    assert result["C0_minus_T100-G"]["epn612"]["benefit"] < 0
    assert "C0 − T100-G" in (out/"report.md").read_text()
    replay = C.from_manifest(out/"manifest.json")
    assert all(result[k] == v for k, v in replay.items())
    path = shards["CN"]["db3"]
    report = json.loads(path.read_bytes())
    audit = path.parent/"audit.jsonl"
    rows = [json.loads(row) for row in audit.read_text().splitlines()]
    rows[0]["warnings"].append({"category": "ConvergenceWarning"})
    with pytest.raises(ValueError, match="solver evidence"):
        M._audit_rows(rows)
    rows[0].update(convergence_warnings=1, converged_by_criterion=False, anomalous_stop=True)
    audit.write_text("".join(json.dumps(r)+"\n" for r in rows))
    with pytest.raises(ValueError, match="hash mismatch"):
        M._read_shard(path, "db3", report["plan"])
    report.update(audit_summary=T.audit_summary(rows), audit_sha256=T.sha(audit))
    path.write_text(json.dumps(report))
    unresolved = M.compare(shards, grid, tmp_path, tmp_path/"unresolved", CODE)
    assert not unresolved["decision_valid"] and unresolved["reading"] == "interpretation_withheld"
    assert len(unresolved["fit_audit"]["unresolved"]) == 1
    assert unresolved["contrasts"]["CN_minus_C0"]["epn612"]["noninferiority"] is None
    assert unresolved["contrasts"]["CN_minus_C0"]["p1"]["benefit"] == result["contrasts"]["CN_minus_C0"]["p1"]["benefit"]
    rows[0]["solver_params"]["solver"] = "saga"
    audit.write_text("".join(json.dumps(r)+"\n" for r in rows))
    report.update(audit_sha256=T.sha(audit))
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="solver recipe"):
        M.compare(shards, grid, tmp_path, tmp_path/"changed_solver", CODE)


def test_isolated_worker_rejects_cross_task_cache_before_fit(tmp_path, capfd):
    # Uses a fresh process, including its import path and actual historical pins.
    out = tmp_path/"invalid"
    with pytest.raises(M.subprocess.CalledProcessError):
        M.run_shard("CN", "p2", {"ninapro_db2": {}}, out, CODE)
    assert "incomplete task or unexpected dataset" in capfd.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("key,value", [
    ("n_iter", 11999), ("n_iter_all", []), ("n_iter_all", [0]), ("n_iter_all", [T.MAX_ITER+1]),
    ("scale", False), ("reached_limit", True), ("warnings", [{"category": "ConvergenceWarning"}]),
    ("convergence_warnings", 1), ("anomalous_stop", True), ("converged_by_criterion", False),
    ("exception", "InterruptedError")])
def test_rejects_inconsistent_solver_evidence(key, value):
    row = json.loads((M.HISTORICAL/"completed_aggregates/T100-G/p1.audit.jsonl").read_text().splitlines()[0])
    M._audit_rows([row])
    with pytest.raises(ValueError, match="invalid solver evidence"):
        M._audit_rows([{**row, key: value}])


def test_absent_and_mixed_arms_stop_before_joint_report(grid, tmp_path):
    shards = {a: dict.fromkeys(M.SHARDS, tmp_path/"absent") for a in C.ARMS}
    def rejected(caches):
        M.compare(shards, caches, tmp_path/"pose", tmp_path/"joint", CODE)
    with pytest.raises(ValueError, match="three-arm grid"):
        rejected({k: v for k, v in grid.items() if k != "CR"})
    with pytest.raises(ValueError, match="duplicate arm checkpoint"):
        rejected({**grid, "CR": grid["CN"]})
    grid["C0"]["epn612"]["checkpoint_sha256"] = CHECKPOINTS["CR"]
    with pytest.raises(ValueError, match="mixed task checkpoints"):
        rejected(grid)
    assert not (tmp_path/"joint").exists()
