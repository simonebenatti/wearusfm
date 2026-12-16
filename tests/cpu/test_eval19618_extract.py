"""19,618 extraction with true registered recipes, historical readers and CPU-local oracles."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from release import eval19618_extract as A
from test_tokenizer_evaluation import (CODE, CKPT_SHA, pose_scene, pose_check, classification_scene,
                                       class_check, save_json)


def pilot(task):
    reference = A.H.checked_json(A.BENCH, A.HISTORICAL["benchmark"])
    return [{"group": r["group"], "input": r["input"], "seconds": [r["mean_seconds"]["T100-L"]] * 6}
            for r in reference["records"] if r["group"] in (("pose",) if task == "pose" else A.NAMES[task])]


@pytest.mark.parametrize("task,seconds,count", [("pose", 1845, 2), ("p1", 895, 3), ("p2", 1719, 3)])
def test_pilot_fixed_groups_no_speedup_credit_maximum_and_stop(task, seconds, count):
    rows = pilot(task)
    wall = A.WALL[task]
    result = A._projection(task, rows, 2.4, wall)
    assert len(rows) == count and result["passed"] and result["required_s"] == 183 + A.math.ceil(1.25 * seconds)
    assert all(value == pytest.approx(1) for value in result["ratios"].values())
    with pytest.raises(ValueError, match="walltime"):
        A._projection(task, rows, 0, wall + 60)
    with pytest.raises(ValueError, match="coverage"):
        A._projection(task, rows[:-1], 0, wall)
    rows[-1]["seconds"][0] *= 100
    assert not A._projection(task, rows, 0, wall)["passed"]
    rows[-1]["seconds"][0] = float("nan")
    with pytest.raises(ValueError, match="repeats"):
        A._projection(task, rows, 0, wall)
    rows[0]["input"]["n_windows"] -= 1
    with pytest.raises(ValueError, match="support"):
        A._projection(task, rows, 0, wall)


def test_pilot_runs_actual_two_warmups_six_measures_and_rejects_mutation(monkeypatch):
    x = {"sample": 7}
    calls = []
    m = A._Meter(42)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(A.B, "input_identity", lambda val: dict(val))
    def forward(model, inp):
        calls.append(model)
        return {"pool": torch.ones(3)}
    m.measure("ninapro_db6", x, forward)
    assert len(m.records[0]["seconds"]) == 6 and calls == [42] * 8
    with pytest.raises(ValueError, match="inputs changed"):
        m.measure("ninapro_db6", x, lambda model, inp: inp.update(sample=9) or forward(model, inp))


@pytest.mark.parametrize("arm", ["C0", "CN", "CR"])
def test_science_and_history(arm):
    cfg = A._recipe(arm)
    assert cfg == A.R.config_to_dict(A.config_from_dict(cfg))
    assert cfg["max_steps"] == 19618 and cfg["contrastive"]["arm"] == arm
    assert cfg["model"]["window_ms"] == 100 and cfg["model"]["tokenizer_activation"] == "gelu"
    assert cfg["loader"]["ms_fast_window_ms"] == 125
    for task in A.NAMES:
        ident = A._identity(arm, task, CKPT_SHA, CODE)
        assert ident["which"] == "teacher" and ident["pre_projection"] and ident["checkpoint_step"] == 19618
        for key, ref in A._references(task).items():
            assert ref["arm"] == "T100-G" and ref["checkpoint_step"] == ident["checkpoint_step"]
            assert ref["stats_sha256"] == ident["stats_sha256"]
            info = A._details(ref, task, "/new/checkpoint.pt", CODE)
            if task == "pose":
                assert info["config"]["which"] == "teacher" and info["config"]["code_sha"] == CODE
                assert info["n_users"] == {"train": 40, "val": 15}[key]
            else:
                assert info["pool_shape"] == [info["n_windows"], 768]
                assert info["extraction_recipe"] == A.C.recipe(task)


def test_strict_real_30m_teacher_gain_no_projector_no_calibration():
    cfg = A.config_from_dict(A._recipe("CN"))
    original = A.attach_contrastive_head(A.WearUsFM(cfg.model))
    original.tokenizer.fe_gain.fill_(18.25)
    state = original.state_dict()
    teacher, guard = A._load_ema(cfg, state, A.state_sha256(state))
    assert not teacher.training and not hasattr(teacher, "contrastive_head")
    assert not any(v.requires_grad for v in teacher.parameters())
    assert guard["excluded"] == A.PROJECTOR and guard["fe_gain"] == 18.25
    assert len(teacher.state_dict()) == len(state) - 4
    for key, value in teacher.state_dict().items():
        assert torch.equal(value, state[key])
    with pytest.raises(ValueError, match="training summary"):
        A._load_ema(cfg, state, "0" * 64)
    state[A.PROJECTOR[0]][0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite teacher tensor"):
        A._load_ema(cfg, state, A.state_sha256(state))
    state.pop(A.PROJECTOR[0])
    with pytest.raises(RuntimeError, match="Missing key"):
        A._load_ema(cfg, state, A.state_sha256(state))


def test_archive_real_torch_loading_step_and_full_recipe(tmp_path, monkeypatch):
    recipe = A._recipe("CR")
    # Keep every data/contrastive field, shrink the fixture weights only.
    cfg = A.config_from_dict(recipe)
    cfg = replace(cfg, model=replace(cfg.model, dim=24, n_heads=4, k_latents=4, local_layers=1,
                                     backbone_layers=1, decoder_layers=1))
    recipe = A.R.config_to_dict(cfg)
    monkeypatch.setattr(A, "_recipe", lambda arm: recipe)
    teacher = A.attach_contrastive_head(A.WearUsFM(cfg.model)).state_dict()
    states = {k: save_json(tmp_path / k, payload) for k, payload in
              [("pose_stats", {}), ("manifest", {}), ("scales", {"scales": {}}), ("windows", {"window_s": {}})]}
    signature = A.E.canonical(A.R.calibration_signature(cfg, states["manifest"]["path"], {}, {}))
    summary = {"steps": 19618, "world_size": 4, "stopped": "max_steps", "pose_stats_sha256": states["pose_stats"]["sha256"],
               "contrastive": {"config": recipe["contrastive"], "optimizer_updates": 19618,
                               "final_teacher_sha256": A.state_sha256(teacher)}}
    checkpoint = tmp_path / "checkpoint.pt"
    payload = {"teacher": teacher, "step": 19618, "world_size": 4, "config": recipe, "contrastive_state":
               {"queue": {"last_step": 19617}}, "ddp_resume_policy": "neutral_backward_v1",
               "data_signature": signature, "pose_stats_sha256": states["pose_stats"]["sha256"]}
    save_json(tmp_path / "config.json", recipe)
    save_json(tmp_path / "summary.json", summary)
    def save():
        torch.save(payload, checkpoint)
        files = {f: A._pin(tmp_path / f) for f in ("checkpoint.pt", "config.json", "summary.json")}
        save_json(tmp_path / "phase_receipt.json",
                  {"status": "PASSED", "errors": [], "arm": "CR", "endpoint": 19618, "files": files})
    save()
    assert A._teacher("CR", checkpoint, states)[1]["teacher_sha256"] == A.state_sha256(teacher)
    with pytest.raises(ValueError, match="invalid training parent"):
        A._teacher("CN", checkpoint, states)
    payload["step"] = 49046
    save()
    with pytest.raises(ValueError, match="checkpoint dose"):
        A._teacher("CR", checkpoint, states)
    payload["step"] = 19618
    payload["data_signature"] = {}
    save()
    with pytest.raises(ValueError, match="training inputs"):
        A._teacher("CR", checkpoint, states)


def test_pose_cache_can_change_features_but_not_target_or_identity(tmp_path):
    scene = pose_scene(tmp_path)
    actual, _, data = scene
    expected = pose_check(scene)
    A._pose_cache(actual, expected)
    data["target"][0, 0, 0] += 1
    A.E.PE.save_npz(actual, data)
    with pytest.raises(ValueError, match="unaligned"):
        A._pose_cache(actual, expected)


@pytest.mark.parametrize("dataset", ["ninapro_db2", "epn612", "uci_emg"])
def test_historical_classification_subject_ids_labels_and_support(tmp_path, dataset):
    scene = classification_scene(tmp_path, dataset)
    actual, _, data, splits, _ = scene
    expected = class_check(scene)
    args = (actual, expected, "/checkpoint.pt", {"checkpoint_sha256": CKPT_SHA, "code_sha": CODE}, splits)
    A._class_cache(*args)
    data["y"] = data["y"][::-1]
    np.savez(actual, **data)
    with pytest.raises(ValueError, match="rows or folds"):
        A._class_cache(*args)


@pytest.mark.parametrize("task", ["pose", "p1", "p2"])
def test_receipt_complete_bound_pairs_and_tamper_checks(tmp_path, task):
    common = A._identity("CN", task, CKPT_SHA, CODE)
    states = {**A._plan()["inputs"], "checkpoint": {"path": "/checkpoint.pt", "sha256": CKPT_SHA}}
    guard = {"teacher_sha256": "1" * 64, "pre_projection_sha256": "2" * 64,
             "excluded": A.PROJECTOR, "fe_gain": 2.}
    benchmark = A._projection(task, pilot(task), 2., A.WALL[task])
    A.P.write_json(tmp_path / "benchmark.json", benchmark)
    outputs = {}
    for key, path in A._paths(tmp_path, task).items():
        path.write_bytes(b"test")
        details = A._details(A._references(task)[key], task, "/checkpoint.pt", CODE)
        pin = A._pin(path)
        A.P.write_json(str(path) + ".provenance.json", A._provenance(pin, common, details))
        outputs[key] = A._output(path, pin)
    report = {**common, "complete": True, "checkpoint_unchanged": True, "outputs": outputs,
              "checkpoint_guard": guard, "raw_inputs": {"count": 37, "unchanged": True},
              "runtime": {"matmul_allow_tf32": False, "cudnn_allow_tf32": True, "torch_threads": 1},
              "source_states": states, "benchmark": benchmark}
    rp = tmp_path / "receipt.json"
    A.P.write_json(rp, report)
    args = (tmp_path, "CN", task, CKPT_SHA, CODE)
    assert A.validate_receipt(*args) == outputs
    for key, value in (("complete", False), ("step", 5000), ("pre_projection", False),
                       ("code_sha", "c" * 40), ("checkpoint_sha256", "9" * 64), ("which", "student")):
        bad = deepcopy(report)
        bad[key] = value
        rp.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="receipt"):
            A.validate_receipt(*args)
    rp.write_text(json.dumps(report))
    path.write_bytes(b"cell")
    with pytest.raises(ValueError, match="changed"):
        A.validate_receipt(*args)


def test_end_to_end_pose_extraction_and_local_receipt_through_real_npz(tmp_path, monkeypatch):
    """Only CUDA, raw source reads and upstream verified archive are stubbed."""
    work = tmp_path.resolve()
    out = work / "run"
    monkeypatch.setenv("SCRATCH", str(work))
    monkeypatch.setenv("EXPECTED_SHA", CODE)
    monkeypatch.setenv("WEARUSFM_CODE_SHA", CODE)
    monkeypatch.setattr(A.P, "code_identity", lambda sha: sha)
    monkeypatch.setattr(A.P, "check_unchanged", lambda states: None)
    monkeypatch.setattr(A, "check_inputs", lambda task: deepcopy(A._plan()["inputs"]))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)

    data, refs = {}, {}
    for split in ("train", "val"):
        scene = pose_scene(work, split)
        path, old, sample = scene
        sample["config"]["pose_root"] = A._plan()["paths"]["pose_root"]
        sample["config"]["pose_stats_sha256"] = A._plan()["inputs"]["pose_stats"]["sha256"]
        refs[split] = {**old, "config": deepcopy(sample["config"]), "split": split, "cache_sha256": old["sha256"],
                       "targets": A.Q.target_signature(A.Q.read_targets(path))}
        refs[split]["config"]["checkpoint_pose_stats_sha256"] = sample["config"]["pose_stats_sha256"]
        data[split] = sample

    class Model(torch.nn.Module):
        def to(self, device):
            assert device == "cuda"
            return self

    def fake_teacher(arm, checkpoint, states):
        states["checkpoint"] = {"path": str(checkpoint), "sha256": CKPT_SHA}
        return Model().eval(), {"excluded": A.PROJECTOR, "teacher_sha256": "1" * 64, "fe_gain": 2.,
                                "pre_projection_sha256": A.state_sha256({})}

    monkeypatch.setattr(A, "_teacher", fake_teacher)
    monkeypatch.setattr(A, "_sources", lambda *args: ({"train": "train", "val": "val"}, {"file": {}}))
    monkeypatch.setattr(A, "_references", lambda task: refs)
    monkeypatch.setattr(A, "_pilot", lambda *args: pilot("pose"))
    monkeypatch.setattr(A.E.PT, "PoseStore", str)
    monkeypatch.setattr(A.E.PE, "extract", lambda m, selection, store, cfg: data[selection])
    args = ("CN", "pose", work / "checkpoint.pt", out, 3600)
    outputs = A.extract(*args)
    assert A.validate_receipt(out, "CN", "pose", CKPT_SHA, CODE) == outputs
    assert {Path(pin["path"]).name for pin in outputs.values()} == {"val.npz", "train_subset.npz"}
    with pytest.raises(ValueError, match="exclusive"):
        A.extract(*args)


@pytest.mark.parametrize("task", ["p1", "p2"])
def test_historical_reader_receives_only_the_selected_teacher(task, tmp_path, monkeypatch):
    model = object()
    original = A.E.FF.load_model
    checkpoint = Path("/verified/checkpoint.pt")
    seen = []

    def spy(args, *rest):
        assert args.datasets == A.NAMES[task] and args.batch == 64 and args.device == "cuda"
        assert A.E.FF.load_model(args.checkpoint, args.device, "teacher") is model
        with pytest.raises(ValueError, match="classification model"):
            A.E.FF.load_model(args.checkpoint, args.device, "student")
        seen.append(True)

    monkeypatch.setattr(A.C, "extract_" + task, spy)
    A._full(model, task, checkpoint, tmp_path, A._plan(), {}, CODE)
    assert seen == [True] and A.E.FF.load_model is original
