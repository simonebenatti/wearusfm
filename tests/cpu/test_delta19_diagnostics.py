"""Small independent checks for DELTA's train-only diagnostics."""
import json
import math
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from delta19 import diagnostics as d


def _geometry():
    real = torch.ones(3, 13, dtype=torch.bool)
    real[1, 11:] = False
    real[2, 2:] = False
    counts = [2, 1, 1]
    full = real[[0, 0, 1, 2]]
    masked = full.clone()
    masked[0, 5:] = False
    masked[2, 4] = False

    def frame(v):
        return dict(visible=v, real=real, key=torch.stack([r.any(0) for r in v.split(counts)]))

    return frame(masked), frame(full), counts


def test_support_matches_explicit_four_center_and_expanded_windows():
    masked, full, counts = _geometry()
    groups, only = d._groups(masked, full, counts)
    for i, size in enumerate((13, 11, 2)):
        v = masked["visible"].split(counts)[i]
        for t in range(13):
            valid = 3 <= t < size
            good = valid and all(bool(v[:, j].any()) for j in range(t-3, t+1))
            assert bool(only[i, t]) == (valid and not good)
            assert bool(groups["common"][i, t]) == good
            if not good:
                assert not any(bool(g[i, t]) for g in groups.values())
                continue
            changed = any(not torch.equal(v[:, t], v[:, j]) for j in range(t-3, t))
            wide = any(not torch.equal(v[:, t], v[:, j]) for j in range(max(t-5, 0), min(t+3, size)))
            side = "interior" if t >= 5 and t + 2 < size else "edge"
            kind = "changed" if changed else "stable_extended_change" if wide else "stable_extended_stable"
            found = {name for name, g in groups.items() if bool(g[i, t])}
            assert found == {"common", "changed" if changed else "stable", side + "_" + kind}
    assert int(only.sum()) == 4


def _outputs():
    masked, full, counts = _geometry()
    for data, x, z, p in ((masked, 3., 6., 1.), (full, 1., 4., 0.)):
        data.update(delta=torch.full((3, 13, 2, 3), x),
                    z=torch.full((3, 13, 2, 3), z),
                    pred=torch.full((3, 13, 2), p))
    # No residual for C0. Measured response to masking is twice as large.
    c0 = [{**data, "pred": data["pred"] * 2} for data in (masked, full)]
    valid = torch.zeros(3, 13, 2, dtype=torch.bool)
    valid[0, 6, 0] = valid[0, 9, 1] = valid[1, 4, 1] = valid[1, 12, 0] = True
    pose = None, valid, torch.tensor([[2., 4.]]).expand(3, -1)
    return {"C0": c0, "DELTA": [masked, full]}, counts, pose


def test_aggregate_uses_ratio_of_fp64_sums_and_pose_in_degrees():
    values, counts, pose = _outputs()
    # Padding and nonexistent four-patch neighborhoods must not affect ratios.
    values["DELTA"][0]["delta"][:, :3] = 1000
    values["DELTA"][0]["z"][1, 4:8] = 1000
    a, support_sha = d._sums(values, counts, pose)
    assert len(support_sha) == 64
    for data in values["DELTA"]:
        data["z"] *= 2
    b, _ = d._sums(values, counts, None)
    out = d._aggregate([a, b])
    assert out["common"]["centers"] == 2 * (10 + 4)
    assert a["common"]["masked_delta_sq"] == 14 * 6 * 9
    for field, ratio in (("masked_delta_over_z", 3/6), ("full_delta_over_z", 1/4),
                         ("delta_difference_over_full_z", 2/4)):
        assert out["common"][field] == pytest.approx(ratio * math.sqrt(2 / 5))
    assert out["common"]["pose_cells"] == 2
    assert out["common"]["DELTA_prediction_rms_deg"] == pytest.approx(math.degrees(math.sqrt(10)))
    assert out["all_real"]["pose_cells"] == 3   # Include the slab, exclude padding.
    assert out["all_real"]["C0_prediction_rms_deg"] == pytest.approx(math.degrees(2 * math.sqrt(12)))
    assert out["full_only"]["pose_cells"] == 1
    assert "masked_delta_over_z" not in out["full_only"]
    assert d._aggregate([b])["common"]["C0_prediction_rms_deg"] is None
    json.dumps(out, allow_nan=False)


def test_empty_groups_and_zero_baseline_are_not_measured():
    values, counts, pose = _outputs()
    for x in values["DELTA"]:
        x["z"].zero_()
    stats, _ = d._sums(values, counts, pose)
    result = d._aggregate([stats])
    for key in ("masked_delta_over_z", "full_delta_over_z", "delta_difference_over_full_z"):
        assert result["common"][key] is None
    assert result["edge_changed"]["centers"] == 0
    json.dumps(result, allow_nan=False)


def test_nonpaired_masks_rejected():
    values, counts, pose = _outputs()
    values["C0"][0]["visible"] = ~values["C0"][0]["visible"]
    with pytest.raises(ValueError, match="different visibility"):
        d._sums(values, counts, pose)


def _branch():
    named = [("other", torch.ones(1)), (d.check.PREFIX + "conv.weight", torch.ones(2, 3)),
             (d.check.PREFIX + "out.weight", torch.zeros(2, 1))]
    checkpoint = {"student": {n: t + 0.2 for n, t in named}, "teacher": {n: t + 0.1 for n, t in named},
                  "optimizer": {"param_groups": [{"params": [0, 1, 2]}],
                                "state": {i: dict(step=torch.tensor(d.STEP), exp_avg=t+2, exp_avg_sq=t+3)
                                          for i, (_, t) in enumerate(named)}}}
    return named, checkpoint


def test_moments_use_delta_parameter_names():
    named, state = _branch()
    report = d._branch_state(named, state)
    assert set(report) == d.BRANCH
    check = report[named[1][0]]
    assert check["teacher_changed_elements"] == 6 and check["adam_first_l2"] == pytest.approx(3 * math.sqrt(6))
    assert check["teacher_displacement_l2"] == pytest.approx(.1 * math.sqrt(6))


@pytest.mark.parametrize("defect", ["initial", "duplicated", "ids", "badname", "negative", "nan", "wrong_step"])
def test_branch_rejects_stale_teacher_or_wrong_optimizer(defect):
    named, state = _branch()
    key, tensor = named[1]
    group, moments = state["optimizer"]["param_groups"][0], state["optimizer"]["state"][1]
    if defect == "initial":
        state["teacher"][key] = tensor
    elif defect == "duplicated":
        state["teacher"][key] = state["student"][key]
    elif defect == "ids":
        group["params"] = [0, 2, 1]
    elif defect == "badname":
        group["param_names"] = ["other"] * 3
    elif defect == "negative":
        moments["exp_avg_sq"][0] = -1
    elif defect == "nan":
        moments["exp_avg"][0] = float("nan")
    else:
        moments["step"] -= 1
    with pytest.raises(ValueError):
        d._branch_state(named, state)


@torch.no_grad()
def test_capture_taps_pre_sum_and_cleans_hooks_even_on_error():
    cfg = d.train.phase_config("train-start")
    model, _ = d.check.initialize(cfg)
    model.backbone.temporal_delta.out.weight.fill_(0.125)
    inp = d.check.synthetic_input()
    v = torch.ones(16, 40, dtype=torch.bool)
    v[:, 5] = False
    frame = d._capture(model, inp, v)
    encoded = model.encode(inp, v)
    assert torch.allclose(model.backbone.norm(frame["z"] + frame["delta"]), encoded.z)
    assert frame["delta"].abs().max() > 0
    assert torch.equal(frame["pred"], model.pose_head(d.latent_mean(encoded.z)))
    assert not frame["delta"][:, 5:9].any()
    with pytest.raises((ValueError, RuntimeError, IndexError)):
        d._capture(model, inp, v[:, :-1])
    for layer in (model.backbone.blocks[-1], model.backbone.temporal_delta):
        assert not layer._forward_hooks


def test_real_checkpoint_identity_required_before_deserialization(tmp_path):
    p = tmp_path / "checkpoint.pt"
    p.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="unexpected C0 checkpoint"):
        d._load("C0", None, p, "cpu")
    with pytest.raises(ValueError, match="CUDA"):
        d.diagnostics(p, p, device="cpu")


def test_replay_keys_follow_rank_order_and_refuse_changed_index(tmp_path, monkeypatch):
    names = tmp_path / "origin_sessions.json"
    names.write_text(json.dumps(["a", "b"]))
    monkeypatch.setattr(d.gate, "SESSIONS", d.R.sha256_file(names))
    metrics = tmp_path / "metrics.jsonl"
    origins = [[(i // 8) % 2, None, 100+i] for i in range(32)]
    metrics.write_text(json.dumps({"step": 1, "origin": origins}) + "\nnever decoded")
    result = d._first_keys(tmp_path)
    assert result[:2] == [("a", None, 100), ("a", None, 101)]
    assert result[8:10] == [("b", None, 108), ("b", None, 109)]
    metrics.write_text(json.dumps({"step": 2, "origin": origins}))
    with pytest.raises(ValueError, match="first training row"):
        d._first_keys(tmp_path)
    names.write_text(json.dumps(["b", "a"]))
    with pytest.raises(ValueError, match="session index"):
        d._first_keys(tmp_path)


def test_control_recipe_and_reference_match_archived_19618():
    reference = d.train.ROOT / "results/infra/backbone_delta_20261217/restart_20261226"
    b = reference / "bench_receipt.json"
    assert d.R.sha256_file(b) == d.BENCH
    counts = json.loads(b.read_bytes())["observations"]["gates"]["bench-resume"]["channel_changes"]
    assert sum(r["changed"]["n"] for r in counts) == 3416
    assert sum(r["stable"]["n"] for r in counts) == 479
    assert json.loads((reference/"train_start_receipt.json").read_bytes())["files"]["checkpoint.pt"]["sha256"] == d.PINS["DELTA"]
    cfg = d.train.phase_config("train-start")
    c0 = d.replace(cfg, model=d.replace(cfg.model, temporal_delta=False))
    recipe = d.check.checked_recipes()[1]["C0.19618.config.json"]
    assert d.R.config_to_dict(c0) == recipe


def test_preflight_reads_all_streams_and_detects_replay_drift(monkeypatch, tmp_path):
    from types import SimpleNamespace
    simulated = [(f"a/b/s{i}", 0, i) for i in range(32)]
    monkeypatch.setattr(d.train, "checked_inputs", lambda cfg: ("m", None, {}, 4.0, {}))
    monkeypatch.setattr(d.R, "load_index", lambda *args: [])
    monkeypatch.setattr(d, "_first_keys", lambda root: simulated.copy())
    monkeypatch.setattr(d.R.L, "to_model_inputs", lambda b: (None, torch.tensor([b.rank]), None))
    monkeypatch.setattr(d.R, "_to_device", lambda inp, mask, on, device: (inp, mask.to(device), on))

    def stream(*args, rank, segment):
        ix = range(8*rank, 8*rank+8)
        return [SimpleNamespace(index=0, rank=rank,
                                rows=[dict(dataset="a", subject="b", session=f"s{i}") for i in ix],
                                windows=[SimpleNamespace(trial=0, start=i, stop=i+4) for i in ix])]

    monkeypatch.setattr(d.R, "BatchStream", stream)
    panel = d.preflight(tmp_path / "checkpoint.pt")
    ranks = [dict(p, sums={}) for p in panel]
    d.require_same_panel(ranks, panel)
    for field in ("mask_sha256", "keys_sha256"):
        with pytest.raises(ValueError, match="panels differ"):
            d.require_same_panel(ranks[:-1] + [dict(ranks[-1], **{field: "changed"})], panel)
    simulated[-1] = simulated[0]
    with pytest.raises(ValueError, match="wrong origins for rank 3"):
        d.preflight(tmp_path / "checkpoint.pt")
