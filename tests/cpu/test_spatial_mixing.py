"""Numerical oracles for the early spatial ablation, independently of attention."""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from test_channel_codes import _dict
from test_contrastive_runtime import _config, _load, _same_nested
from test_pose_training import _pose_setup
from wearusfm.data import virtual_montage as vm
from wearusfm.ingest import camargo, capgmyo, emg2pose, hyser
from wearusfm.model import channel_codes as cc
from wearusfm.model.local_encoder import sets_to_tensors
from wearusfm.model.spatial_mixing import SpatialMixer
from wearusfm.training import run as R


def geometry(*montages):
    layouts = [cc.layout_from_montage(m) for m in montages]
    return sets_to_tensors(cc.pack_attention_sets([cc.attention_sets(m, 8) for m in layouts]))


def active():
    mixer = SpatialMixer()
    with torch.no_grad():
        mixer.gain.copy_(torch.atanh(torch.tensor([0.5, -0.5])))
    return mixer


def test_ring_wraparound_zero_is_a_measurement_and_missing_is_not_zero():
    ring = _dict(emg2pose.build_montage_metadata("u", "s", "left"))
    x = torch.zeros(16, 5)
    x[0] = 4
    x[15] = 6
    x[2] = 999  # two pitches away
    valid = torch.ones_like(x, dtype=torch.bool)
    valid[1, 1:3] = False
    valid[15, 2:4] = False
    valid[0, 4] = False
    x[~valid] = 0
    before = x.clone()
    y = active()(x, valid, geometry(ring), 0)
    torch.testing.assert_close(y[0], torch.tensor([4.5, 3., 4., 6., 0.]))
    assert torch.equal(x, before)


def test_packed_grid_corners_diagonals_qc_and_no_cross_montage():
    ring = _dict(emg2pose.build_montage_metadata("u", "s", "left"))
    grid = _dict(capgmyo.build_montage_metadata(1))
    sets = geometry(ring, grid)
    x = torch.zeros(128, 2)
    x[0], x[1], x[8], x[9] = 10., 4., 2., 500.
    valid = torch.ones_like(x, dtype=torch.bool)
    valid[8, 1] = False
    y = active()(x, valid, sets, 16)
    torch.testing.assert_close(y[0], torch.tensor([6.5, 7.]))
    torch.testing.assert_close(y[9, 0], torch.tensor(250.75))
    sets["index"][16, 1:5] = torch.tensor([0, -1, 16, 144])
    assert torch.equal(active()(x, valid, sets, 16)[0], x[0])


@pytest.mark.parametrize("stride,bipolar", [(1, False), (1, True), (2, False)])
def test_virtual_grid_uses_physical_pitch_and_per_destination_normalization(stride, bipolar):
    layout = [(name, i, j) for name in hyser.ARRAY_NAMES for i in range(1, 9) for j in range(1, 9)]
    source = _dict(hyser.build_montage_metadata(layout, 1, 1, "x"))
    spec = vm.VirtualSpec(p=1., p_bipolar=float(bipolar), shapes=((4, 4),), strides=(stride,))
    subgrid = vm.draw(source, np.ones(256, bool), spec, np.random.default_rng(42))
    assert subgrid.stride == stride and subgrid.kind == ("bip" if bipolar else "mono")
    # One impulse per channel gives the full mixing matrix, including edge weights.
    x = torch.eye(16)
    mixed = active()(x, torch.ones_like(x, dtype=torch.bool), geometry(subgrid.montage), 0)
    if stride == 2:
        # A two-pitch gap does not become a one-pitch edge after subsampling.
        assert torch.equal(mixed, x)
        return
    expected = torch.zeros_like(x)
    for i in range(16):
        r, c = divmod(i, 4)
        neighbors = [j for j in range(16) if abs(j // 4 - r) + abs(j % 4 - c) == 1]
        expected[i, i] = .5
        expected[i, neighbors] = .5 / len(neighbors)
    torch.testing.assert_close(mixed, expected)


def test_no_geometry_and_constant_signals():
    meta = _dict(camargo.build_montage_metadata(1, "d"))
    sets = geometry(meta)
    mixer = active()
    x = torch.randn(len(sets["index"]), 7)
    y = mixer(x, torch.ones_like(x, dtype=torch.bool), sets, 0)
    assert torch.equal(y, x)
    y.sum().backward()
    assert torch.equal(mixer.gain.grad, torch.zeros(2))
    ring = _dict(emg2pose.build_montage_metadata("u", "s", "left"))
    x = torch.randn(1, 11).expand(16, -1)
    assert torch.equal(mixer(x, torch.ones_like(x, dtype=torch.bool), geometry(ring), 0), x)


def test_channel_order_does_not_change_physical_neighbor_pairs():
    ring = _dict(emg2pose.build_montage_metadata("u", "s", "left"))
    permuted = copy.deepcopy(ring)
    perm = torch.randperm(16, generator=torch.Generator().manual_seed(91))
    permuted["groups"][0]["channels"] = [ring["groups"][0]["channels"][i] for i in perm]
    x = torch.randn(16, 5)
    valid = torch.ones_like(x, dtype=torch.bool)
    mixer = active()
    y = mixer(x, valid, geometry(ring), 0)
    assert torch.equal(y[perm], mixer(x[perm], valid, geometry(permuted), 0))


def test_recipe_and_cli(monkeypatch):
    from scripts import train_jepa
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from spatial_mixing_check import paired_configs
    base, cfg = paired_configs()
    folder = root / "results/infra/spatial_mixing_20261227"
    recipe = (folder / "config_49046.json").read_bytes()
    assert hashlib.sha256(recipe).hexdigest() == json.loads((folder / "initial_cpu.json").read_bytes())["candidate_recipe_sha256"]
    assert R.config_to_dict(cfg) == json.loads(recipe)
    assert replace(cfg, model=replace(cfg.model, spatial_mixing=False)) == base
    assert cfg.contrastive["arm"] == "C0" and cfg.schedule.total_steps == cfg.max_steps == 49046
    args = ["--preset", "30m", "--manifest", "manifest", "--out-dir", "unused", "--root", "unused", "--spatial-mixing"]
    assert train_jepa.build_config(train_jepa.build_parser().parse_args(args)).model.spatial_mixing
    with pytest.raises(ValueError, match="temporal_delta"):
        train_jepa.build_config(train_jepa.build_parser().parse_args(args + ["--temporal-delta"]))


def test_training_restarts_exactly_and_updates_ema(tmp_path):
    root, manifest, pose_root = _pose_setup(tmp_path)
    cfg = _config(pose_root, "C0")
    cfg = replace(cfg, model=replace(cfg.model, window_ms=100., tokenizer_activation="gelu",
                                     spatial_mixing=True, grad_checkpoint=True),
                  jepa=replace(cfg.jepa, masked_loss_radius=0))
    for folder, steps in (("continuous", 4), ("split", 2), ("split", 4)):
        summary = R.train(replace(cfg, max_steps=steps), manifest, [root], tmp_path / folder, log=lambda _: None)
        assert summary["stopped"] == "max_steps" and summary["steps"] == steps
    a, b = (_load(tmp_path / name) for name in ("continuous", "split"))
    for field in ("student", "teacher", "optimizer", "contrastive_state"):
        _same_nested(a[field], b[field])
    for field in ("student", "teacher"):
        assert a[field]["tokenizer.spatial_mixer.gain"][0].abs() > 0
