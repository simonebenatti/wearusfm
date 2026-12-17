"""Temporal residual, including the C0 trainer path with synthetic signals."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from test_contrastive_runtime import _config, _load, _same_nested
from test_pose_training import _pose_setup
from test_tokenizer_activation import CFG, inputs
from wearusfm.model.backbone import TemporalBackbone, TemporalDelta
from wearusfm.model.fm import WearUsFM
from wearusfm.model.pose_head import latent_mean
from wearusfm.training import run as R


def active_path():
    path = TemporalDelta(16)
    with torch.no_grad():
        path.out.weight.copy_(torch.eye(16, 64))
    return path


def test_local_path_matches_explicit_slots_and_never_uses_future_or_crosses_gaps():
    x = torch.randn(2, 14, 3, 16, generator=torch.Generator().manual_seed(7))
    valid = torch.ones(2, 14, dtype=torch.bool)
    valid[0, 5] = False
    valid[0, 12:] = False
    pos = torch.arange(14).repeat(2, 1)
    pos[1, 6:] += 1
    path = active_path()
    actual = path(x, valid, pos)
    # Independent reference, no convolution or vectorized mask construction.
    expected = torch.zeros_like(x)
    for sample, times in enumerate(([3, 4, 9, 10, 11], [3, 4, 5, 9, 10, 11, 12, 13])):
        for t in times:
            for slot in range(3):
                a, b, c, d = x[sample, t-3:t+1, slot]
                dx = torch.stack((b-a, c-b, d-c), dim=1)
                hidden = (path.conv.weight * dx).sum((1, 2))
                expected[sample, t, slot] = path.out.weight @ F.gelu(hidden)
    torch.testing.assert_close(actual, expected)
    assert actual[1, -1].abs().sum() > 0
    assert not path(x[:, :1].expand_as(x), valid, pos).count_nonzero()
    perturbed = x.clone()
    perturbed[0, 5] = 100
    assert torch.equal(actual, path(perturbed, valid, pos))
    # Vectorized CPU GELU can change the last bit of adjacent entries when
    # extreme future values are present. Check exact support via gradients.
    perturbed[:, 10:] += 37 * x[:, 10:]
    torch.testing.assert_close(actual[:, :10], path(perturbed, valid, pos)[:, :10], rtol=0, atol=2e-7)
    x.requires_grad_()
    path(x, valid, pos)[0, 9, 1].sum().backward()
    assert x.grad.abs().sum(dim=-1).nonzero().tolist() == [[0, t, 1] for t in range(6, 10)]


@pytest.mark.parametrize("p", [1, 2, 3, 7])
def test_short_and_fully_hidden_inputs_stay_in_ddp_graph(p):
    x = torch.randn(2, p, 3, 16, requires_grad=True)
    pos = torch.arange(p).expand(2, p)
    valid = torch.full((2, p), p < 4)
    path = active_path()
    y = path(x, valid, pos)
    assert y.shape == x.shape and not y.count_nonzero()
    y.sum().backward()
    for t in (x, *path.parameters()):
        assert t.grad is not None and not t.grad.count_nonzero()


@pytest.mark.parametrize("checkpoint", [False, True])
def test_global_parity_then_both_layers_learn(checkpoint):
    torch.manual_seed(14)
    base = TemporalBackbone(16, 4, 2)
    rng = torch.get_rng_state()
    torch.manual_seed(14)
    candidate = TemporalBackbone(16, 4, 2, temporal_delta=True)
    assert torch.equal(rng, torch.get_rng_state())
    candidate.grad_checkpoint = checkpoint
    first = torch.randn(2, 10, 3, 16, requires_grad=True)
    second = first.detach().clone().requires_grad_()
    weights = torch.randn_like(first)
    y, z = base(first), candidate(second)
    assert torch.equal(y, z)
    (y * weights).mean().backward()
    (z * weights).mean().backward()
    assert torch.equal(first.grad, second.grad)
    for key, par in base.named_parameters():
        assert torch.equal(par.grad, candidate.get_parameter(key).grad)
    branch = candidate.temporal_delta
    assert branch.out.weight.grad.abs().sum() > 0
    assert not branch.conv.weight.grad.count_nonzero()
    torch.optim.AdamW(branch.parameters(), lr=1e-3).step()
    candidate.zero_grad(set_to_none=True)
    updated = candidate(second)
    assert not torch.equal(z[:, -1], updated[:, -1])
    assert torch.equal(z[:, :3], updated[:, :3])
    (updated * weights).mean().backward()
    assert torch.isfinite(branch.conv.weight.grad).all() and branch.conv.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("fs", [200., 2000.])
def test_raw_hidden_samples_do_not_leak_and_pose_reaches_branch(fs):
    cfg = replace(CFG, pose_head=True, tokenizer_activation="gelu", temporal_delta=True)
    model = WearUsFM(cfg).eval()
    path = model.backbone.temporal_delta
    with torch.no_grad():
        path.out.weight.copy_(torch.eye(16, 64))
        model.pose_head.out.weight.copy_(torch.eye(20, 16))
    inp = inputs(fs)
    visible = torch.ones(8, 40, dtype=torch.bool)
    visible[:, 7:11] = False
    visible[:3, 18:25] = False
    altered = inp.signals[0].clone()
    altered[(~visible).repeat_interleave(int(fs / 40), dim=1)] += 500
    z = model.encode(inp, visible).z
    assert torch.equal(z, model.encode(replace(inp, signals=[altered]), visible).z)
    pred = model.pose_head(latent_mean(z))
    assert pred.shape == (1, 40, 20)
    pred[..., 0].sum().backward()
    for param in path.parameters():
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0


def test_cli_and_architecture_guards():
    from scripts import train_jepa

    args = ["--preset", "30m", "--manifest", "manifest", "--out-dir", "unused", "--root", "unused"]

    def config(extra):
        return train_jepa.build_config(train_jepa.build_parser().parse_args(args + extra))

    old, new = config([]), config(["--temporal-delta"])
    assert "temporal_delta" not in R.config_to_dict(old)["model"]
    assert R.config_to_dict(new)["model"]["temporal_delta"] is True
    for a, b in ((old, new), (new, old)):
        R._check_resume_recipe(a, {"config": R.config_to_dict(a)})
        with pytest.raises(ValueError, match="model"):
            R._check_resume_recipe(a, {"config": R.config_to_dict(b)})
    with pytest.raises(ValueError, match="temporal_delta"):
        replace(CFG, temporal_delta="False")


def test_recorded_recipe_has_one_change_and_a_single_schedule(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from backbone_delta_check import paired_configs
    from wearusfm.training.contrastive_objectives import ContrastiveConfig

    folder = root / "results/infra/backbone_delta_20261217"
    expected = json.loads((folder / "initial_cpu.json").read_bytes())
    recipe = (folder / "config_49046.json").read_bytes()
    assert hashlib.sha256(recipe).hexdigest() == expected["candidate_recipe_sha256"]
    control, candidate = paired_configs()
    assert json.loads(recipe) == R.config_to_dict(candidate)
    assert replace(candidate, model=replace(candidate.model, temporal_delta=False)) == control
    assert candidate.max_steps == candidate.schedule.total_steps == 49046
    assert candidate.schedule.decay_start == 39237
    assert candidate.schedule.keep_checkpoints == (5000, 19618)
    assert candidate.warmup_steps == 1962
    obj = ContrastiveConfig(**candidate.contrastive)
    assert obj.arm == "C0" and obj.weights(19617) == obj.weights(49045) == (0., 0.)


def test_c0_training_ema_and_split_resume(tmp_path):
    root, manifest, pose_root = _pose_setup(tmp_path)
    base = _config(pose_root, "C0")
    cfg = replace(base, model=replace(base.model, window_ms=100., tokenizer_activation="gelu",
                                      temporal_delta=True, grad_checkpoint=True),
                  jepa=replace(base.jepa, masked_loss_radius=0))
    for folder, steps in (("continuous", 4), ("split", 2), ("split", 4)):
        summary = R.train(replace(cfg, max_steps=steps), manifest, [root], tmp_path / folder, log=lambda _: None)
        assert summary["stopped"] == "max_steps" and summary["steps"] == steps
    a, b = (_load(tmp_path / name) for name in ("continuous", "split"))
    for name in ("student", "teacher", "optimizer", "contrastive_state"):
        _same_nested(a[name], b[name])
    for name in ("student", "teacher"):
        assert a[name]["backbone.temporal_delta.out.weight"].abs().sum() > 0
        assert a[name]["pose_head.out.weight"].abs().sum() > 0
