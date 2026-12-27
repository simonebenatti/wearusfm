"""SPATIAL in the real T100-G path, on synthetic signals with actual montage metadata."""
from dataclasses import replace

import pytest
import torch

from test_channel_codes import _dict
from test_contrastive_runtime import _config
from test_tokenizer_activation import CFG, inputs
from wearusfm.harness import checkpoint_config
from wearusfm.ingest import capgmyo, emg2pose
from wearusfm.model import channel_codes as CC
from wearusfm.model.channel_identity import codes_to_tensors
from wearusfm.model.fm import FMConfig, ModelInputs, WearUsFM
from wearusfm.model.local_encoder import sets_to_tensors
from wearusfm.model.pose_head import latent_mean
from wearusfm.training import run as R
from wearusfm.training.contrastive_objectives import attach_contrastive_head


T100_G = replace(CFG, tokenizer_activation="gelu", pose_head=True, multiscale_anchor=True)


def _packed():
    montages = [_dict(emg2pose.build_montage_metadata("u", "s", "left")), _dict(capgmyo.build_montage_metadata(1))]
    layouts = [CC.layout_from_montage(m) for m in montages]
    codes = CC.pack_codes([CC.anatomy_codes(m) for m in montages])
    sets = CC.pack_attention_sets([CC.attention_sets(layout, 8) for layout in layouts])
    counts = [layout.n_channels for layout in layouts]
    rng = torch.Generator().manual_seed(7)
    signals = [torch.randn(c, n, generator=rng) for c, n in zip(counts, [400, 150])]
    return ModelInputs(signals, [2000., 1000.], codes_to_tensors(codes), sets_to_tensors(sets),
                       counts, torch.ones(sum(counts), dtype=torch.bool))


def test_zero_gain_preserves_c0_and_both_topologies_receive_pose_gradients():
    torch.manual_seed(0)
    base = attach_contrastive_head(WearUsFM(T100_G)).eval()
    rng = torch.get_rng_state()
    torch.manual_seed(0)
    candidate = attach_contrastive_head(WearUsFM(replace(T100_G, spatial_mixing=True))).eval()
    assert torch.equal(rng, torch.get_rng_state())
    old, new = base.state_dict(), candidate.state_dict()
    assert not any("spatial_mixer" in key for key in old)
    assert new.keys() - old.keys() == {"tokenizer.spatial_mixer.gain"}
    assert all(torch.equal(value, new[key]) for key, value in old.items())
    gain = candidate.tokenizer.spatial_mixer.gain
    assert gain.requires_grad and torch.equal(gain, torch.zeros(2))
    inp = _packed()
    mask = torch.ones(sum(inp.counts), 8, dtype=torch.bool)
    mask[inp.counts[0]:, 6:] = False  # shorter grid sample
    mask[::3, 2:4] = False
    for visible in (None, mask):
        with torch.no_grad():
            ref = base.encode(inp, visible)
        enc = candidate.encode(inp, visible)
        assert torch.equal(enc.local, ref.local) and torch.equal(enc.z, ref.z)
    # A zero-initialized PoseHead blocks encoder gradients until its first update.
    with torch.no_grad():
        candidate.pose_head.out.weight.copy_(torch.eye(20, T100_G.dim))
    predictions = candidate.pose_head(latent_mean(enc.z))
    predictions[:, :6, 0].sum().backward()
    assert gain.grad is not None and torch.isfinite(gain.grad).all() and (gain.grad != 0).all()


@pytest.mark.parametrize("fs", [200, 2000, 2048])
@torch.no_grad()
def test_active_mixer_cannot_expose_hidden_samples_before_filtering(fs):
    torch.manual_seed(3)
    model = WearUsFM(replace(T100_G, spatial_mixing=True)).eval()
    model.tokenizer.spatial_mixer.gain.fill_(0.7)
    inp = inputs(fs)
    visible = torch.ones(8, 40, dtype=torch.bool)
    visible[:, 7:11] = False
    visible[0, 18:25] = False
    # Independent integer oracle for 25 ms bins, including fractional samples per bin.
    hidden = ~visible[:, torch.arange(fs) * 40 // fs]
    changed = inp.signals[0].clone()
    changed[hidden] += 500
    observed = []
    hook = model.tokenizer.frontend.register_forward_pre_hook(lambda module, args: observed.append(args[0][0].clone()))
    try:
        original = model.encode(inp, visible)
        perturbed = model.encode(replace(inp, signals=[changed]), visible)
    finally:
        hook.remove()
    assert not observed[0][hidden].count_nonzero()  # visible neighbors cannot refill a hidden destination
    assert not torch.equal(observed[0][~hidden], inp.signals[0][~hidden])
    assert torch.equal(observed[0], observed[1]) and torch.equal(original.z, perturbed.z)


def test_spatial_config_serialization_and_resume_guards(tmp_path):
    base = replace(_config(tmp_path, "C0"), model=T100_G)
    candidate = replace(base, model=replace(base.model, spatial_mixing=True))
    old, new = R.config_to_dict(base), R.config_to_dict(candidate)
    assert "spatial_mixing" not in old["model"]
    assert new == {**old, "model": {**old["model"], "spatial_mixing": True}}
    assert checkpoint_config.model_fields({**old["model"], "spatial_mixing": False}) == old["model"]
    for cfg, own, other in ((base, old, new), (candidate, new, old)):
        assert FMConfig(**own["model"]) == cfg.model
        assert checkpoint_config.loaded_model_fields(cfg.model) == own["model"]
        assert checkpoint_config.full_model_schema(own["model"])
        R._check_resume_recipe(cfg, {"config": own})
        with pytest.raises(ValueError, match="model"):
            R._check_resume_recipe(cfg, {"config": other})
    with pytest.raises(ValueError):
        replace(candidate.model, temporal_delta=True)
    with pytest.raises(ValueError):
        replace(base.model, spatial_mixing="False")


@torch.no_grad()
def test_per_channel_readout_does_not_skip_early_mixing():
    from wearusfm.harness.channel_readout import forward_layers

    model = WearUsFM(replace(T100_G, spatial_mixing=True)).eval()
    inp = inputs(200.)
    baseline = model.encode(inp).z
    model.tokenizer.spatial_mixer.gain.fill_(0.7)
    enc, _ = forward_layers(model, inp)
    assert not torch.equal(enc.z, baseline)
    assert torch.equal(enc.z, model.encode(inp).z)
