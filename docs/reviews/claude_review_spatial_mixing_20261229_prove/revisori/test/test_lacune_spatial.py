"""Test aggiuntivi proposti: coprono i mutanti sopravvissuti. Solo segnali sintetici."""
from dataclasses import replace
import math

import numpy as np
import pytest
import torch

from test_channel_codes import _dict
from test_spatial_mixing import active, geometry
from test_spatial_mixing_integration import T100_G, _packed
from wearusfm.ingest import emg2pose
from wearusfm.model import channel_codes as cc
from wearusfm.model.fm import WearUsFM


def spatial_model(gain=(0.7, -0.6)):
    torch.manual_seed(3)
    model = WearUsFM(replace(T100_G, spatial_mixing=True)).eval()
    with torch.no_grad():
        model.tokenizer.spatial_mixer.gain.copy_(torch.tensor(gain))
    return model


def at_frontend(model, inp, visible=None):
    seen = []
    hook = model.tokenizer.frontend.register_forward_pre_hook(lambda m, a: seen.append(a[0][0].detach().clone()))
    try:
        with torch.no_grad():
            enc = model.encode(inp, visible)
    finally:
        hook.remove()
    return seen, enc


def with_tail():
    inp = _packed()
    g = torch.Generator().manual_seed(11)
    # 2000 Hz: 8 patches + 13 samples; 1000 Hz: 6 patches + 7 samples
    return replace(inp, signals=[torch.randn(16, 413, generator=g), torch.randn(inp.counts[1], 157, generator=g)]), (400, 150)


def oracle(x, neighbors, keep, gain):
    """Triple loop, independent of the packed sets."""
    y = x.clone()
    for i, near in enumerate(neighbors):
        for t in range(x.shape[1]):
            js = [j for j in near if keep[j, t]] if keep[i, t] else []
            if js:
                y[i, t] = x[i, t] + math.tanh(gain) * sum(float(x[i, t] - x[j, t]) for j in js) / len(js)
    return y


@pytest.mark.parametrize("masked", [False, True])
def test_final_incomplete_patch_is_untouched_and_kept(masked):  # mutanti 07, 23
    model, (inp, ends) = spatial_model(), with_tail()
    visible = torch.rand(sum(inp.counts), 8, generator=torch.Generator().manual_seed(2)) > .4 if masked else None
    seen, _ = at_frontend(model, inp, visible)
    for y, x, end in zip(seen, inp.signals, ends):
        assert y.shape == x.shape and not torch.equal(y[:, :end], x[:, :end])
        if end == 400:  # the longest sample has no padded patch after its own grid
            assert torch.equal(y[:, end:], x[:, end:])
    if not masked:
        assert torch.equal(seen[1][:, 150:], inp.signals[1][:, 150:])


@pytest.mark.parametrize("masked", [False, True])
def test_runtime_qc_is_enforced_even_if_the_sets_list_the_channel(masked):  # mutanti 20, 21
    model, inp = spatial_model(), _packed()
    qc = inp.qc_valid.clone()
    qc[1] = False  # not reflected in the packed sets
    inp = replace(inp, qc_valid=qc)
    visible = torch.ones(sum(inp.counts), 8, dtype=torch.bool) if masked else None
    seen, _ = at_frontend(model, inp, visible)
    signals = [x.clone() for x in inp.signals]
    signals[0][1] += 1000
    again, _ = at_frontend(model, replace(inp, signals=signals), visible)
    others = [i for i in range(16) if i != 1]
    assert torch.equal(seen[0][others], again[0][others])
    assert torch.equal(seen[0][1], inp.signals[0][1])  # a rejected destination is not mixed


@pytest.mark.parametrize("masked", [False, True])
def test_encode_equals_a_triple_loop_on_ring_and_grid(masked):
    model, (inp, ends) = spatial_model(), with_tail()
    visible = torch.ones(sum(inp.counts), 8, dtype=torch.bool)
    if masked:
        visible = torch.rand(sum(inp.counts), 8, generator=torch.Generator().manual_seed(2)) > .4
    seen, _ = at_frontend(model, inp, visible if masked else None)
    ring = [[(i - 1) % 16, (i + 1) % 16] for i in range(16)]
    # capgmyo: eight 8x2 blocks; the layout is read from the independent relative geometry
    from wearusfm.ingest import capgmyo
    rel = cc.relative_geometry(cc.layout_from_montage(_dict(capgmyo.build_montage_metadata(1))))
    n = inp.counts[1]
    grid = [[j for j in range(n) if rel["grid"][i, j] and abs(rel["d_row"][i, j]) + abs(rel["d_col"][i, j]) == 1] for i in range(n)]
    for k, (near, fs, gain, end) in enumerate(zip((ring, grid), (2000, 1000), (.7, -.6), ends)):
        a = 0 if k == 0 else 16
        per = int(fs * .025)
        keep = visible[a:a + inp.counts[k]].repeat_interleave(per, 1)[:, :end]
        x = inp.signals[k][:, :end] * keep
        torch.testing.assert_close(seen[k][:, :end], oracle(x, near, keep, gain), atol=1e-5, rtol=1e-5)


def test_pair_type_is_checked_not_only_the_distance():  # mutante 05
    sets = geometry(_dict(emg2pose.build_montage_metadata("u", "s", "left")))
    x = torch.randn(16, 3)
    ok = torch.ones_like(x, dtype=torch.bool)
    sets["pair_type"][0, 1:] = cc.PAIR_SET  # the distance stays 1
    y = active()(x, ok, sets, 0)
    assert torch.equal(y[0], x[0]) and not torch.equal(y[1:], x[1:])


def test_last_full_patch_is_mixed_when_the_division_is_not_exact():  # mutante 32
    # durations where n / fs / 0.025 falls just below an integer
    cases = [(fs, p) for fs in (200., 1000., 2000., 2048., 2222.) for p in range(4, 60)
             if (n := math.ceil(p * .025 * fs - 1e-9)) and math.floor(n / fs / .025) == p - 1 and math.floor(n / fs / .025 + 1e-9) == p]
    assert cases
    fs, p = cases[0]
    n = math.ceil(p * .025 * fs - 1e-9)
    model, inp = spatial_model(), _packed()
    inp = replace(inp, signals=[torch.randn(16, n), torch.randn(inp.counts[1], n)], fs=[fs, fs])
    seen, enc = at_frontend(model, inp)
    assert enc.z.shape[1] == p and (seen[0][:, -1] != inp.signals[0][:, -1]).all()


@pytest.mark.parametrize("fs", [1000., 2048.])
def test_no_gradient_reaches_a_hidden_sample_ring_and_grid(fs):
    model, inp = spatial_model(), _packed()
    n, p = math.ceil(fs * .6), 24
    x = [torch.randn(c, n, generator=torch.Generator().manual_seed(c), requires_grad=True) for c in inp.counts]
    visible = torch.rand(sum(inp.counts), p, generator=torch.Generator().manual_seed(4)) > .5
    model.encode(replace(inp, signals=x, fs=[fs, fs]), visible).z.square().sum().backward()
    bounds = np.array([math.ceil(k * fs / 40 - 1e-9) for k in range(p + 1)])
    patch = torch.from_numpy(np.searchsorted(bounds, np.arange(n), side="right") - 1)
    a = 0
    for s in x:
        vis = visible[a:a + len(s)]; a += len(s)
        inside = patch < p
        hidden = ~vis[:, patch[inside]]
        assert not s.grad[:, inside][hidden].count_nonzero() and s.grad[:, inside][~hidden].count_nonzero()


def test_optimizer_state_dtype_and_ddp_single_process_sparse_only(tmp_path):
    """One gloo process: a reducer with find_unused_parameters=False must finish with no metric edges at all."""
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from test_spatial_mixing import camargo
    from wearusfm.model.spatial_mixing import SpatialMixer
    sets = geometry(_dict(camargo.build_montage_metadata(1, "d")))
    n = len(sets["index"])
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1)
    try:
        ddp = DDP(SpatialMixer(), find_unused_parameters=False)
        x = torch.randn(n, 5)
        for _ in range(3):  # the unused-parameter error appears at the next forward
            ddp.zero_grad()
            ddp(x, torch.ones_like(x, dtype=torch.bool), sets, 0).sum().backward()
            assert torch.equal(ddp.module.gain.grad, torch.zeros(2))
    finally:
        dist.destroy_process_group()


def test_foreign_and_self_indices_are_rejected_even_at_unit_distance():  # mutanti 28, 29
    ring = _dict(emg2pose.build_montage_metadata("u", "s", "left"))
    x = torch.randn(16, 3, generator=torch.Generator().manual_seed(1))
    ok = torch.ones_like(x, dtype=torch.bool)
    for bad in (32, 16):  # first channel of the NEXT sample; the destination itself
        sets = geometry(ring, ring, ring)
        near = int(sets["index"][16, 1]) - 16
        sets["index"][16, 2] = bad
        assert abs(float(sets["dist"][16, 2]) - 1) < 1e-5  # otherwise the distance check hides the index check
        y = active()(x, ok, sets, 16)
        torch.testing.assert_close(y[0], x[0] + .5 * (x[0] - x[near]))


def test_small_grid_with_padding_uses_the_grid_gain():  # mutante 33
    sets = {"index": torch.tensor([[0, 1, -1, -1, -1], [1, 0, -1, -1, -1]]),
            "pair_type": torch.tensor([[0, 2, -1, -1, -1]] * 2), "dist": torch.tensor([[0., 1.] + [float("nan")] * 3] * 2)}
    x = torch.tensor([[1.], [3.]])
    torch.testing.assert_close(active()(x, torch.ones_like(x, dtype=torch.bool), sets, 0), torch.tensor([[2.], [2.]]))
