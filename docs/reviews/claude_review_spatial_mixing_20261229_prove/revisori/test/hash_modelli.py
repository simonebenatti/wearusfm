"""Uscite di forward_layers ed encode per modelli SENZA mixer: hash dei byte. Si lancia due volte (PYTHONPATH base / candidato)."""
import hashlib, json, sys
from dataclasses import fields
from pathlib import Path
import torch, wearusfm
print("import", wearusfm.__file__, file=sys.stderr)
torch.use_deterministic_algorithms(True)
from test_channel_codes import _dict
from wearusfm.harness.channel_readout import forward_layers
from wearusfm.ingest import capgmyo, emg2pose
from wearusfm.model import channel_codes as CC
from wearusfm.model.channel_identity import codes_to_tensors
from wearusfm.model.fm import FMConfig, ModelInputs, WearUsFM
from wearusfm.model.local_encoder import sets_to_tensors
def h(t): return hashlib.sha256(str((t.dtype, tuple(t.shape))).encode() + t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:20] if t.dtype != torch.bool else hashlib.sha256(t.numpy().tobytes()).hexdigest()[:20]
def packed():
    ms = [_dict(emg2pose.build_montage_metadata("a", "b", "left")), _dict(capgmyo.build_montage_metadata(1))]
    ls = [CC.layout_from_montage(m) for m in ms]; counts = [l.n_channels for l in ls]
    g = torch.Generator().manual_seed(7)
    qc = torch.ones(sum(counts), dtype=torch.bool); qc[[3, 40, 41]] = False
    return ModelInputs([torch.randn(c, n, generator=g) for c, n in zip(counts, [413, 150])], [2000., 1000.],
        codes_to_tensors(CC.pack_codes([CC.anatomy_codes(m) for m in ms])), sets_to_tensors(CC.pack_attention_sets([CC.attention_sets(l, 8) for l in ls])), counts, qc)
small = dict(dim=16, n_heads=4, k_latents=4, local_layers=1, backbone_layers=1, decoder_layers=1, muscle_dropout=0.4)
raw = json.loads(Path("results/infra/spatial_mixing_20261227/config_49046.json").read_text())["model"]; raw.pop("spatial_mixing")
CFGS = {"T100-G_piccolo": dict(small, window_ms=100., tokenizer_activation="gelu", pose_head=True, multiscale_anchor=True),
        "storico_identity_25ms": dict(small), "storico_identity_100ms": dict(small, window_ms=100.),
        "logsquare": dict(small, window_ms=100., tokenizer_activation="identity", tokenizer_logsquare=True),
        "delta": dict(small, window_ms=100., tokenizer_activation="gelu", temporal_delta=True),
        "T100-G_30M_ricetta": raw}
out = {}
for name, kw in CFGS.items():
    try: cfg = FMConfig(**kw)
    except ValueError as e:
        out[name] = "config rifiutata: " + str(e); continue
    torch.manual_seed(0); m = WearUsFM(cfg).eval(); inp = packed()
    vis = torch.rand(sum(inp.counts), m.n_patches(inp), generator=torch.Generator().manual_seed(5)) > .5
    r = {}
    with torch.no_grad():
        enc, dec = forward_layers(m, inp)
        em = m.encode(inp, vis)
        with torch.autocast("cpu", dtype=torch.bfloat16): ea, da = forward_layers(m, inp)
    for tag, e in (("forward_layers", enc), ("encode_mascherato", em), ("forward_layers_bf16", ea)):
        for f in fields(e): r[f"{tag}.{f.name}"] = h(getattr(e, f.name))
        assert torch.isfinite(e.z).all()
    r["dec"], r["dec_bf16"] = h(dec), h(da); assert dec.count_nonzero()
    r["rng_dopo"] = h(torch.get_rng_state()); r["stato"] = hashlib.sha256("".join(k + h(v) for k, v in m.state_dict().items()).encode()).hexdigest()[:20]
    out[name] = r
    m.zero_grad()
print(json.dumps(out, indent=1))
