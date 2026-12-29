"""Verifica indipendente del revisore sui punti che decidono il verdetto (candidato 46f85e29).

Solo CPU, segnali sintetici, metadati dei montaggi costruiti dal codice di ingest. Nessun dato reale.
Uso: PYTHONPATH=<wt>/src:<wt>/scripts:<wt>/tests/cpu python verifica_claude.py
"""
import json
import math
from dataclasses import replace
from pathlib import Path

import torch

import wearusfm
from test_channel_codes import _dict
from test_tokenizer_activation import CFG
from wearusfm.ingest import capgmyo, emg2pose
from wearusfm.model import channel_codes as CC
from wearusfm.model.channel_identity import codes_to_tensors
from wearusfm.model.fm import ModelInputs, WearUsFM
from wearusfm.model.local_encoder import sets_to_tensors
from wearusfm.model.pose_head import latent_mean
from wearusfm.model.spatial_mixing import SpatialMixer
from wearusfm.training import run as R

print("pacchetto:", wearusfm.__file__)
torch.set_num_threads(1)
T100_G = replace(CFG, tokenizer_activation="gelu", pose_head=True, multiscale_anchor=True)


def matrice(mixer, sets, n, offset=0):
    """Matrice del filtro misurata con impulsi unitari, tutti i punti disponibili."""
    eye = torch.eye(n, dtype=torch.float64)[:, :, None]  # canale di ingresso -> una colonna per impulso
    out = [mixer(eye[:, j], torch.ones(n, 1, dtype=torch.bool), sets, offset)[:, 0] for j in range(n)]
    return torch.stack(out, dim=1)


# ---------------------------------------------------------------- 1) famiglia sull'anello da 16 di emg2pose
montage = _dict(emg2pose.build_montage_metadata("u", "s", "left"))
layout = CC.layout_from_montage(montage)
sets = sets_to_tensors(CC.pack_attention_sets([CC.attention_sets(layout, 8)]))
n = layout.n_channels
A = torch.zeros(n, n, dtype=torch.float64)
for i in range(n):
    A[i, (i - 1) % n] = A[i, (i + 1) % n] = 0.5
print("\n1) anello emg2pose, canali", n)
for a in (-4.0, -0.55, 0.0, 0.31, 0.55, 4.0):
    mixer = SpatialMixer().double()
    with torch.no_grad():
        mixer.gain.fill_(a)
        W = matrice(mixer, sets, n)
    t = math.tanh(a)
    atteso = torch.eye(n, dtype=torch.float64) + t * (torch.eye(n, dtype=torch.float64) - A)
    autovalori = torch.linalg.eigvalsh((W + W.T) / 2)
    k = torch.arange(n // 2 + 1, dtype=torch.float64)
    formula = 1 + t * (1 - torch.cos(2 * math.pi * k / n))
    print(f"  a={a:+.2f} tanh={t:+.4f}  scarto dalla formula I+t(I-A)={float((W - atteso).abs().max()):.1e}"
          f"  somma righe-1={float((W.sum(1) - 1).abs().max()):.1e}"
          f"  autovalori min/max={float(autovalori.min()):+.4f}/{float(autovalori.max()):+.4f}"
          f"  formula min/max={float(formula.min()):+.4f}/{float(formula.max()):+.4f}"
          f"  vicino/proprio={float(W[0, 1] / W[0, 0]):+.4f}")
print("  rapporto vicino/proprio = -t/(2(1+t)) per vicino; la laplaciana x - media vorrebbe peso proprio 1,"
      " somma righe 0: con somma righe sempre 1 non e' raggiungibile")

# ---------------------------------------------------------------- 2) griglie: passo 1 attivo, passo 2 identita'
grid = _dict(capgmyo.build_montage_metadata(1))
gl = CC.layout_from_montage(grid)
gs = sets_to_tensors(CC.pack_attention_sets([CC.attention_sets(gl, 8)]))
mixer = SpatialMixer().double()
with torch.no_grad():
    mixer.gain.copy_(torch.tensor([0.0, 0.55], dtype=torch.float64))
    Wg = matrice(mixer, gs, gl.n_channels)
vicini = ((Wg - torch.diag(torch.diagonal(Wg))).abs() > 1e-12).sum(1)
print("\n2) griglia capgmyo, canali", gl.n_channels, " vicini usati per canale (conteggio: quanti canali):",
      {int(v): int((vicini == v).sum()) for v in vicini.unique()},
      " somma righe-1 max", f"{float((Wg.sum(1) - 1).abs().max()):.1e}")
kind, dist = gs["pair_type"], gs["dist"]
print("   coppie di griglia con distanza 1:", int(((kind == CC.PAIR_GRID) & ((dist - 1).abs() <= 1e-5)).sum()),
      " con distanza 2:", int(((kind == CC.PAIR_GRID) & ((dist - 2).abs() <= 1e-5)).sum()))
# sottogriglie virtuali di Hyser (il loader le estrae con passo 1 o 2): con il codice vero dei montaggi virtuali
import numpy as np
from wearusfm.data import virtual_montage as vm
from wearusfm.ingest import hyser
source = _dict(hyser.build_montage_metadata([(name, i, j) for name in hyser.ARRAY_NAMES for i in range(1, 9) for j in range(1, 9)], 1, 1, "x"))
for stride in (1, 2):
    spec = vm.VirtualSpec(p=1., p_bipolar=0., shapes=((4, 4),), strides=(stride,))
    peggiore, usati = 0.0, set()
    for seed in range(40):
        sub = vm.draw(source, np.ones(256, bool), spec, np.random.default_rng(seed))
        sl = CC.layout_from_montage(sub.montage)
        ss = sets_to_tensors(CC.pack_attention_sets([CC.attention_sets(sl, 8)]))
        with torch.no_grad():
            Ws = matrice(mixer, ss, sl.n_channels)
        peggiore = max(peggiore, float((Ws - torch.eye(sl.n_channels, dtype=torch.float64)).abs().max()))
        usati |= set(((Ws - torch.diag(torch.diagonal(Ws))).abs() > 1e-12).sum(1).tolist())
    print(f"   Hyser, sottogriglia 4x4 monopolare a passo {stride}, 40 estrazioni: scarto massimo dall'identita' {peggiore:.3f},"
          f" numero di vicini usati {sorted(usati)}")

# ---------------------------------------------------------------- 3) parita' a zero e fuga, anello + griglia nel modello
def impacchetta(seed=7):
    montages = [montage, grid]
    layouts = [CC.layout_from_montage(m) for m in montages]
    codes = CC.pack_codes([CC.anatomy_codes(m) for m in montages])
    packed = CC.pack_attention_sets([CC.attention_sets(l, 8) for l in layouts])
    counts = [l.n_channels for l in layouts]
    rng = torch.Generator().manual_seed(seed)
    signals = [torch.randn(c, m, generator=rng) for c, m in zip(counts, [400, 150])]
    return ModelInputs(signals, [2000., 1000.], codes_to_tensors(codes), sets_to_tensors(packed), counts,
                       torch.ones(sum(counts), dtype=torch.bool))

torch.manual_seed(0)
c0 = WearUsFM(T100_G).eval()
torch.manual_seed(0)
sp = WearUsFM(replace(T100_G, spatial_mixing=True)).eval()
inp = impacchetta()
tot = sum(inp.counts)
mask = torch.ones(tot, 8, dtype=torch.bool)
mask[inp.counts[0]:, 6:] = False
gen = torch.Generator().manual_seed(11)
mask &= torch.rand(tot, 8, generator=gen) > 0.35
uguali = []
for visible in (None, mask):
    with torch.no_grad():
        a, b = c0.encode(inp, visible), sp.encode(inp, visible)
    uguali.append(bool(torch.equal(a.z, b.z) and torch.equal(a.local, b.local)))
print("\n3) parita' a coefficiente zero, anello+griglia, completo e mascherato (z e local bit per bit):", uguali,
      " token visibili", int(mask.sum()), "su", mask.numel())

with torch.no_grad():
    sp.tokenizer.spatial_mixer.gain.copy_(torch.tensor([0.7, -0.6]))
    sp.pose_head.out.weight.copy_(torch.randn(20, T100_G.dim, generator=torch.Generator().manual_seed(5)) * 0.1)
signals = [s.clone().requires_grad_(True) for s in inp.signals]
enc = sp.encode(replace(inp, signals=signals), mask)
(sp.pose_head(latent_mean(enc.z)).pow(2).sum() + enc.z.pow(2).sum()).backward()
nascosti, visibili, massimo_nascosti, massimo_visibili, row = 0, 0, 0.0, 0.0, 0
for s, fs, count in zip(signals, inp.fs, inp.counts):
    bins = (torch.arange(s.shape[1]) * 40 // int(fs)).clamp(max=7)  # patch da 25 ms
    vis = mask[row:row + count][:, bins]
    g = s.grad.abs()
    nascosti += int((~vis).sum()); visibili += int(vis.sum())
    massimo_nascosti = max(massimo_nascosti, float(g[~vis].max()) if (~vis).any() else 0.0)
    massimo_visibili = max(massimo_visibili, float(g[vis].max()))
    row += count
print(f"   fuga con coefficienti [+0,7; -0,6]: campioni nascosti {nascosti}, gradiente massimo su di essi {massimo_nascosti:.1e};"
      f" campioni visibili {visibili}, gradiente massimo {massimo_visibili:.1e}")
print("   gradiente dei due coefficienti:", [f"{v:+.3e}" for v in sp.tokenizer.spatial_mixer.gain.grad.tolist()])

# ---------------------------------------------------------------- 4) coefficiente nel grafo anche senza vicini
mixer = SpatialMixer()
x = torch.randn(n, 50)
senza = {k: v.clone() for k, v in sets.items()}
senza["pair_type"] = torch.full_like(senza["pair_type"], CC.PAIR_SET)
y = mixer(x, torch.ones(n, 50, dtype=torch.bool), senza, 0)
(grad,) = torch.autograd.grad(y.sum(), mixer.gain, allow_unused=False)
print("\n4) solo coppie sparse: uscita uguale all'ingresso", bool(torch.equal(y, x)), " gradiente presente e nullo", grad.tolist())

# ---------------------------------------------------------------- 5) somma dei learning rate con la formula di run._lr_at
# formula copiata da training/run.py:887-891 (warmup lineare, poi costante, poi discesa lineare da decay_start)
cfg = json.loads((Path(wearusfm.__file__).parents[2] / "results/infra/spatial_mixing_20261227/config_49046.json").read_text())
def trova(d, chiave):
    if isinstance(d, dict):
        if chiave in d and not isinstance(d[chiave], dict):
            return d[chiave]
        for v in d.values():
            r = trova(v, chiave)
            if r is not None:
                return r
    return None
lr, warmup, total, frac, wd = (trova(cfg, k) for k in ("lr", "warmup_steps", "total_steps", "decay_fraction", "weight_decay"))
decay_start = total - round(frac * total)
def lr_at(step):
    v = lr * min(1.0, (step + 1) / max(1, warmup))
    if step >= decay_start:
        v *= max(0.0, 1.0 - (step - decay_start) / max(1, total - decay_start))
    return v
print(f"\n5) ricetta: lr {lr}, warmup {warmup}, passi {total}, decay_fraction {frac}, decay_start {decay_start}, weight_decay {wd}")
acc = 0.0
for step in range(total):
    acc += lr_at(step)
    if step + 1 in (544, 576, 1962, 5000, 19618, 39237, 49046):
        print(f"   somma dei learning rate dopo {step + 1:>6} aggiornamenti: {acc:.5f}   contrazione da weight decay exp(-wd*somma) {math.exp(-wd * acc):.4f}")
