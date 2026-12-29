"""Monte Carlo di virtual_montage.draw con la specifica della ricetta; vicini usati dal mixer; geometria presentata all'encoder locale."""
from comune import *
from dataclasses import replace
from collections import Counter, defaultdict
from fractions import Fraction
from wearusfm.data import virtual_montage as VM
from wearusfm.data.pretraining_manifest import CLASS_BY_UNIT
import itertools
v = CFG["loader"]["virtual"]
SPEC = VM.VirtualSpec(p=v["p"], p_bipolar=v["p_bipolar"], shapes=tuple(map(tuple, v["shapes"])), strides=tuple(v["strides"]), classes=tuple(v["classes"]),
                      exclude_datasets=tuple(v["exclude_datasets"]), no_bipolar_datasets=tuple(v["no_bipolar_datasets"]))
print("spec:", SPEC); print("classe C:", [k for k, c in CLASS_BY_UNIT.items() if c == "C"])
N = 20000; cache = {}
def usati(vm):
    ch = vm.montage["groups"][0]["channels"]; r0 = min(c["sensor_coords"]["grid_row"] for c in ch); c0 = min(c["sensor_coords"]["grid_col"] for c in ch)
    key = tuple((c["sensor_coords"]["grid_row"], c["sensor_coords"]["grid_col"]) for c in ch)
    if key not in cache:
        lay, a = aset(vm.montage); r = regola(sets_to_tensors(cc.pack_attention_sets([a])), 0, lay.n_channels)
        assert r == fisici(lay)
        dd = a.dist[a.pair_type == cc.PAIR_GRID]
        cache[key] = (np.mean([len(s) > 0 for s in r]), np.mean([len(s) for s in r]), float(dd.min()))
    return cache[key]
quota_attiva = 0; 
for ds, var, m in varianti():
    if CLASS_BY_UNIT.get(ds) != "C": continue
    if ds in SPEC.exclude_datasets:
        print(f"\n== {ds}: escluso dai virtuali, sempre griglia intera (100% dei canali con vicini)"); quota_attiva += QUOTE[ds]; continue
    s = replace(SPEC, p_bipolar=0.) if ds in SPEC.no_bipolar_datasets else SPEC
    qc = np.ones(cc.layout_from_montage(m).n_channels, bool); rng = np.random.default_rng(20261229); cnt = Counter(); lab = Counter(); att = defaultdict(list)
    for _ in range(N):
        x = VM.draw(m, qc, s, rng)
        k = "intera" if x is None else (x.kind, x.stride); cnt[k] += 1; lab["full" if x is None else x.label] += 1
        if x is not None: att[k].append(usati(x))
    print(f"\n== {ds}: {N} estrazioni")
    for k, c in sorted(cnt.items(), key=str):
        if k == "intera": print(f"  intera            {100*c/N:6.2f}%  canali con vicini 100%"); continue
        A = np.array(att[k]); print(f"  {k[0]:5s} passo {k[1]}     {100*c/N:6.2f}%  canali con almeno un vicino usato {100*A[:,0].mean():5.1f}% (min {100*A[:,0].min():.0f}, max {100*A[:,0].max():.0f}); vicini medi {A[:,1].mean():.2f}; distanza minima fra canali {A[:,2].min():g}")
    print("  etichette:", {k: f"{100*c/N:.2f}%" for k, c in sorted(lab.items())})
    # quote esatte dal conteggio delle opzioni (indipendenti dal gruppo: griglie uguali)
    g = VM.grids(m)[0]; cells = VM._cells(g[2], g[1]); pb = Fraction(s.p_bipolar); ex = Counter()
    for kind, ax, pr in (("mono", None, 1 - pb), ("bip", "row", pb / 2), ("bip", "col", pb / 2)):
        if not pr: continue
        opt = [(sh, st) for sh in s.shapes for st in s.strides if VM._placements(cells, sh, st, (0, 0) if ax is None else ((st, 0) if ax == "row" else (0, st)))]
        for sh, st in opt: ex[(kind, st)] += Fraction(1, 2) * pr / len(opt)
    print("  quote esatte per conteggio delle opzioni:", {f"{k[0]} s{k[1]}": f"{f} = {100*float(f):.3f}%" for k, f in ex.items()})
    p2 = sum(f for (kk, st), f in ex.items() if st == 2); print(f"  quota di finestre a passo 2: {100*float(p2):.3f}% del dataset, {100*float(p2)*QUOTE[ds]:.3f}% di tutte le finestre")
    quota_attiva += QUOTE[ds] * (1 - float(p2))
print(f"\nQuota di tutte le finestre in cui il coefficiente di griglia lavora: {100*quota_attiva:.3f}% (griglie in tutto {100*(QUOTE['hyser']+QUOTE['csl_hdemg']+QUOTE['capgmyo']):.3f}%)")
print("finestre di griglia attese in un batch da 32:", round(32*quota_attiva, 3), "| P(nessuna nel batch) =", round((1-quota_attiva)**32, 4))
print("\n== Enumerazione COMPLETA delle posizioni a passo 2 (tutte le forme, tipi, assi, griglie)")
tot = acc = 0
for ds, var, m in varianti():
    if ds not in ("hyser", "csl_hdemg"): continue
    for gi, col0, g in VM.grids(m):
        cells = VM._cells(g, col0)
        for sh in SPEC.shapes:
            for step in ((0, 0), (2, 0), (0, 2)):
                for r0, c0 in VM._placements(cells, sh, 2, step):
                    pos = [(r0 + 2*i + step[0]/2, c0 + 2*j + step[1]/2) for i in range(sh[0]) for j in range(sh[1])]
                    n = len(pos); lay = cc.ChannelLayout(np.zeros(n, int), np.full(n, 1), np.full(n, np.nan), np.array(pos, float), np.ones(n, bool), ("unknown",)*n)
                    r = regola(sets_to_tensors(cc.pack_attention_sets([cc.attention_sets(lay, K)])), 0, n); tot += 1; acc += any(map(len, r))
print(f"  posizioni a passo 2: {tot}, con almeno un vicino usato: {acc}")
print("\n== Geometria presentata a passo 2 (Hyser, mono 4x4): coordinate e distanze viste dall'encoder locale")
src = [m for ds, _, m in varianti() if ds == "hyser"][0]
x = VM.draw(src, np.ones(256, bool), replace(SPEC, p=1., p_bipolar=0., shapes=((4, 4),), strides=(2,)), np.random.default_rng(1))
lay, a = aset(x.montage); print("  righe", sorted(set(lay.grid_rc[:, 0])), "colonne", sorted(set(lay.grid_rc[:, 1])), "grid_extent", x.montage["groups"][0]["grid_extent"])
print("  canale interno 5: dist", a.dist[5].round(3).tolist(), "d_row", a.d_row[5].tolist(), "d_col", a.d_col[5].tolist())
y = VM.draw(src, np.ones(256, bool), replace(SPEC, p=1., p_bipolar=0., shapes=((4, 4),), strides=(1,)), np.random.default_rng(1))
_, b = aset(y.montage); print("  a passo 1, canale 5: dist", b.dist[5].round(3).tolist())
from wearusfm.model.local_encoder import GeometricBias
bias = GeometricBias(1)
for nome, q in (("passo 1", b), ("passo 2", a)):
    w = torch.softmax(bias(sets_to_tensors(cc.pack_attention_sets([q])))[5, :, 0], 0); print(f"  {nome}: peso iniziale dell'attenzione dal solo bias, canale 5: se' {float(w[0]):.3f}, somma dei 4 vicini assiali {float(w[1:5].sum()):.3f}, altri {float(w[5:].sum()):.3f}")
