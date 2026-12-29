"""Conservazione del segnale comune, asimmetria dei pesi ai bordi, fuzz su batch impacchettati (mixer e percorso del modello _spatial_inputs)."""
from comune import *
import copy
from wearusfm.model.fm import FMConfig, ModelInputs, WearUsFM
V = [(ds, var, m) for ds, var, m in varianti()]
G = 0.5
print("A. Somma delle righe della matrice W su tutte le varianti, senza e con vicini mancanti a caso (a = +0,9 e -0,9)")
rng = np.random.default_rng(3); worst = 0
for ds, var, m in V:
    lay, a = aset(m); t = sets_to_tensors(cc.pack_attention_sets([a])); n = lay.n_channels
    for g in ((.9, .9), (-.9, -.9)):
        for av in (None, rng.random(n) > .4): worst = max(worst, float(np.abs(matrice(t, 0, n, av, g).sum(1) - 1).max()))
print(f"  scarto massimo da 1: {worst:.1e} (float64)")
tf = sets_to_tensors(cc.pack_attention_sets([aset(m)[1] for _, _, m in V])); ok = True
mx = SpatialMixer(); mx.gain.data = torch.tensor([1.3, -2.1]); off = 0
for ds, var, m in V:
    n = cc.layout_from_montage(m).n_channels; s = (torch.randn(1, 400) * 37).expand(n, -1); av = torch.rand(n, 400) > .4
    ok &= torch.equal(mx(s, av, tf, off), s); off += n
print("  segnale identico su tutti i canali, float32, disponibilita' casuale: uscita bit per bit uguale:", ok)
print("B. Asimmetria (griglia Hyser 8x8, a = +0,5 e -0,5): righe = destinazione")
m = [x for ds, _, x in V if ds == "hyser"][0]; lay, a = aset(m); t = sets_to_tensors(cc.pack_attention_sets([a]))
W = matrice(t, 0, 256, g=(.5, .5)); rc = {tuple(map(int, lay.grid_rc[i])): i for i in range(64)}
ang, bor, intr, bor2, intr2 = rc[0, 0], rc[0, 1], rc[1, 1], rc[0, 2], rc[2, 1]
for nome, i, j in (("angolo<-bordo", ang, bor), ("bordo<-angolo", bor, ang), ("bordo<-interno", bor, intr), ("interno<-bordo", intr, bor), ("interno<-interno", intr, intr2), ("bordo<-bordo", bor, bor2)):
    print(f"  {nome:18s} peso normalizzato {-W[i, j]/.5:.4f}")
D0 = lambda M: M - np.diag(np.diag(M))
print("  |W - W^T| max / a:", round(np.abs(W - W.T).max() / .5, 4), "| somma delle colonne di W: min", W.sum(0).min().round(4), "max", W.sum(0).max().round(4))
print("  guadagno su rumore bianco indipendente (norma di riga di W), per posizione e per a:")
for g in (-.9, -.5, -.1, .1, .5, .9):
    W = matrice(t, 0, 256, g=(g, g)); r = np.linalg.norm(W, axis=1); print(f"    a={g:+.1f}: angolo {r[ang]:.3f}, bordo {r[bor]:.3f}, interno {r[intr]:.3f}")
m1 = [x for ds, _, x in V if ds == "emg2pose"][0]; t1 = sets_to_tensors(cc.pack_attention_sets([aset(m1)[1]])); W1 = matrice(t1, 0, 16)
print("  anello da 16: W simmetrica:", np.array_equal(W1, W1.T), "| autovalori (a=0,5) min/max", np.linalg.eigvalsh(W1).round(3)[[0, -1]].tolist())
w = -1/3; print("  confronto: gradiente lineare sulla griglia x = colonna -> contrasto ai bordi e all'interno:")
x = lay.grid_rc[:64, 1]; L = (np.eye(64) - 0) ; W = matrice(t, 0, 256, g=(.5, .5))[:64, :64]; c = (W @ x - x) / .5
print(f"    interno {c[intr]:+.3f}, bordo col 0 {c[rc[3,0]]:+.3f}, bordo riga 0 {c[bor]:+.3f}, angolo {c[ang]:+.3f}")

print("C. Fuzz del mixer su batch impacchettati")
small = [x for x in V if cc.layout_from_montage(x[2]).n_channels <= 168]
stat = dict(batch=0, isolamento=0, permutazione=0, nascosti=0, sporchi=0, oracolo=0)
torch.manual_seed(0)
for it in range(400):
    pick = [small[i] for i in rng.integers(len(small), size=rng.integers(2, 6))]
    ms = []
    for ds, var, m in pick:
        m = copy.deepcopy(m); pq = rng.uniform(0, .3)
        for g in m["groups"]:
            for c in g["channels"]: c["qc_valid"] = c["qc_valid"] and bool(rng.random() > pq)
        ms.append(m)
    la = [aset(m) for m in ms]; t = sets_to_tensors(cc.pack_attention_sets([a for _, a in la])); ns = [l.n_channels for l, _ in la]; off = np.cumsum([0] + ns)
    T = 40; x = [torch.randn(n, T, dtype=torch.float64) for n in ns]
    av = [torch.as_tensor(l.qc_valid)[:, None] & (torch.rand(n, T) > float(rng.uniform(0, .7))) for (l, _), n in zip(la, ns)]
    mix = SpatialMixer().double(); mix.gain.data = torch.randn(2, dtype=torch.float64)
    run = lambda x, t, av, off, ns: [mix(x[k], av[k], t, int(off[k])).detach() for k in range(len(ns))]
    y = run(x, t, av, off, ns); stat["batch"] += 1
    # oracolo con ciclo esplicito, dai vicini geometrici indipendenti
    for k, (l, _) in enumerate(la):
        f = fisici(l); gg = torch.tanh(mix.gain.detach())
        for i in rng.integers(ns[k], size=4):
            i = int(i); a_ = float(gg[1 if l.topology[i] == 1 else 0]); tt = int(rng.integers(T))
            nb = [j for j in f[i] if av[k][j, tt]] if av[k][i, tt] else []
            e = float(x[k][i, tt]) + (a_ * np.mean([float(x[k][i, tt] - x[k][j, tt]) for j in nb]) if nb else 0.)
            assert abs(e - float(y[k][i, tt])) < 1e-12; stat["oracolo"] += 1
    # isolamento: perturbo segnale, disponibilita' di un montaggio
    p = int(rng.integers(len(ns))); x2 = list(x); av2 = list(av); x2[p] = torch.full_like(x[p], 1e6); av2[p] = ~av[p]
    y2 = run(x2, t, av2, off, ns); assert all(torch.equal(y[k], y2[k]) for k in range(len(ns)) if k != p); stat["isolamento"] += 1
    # i valori dei punti non disponibili non entrano nelle uscite degli altri punti; le destinazioni non disponibili restano x
    x3 = [torch.where(av[k], x[k], torch.randn_like(x[k]) * 1e6) for k in range(len(ns))]; y3 = run(x3, t, av, off, ns)
    assert all(torch.equal(y3[k][av[k]], y[k][av[k]]) and torch.equal(y3[k][~av[k]], x3[k][~av[k]]) for k in range(len(ns))); stat["nascosti"] += 1
    # ordine dei montaggi e permutazione dei canali dentro ogni gruppo
    o = rng.permutation(len(ns)); perm = []; mp = []
    for m in ms:
        m = copy.deepcopy(m); P = []; k0 = 0
        for g in m["groups"]:
            q = rng.permutation(len(g["channels"])); g["channels"] = [g["channels"][i] for i in q]; P += (k0 + q).tolist(); k0 += len(q)
        mp.append(m); perm.append(P)
    tp = sets_to_tensors(cc.pack_attention_sets([aset(mp[k])[1] for k in o])); offp = np.cumsum([0] + [ns[k] for k in o])
    for r, k in enumerate(o):
        z = mix(x[k][perm[k]], av[k][perm[k]], tp, int(offp[r])).detach(); assert torch.allclose(z, y[k][perm[k]], rtol=0, atol=1e-9)
    stat["permutazione"] += 1
    # indici sporchi: fuori montaggio, padding, se stesso, tipo sparso, distanza sbagliata nelle colonne 1..4 -> nessun contributo
    d2 = {q: v.clone() for q, v in t.items()}; w = d2["index"].shape[1]
    if w < 5: continue
    bad = [-1, int(off[p]) - 1, int(off[p + 1]), int(off[-1]) + 1000]
    for i in range(off[p], off[p + 1]):
        for c in range(1, 5):
            z = int(rng.integers(6))
            if z < 4: d2["index"][i, c], d2["pair_type"][i, c], d2["dist"][i, c] = bad[z], 2 - (i % 2), 1.
            elif z == 4: d2["index"][i, c], d2["pair_type"][i, c], d2["dist"][i, c] = i, 1, 1.
            else: d2["index"][i, c], d2["pair_type"][i, c], d2["dist"][i, c] = int(off[p]), 3, 1.
    y4 = run(x, d2, av, off, ns); assert torch.equal(y4[p], x[p]) and all(torch.equal(y4[k], y[k]) for k in range(len(ns)) if k != p); stat["sporchi"] += 1
print("  prove superate:", stat)

print("D. Percorso del modello (_spatial_inputs) con fs diverse, maschere a patch e canali non validi")
cfg = FMConfig(dim=24, n_heads=2, k_latents=4, local_layers=1, backbone_layers=1, decoder_layers=1, muscle_dropout=0., window_ms=100., tokenizer_activation="gelu", spatial_mixing=True)
model = WearUsFM(cfg).eval(); model.tokenizer.spatial_mixer.gain.data = torch.tensor([.8, -.6])
FS = {"emg2pose": 2000., "emg2qwerty": 2000., "ninapro_db5": 200., "ninapro_db10": 1926., "putemg": 5120., "camargo2021": 1000., "csl_hdemg": 2048.}
tot = 0
with torch.no_grad():
    for it in range(60):
        pick = [x for x in V if x[0] in FS]; pick = [pick[i] for i in rng.permutation(len(pick))[:4]]
        la = [aset(m) for _, _, m in pick]; ns = [l.n_channels for l, _ in la]; fs = [FS[p[0]] for p in pick]
        P = [int(rng.integers(4, 13)) for _ in pick]; pm = max(P); vis = torch.rand(sum(ns), pm) > .5
        qc = torch.cat([torch.as_tensor(l.qc_valid) for l, _ in la]) & (torch.rand(sum(ns)) > .15)
        xs = [torch.randn(n, int(np.ceil(p * .025 * f)) + int(rng.integers(0, int(.02 * f)))) for n, p, f in zip(ns, P, fs)]
        S_ = sets_to_tensors(cc.pack_attention_sets([a for _, a in la]))
        inp = lambda xs: ModelInputs(signals=xs, fs=fs, counts=ns, qc_valid=qc, codes=None, sets=S_)
        y = model._spatial_inputs(inp(xs), vis); k = int(rng.integers(4)); xs2 = list(xs); xs2[k] = xs[k] * 1e4 + 7
        y2 = model._spatial_inputs(inp(xs2), vis); assert all(torch.equal(y[i], y2[i]) for i in range(4) if i != k)
        o = np.cumsum([0] + ns)
        xb = [x.clone() for x in xs]
        for i in range(4): xb[i][~qc[o[i]:o[i+1]]] = 1e5  # canali non validi: nessun effetto sui validi
        y3 = model._spatial_inputs(inp(xb), vis); assert all(torch.equal(y3[i][qc[o[i]:o[i+1]]], y[i][qc[o[i]:o[i+1]]]) for i in range(4))
        solo = [model._spatial_inputs(ModelInputs(signals=[xs[i]], fs=[fs[i]], counts=[ns[i]], qc_valid=qc[o[i]:o[i+1]], codes=None, sets=sets_to_tensors(cc.pack_attention_sets([la[i][1]]))), vis[o[i]:o[i+1]])[0] for i in range(4)]
        assert all(torch.equal(solo[i], y[i]) for i in range(4)); tot += 1
print("  batch misti superati:", tot, "(isolamento, canali QC non validi, batch = campione singolo, tutti bit per bit)")
