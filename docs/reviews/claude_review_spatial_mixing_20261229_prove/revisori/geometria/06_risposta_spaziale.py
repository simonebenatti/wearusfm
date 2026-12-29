"""Che cosa fa lo stesso coefficiente su anelli con passo diverso e su sottogriglie; convenzione alternativa per le griglie a passo 2."""
from comune import *
from dataclasses import replace
from wearusfm.data import virtual_montage as VM
def ringm(n):
    m = [x for ds, v, x in varianti() if ds == {16: "emg2pose", 8: "putemg", 6: "grabmyo", 4: "ninapro_db10"}[n]][0]
    lay, a = aset(m); g = [g for g in np.unique(lay.group) if (lay.group == g).sum() == n][0]; ix = np.flatnonzero(lay.group == g)
    return matrice(sets_to_tensors(cc.pack_attention_sets([a])), 0, lay.n_channels, g=(.5, .5))[np.ix_(ix, ix)], lay.ring_angle[ix]
print("A. Contrasto relativo d/x per l'armonica angolare m, misurato sul mixer (= 1 - cos(m * passo)); fra parentesi uscita/ingresso a tanh(a)=0,5")
for n in (16, 8, 6, 4):
    W, th = ringm(n); r = []
    for m in range(1, min(4, n // 2) + 1):
        x = np.cos(m * (th - th[0])); c = ((W @ x)[0] / x[0] - 1) / .5; assert abs(c - (1 - np.cos(2*np.pi*m/n))) < 1e-9
        r.append(f"m={m}: {c:.3f} (x{1+.5*c:.3f})")
    print(f"   passo {360/n:5.1f} gradi  " + "  ".join(r))
print("   rapporto a m=1 rispetto all'anello da 16:", {n: round(float((1-np.cos(2*np.pi/n))/(1-np.cos(2*np.pi/16))), 2) for n in (8, 6, 4)})
print("B. Griglia: convenzione attuale contro passo della sottogriglia (Hyser 4x4 mono)")
src = [x for ds, _, x in varianti() if ds == "hyser"][0]; base = VM.VirtualSpec(p=1., p_bipolar=0., shapes=((4, 4),)); Ms = {}
for st in (1, 2):
    x = VM.draw(src, np.ones(256, bool), replace(base, strides=(st,)), np.random.default_rng(1)); lay, a = aset(x.montage); t = sets_to_tensors(cc.pack_attention_sets([a]))
    Ms[st, "a"] = matrice(t, 0, 16); t2 = dict(t); t2["dist"] = t["dist"] / float(a.dist[a.pair_type == cc.PAIR_GRID].min()); Ms[st, "n"] = matrice(t2, 0, 16)
print("   passo 1: le due convenzioni coincidono:", np.array_equal(Ms[1, "a"], Ms[1, "n"]))
print("   passo 2: attuale = identita':", np.array_equal(Ms[2, "a"], np.eye(16)), "| normalizzata = matrice del passo 1:", np.array_equal(Ms[2, "n"], Ms[1, "a"]))
for ds, _, m in varianti():
    if ds in ("capgmyo", "csl_hdemg", "hyser"): a = aset(m)[1]; print(f"   griglia nativa {ds}: distanza minima {a.dist[a.pair_type == 2].min():g} (1 = convenzioni uguali)")
print("   contrasto interno per un'onda di lunghezza L passi lungo un asse, vicini a 1 passo / a 2 passi:")
for L in (4, 8, 16, 32): print(f"     L={L:2d}: {(1-np.cos(2*np.pi/L))/2:.3f} / {(1-np.cos(4*np.pi/L))/2:.3f}")
q = QUOTE; r16 = q["emg2pose"] + q["emg2qwerty"]
ring = r16 + q["putemg"] + q["ninapro_db5"] + q["ninapro_db8"]*10/12 + sum(q[f"ninapro_db{i}"] for i in (2,3,4,6,7)) + q["grabmyo"] + q["ninapro_db10"]*24/36
print(f"C. finestre con almeno un anello {100*ring:.2f}%, di cui anelli da 16 {100*r16/ring:.1f}%")
