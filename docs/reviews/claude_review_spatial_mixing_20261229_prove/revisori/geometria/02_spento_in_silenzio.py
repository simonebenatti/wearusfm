"""Casi in cui il filtro si spegne in silenzio: angoli arrotondati, anelli non uniformi, varchi, passo NaN, canali non validi; e canale quasi muto ma valido."""
from comune import *
import copy
def ring(ang, qc=None):
    m = d(emg2pose.build_montage_metadata("u", "s", "left")); ch = m["groups"][0]["channels"]
    out = []
    for i, a in enumerate(ang):
        c = copy.deepcopy(ch[0]); c["sensor_coords"].update(channel_index=i, ring_angle_deg=float(a)); c["qc_valid"] = True if qc is None else bool(qc[i]); out.append(c)
    m["groups"][0]["channels"] = out; return m
def conta(m):
    lay, a = aset(m); t = sets_to_tensors(cc.pack_attention_sets([a])); r = regola(t, 0, lay.n_channels)
    W = matrice(t, 0, lay.n_channels); assert r == [set(np.flatnonzero((W[i] != 0) & (np.arange(len(W)) != i)).tolist()) for i in range(len(W))]
    return [len(v) for v in r]
print("A. Anelli uniformi con angoli arrotondati (canali con 0/1/2 vicini usati)")
for n in (6, 7, 8, 10, 12, 14, 16):
    for dec in (None, 3, 2, 1, 0):
        a = 360 * np.arange(n) / n; a = a if dec is None else np.round(a, dec)
        print(f"  n={n:2d} cifre={'esatti' if dec is None else dec}: {np.bincount(conta(ring(a)), minlength=3).tolist()}")
print("B. Rumore sugli angoli di un anello da 8 (100 estrazioni; media dei canali con 0/1/2 vicini)")
rng = np.random.default_rng(0)
for s in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1):
    c = np.mean([np.bincount(conta(ring(45 * np.arange(8) + rng.normal(0, s, 8))), minlength=3) for _ in range(100)], 0)
    print(f"  dev. std {s:g} gradi: {c.round(2).tolist()}")
print("C. Rotazione rigida casuale di un anello uniforme (2.000 per n): vicini sempre 2?")
for n in (4, 6, 8, 16): print(f"  n={n}:", all(set(conta(ring(360 * np.arange(n) / n + rng.uniform(0, 360)))) == {2} for _ in range(2000)))
print("D. Varchi: un canale di anello non valido, per numero di elettrodi")
for n in (4, 6, 8, 16):
    print(f"  n={n}: vicini per canale {conta(ring(360*np.arange(n)/n, np.arange(n) != 1))}")
print("  n=8, validi solo i pari:", conta(ring(45 * np.arange(8), np.arange(8) % 2 == 0)), "(passo calcolato su tutti i canali, anche non validi)")
print("  n=8, presenti solo i pari (elettrodi assenti dai metadati):", conta(ring(90 * np.arange(4))), "(passo del gruppo 90 gradi: il filtro e' acceso)")
print("  un solo canale (passo NaN):", conta(ring([0.])), "| due canali opposti:", conta(ring([0., 180.])), "| due a 45 gradi:", conta(ring([0., 45.])))
print("E. Fuzz del QC su tutte le varianti: 200 maschere di QC casuali per variante, vicini usati = oracolo geometrico, canali non validi isolati")
tot = 0
for ds, var, m in varianti():
    base = cc.layout_from_montage(m).qc_valid
    nrep = 200 if len(base) <= 32 else 15
    for _ in range(nrep):
        qc = base & (rng.random(len(base)) > rng.uniform(0, .6)); k = 0; mm = copy.deepcopy(m)
        for g in mm["groups"]:
            for c in g["channels"]: c["qc_valid"] = bool(qc[k]); k += 1
        lay, a = aset(mm); t = sets_to_tensors(cc.pack_attention_sets([a])); r = regola(t, 0, len(qc))
        assert r == fisici(lay); assert all(not r[i] for i in np.flatnonzero(~qc)); assert not (set().union(*r) & set(np.flatnonzero(~qc).tolist())); tot += 1
print("  configurazioni controllate:", tot, "differenze: 0")
print("F. Canale quasi muto ma VALIDO (anello da 8, canale 3 a zero, gli altri = segnale comune 1), a = +0,5 e -0,5")
t = sets_to_tensors(cc.pack_attention_sets([aset(ring(45 * np.arange(8)))[1]]))
for g in (.5, -.5):
    W = matrice(t, 0, 8, g=(g, g)); x = np.ones(8); x[3] = 0; print(f"  a={g:+}: uscite {(W @ x).round(3).tolist()}")
