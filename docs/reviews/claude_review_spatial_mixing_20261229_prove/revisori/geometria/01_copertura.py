from comune import *
print("wearusfm:", wearusfm.__file__)
print(f"{'dataset':13s}|{'variante':27s}|{'gruppo':20s}|{'topol.':8s}|can|qc|passo_gr| 0| 1| 2| 3| 4|max|dist-1| usati")
peggio = 0; esclusi = 0; oltre4 = 0; vicino_ma_fuori = 0
quasi = []
for ds, var, m in varianti():
    lay, a = aset(m); t = sets_to_tensors(cc.pack_attention_sets([a])); n = lay.n_channels
    r = regola(t, 0, n); W = matrice(t, 0, n)
    r2 = [set(np.flatnonzero((W[i] != 0) & (np.arange(n) != i)).tolist()) for i in range(n)]
    f = fisici(lay)
    assert r == r2, "regola riscritta diversa dal mixer"
    assert r == f, "vicini usati diversi dall'oracolo geometrico"
    assert np.allclose(W.sum(1), 1, atol=1e-12)
    metric = np.isin(a.pair_type, (1, 2)); dd = np.abs(a.dist - 1)
    oltre4 += int((metric[:, 5:] & (dd[:, 5:] < .1)).sum())
    vicino_ma_fuori += int((metric & (dd > 1e-5) & (dd < .1)).sum())
    pit = cc._ring_pitch(lay, cc.relative_geometry(lay))
    for gi, g in enumerate(m["groups"]):
        ix = np.flatnonzero(lay.group == gi); cnt = np.bincount([len(r[i]) for i in ix], minlength=5)
        used = [abs(float(t["dist"][i, c]) - 1) for i in ix for c in range(1, min(5, a.index.shape[1])) if metric[i, c] and dd[i, c] < 1e-4]
        e = max(used) if used else float("nan")
        p = np.degrees(pit[ix[0]]) if g["topology"] == "ring" else float("nan")
        print(f"{ds:13s}|{var:27s}|{g['group_id']:20s}|{g['topology']:8s}|{len(ix):3d}|{int(lay.qc_valid[ix].sum()):3d}|{p:7.2f}|" + "|".join(f"{c:3d}" for c in cnt) + f"| {e:.1e}")
print("coppie metriche con 1e-5 < |dist-1| < 0,1:", vicino_ma_fuori, "| coppie con |dist-1| < 0,1 oltre la colonna 4:", oltre4)
print("regola riscritta = mixer (impulsi) = oracolo geometrico indipendente, su tutte le varianti: OK")
# quota di dati per passo angolare
split = json.loads(Path(WT, "splits/v1/splits_v1.json").read_text())["datasets"]
def num(s): 
    import re; return int(re.findall(r"\d+", s)[-1])
p10 = [num(s) for s in split["ninapro_db10"]["pretraining"]]; p8 = [num(s) for s in split["ninapro_db8"]["pretraining"]]
sp10 = np.mean([s >= 101 or s == 39 for s in p10]); sp8 = np.mean([s in (11, 12) for s in p8])
print(f"\nSoggetti di pretraining: DB10 {len(p10)}, di cui senza geometria {sum(s>=101 or s==39 for s in p10)}; DB8 {len(p8)}, di cui sparsi {sum(s in (11,12) for s in p8)}")
print("somma delle quote", sum(QUOTE.values()))
q = QUOTE
A = {"solo 22,5 (16 el.)": q["emg2pose"] + q["emg2qwerty"],
     "solo 45 (8 el.)": q["putemg"] + q["ninapro_db5"] + q["ninapro_db8"] * (1 - sp8),
     "45 (8 el.) + canali sparsi": sum(q[f"ninapro_db{i}"] for i in (2, 3, 4, 6, 7)),
     "45 e 60 (GRABMyo 8+8+6+6)": q["grabmyo"],
     "45 e 90 (DB10 8+4)": q["ninapro_db10"] * (1 - sp10),
     "griglia": q["capgmyo"] + q["csl_hdemg"] + q["hyser"],
     "nessuna geometria": q["camargo2021"] + q["zhang2026"] + q["ninapro_db10"] * sp10 + q["ninapro_db8"] * sp8}
print("Quota di finestre per tipo di montaggio (DB8 e DB10 ripartiti per numero di soggetti: approssimazione):")
for k, v in A.items(): print(f"  {k:32s} {100*v:6.2f}%")
print("  somma", round(sum(A.values()), 9))
