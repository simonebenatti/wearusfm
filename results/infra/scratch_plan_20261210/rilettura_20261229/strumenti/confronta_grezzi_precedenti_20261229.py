#!/usr/bin/env python3
"""Grezzi di data/raw su $SCRATCH il 29/12/2026 contro due fonti precedenti e complete, gia' nel repo:
- i numeri di file verificati il 04/10/2026 prima di togliere gli originali da $WORK (docs/decisioni.md: «CHECKSUM IDENTICI»
  per sette dataset, e per ninapro i 419 file della copia su $SCRATCH);
- le dimensioni per voce dell'elenco del 10/12/2026 (elenco_scratch.md, sezione E: letture del 04/12, du).
Di oggi usa la lettura di letture_raw_atime_20261216.sh e, per hyser, la lettura completa di letture_raw_hyser_20261229.sh.
Stampa solo nomi di dataset, conteggi, GiB e date. Le dimensioni si confrontano a un decimale (differenza fino a 0,05 GiB):
un file piccolo mancante non si vedrebbe. Codice 1 se un numero di file e' diverso o una dimensione differisce di piu'.
Uso: python3 -I confronta_grezzi_precedenti_20261229.py <lettura raw di oggi> <lettura completa di hyser> <elenco_scratch.md> <decisioni.md>
"""
import re
import sys

raw = open(sys.argv[1], encoding="utf-8", errors="replace").read().split("\n")
hys = open(sys.argv[2], encoding="utf-8", errors="replace").read().split("\n")
elenco = open(sys.argv[3], encoding="utf-8").read().split("\n")
decisioni = open(sys.argv[4], encoding="utf-8").read()

# 1. lettura di oggi per voce
oggi, voce = {}, None
for r in raw:
    m = re.match(r"^-- (\S+)$", r)
    if m:
        voce = m.group(1)
        oggi[voce] = {"file": 0, "gib": 0.0, "parziale": False, "A": {}, "M": {}}
        continue
    if voce is None:
        continue
    m = re.match(r"^\s+([AM]) (\d{4}-\d{2}-\d{2}) file=(\d+) GiB=([0-9.]+)$", r)
    if m:
        oggi[voce][m.group(1)][m.group(2)] = int(m.group(3))
        if m.group(1) == "A":
            oggi[voce]["file"] += int(m.group(3))
            oggi[voce]["gib"] += float(m.group(4))
    if "PARZIALE" in r:
        oggi[voce]["parziale"] = True
# 2. hyser, lettura completa
h = {"file": None, "byte": None, "parziale": any("PARZIALE" in r for r in hys), "A": {}, "M": {}, "testa": [r for r in hys if r.startswith("# ")]}
for r in hys:
    m = re.match(r"^\s+([AM]) (\d{4}-\d{2}-\d{2}) file=(\d+) byte=(\d+) GiB=([0-9.]+)$", r)
    if m:
        h[m.group(1)][m.group(2)] = int(m.group(3))
    m = re.match(r"^\s+T totale file=(\d+) byte=(\d+) GiB=([0-9.]+)$", r)
    if m:
        h["file"], h["byte"] = int(m.group(1)), int(m.group(2))
if h["file"] is not None and not h["parziale"]:
    oggi["hyser"] = {"file": h["file"], "gib": round(h["byte"] / 2**30, 2), "parziale": False, "A": h["A"], "M": h["M"], "a_parte": True}
# 3. elenco del 10/12, sezione E
inv, dentro = {}, False
for r in elenco:
    if r.startswith("## E."):
        dentro = True
        continue
    if dentro and r.startswith("## "):
        break
    if dentro:
        m = re.match(r"^\| `([a-z0-9_]+)`[^|]*\| ([0-9.,]+) \|", r)
        if m:
            inv[m.group(1)] = float(m.group(2).replace(".", "").replace(",", "."))
# 4. numeri di file del 04/10
m = re.search(r"«CHECKSUM IDENTICI» per tutti e 7 i dataset \(([^)]*)\)", decisioni)
c0410 = {}
if m:
    for pezzo in re.split(r",\s*", m.group(1).replace("\n", " ")):
        mm = re.match(r"^(\S+) ([0-9.]+)(?: file)?$", pezzo.strip())
        if mm:
            c0410[mm.group(1)] = int(mm.group(2).replace(".", ""))
mm = re.search(r"«NUMERO FILE DIVERSO \((\d+) vs (\d+)\)»", decisioni)
nota_ninapro = None
if mm and "ninapro" in c0410 and c0410["ninapro"] == int(mm.group(1)):
    nota_ninapro = (int(mm.group(1)), int(mm.group(2)))
    c0410["ninapro"] = int(mm.group(2))

print("# confronta_grezzi_precedenti_20261229.py, sul Mac: i grezzi di oggi contro i numeri di file del 04/10 e le dimensioni del 10/12")
print("lettura completa di hyser: " + " | ".join(h["testa"]))
if nota_ninapro:
    print(f"ninapro: il 04/10 l'originale su $WORK aveva {nota_ninapro[0]} file e la copia su $SCRATCH {nota_ninapro[1]}; qui vale la copia")
problemi = 0
tf = 0
tg = 0.0
solo_1211 = True
for v in sorted(oggi):
    o = oggi[v]
    tf += o["file"]
    tg += o["gib"]
    date_a = ", ".join(f"{d}: {n}" for d, n in sorted(o["A"].items()))
    date_m = ", ".join(f"{d}: {n}" for d, n in sorted(o["M"].items()))
    if set(o["A"]) != {"2026-11-12"} or set(o["M"]) != {"2026-11-12"}:
        solo_1211 = False
    pezzi = [f"{v}: oggi {o['file']} file, {o['gib']:.2f} GiB" + (" (PARZIALE)" if o["parziale"] else "") + (" (lettura a parte)" if o.get("a_parte") else "")]
    if v in c0410:
        ok = c0410[v] == o["file"] and not o["parziale"]
        problemi += not ok
        etichetta = "file della copia su $SCRATCH contati il 04/10" if (v == "ninapro" and nota_ninapro) else "file verificati il 04/10"
        pezzi.append(f"{etichetta}: {c0410[v]}, {'UGUALI' if ok else 'DIVERSI'}")
    else:
        pezzi.append("file del 04/10: nessun numero")
    if v in inv:
        ok = abs(inv[v] - o["gib"]) <= 0.0501 and not o["parziale"]
        problemi += not ok
        pezzi.append(f"GiB nell'elenco del 10/12: {inv[v]:g}, differenza {o['gib'] - inv[v]:+.2f}, {'UGUALE a un decimale' if ok else 'DIVERSO'}")
    else:
        problemi += 1
        pezzi.append("GiB nell'elenco del 10/12: voce assente")
    pezzi.append(f"ultimo accesso: {date_a}; modifica: {date_m}")
    print("; ".join(pezzi))
solo_inv = sorted(set(inv) - set(oggi))
print(f"voci di oggi: {len(oggi)}; nell'elenco del 10/12: {len(inv)}; solo nell'elenco: {', '.join(solo_inv) or 'nessuna'}")
print(f"voci con il numero di file del 04/10: {len([v for v in oggi if v in c0410])}; senza: {', '.join(sorted(v for v in oggi if v not in c0410))}")
print(f"totale di oggi: {tf} file, {tg:.2f} GiB (somma dei valori per voce); somma dell'elenco del 10/12: {sum(inv.values()):.2f} GiB")
print("tutti i file contati hanno ultimo accesso e modifica al 2026-11-12: " + ("SI" if solo_1211 else "NO"))
print(f"PROBLEMI: {problemi + len(solo_inv)}")
sys.exit(1 if problemi or solo_inv else 0)
