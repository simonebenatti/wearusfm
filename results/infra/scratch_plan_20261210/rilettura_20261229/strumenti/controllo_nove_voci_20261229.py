#!/usr/bin/env python3
"""Le nove voci della campagna infra_storage_20261210 nella lettura dello stato del 29/12/2026: per ogni voce controlla che su
$WORK ci sia un link verso il bersaglio atteso su $SCRATCH, che il bersaglio ci sia, che accanto ci sia la copia, e che numero di
file e byte del bersaglio e della copia siano uguali fra loro e a quelli della ricevuta della copia verificata del 14/12 (job
67016708). Stampa una riga per voce, le date di ultimo accesso del bersaglio, i totali e il numero di problemi.
Uso: python3 -I controllo_nove_voci_20261229.py <lettura dello stato> <esito_copia_67016708_20261214_2002.txt>
"""
import datetime
import re
import sys

stato = open(sys.argv[1], encoding="utf-8").read().split("\n")
esito = open(sys.argv[2], encoding="utf-8").read().split("\n")

# ricevute del 14/12: nome della voce (con _ al posto di /) -> (stato, file, byte)
ric, nome, st = {}, None, None
for r in esito:
    m = re.match(r"^## (\S+)\.copy\.receipt\.txt ", r)
    if m:
        nome, st = m.group(1), None
        continue
    if nome and r.startswith("stato: "):
        st = r[len("stato: "):].strip()
    m = re.match(r"^file: (\d+); byte: (\d+);", r)
    if m and nome:
        ric[nome] = (st, int(m.group(1)), int(m.group(2)))
        nome = None

voci, bers, copie, accanto = {}, {}, {}, {}
for r in stato:
    f = r.split("|")
    if f[0] == "VOCE":
        voci[f[1]] = f[2:]
    elif f[0] in ("DATE_BERSAGLIO", "DATE_COPIA"):
        m = re.match(r"^file=(\d+) byte=(\d+);(.*)$", f[2])
        d = {}
        if m:
            for x in m.group(3).split():
                k, v = x.rsplit(":", 1)
                d[k] = int(v)
            (bers if f[0] == "DATE_BERSAGLIO" else copie)[f[1]] = (int(m.group(1)), int(m.group(2)), d)
        else:
            (bers if f[0] == "DATE_BERSAGLIO" else copie)[f[1]] = None
    elif f[0] == "ACCANTO":
        accanto.setdefault(f[1], []).append((f[2], f[3].rsplit("/", 1)[-1]))

print("# controllo_nove_voci_20261229.py, sul Mac: le nove voci nella lettura dello stato, contro le ricevute del 14/12")
problemi = 0
tf = tb = 0
tutte = {}
for rel in voci:
    chiave = rel.replace("/", "_")
    v, b, c, r = voci[rel], bers.get(rel), copie.get(rel), ric.get(chiave)
    base = rel.rsplit("/", 1)[-1]
    att = sorted(accanto.get(rel, []))
    ok_link = len(v) >= 4 and v[0] == "link" and v[2] == "BERSAGLIO_ATTESO" and v[3] == "bersaglio_presente"
    ok_acc = att == sorted([("link", base), ("cartella", base + ".__copia_work_20261210")])
    ok_num = bool(b and c and r) and b[0] == c[0] == r[1] and b[1] == c[1] == r[2] and r[0] == "COPIA_VERIFICATA"
    if not (ok_link and ok_acc and ok_num):
        problemi += 1
    date_b = ", ".join(f"{d}: {n}" for d, n in sorted(b[2].items())) if b else "?"
    if b:
        tf += b[0]
        tb += b[1]
        for d, n in b[2].items():
            tutte[d] = tutte.get(d, 0) + n
    print(f"{rel}: link verso il bersaglio atteso e presente {'SI' if ok_link else 'NO'}; accanto solo il link e la copia "
          f"{'SI' if ok_acc else 'NO'}; file bersaglio {b[0] if b else '?'}, copia {c[0] if c else '?'}, ricevuta del 14/12 "
          f"{r[1] if r else '?'}; byte bersaglio {b[1] if b else '?'}, copia {c[1] if c else '?'}, ricevuta {r[2] if r else '?'}: "
          f"{'UGUALI' if ok_num else 'DIVERSI'}; ultimo accesso dei file del bersaglio: {date_b}")
print(f"voci: {len(voci)}; file dei bersagli {tf}; byte dei bersagli {tb} ({tb / 2**30:.2f} GiB)")
print("ultimo accesso dei file dei bersagli, tutte le voci: " + ", ".join(f"{d}: {n}" for d, n in sorted(tutte.items())))
if tutte:
    piu = min(tutte)
    print(f"il piu' vecchio: {piu}; 40 giorni dal {(datetime.date.fromisoformat(piu) + datetime.timedelta(days=40)).isoformat()}")
print(f"PROBLEMI: {problemi}")
sys.exit(0 if problemi == 0 and len(voci) == 9 else 1)
