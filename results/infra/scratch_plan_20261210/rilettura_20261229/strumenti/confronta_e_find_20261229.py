#!/usr/bin/env python3
"""Confronta, per le due cartelle di emg2pose, la lettura _e (lfs find e stat) con la lettura fatta da
letture_processed_atime_20261216.sh (find -printf) lo stesso giorno: file e GiB per cartella e data di ultimo accesso.
Stampa solo nomi delle due cartelle, date e conteggi. Codice 0 se tutte le coppie sono uguali.
Uso: python3 -I confronta_e_find_20261229.py <lettura _e> <uscita di letture_processed_atime_20261216.sh>
"""
import collections
import re
import sys

e = collections.defaultdict(lambda: [0, 0])
ds = None
for r in open(sys.argv[1], encoding="utf-8", errors="replace"):
    r = r.rstrip("\n")
    m = re.match(r"^## (\S+): (.*)$", r)
    if m:
        ds = m.group(1) if m.group(2).startswith("tutti i file") else None
        continue
    if ds is None or r.startswith("#"):
        continue
    f = r.split("\t")
    if len(f) == 3 and f[0].isdigit():
        e[(ds, f[1])][0] += 1
        e[(ds, f[1])][1] += int(f[0])
p, voce, testa = {}, None, []
for r in open(sys.argv[2], encoding="utf-8", errors="replace"):
    r = r.rstrip("\n")
    if r.startswith("# Letture su Leonardo") or r.startswith("# fine letture"):
        testa.append(r)
    m = re.match(r"^-- (\S+)$", r)
    if m:
        voce = m.group(1)
        continue
    m = re.match(r"^\s+(\d{4}-\d{2}-\d{2}) file=(\d+) GiB=([0-9.]+)$", r)
    if m and voce in ("emg2pose", "emg2pose_pose"):
        p[(voce, m.group(1))] = (int(m.group(2)), m.group(3))
print("# confronta_e_find_20261229.py, sul Mac: le due cartelle di emg2pose lette due volte con comandi diversi")
print("lettura con find: " + " | ".join(testa))
diversi = 0
for k in sorted(set(e) | set(p)):
    a, b = e.get(k), p.get(k)
    ga = f"{a[1] / 2**30:.2f}" if a else "?"
    ok = bool(a and b) and a[0] == b[0] and ga == b[1]
    diversi += not ok
    print(f"{k[0]:14s} {k[1]}: lettura _e {a[0] if a else '?'} file, {ga} GiB; find {b[0] if b else '?'} file, "
          f"{b[1] if b else '?'} GiB: {'UGUALI' if ok else 'DIVERSI'}")
print(f"coppie cartella e data: {len(set(e) | set(p))}; diverse: {diversi}")
sys.exit(1 if diversi else 0)
