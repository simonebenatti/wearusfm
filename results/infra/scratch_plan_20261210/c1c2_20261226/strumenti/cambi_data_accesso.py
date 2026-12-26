#!/usr/bin/env python3
"""Array di emg2pose ed emg2pose_pose la cui data di ultimo accesso e' cambiata fra due letture _e: conteggi per data nuova e
per data vecchia, e GiB per data nuova. Solo conteggi, nessun nome.
Uso: cambi_data_accesso.py <lettura _e vecchia> <lettura _e nuova>
"""
import collections
import re
import sys

ARRAY = ("data_int16.npy", "pose_200hz_f16.npy")


def lettura(p):
    ds, out = None, {}
    for r in open(p, encoding="utf-8", errors="replace"):
        r = r.rstrip("\n")
        m = re.match(r"^## (\S+): (.*)$", r)
        if m:
            ds = m.group(1) if m.group(2).startswith("tutti i file") else None
            continue
        if r.startswith("#") or ds is None:
            continue
        f = r.split("\t")
        if len(f) == 3 and f[0].isdigit() and f[2].rsplit("/", 1)[-1] in ARRAY:
            out[(ds, f[2])] = (int(f[0]), f[1])
    return out


v, n = lettura(sys.argv[1]), lettura(sys.argv[2])
cambio, prima, gb = collections.Counter(), collections.Counter(), collections.Counter()
for k in v:
    if k in n and v[k][1] != n[k][1]:
        cambio[n[k][1]] += 1
        prima[v[k][1]] += 1
        gb[n[k][1]] += n[k][0]
print(f"array nella lettura vecchia: {len(v)}; nella nuova: {len(n)}; in tutte e due: {len(v.keys() & n.keys())}")
print("array con data di accesso cambiata fra le due letture:", sum(cambio.values()))
print("  per data nuova (numero, GiB):", ", ".join(f"{d}: {cambio[d]} ({gb[d] / 2**30:.2f})" for d in sorted(cambio)))
print("  per data vecchia (numero):", ", ".join(f"{d}: {prima[d]}" for d in sorted(prima)))
