#!/usr/bin/env python3
"""Conta, nella lettura dei metadati delle 21:54:56 del 26/12/2026, i file di emg2pose ed emg2pose_pose che lo script di
conservazione elencherebbe con CUTOFF='2026-11-28 00:00:00' (ultimo accesso prima del 28/11, senza limite inferiore e senza
filtro sul tipo), divisi fra gli array scelti (accesso dopo il 12/11), gli array fermi al 12/11 o prima (li rilegge B) e gli
altri file (li rilegge A, voci contorno_emg2pose_pose, contorno_emg2pose e il file unico). Solo conteggi, nessun nome.
Uso: python3 -I file_prima_soglia.py <lettura _e> <uscita>
"""
import collections
import re
import sys

ARRAY = ("data_int16.npy", "pose_200hz_f16.npy")
SOGLIA = "2026-11-28"
LIMITE_B = "2026-11-12"


def lettura(percorso):
    ds, out, testa = None, {}, []
    for riga in open(percorso, encoding="utf-8", errors="replace"):
        riga = riga.rstrip("\n")
        if riga.startswith("#"):
            testa.append(riga)
            m = re.match(r"^## (\S+): (.*)$", riga)
            if m:
                ds = m.group(1) if m.group(2).startswith("tutti i file") else None
            continue
        if ds is None:
            continue
        f = riga.split("\t")
        if len(f) != 3 or not f[0].isdigit():
            continue
        out[(ds, f[2])] = (int(f[0]), f[1])
    return out, testa


let, testa = lettura(sys.argv[1])
righe = [testa[0] if testa else "# lettura senza testata"]
righe.append("# file con ultimo accesso prima del %s alla lettura (cartella, gruppo: file, byte; poi giorni di accesso)" % SOGLIA)
for ds in ("emg2pose", "emg2pose_pose"):
    gruppi = collections.defaultdict(lambda: [0, 0])
    giorni = collections.defaultdict(collections.Counter)
    tutti = 0
    for (d, rel), (b, acc) in let.items():
        if d != ds:
            continue
        tutti += 1
        if acc >= SOGLIA:
            continue
        nome = rel.rsplit("/", 1)[-1]
        if nome in ARRAY:
            g = "array scelti (accesso dopo il 12/11)" if acc > LIMITE_B else "array fermi al 12/11 o prima (li rilegge B)"
        else:
            g = "altri file (li rilegge A)"
        gruppi[g][0] += 1
        gruppi[g][1] += b
        giorni[g][acc] += 1
    righe.append("%s: %d file letti in tutto" % (ds, tutti))
    for g in sorted(gruppi):
        n, b = gruppi[g]
        righe.append("  %s: %d file, %d byte (%.3f GiB)" % (g, n, b, b / 2 ** 30))
        righe.append("    giorni: " + ", ".join("%s %d" % (k, v) for k, v in sorted(giorni[g].items())))
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(righe) + "\n")
print("\n".join(righe))
