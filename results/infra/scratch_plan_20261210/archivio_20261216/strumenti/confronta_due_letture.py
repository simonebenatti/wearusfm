#!/usr/bin/env python3
"""Confronta due letture `letture_decisione3_20261216_e.sh` (byte, data di accesso, percorso) e stampa SOLO conteggi:
file con data di accesso cambiata, per radice, tipo di file e nuova data; file comparsi o spariti.

Uso: confronta_due_letture.py <prima.txt> <seconda.txt>
"""
import collections
import re
import sys

G = 2**30


def leggi(percorso):
    out, ds, dentro = {}, None, False
    for riga in open(percorso, encoding="utf-8", errors="replace"):
        riga = riga.rstrip("\n")
        m = re.match(r"^## (\S+): (.*)$", riga)
        if m:
            ds, dentro = m.group(1), m.group(2).startswith("tutti i file")
            continue
        if not dentro:
            continue
        f = riga.split("\t")
        if len(f) != 3 or not f[0].isdigit():
            continue
        out[(ds, f[2])] = (int(f[0]), f[1])
    return out


def main():
    a, b = leggi(sys.argv[1]), leggi(sys.argv[2])
    print(f"file nella prima lettura: {len(a)}; nella seconda: {len(b)}")
    print(f"spariti: {len(set(a) - set(b))}; comparsi: {len(set(b) - set(a))}")
    cambiati = collections.Counter()
    byte = collections.Counter()
    dimensione = 0
    for k in set(a) & set(b):
        if a[k][0] != b[k][0]:
            dimensione += 1
        if a[k][1] != b[k][1]:
            nome = k[1].rsplit("/", 1)[-1]
            chiave = (k[0], nome, a[k][1], b[k][1])
            cambiati[chiave] += 1
            byte[chiave] += b[k][0]
    print(f"file con byte cambiati: {dimensione}")
    print(f"file con data di accesso cambiata: {sum(cambiati.values())}, {sum(byte.values()) / G:.3f} GiB")
    per = collections.Counter()
    per_b = collections.Counter()
    for (ds, nome, prima, dopo), n in cambiati.items():
        per[(ds, nome, dopo)] += n
        per_b[(ds, nome, dopo)] += byte[(ds, nome, prima, dopo)]
    for (ds, nome, dopo), n in sorted(per.items()):
        print(f"  {ds:<14} {nome:<32} nuova data {dopo}: {n} file, {per_b[(ds, nome, dopo)] / G:.3f} GiB")
    vecchie = collections.Counter()
    for (ds, nome, prima, dopo), n in cambiati.items():
        vecchie[prima] += n
    print("date di accesso precedenti dei file cambiati: " + ", ".join(f"{d} {n}" for d, n in sorted(vecchie.items())))


if __name__ == "__main__":
    main()
