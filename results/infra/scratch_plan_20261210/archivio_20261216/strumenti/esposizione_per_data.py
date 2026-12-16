#!/usr/bin/env python3
"""Esposizione per data (ultimo accesso + 40 giorni <= data), SOLO conteggi.

Uso: esposizione_per_data.py <manifest.json.gz> <letture emg2pose (formato _e)> <elenco_file_runs_e_copie.tsv>
1. emg2pose: per split del manifest e per tipo di file (array EMG, array di posa, il resto), byte esposti entro ogni data.
2. runs/ e piccole copie: byte dei file scelti dall'archivio esposti entro ogni data.
"""
import collections
import datetime
import gzip
import json
import re
import sys

G = 2**30
DATE = ("2026-12-22", "2026-12-26", "2026-12-29", "2027-01-01", "2027-01-07", "2027-01-14", "2027-01-25")


def piu40(d):
    return (datetime.date.fromisoformat(d) + datetime.timedelta(days=40)).isoformat()


def manifest(percorso):
    with gzip.open(percorso, "rt", encoding="utf-8") as f:
        m = json.load(f)
    ic = {c: i for i, c in enumerate(m["columns"])}
    out = {}
    for r in m["rows"]:
        if r[ic["dataset"]] != "emg2pose":
            continue
        sp = r[ic["split"]]
        if sp == "pretraining" and not r[ic["weight"]]:
            sp = "pretraining (peso 0)"
        out[(str(r[ic["subject"]]), str(r[ic["session"]]))] = sp
    return out


def letture(percorso):
    ds, dentro = None, False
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
        p = f[2].split("/")
        if len(p) != 3:
            continue
        yield ds, (p[0], p[1]), p[2], int(f[0]), f[1]


def main():
    sess = manifest(sys.argv[1])
    acc = collections.defaultdict(lambda: collections.Counter())
    tot = collections.Counter()
    for ds, k, nome, b, a in letture(sys.argv[2]):
        sp = sess.get(k, "fuori dal manifest")
        tipo = {"data_int16.npy": "array EMG", "pose_200hz_f16.npy": "array di posa"}.get(nome, "altri file")
        tot[(sp, tipo)] += b
        for d in DATE:
            if piu40(a) <= d:
                acc[(sp, tipo)][d] += b
    print("emg2pose ed emg2pose_pose (lettura 16/12 18:12): GiB esposti entro la data, se conta l'ultimo accesso")
    print(f"{'split':<22}{'tipo':<15}{'totale':>8}" + "".join(f"{d[5:]:>8}" for d in DATE))
    for (sp, tipo) in sorted(tot):
        print(f"{sp:<22}{tipo:<15}{tot[(sp, tipo)] / G:8.2f}" + "".join(f"{acc[(sp, tipo)][d] / G:8.2f}" for d in DATE))
    print()
    run = collections.defaultdict(collections.Counter)
    rtot = collections.Counter()
    for riga in open(sys.argv[3], encoding="utf-8"):
        if riga.startswith("#") or riga.startswith("voce\t"):
            continue
        voce, regola, rel, b, a = riga.rstrip("\n").split("\t")
        if regola != "scelti" and regola != "tutti":
            continue
        gruppo = "checkpoint .pt scelti" if rel.endswith(".pt") and regola == "scelti" else "altri file scelti"
        if regola == "scelti" and rel.endswith(".pt"):
            pass
        rtot[gruppo] += int(b)
        for d in DATE:
            if piu40(a[:10]) <= d:
                run[gruppo][d] += int(b)
    print("runs/ e piccole copie (elenco per file, letture del 16/12): GiB dei file dell'elenco esposti entro la data")
    print(f"{'gruppo':<37}{'totale':>8}" + "".join(f"{d[5:]:>8}" for d in DATE))
    for gruppo in sorted(rtot):
        print(f"{gruppo:<37}{rtot[gruppo] / G:8.2f}" + "".join(f"{run[gruppo][d] / G:8.2f}" for d in DATE))


if __name__ == "__main__":
    main()
