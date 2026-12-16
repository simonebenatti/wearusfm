#!/usr/bin/env python3
"""Array fermi al 12/11 (letture _c e _d del 16/12) divisi per split del manifest; poi, da una lettura _e di emg2pose,
gli array letti dopo il 12/11 ed esposti entro ogni data. Stampa SOLO conteggi (nessun nome di soggetto o sessione).

Uso: split_array_fermi.py <manifest.json.gz> <letture_c.txt> <letture_d.txt> <letture_e_sera.txt>
"""
import collections
import datetime
import gzip
import json
import re
import sys

G = 2**30
ARRAY = ("data_int16.npy", "pose_200hz_f16.npy")
DATE = ("2026-12-22", "2026-12-26", "2026-12-29", "2027-01-01", "2027-01-07", "2027-01-14", "2027-01-25")


def manifest(percorso):
    with gzip.open(percorso, "rt", encoding="utf-8") as f:
        m = json.load(f)
    ic = {c: i for i, c in enumerate(m["columns"])}
    out = {}
    for r in m["rows"]:
        sp = r[ic["split"]]
        if sp == "pretraining" and not r[ic["weight"]]:
            sp = "pretraining (peso 0)"
        out[(str(r[ic["dataset"]]), str(r[ic["subject"]]), str(r[ic["session"]]))] = sp
    return out


def righe(percorso, inizio):
    ds, dentro = None, False
    for riga in open(percorso, encoding="utf-8", errors="replace"):
        riga = riga.rstrip("\n")
        m = re.match(r"^## (\S+): (.*)$", riga)
        if m:
            ds, dentro = m.group(1), m.group(2).startswith(inizio)
            continue
        if not dentro:
            continue
        f = riga.split("\t")
        if len(f) != 3 or not f[0].isdigit():
            continue
        yield ds, int(f[0]), f[1], f[2]


def split_di(sess, ds, rel):
    p = rel.split("/")
    if len(p) < 3:
        return f"({len(p)} componenti)"
    base = "emg2pose" if ds == "emg2pose_pose" else ds
    return sess.get((base, p[-3], p[-2]), "fuori dal manifest")


def main():
    sess = manifest(sys.argv[1])
    n = collections.Counter()
    b = collections.Counter()
    comp = collections.Counter()
    for percorso in sys.argv[2:4]:
        for ds, byte, acc, rel in righe(percorso, "file con ultimo accesso"):
            if acc > "2026-11-12" or rel.rsplit("/", 1)[-1] not in ARRAY:
                continue
            comp[len(rel.split("/"))] += 1
            k = (ds, split_di(sess, ds, rel))
            n[k] += 1
            b[k] += byte
    print("array fermi al 12/11 (letture _c e _d del 16/12), per dataset e split del manifest")
    print(f"componenti dei percorsi: {dict(sorted(comp.items()))}")
    print(f"{'dataset':<16}{'split':<24}{'array':>8}{'byte':>16}{'GiB':>9}")
    for k in sorted(n):
        print(f"{k[0]:<16}{k[1]:<24}{n[k]:>8}{b[k]:>16}{b[k] / G:>9.3f}")
    tot = collections.Counter()
    totb = collections.Counter()
    for k in n:
        tot[k[1]] += n[k]
        totb[k[1]] += b[k]
    for s in sorted(tot):
        print(f"  totale {s:<24}{tot[s]:>8}{totb[s]:>16}{totb[s] / G:>9.3f}")
    print()
    print("emg2pose ed emg2pose_pose, lettura delle 18:12: array letti DOPO il 12/11, GiB esposti entro la data (ultimo accesso)")
    acc_n = collections.defaultdict(collections.Counter)
    tot2 = collections.Counter()
    for ds, byte, acc, rel in righe(sys.argv[4], "tutti i file"):
        nome = rel.rsplit("/", 1)[-1]
        if nome not in ARRAY or acc <= "2026-11-12":
            continue
        k = (split_di(sess, ds, rel), "EMG" if nome == "data_int16.npy" else "posa")
        tot2[k] += byte
        a = datetime.date.fromisoformat(acc) + datetime.timedelta(days=40)
        for d in DATE:
            if a.isoformat() <= d:
                acc_n[k][d] += byte
    print(f"{'split':<24}{'tipo':<6}{'totale':>9}" + "".join(f"{d[5:]:>9}" for d in DATE))
    for k in sorted(tot2):
        print(f"{k[0]:<24}{k[1]:<6}{tot2[k] / G:9.3f}" + "".join(f"{acc_n[k][d] / G:9.3f}" for d in DATE))


if __name__ == "__main__":
    main()
