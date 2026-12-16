#!/usr/bin/env python3
"""Peso atteso dei dati EMG (`data_int16.npy`) per dataset e split, calcolato dal manifest: n_samples x n_channels x 2 byte.

Uso: peso_split_manifest.py <manifest.json.gz>
Legge solo il manifest locale. E' un conto, non una misura: non comprende i file di contorno e l'intestazione dei `.npy`.
"""
import collections
import gzip
import json
import sys

G = 2**30


def main():
    with gzip.open(sys.argv[1], "rt", encoding="utf-8") as f:
        m = json.load(f)
    col = m["columns"]
    righe = m["rows"]
    if righe and not isinstance(righe[0], dict):
        righe = [dict(zip(col, r)) for r in righe]
    byte = collections.Counter()
    sess = collections.Counter()
    for r in righe:
        k = (r["dataset"], r["split"])
        byte[k] += int(r["n_samples"]) * int(r["n_channels"]) * 2
        sess[k] += 1
    print("| Dataset | Split | Sessioni | GiB attesi di `data_int16.npy` |")
    print("|---|---|---:|---:|")
    tot = collections.Counter()
    for k in sorted(byte):
        print(f"| `{k[0]}` | {k[1]} | {sess[k]} | {byte[k] / G:.2f} |")
        tot[k[1]] += byte[k]
    print()
    for s in sorted(tot):
        print(f"totale {s}: {tot[s] / G:.2f} GiB")
    sc = ("emg2pose", "emg2qwerty", "hyser", "kaifosh", "ninapro_db10", "ninapro_db2", "ninapro_db3", "ninapro_db4", "ninapro_db6",
          "ninapro_db7", "ninapro_db8", "zhang2026")
    t = sum(v for k, v in byte.items() if k[0] in sc and k[1] in ("test", "benchmark"))
    print(f"test + benchmark dei dataset che stanno su SCRATCH: {t / G:.2f} GiB")
    t2 = sum(v for k, v in byte.items() if k[0] not in sc)
    print(f"dataset del manifest che non stanno in SCRATCH/data/processed: {sorted({k[0] for k in byte if k[0] not in sc})}, {t2 / G:.2f} GiB")


if __name__ == "__main__":
    main()
