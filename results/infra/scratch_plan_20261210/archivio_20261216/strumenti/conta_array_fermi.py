#!/usr/bin/env python3
"""Dalle letture `_c` (undici dataset) e `_d` (emg2pose, emg2pose_pose) del 16/12: file fermi al 12/11 (ultimo accesso <= 2026-11-12),
divisi fra array (`data_int16.npy`, `pose_200hz_f16.npy`) e tutto il resto, per dataset. Stampa SOLO conteggi.

Uso: conta_array_fermi.py <letture_c.txt> <letture_d.txt>
"""
import collections
import re
import sys

G = 2**30
ARRAY = ("data_int16.npy", "pose_200hz_f16.npy")


def leggi(percorsi):
    out = []
    for percorso in percorsi:
        ds, dentro = None, False
        for riga in open(percorso, encoding="utf-8", errors="replace"):
            riga = riga.rstrip("\n")
            m = re.match(r"^## (\S+): (.*)$", riga)
            if m:
                ds, dentro = m.group(1), m.group(2).startswith("file con ultimo accesso")
                continue
            if not dentro:
                continue
            f = riga.split("\t")
            if len(f) != 3 or not f[0].isdigit():
                continue
            out.append((ds, int(f[0]), f[1], f[2]))
    return out


def main():
    righe = [r for r in leggi(sys.argv[1:3]) if r[2] <= "2026-11-12"]
    tot = collections.Counter()
    tot_b = collections.Counter()
    for ds, b, _, p in righe:
        tipo = "array" if p.rsplit("/", 1)[-1] in ARRAY else "altro"
        tot[(ds, tipo)] += 1
        tot_b[(ds, tipo)] += b
    print(f"file fermi al 12/11 nelle due letture: {len(righe)}, {sum(r[1] for r in righe)} byte = {sum(r[1] for r in righe) / G:.3f} GiB")
    print(f"{'dataset':<16}{'array file':>11}{'array byte':>16}{'array GiB':>11}{'altro file':>11}{'altro GiB':>11}")
    for ds in sorted({k[0] for k in tot}):
        print(f"{ds:<16}{tot[(ds, 'array')]:>11}{tot_b[(ds, 'array')]:>16}{tot_b[(ds, 'array')] / G:>11.3f}"
              f"{tot[(ds, 'altro')]:>11}{tot_b[(ds, 'altro')] / G:>11.3f}")
    fa = sum(n for (ds, t), n in tot.items() if t == "array" and ds != "kaifosh")
    fb = sum(n for (ds, t), n in tot_b.items() if t == "array" and ds != "kaifosh")
    print(f"array fuori da kaifosh: {fa} file, {fb} byte = {fb / G:.3f} GiB")
    ka = tot[("kaifosh", "array")], tot_b[("kaifosh", "array")]
    print(f"array di kaifosh: {ka[0]} file, {ka[1]} byte = {ka[1] / G:.3f} GiB")
    alt = sum(n for (ds, t), n in tot.items() if t == "altro"), sum(n for (ds, t), n in tot_b.items() if t == "altro")
    print(f"tutto il resto (contorno, anche di kaifosh): {alt[0]} file, {alt[1]} byte = {alt[1] / G:.3f} GiB")


if __name__ == "__main__":
    main()
