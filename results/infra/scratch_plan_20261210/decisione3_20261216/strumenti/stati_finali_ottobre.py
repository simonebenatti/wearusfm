#!/usr/bin/env python3
"""Decisione 3: quanto pesano i soli stati finali dei run di ottobre in `runs/` (lettura del 16/12/2026, file locale).

Uso: stati_finali_ottobre.py <uscita di letture_decisione3_20261216.sh>
Per ogni run delle sei cartelle di ottobre prende UN file: `checkpoint_postdecay.pt` se c'e', altrimenti `checkpoint.pt`,
altrimenti il `.pt` piu' grande. E' un conto di peso, non una scelta: quali stati servano lo dice chi ha la responsabilita'
scientifica. Stampa anche, per cartella, i nomi dei file `.pt` trovati con quante volte compaiono.
"""
import collections
import sys

G = 2**30
OTTOBRE = ("w1cal", "w1arm", "pilot_obiettivi", "pilot_posa", "step1_ab_0810", "sanity_0410")


def main():
    dentro = False
    run = collections.defaultdict(dict)
    tot = collections.Counter()
    nfile = collections.Counter()
    for riga in open(sys.argv[1], encoding="utf-8"):
        riga = riga.rstrip("\n")
        if riga.startswith("## "):
            dentro = riga.startswith("## 1)")
            continue
        if not dentro:
            continue
        f = riga.split("\t")
        if len(f) != 4 or not f[0].isdigit():
            continue
        p = f[3].split("/")
        if p[0] not in OTTOBRE:
            continue
        tot[p[0]] += int(f[0])
        nfile[p[0]] += 1
        if p[-1].endswith(".pt"):
            run[(p[0], "/".join(p[1:-1]))][p[-1]] = int(f[0])
    scelti = collections.Counter()
    nrun = collections.Counter()
    nomi = collections.defaultdict(collections.Counter)
    senza = []
    for (cartella, r), files in sorted(run.items()):
        nrun[cartella] += 1
        for n in files:
            nomi[cartella][n] += 1
        if "checkpoint_postdecay.pt" in files:
            scelti[cartella] += files["checkpoint_postdecay.pt"]
        elif "checkpoint.pt" in files:
            scelti[cartella] += files["checkpoint.pt"]
            senza.append(f"{cartella}/{r}: senza postdecay, preso checkpoint.pt")
        else:
            n = max(files, key=files.get)
            scelti[cartella] += files[n]
            senza.append(f"{cartella}/{r}: preso {n}")
    print("| Cartella | Run con `.pt` | File | GiB in tutto | GiB di un solo stato finale per run |")
    print("|---|---:|---:|---:|---:|")
    for c in OTTOBRE:
        print(f"| `{c}` | {nrun[c]} | {nfile[c]} | {tot[c] / G:.2f} | {scelti[c] / G:.2f} |")
    print(f"| Somma | {sum(nrun.values())} | {sum(nfile.values())} | {sum(tot.values()) / G:.2f} | {sum(scelti.values()) / G:.2f} |")
    print(f"byte di un solo stato finale per run: {sum(scelti.values())}")
    print()
    for c in OTTOBRE:
        print(f"{c}: " + ", ".join(f"{n} x{k}" for n, k in sorted(nomi[c].items())))
    print()
    for s in senza:
        print(s)


if __name__ == "__main__":
    main()
