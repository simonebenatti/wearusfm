#!/usr/bin/env python3
"""Per `emg2pose` e `emg2pose_pose`: quando ogni parte e' stata letta l'ultima volta, split per split del manifest.

Uso: accessi_per_split.py <manifest.json.gz> <uscita di letture_decisione3_20261216_e.sh>
Legge solo file locali. Ogni riga dell'uscita e' «byte, data di ultimo accesso, percorso»; il soggetto e' il primo pezzo del
percorso, la sessione il secondo. Stampa solo conteggi (nessun nome di soggetto o di sessione):
- per dataset e split, file e GiB per fascia di data di accesso;
- per dataset, split e tipo di file, la data di accesso piu' vecchia e i file per fascia;
- le sessioni di test del manifest e quante hanno almeno un file in ogni fascia.
Fasce: «fino al 12/11» (ferme al giro del 12/11), «13/11-30/11», «01/12-14/12», «15/12 e 16/12».
"""
import collections
import datetime
import gzip
import json
import re
import sys

G = 2**30
ALIAS = {"emg2pose_pose": "emg2pose"}
FASCE = ("fino al 12/11", "13/11-30/11", "01/12-14/12", "15/12 e 16/12")


def fascia(data):
    if data <= "2026-11-12":
        return FASCE[0]
    if data <= "2026-11-30":
        return FASCE[1]
    if data <= "2026-12-14":
        return FASCE[2]
    return FASCE[3]


def leggi_manifest(percorso):
    with gzip.open(percorso, "rt", encoding="utf-8") as f:
        m = json.load(f)
    ic = {c: i for i, c in enumerate(m["columns"])}
    sess = collections.defaultdict(dict)
    for r in m["rows"]:
        d, s, se, sp, w = r[ic["dataset"]], str(r[ic["subject"]]), str(r[ic["session"]]), r[ic["split"]], r[ic["weight"]]
        sess[d][(s, se)] = sp + (" (peso 0)" if sp == "pretraining" and not w else "")
    return sess


def main():
    sess = leggi_manifest(sys.argv[1])
    ds, dentro = None, False
    conta = collections.defaultdict(lambda: [0, 0])          # (ds, split, fascia) -> file, byte
    tipi = collections.defaultdict(lambda: [0, 0, "9999"])   # (ds, split, tipo, fascia) -> file, byte ; minimo a parte
    vecchia = {}                                              # (ds, split, tipo) -> data piu' vecchia
    date = collections.defaultdict(lambda: [0, 0])           # (ds, data) -> file, byte
    per_data = collections.defaultdict(lambda: [0, 0, 0])    # (ds, split, data) -> file, byte, array .npy
    righe = collections.Counter()
    fine = {}
    for riga in open(sys.argv[2], encoding="utf-8", errors="replace"):
        riga = riga.rstrip("\n")
        m = re.match(r"^## (\S+): (.*)$", riga)
        if m:
            if m.group(2).startswith("tutti i file") or m.group(2).startswith("file con ultimo accesso"):
                ds, dentro = m.group(1), True
            elif m.group(2).startswith("fine"):
                fine[m.group(1)] = m.group(2)
                dentro = False
            elif "ATTENZIONE" in m.group(2):
                fine[m.group(1)] = fine.get(m.group(1), "") + " | " + m.group(2)
            continue
        if not dentro:
            continue
        f = riga.split("\t")
        if len(f) != 3 or not f[0].isdigit():
            continue
        b, data, p = int(f[0]), f[1], f[2]
        pezzi = p.split("/")
        righe[ds] += 1
        if len(pezzi) < 3:
            split = "file alla radice del dataset" if len(pezzi) == 1 else "fuori dallo schema soggetto/sessione"
        else:
            split = sess[ALIAS.get(ds, ds)].get((pezzi[0], pezzi[1]), "sessione non nel manifest")
        fa = fascia(data)
        tipo = re.sub(r"\d+", "N", pezzi[-1])
        conta[(ds, split, fa)][0] += 1
        conta[(ds, split, fa)][1] += b
        tipi[(ds, split, tipo, fa)][0] += 1
        tipi[(ds, split, tipo, fa)][1] += b
        k = (ds, split, tipo)
        if k not in vecchia or data < vecchia[k]:
            vecchia[k] = data
        date[(ds, data)][0] += 1
        date[(ds, data)][1] += b
        per_data[(ds, split, data)][0] += 1
        per_data[(ds, split, data)][1] += b
        if pezzi[-1].endswith(".npy"):
            per_data[(ds, split, data)][2] += 1
    for d in sorted(righe):
        print(f"# {d}: {righe[d]} file letti; {fine.get(d, 'senza riga di fine: lettura forse interrotta')}")
    print()
    print("| Dataset | Split nel manifest | " + " | ".join(f"{x}: file, GiB" for x in FASCE) + " |")
    print("|---|---|" + "---|" * len(FASCE))
    for d, sp in sorted({(k[0], k[1]) for k in conta}):
        celle = []
        for fa in FASCE:
            n, b = conta.get((d, sp, fa), (0, 0))
            celle.append(f"{n}, {b / G:.2f}")
        print(f"| `{d}` | {sp} | " + " | ".join(celle) + " |")
    print()
    print("Per tipo di file (cifre sostituite da N): data di accesso piu' vecchia; file per fascia (" + "; ".join(FASCE) + ")")
    for (d, sp, t) in sorted(vecchia):
        n = [tipi.get((d, sp, t, fa), (0, 0))[0] for fa in FASCE]
        b = sum(tipi.get((d, sp, t, fa), (0, 0))[1] for fa in FASCE)
        print(f"   {d} | {sp} | {t}: piu' vecchia {vecchia[(d, sp, t)]}; file {n[0]} / {n[1]} / {n[2]} / {n[3]}; {b / G:.3f} GiB")
    print()
    print("Per data di accesso (tutti gli split):")
    for (d, data), (n, b) in sorted(date.items()):
        print(f"   {d} | {data}: {n} file, {b / G:.2f} GiB")
    print()
    print("| Dataset | Split nel manifest | Ultimo accesso | 40 giorni dopo | File | GiB | Di cui array (`.npy`) |")
    print("|---|---|---|---|---:|---:|---:|")
    for (d, sp, data), (n, b, na) in sorted(per_data.items()):
        dopo = (datetime.date.fromisoformat(data) + datetime.timedelta(days=40)).isoformat()
        print(f"| `{d}` | {sp} | {data} | {dopo} | {n} | {b / G:.2f} | {na} |")


if __name__ == "__main__":
    main()
