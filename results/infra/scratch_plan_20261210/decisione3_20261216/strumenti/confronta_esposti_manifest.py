#!/usr/bin/env python3
"""Confronta i file di `data/processed` non letti dal giro del 12/11 con gli split del manifest dei training.

Uso: confronta_esposti_manifest.py <manifest.json.gz> <uscita di letture_decisione3_20261216_c.sh> [<altra uscita> ...]
Legge solo file locali. Per ogni dataset conta file e GiB dei file «esposti» (ultimo accesso prima del 16/11) secondo lo split
del soggetto nel manifest (`pretraining`, `test`, `benchmark`) e secondo il nome del file. Il soggetto e' il primo pezzo del
percorso, la sessione il secondo quando c'e'. Non stampa nomi di soggetti o di sessioni: solo conteggi.
"""
import collections
import gzip
import json
import re
import sys

G = 2**30
# cartelle di data/processed che nel manifest stanno sotto un altro nome (le pose di emg2pose hanno le stesse sessioni)
ALIAS = {"emg2pose_pose": "emg2pose"}


def leggi_manifest(percorso):
    with gzip.open(percorso, "rt", encoding="utf-8") as f:
        m = json.load(f)
    ic = {c: i for i, c in enumerate(m["columns"])}
    sogg = collections.defaultdict(lambda: collections.defaultdict(set))   # dataset -> soggetto -> split
    sess = collections.defaultdict(dict)                                    # dataset -> (soggetto, sessione) -> (split, peso)
    for r in m["rows"]:
        d, s, se, sp, w = r[ic["dataset"]], str(r[ic["subject"]]), str(r[ic["session"]]), r[ic["split"]], r[ic["weight"]]
        sogg[d][s].add(sp)
        sess[d][(s, se)] = (sp, w)
    return sogg, sess


def main():
    sogg, sess = leggi_manifest(sys.argv[1])
    tot = collections.Counter()
    for percorso in sys.argv[2:]:
        ds = None
        dentro = False
        conta = collections.defaultdict(lambda: [0, 0])
        nomi = collections.defaultdict(lambda: [0, 0])
        sessioni = collections.defaultdict(set)
        for riga in open(percorso, encoding="utf-8", errors="replace"):
            riga = riga.rstrip("\n")
            m = re.match(r"^## (\S+): (.*)$", riga)
            if m:
                if m.group(2).startswith("file con ultimo accesso"):
                    ds, dentro = m.group(1), True
                elif m.group(2).startswith("fine"):
                    dentro = False
                continue
            if not dentro:
                continue
            f = riga.split("\t")
            if len(f) != 3 or not f[0].isdigit():
                continue
            b, _data, p = int(f[0]), f[1], f[2]
            pezzi = p.split("/")
            s = pezzi[0]
            se = pezzi[1] if len(pezzi) >= 3 else None
            base = pezzi[-1]
            dm = ALIAS.get(ds, ds)      # nome del dataset nel manifest
            if len(pezzi) == 1:
                etichetta = "file alla radice del dataset"
            elif s not in sogg.get(dm, {}):
                etichetta = "soggetto non nel manifest"
            else:
                voce = sess[dm].get((s, se)) if se is not None else None
                if voce is not None:
                    etichetta = voce[0] + (" (peso 0)" if voce[0] == "pretraining" and not voce[1] else "")
                    sessioni[(ds, etichetta)].add((s, se))
                else:
                    etichetta = "/".join(sorted(sogg[dm][s])) + " (sessione non nel manifest)"
            conta[(ds, etichetta)][0] += 1
            conta[(ds, etichetta)][1] += b
            tipo = re.sub(r"\d+", "N", base)
            nomi[(ds, etichetta, tipo)][0] += 1
            nomi[(ds, etichetta, tipo)][1] += b
            tot[etichetta] += b
        print(f"# {percorso.rsplit('/', 1)[-1]}")
        print("| Dataset | Split del soggetto nel manifest | File | GiB | Sessioni del manifest toccate |")
        print("|---|---|---:|---:|---:|")
        for (d, e), (n, b) in sorted(conta.items()):
            print(f"| `{d}` | {e} | {n} | {b / G:.2f} | {len(sessioni.get((d, e), ()))} |")
        print()
        print("Tipi di file (cifre sostituite da N), solo le voci sopra 0,01 GiB o sotto «pretraining»:")
        for (d, e, t), (n, b) in sorted(nomi.items()):
            if b / G >= 0.01 or e.startswith("pretraining"):
                print(f"   {d} | {e} | {t}: {n} file, {b / G:.3f} GiB")
        print()
    print("Totale per split (GiB):", {k: round(v / G, 2) for k, v in sorted(tot.items())})
    print("Sessioni nel manifest per dataset e split (per confronto):")
    per = collections.Counter()
    for d, mm in sess.items():
        for (_s, _se), (sp, w) in mm.items():
            per[(d, sp)] += 1
    for (d, sp), n in sorted(per.items()):
        print(f"   {d} | {sp}: {n}")


if __name__ == "__main__":
    main()
