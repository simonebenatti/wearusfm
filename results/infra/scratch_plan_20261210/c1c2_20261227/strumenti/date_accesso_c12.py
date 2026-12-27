#!/usr/bin/env python3
"""Date di ultimo accesso dei file di emg2pose ed emg2pose_pose dopo le copie di C1/C2 (27/12/2026), da una lettura _e
(solo metadati: lfs find e stat; la lettura tiene il giorno, non l'ora). Stampa SOLO conteggi e date, nessun nome.

1. Per cartella, tipo (EMG, posa, altri file) e split del manifest manifest_v1_1_nested_1: numero di file, tutte le date di
   accesso con i loro conteggi, dalla piu' vecchia, e la data dalla quale la piu' vecchia supera i 40 giorni (data + 40 giorni).
   (La prima versione, scritta alle 17:23:16 del 27/12 e usata per i messaggi delle 17:24:23, 17:24:58 e 17:50:04, stampava
   solo le tre date piu' vecchie di ogni gruppo e non aveva la sezione 5. Questa e' la seconda, delle 18:17.)
2. I file dei due elenchi congelati di C1/C2 (7.667 + 1.977): quanti ci sono nella lettura e con quale data di accesso.
3. File con ultimo accesso prima del 28/11 (quelli che un elenco con CUTOFF 2026-11-28 00:00:00 conterrebbe).
4. Confronto con la lettura delle 21:54:56 del 26/12: file spariti, nuovi, con byte diversi; file con data cambiata, per data
   nuova.
5. Calendario degli array (EMG e posa, le due cartelle insieme), per split: per ogni data di ultimo accesso il numero di
   array e la data dalla quale superano i 40 giorni (data + 40 giorni), se conta l'ultimo accesso.
Le regole di split e di tipo sono quelle di analisi_c1c2_20261226.py (soggetto e sessione dal percorso).
Uso: python3 -I date_accesso_c12.py <manifest.json.gz> <lettura _e del 26/12> <lettura _e nuova> <elenco emg2pose> <elenco pose>
"""
import collections
import datetime
import gzip
import json
import re
import sys

ARRAY = ("data_int16.npy", "pose_200hz_f16.npy")


def manifest(percorso):
    with gzip.open(percorso, "rt", encoding="utf-8") as f:
        m = json.load(f)
    ic = {c: i for i, c in enumerate(m["columns"])}
    out = {}
    for r in m["rows"]:
        if str(r[ic["dataset"]]) != "emg2pose":
            continue
        sp = r[ic["split"]]
        if sp == "pretraining" and not r[ic["weight"]]:
            sp = "pretraining (peso 0)"
        out[(str(r[ic["subject"]]), str(r[ic["session"]]))] = sp
    return out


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


def split_di(sess, rel):
    p = rel.split("/")
    if len(p) < 3:
        return f"({len(p)} componenti)"
    return sess.get((p[-3], p[-2]), "fuori dal manifest")


def tipo(rel):
    nome = rel.rsplit("/", 1)[-1]
    return "EMG" if nome == ARRAY[0] else ("posa" if nome == ARRAY[1] else "altri file")


def piu40(d):
    return (datetime.date.fromisoformat(d) + datetime.timedelta(days=40)).isoformat()


def elenco(percorso):
    out = set()
    for riga in open(percorso, encoding="utf-8", errors="replace"):
        f = riga.rstrip("\n").split("\t")
        if len(f) == 2:
            out.add(f[1])
    return out


sess = manifest(sys.argv[1])
vecchia, testa_v = lettura(sys.argv[2])
nuova, testa_n = lettura(sys.argv[3])
el = {"emg2pose": elenco(sys.argv[4]), "emg2pose_pose": elenco(sys.argv[5])}
print("# date_accesso_c12.py, sul Mac: solo conteggi e date")
print("testata della lettura nuova: " + " | ".join(testa_n))
print("testata della lettura del 26/12: " + testa_v[0] if testa_v else "testata della lettura del 26/12: assente")

print("\n== 1. date di accesso, tutte, per cartella, tipo e split (lettura nuova)")
gruppi = collections.defaultdict(collections.Counter)
for (ds, rel), (_, d) in nuova.items():
    gruppi[(ds, tipo(rel), split_di(sess, rel))][d] += 1
for k in sorted(gruppi):
    c = gruppi[k]
    date = sorted(c)
    tutte = ", ".join(f"{d}: {c[d]}" for d in date)
    print(f"{k[0]:14s} {k[1]:10s} {k[2]:22s} file {sum(c.values()):6d}; date: {tutte}; la piu' vecchia supera i 40 giorni dal {piu40(date[0])}")
for t in ("EMG", "posa", "altri file"):
    for sp in ("pretraining", "pretraining (peso 0)"):
        ds_date = [min(c) for k, c in gruppi.items() if k[1] == t and k[2] == sp]
        if ds_date:
            print(f"piu' vecchia per {t}, {sp}, nelle due cartelle: {min(ds_date)} (supera i 40 giorni dal {piu40(min(ds_date))})")
altri = collections.Counter()
for k, c in gruppi.items():
    if k[1] == "altri file":
        altri.update(c)
if altri:
    print("altri file delle due cartelle, tutti gli split e fuori dal manifest: " + ", ".join(f"{d}: {altri[d]}" for d in sorted(altri)))

print("\n== 2. file dei due elenchi congelati di C1/C2 nella lettura nuova")
for ds, s in el.items():
    trovati = collections.Counter(nuova[(ds, r)][1] for r in s if (ds, r) in nuova)
    mancano = sum((ds, r) not in nuova for r in s)
    print(f"{ds}: righe dell'elenco {len(s)}, nella lettura {sum(trovati.values())}, assenti {mancano}; date: "
          + ", ".join(f"{d}: {trovati[d]}" for d in sorted(trovati)))

print("\n== 3. file con ultimo accesso prima del 2026-11-28 nella lettura nuova (tutti i tipi)")
prima = collections.Counter((ds, tipo(rel)) for (ds, rel), (_, d) in nuova.items() if d < "2026-11-28")
print(", ".join(f"{k[0]} {k[1]}: {n}" for k, n in sorted(prima.items())) or "nessuno")

print("\n== 4. confronto con la lettura del 26/12")
for ds in ("emg2pose", "emg2pose_pose"):
    kv = {k for k in vecchia if k[0] == ds}
    kn = {k for k in nuova if k[0] == ds}
    diversi = sum(vecchia[k][0] != nuova[k][0] for k in kv & kn)
    print(f"{ds}: file il 26/12 {len(kv)}, ora {len(kn)}; spariti {len(kv - kn)}, nuovi {len(kn - kv)}, con byte diversi {diversi}")
cambi = collections.Counter()
for k in vecchia.keys() & nuova.keys():
    if vecchia[k][1] != nuova[k][1]:
        cambi[(k[0], tipo(k[1]), nuova[k][1])] += 1
print("file con data di accesso cambiata, per cartella, tipo e data nuova: "
      + (", ".join(f"{k[0]} {k[1]} {k[2]}: {n}" for k, n in sorted(cambi.items())) or "nessuno"))

print("\n== 5. calendario degli array (EMG e posa, le due cartelle insieme), per split (lettura nuova)")
cal = collections.defaultdict(collections.Counter)
for (ds, rel), (_, d) in nuova.items():
    if tipo(rel) != "altri file":
        cal[split_di(sess, rel)][d] += 1
for sp in sorted(cal):
    c = cal[sp]
    print(f"{sp}: array {sum(c.values())}; " + "; ".join(f"{d}: {c[d]} (40 giorni dal {piu40(d)})" for d in sorted(c)))
