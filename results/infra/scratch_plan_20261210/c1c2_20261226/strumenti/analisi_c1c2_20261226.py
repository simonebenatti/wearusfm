#!/usr/bin/env python3
"""Conti per la proposta C1/C2 (26/12/2026): array di emg2pose ed emg2pose_pose su $SCRATCH, dalla lettura _e nuova, confrontata
con quella del 16/12 alle 18:12. Stampa SOLO conteggi e byte (nessun nome di soggetto o sessione).

1. File per cartella: 16/12 contro oggi (totale, array, altri), percorsi spariti e percorsi nuovi.
2. Array per split del manifest e tipo: fermi al 12/11 (li copia B), letti dopo; esposti entro ogni data se conta l'ultimo
   accesso (ultimo accesso + 40 giorni <= data).
3. Per ogni soglia di ultimo accesso candidata (CUTOFF del job di elenco): array con ultimo accesso dopo il 12/11 e non dopo la
   soglia, cioe' quelli che un elenco fatto DOPO B conterrebbe (B rilegge i suoi e ne rinnova la data).
4. Gli stessi conti con la lettura del 16/12, per vedere quanto hanno riletto i job dal 16/12.

Uso: analisi_c1c2_20261226.py <manifest.json.gz> <lettura _e del 16/12 sera> <lettura _e nuova>
"""
import collections
import datetime
import gzip
import json
import re
import sys

G = 2**30
ARRAY = ("data_int16.npy", "pose_200hz_f16.npy")
DATE = ("2026-12-29", "2027-01-01", "2027-01-07", "2027-01-14", "2027-01-25")
SOGLIE = ("2026-11-20", "2026-11-23", "2026-11-28", "2026-11-29", "2026-12-01")  # CUTOFF alle 00:00: ultimo accesso PRIMA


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
    """{(cartella, percorso relativo): (byte, data di ultimo accesso)}, piu' le righe di testata."""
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
    return "EMG" if nome == ARRAY[0] else ("posa" if nome == ARRAY[1] else None)


def conti(sess, let, titolo):
    print(f"== {titolo}")
    tot = collections.Counter()
    fermi = collections.Counter()
    dopo = collections.Counter()
    esp = collections.defaultdict(collections.Counter)
    soglia = collections.defaultdict(collections.Counter)
    nsoglia = collections.defaultdict(collections.Counter)
    giorni = collections.defaultdict(collections.Counter)
    for (ds, rel), (byte, acc) in let.items():
        t = tipo(rel)
        if t is None:
            continue
        k = (split_di(sess, rel), t)
        tot[k] += byte
        if acc <= "2026-11-12":
            fermi[k] += byte
            continue
        dopo[k] += byte
        giorni[k][acc] += 1
        a = (datetime.date.fromisoformat(acc) + datetime.timedelta(days=40)).isoformat()
        for d in DATE:
            if a <= d:
                esp[k][d] += byte
        for s in SOGLIE:
            if acc < s:
                soglia[k][s] += byte
                nsoglia[k][s] += 1
    print(f"{'split':<22}{'tipo':<6}{'totale':>9}{'12/11 (B)':>10}{'dopo':>9}" + "".join(f"{'esp. ' + d[5:]:>12}" for d in DATE))
    somma = collections.Counter()
    for k in sorted(tot):
        print(f"{k[0]:<22}{k[1]:<6}{tot[k] / G:9.3f}{fermi[k] / G:10.3f}{dopo[k] / G:9.3f}" + "".join(f"{esp[k][d] / G:12.3f}" for d in DATE))
        for d in DATE:
            somma[d] += esp[k][d]
    print(f"{'totale esposto':<37}{'':>10}" + "".join(f"{somma[d] / G:12.3f}" for d in DATE))
    print("array con ultimo accesso dopo il 12/11 e PRIMA della soglia (00:00), per split e tipo: numero e GiB")
    print(f"{'split':<22}{'tipo':<6}" + "".join(f"{'< ' + s[5:]:>18}" for s in SOGLIE))
    stot = collections.Counter()
    ntot = collections.Counter()
    for k in sorted(tot):
        print(f"{k[0]:<22}{k[1]:<6}" + "".join(f"{nsoglia[k][s]:>8} {soglia[k][s] / G:9.3f}" for s in SOGLIE))
        for s in SOGLIE:
            stot[s] += soglia[k][s]
            ntot[s] += nsoglia[k][s]
    print(f"{'totale':<28}" + "".join(f"{ntot[s]:>8} {stot[s] / G:9.3f}" for s in SOGLIE))
    print("array letti dopo il 12/11, numero per giorno di ultimo accesso (tutti gli split)")
    g = collections.Counter()
    for k in giorni:
        g.update(giorni[k])
    print("  " + ", ".join(f"{d}: {g[d]}" for d in sorted(g)))
    print()


def main():
    sess = manifest(sys.argv[1])
    vecchia, tv = lettura(sys.argv[2])
    nuova, tn = lettura(sys.argv[3])
    print("testata della lettura del 16/12:", " | ".join(x for x in tv if x.startswith("# Letture") or "fine in" in x))
    print("testata della lettura nuova:", " | ".join(x for x in tn if x.startswith("# Letture") or "fine in" in x or "ATTENZIONE" in x))
    print()
    print("== file per cartella: 16/12 sera e lettura nuova")
    for ds in ("emg2pose", "emg2pose_pose"):
        v = {r for (d, r) in vecchia if d == ds}
        n = {r for (d, r) in nuova if d == ds}
        va = sum(1 for r in v if tipo(r))
        na = sum(1 for r in n if tipo(r))
        spariti = v - n
        nuovi = n - v
        print(f"{ds:<14} 16/12: {len(v)} file ({va} array, {len(v) - va} altri); ora: {len(n)} file ({na} array, {len(n) - na} altri); "
              f"spariti {len(spariti)} ({sum(1 for r in spariti if tipo(r))} array), nuovi {len(nuovi)} "
              f"({sum(1 for r in nuovi if tipo(r))} array)")
        cambiati = sum(1 for r in v & n if vecchia[(ds, r)][0] != nuova[(ds, r)][0])
        print(f"{'':<14} file presenti in tutte e due con byte diversi: {cambiati}")
    print()
    conti(sess, nuova, "lettura nuova")
    conti(sess, vecchia, "lettura del 16/12 sera (per confronto)")


if __name__ == "__main__":
    main()
