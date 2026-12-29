#!/usr/bin/env python3
"""Rilettura dei metadati di emg2pose ed emg2pose_pose su $SCRATCH (29/12/2026), da una lettura _e (solo metadati: lfs find e
stat; la lettura tiene il giorno dell'ultimo accesso, non l'ora), confrontata con la lettura precedente. Stampa SOLO conteggi,
byte e date: nessun nome di soggetto o di sessione.

0. Testate delle due letture e, per ogni cartella, se la lettura nuova e' completa (riga «fine in», nessuna riga ATTENZIONE).
1. File per cartella nelle due letture: totale, array, altri file; spariti, nuovi, con byte diversi. Degli spariti e dei nuovi:
   tipo, split e data di ultimo accesso (degli spariti quella della lettura precedente).
2. Date di ultimo accesso, tutte, per cartella, tipo e split del manifest (lettura nuova).
3. Array (EMG e posa): passaggi dalla data della lettura precedente alla data della lettura nuova, per split.
4. Calendario degli array per split: per ogni data di ultimo accesso numero, GiB e data dalla quale superano i 40 giorni
   (data + 40 giorni), se conta l'ultimo accesso; poi array e GiB che superano i 40 giorni entro alcune date.
5. Altri file (non array): date di ultimo accesso, tutte, e la piu' vecchia; poi per nome del file (solo i quattro nomi
   generici noti, gli altri insieme), split e data.
6. I file dei due elenchi congelati di C1/C2 nella lettura nuova.
7. File con ultimo accesso piu' vecchio di 40 giorni alla data della lettura nuova.
Le regole di split e di tipo sono quelle di analisi_c1c2_20261226.py e di date_accesso_c12.py (soggetto e sessione dal percorso).
Uso: python3 -I rilettura_20261229.py <manifest.json.gz> <lettura _e precedente> <lettura _e nuova> <elenco emg2pose> <elenco pose>
"""
import collections
import datetime
import gzip
import json
import re
import sys

G = 2**30
ARRAY = ("data_int16.npy", "pose_200hz_f16.npy")
NOMI_NOTI = ("metadata.json", "pose_meta.json", "pose_valid.npy", "pose_stats.json")
CARTELLE = ("emg2pose", "emg2pose_pose")
ENTRO = ("2027-01-07", "2027-01-08", "2027-01-14", "2027-01-25", "2027-01-26", "2027-02-04", "2027-02-05", "2027-02-06", "2027-02-07")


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
    """{(cartella, percorso relativo): (byte, data)}, le righe di testata e lo stato di ogni cartella."""
    ds, out, testa = None, {}, []
    stato = {c: {"aperta": False, "fine": False, "parziale": False} for c in CARTELLE}
    for riga in open(percorso, encoding="utf-8", errors="replace"):
        riga = riga.rstrip("\n")
        if riga.startswith("#"):
            testa.append(riga)
            m = re.match(r"^## (\S+): (.*)$", riga)
            if m and m.group(1) in stato:
                if m.group(2).startswith("tutti i file"):
                    ds = m.group(1)
                    stato[ds]["aperta"] = True
                else:
                    if m.group(2).startswith("fine in"):
                        stato[m.group(1)]["fine"] = True
                    if "ATTENZIONE" in m.group(2):
                        stato[m.group(1)]["parziale"] = True
                    ds = None
            continue
        if ds is None:
            continue
        f = riga.split("\t")
        if len(f) != 3 or not f[0].isdigit():
            continue
        out[(ds, f[2])] = (int(f[0]), f[1])
    return out, testa, stato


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


def giorno_lettura(testa):
    for r in testa:
        m = re.match(r"^# Letture su Leonardo \(sola lettura\), (\d{4}-\d{2}-\d{2}) ", r)
        if m:
            return m.group(1)
    return None


def main():
    sess = manifest(sys.argv[1])
    vecchia, testa_v, stato_v = lettura(sys.argv[2])
    nuova, testa_n, stato_n = lettura(sys.argv[3])
    el = {"emg2pose": elenco(sys.argv[4]), "emg2pose_pose": elenco(sys.argv[5])}
    print("# rilettura_20261229.py, sul Mac: solo conteggi, byte e date")

    print("\n== 0. testate e completezza")
    print("lettura precedente: " + " | ".join(testa_v))
    print("lettura nuova: " + " | ".join(testa_n))
    completa = True
    for nome, st in (("precedente", stato_v), ("nuova", stato_n)):
        for c in CARTELLE:
            ok = st[c]["aperta"] and st[c]["fine"] and not st[c]["parziale"]
            completa = completa and ok
            print(f"lettura {nome}, {c}: " + ("COMPLETA" if ok else f"NON COMPLETA {st[c]}"))
    if not completa:
        print("ATTENZIONE: almeno una lettura non e' completa. I conteggi di file spariti NON sono affidabili.")
    oggi = giorno_lettura(testa_n)
    print(f"giorno della lettura nuova: {oggi}")

    print("\n== 1. file per cartella nelle due letture")
    for ds in CARTELLE:
        kv = {k for k in vecchia if k[0] == ds}
        kn = {k for k in nuova if k[0] == ds}
        av = sum(tipo(k[1]) != "altri file" for k in kv)
        an = sum(tipo(k[1]) != "altri file" for k in kn)
        diversi = sum(vecchia[k][0] != nuova[k][0] for k in kv & kn)
        print(f"{ds}: prima {len(kv)} file ({av} array, {len(kv) - av} altri), ora {len(kn)} ({an} array, {len(kn) - an} altri); "
              f"spariti {len(kv - kn)}, nuovi {len(kn - kv)}, con byte diversi {diversi}")
        for titolo, insieme, fonte in (("spariti", kv - kn, vecchia), ("nuovi", kn - kv, nuova)):
            c = collections.Counter((tipo(k[1]), split_di(sess, k[1]), fonte[k][1]) for k in insieme)
            if c:
                print(f"  {titolo} (tipo, split, data di ultimo accesso: numero): "
                      + ", ".join(f"{t} / {sp} / {d}: {n}" for (t, sp, d), n in sorted(c.items())))
    print(f"byte totali: prima {sum(v[0] for v in vecchia.values())}, ora {sum(v[0] for v in nuova.values())}")

    print("\n== 2. date di ultimo accesso, tutte, per cartella, tipo e split (lettura nuova)")
    gruppi = collections.defaultdict(collections.Counter)
    for (ds, rel), (_, d) in nuova.items():
        gruppi[(ds, tipo(rel), split_di(sess, rel))][d] += 1
    for k in sorted(gruppi):
        c = gruppi[k]
        date = sorted(c)
        tutte = ", ".join(f"{d}: {c[d]}" for d in date)
        print(f"{k[0]:14s} {k[1]:10s} {k[2]:22s} file {sum(c.values()):6d}; date: {tutte}; "
              f"la piu' vecchia supera i 40 giorni dal {piu40(date[0])}")

    print("\n== 3. array: passaggi dalla data della lettura precedente alla data della lettura nuova, per split")
    pas = collections.defaultdict(collections.Counter)
    senza = collections.Counter()
    for k in nuova:
        if tipo(k[1]) == "altri file":
            continue
        sp = split_di(sess, k[1])
        if k in vecchia:
            pas[sp][(vecchia[k][1], nuova[k][1])] += 1
        else:
            senza[sp] += 1
    for sp in sorted(pas):
        c = pas[sp]
        fermi = sum(n for (a, b), n in c.items() if a == b)
        print(f"{sp}: array nelle due letture {sum(c.values())}; data invariata {fermi}; data cambiata {sum(c.values()) - fermi}")
        for a in sorted({a for a, _ in c}):
            riga = ", ".join(f"{b}: {c[(a, b)]}" for b in sorted({b for x, b in c if x == a}))
            print(f"  prima {a} ({sum(n for (x, _), n in c.items() if x == a)}) -> ora {riga}")
    if senza:
        print("array della lettura nuova assenti dalla precedente: " + ", ".join(f"{sp}: {n}" for sp, n in sorted(senza.items())))
    indietro = sum(n for c in pas.values() for (a, b), n in c.items() if b < a)
    print(f"array con data nuova PRECEDENTE alla vecchia (non atteso): {indietro}")

    print("\n== 4. calendario degli array (EMG e posa, le due cartelle insieme), per split (lettura nuova)")
    cal = collections.defaultdict(collections.Counter)
    calb = collections.defaultdict(collections.Counter)
    for (ds, rel), (byte, d) in nuova.items():
        if tipo(rel) != "altri file":
            sp = split_di(sess, rel)
            cal[sp][d] += 1
            calb[sp][d] += byte
    for sp in sorted(cal):
        c = cal[sp]
        print(f"{sp}: array {sum(c.values())}, {sum(calb[sp].values()) / G:.2f} GiB")
        for d in sorted(c):
            print(f"  ultimo accesso {d}: {c[d]} array, {calb[sp][d] / G:.2f} GiB; 40 giorni dal {piu40(d)}")
    tutti = collections.Counter()
    tuttib = collections.Counter()
    for sp in cal:
        tutti.update(cal[sp])
        tuttib.update(calb[sp])
    print(f"tutti gli split: array {sum(tutti.values())}, {sum(tuttib.values()) / G:.2f} GiB; ultimo accesso piu' vecchio {min(tutti)} "
          f"(40 giorni dal {piu40(min(tutti))})")
    print("array che superano i 40 giorni entro la data (data di ultimo accesso + 40 giorni <= data), tutti gli split: numero e GiB")
    for e in ENTRO:
        n = sum(v for d, v in tutti.items() if piu40(d) <= e)
        b = sum(v for d, v in tuttib.items() if piu40(d) <= e)
        per = ", ".join(f"{sp} {sum(v for d, v in cal[sp].items() if piu40(d) <= e)}" for sp in sorted(cal))
        print(f"  entro il {e}: {n} array, {b / G:.2f} GiB ({per})")

    print("\n== 5. altri file (non array) delle due cartelle: date di ultimo accesso, tutte (lettura nuova)")
    altri = collections.Counter()
    altrib = collections.Counter()
    for (ds, rel), (byte, d) in nuova.items():
        if tipo(rel) == "altri file":
            altri[(ds, d)] += 1
            altrib[(ds, d)] += byte
    for (ds, d) in sorted(altri):
        print(f"{ds:14s} {d}: {altri[(ds, d)]} file, {altrib[(ds, d)] / G:.3f} GiB; 40 giorni dal {piu40(d)}")
    if altri:
        piu_vecchia = min(d for _, d in altri)
        print(f"la piu' vecchia: {piu_vecchia} (40 giorni dal {piu40(piu_vecchia)})")
    print("per nome del file, split e data di ultimo accesso (i nomi non noti insieme):")
    pern = collections.defaultdict(collections.Counter)
    for (ds, rel), (_, d) in nuova.items():
        if tipo(rel) == "altri file":
            nome = rel.rsplit("/", 1)[-1]
            pern[(ds, nome if nome in NOMI_NOTI else "(altro nome)", split_di(sess, rel))][d] += 1
    for k in sorted(pern):
        c = pern[k]
        print(f"  {k[0]:14s} {k[1]:16s} {k[2]:22s} file {sum(c.values()):6d}; date: " + ", ".join(f"{d}: {c[d]}" for d in sorted(c)))

    print("\n== 6. file dei due elenchi congelati di C1/C2 nella lettura nuova")
    for ds, s in el.items():
        trovati = collections.Counter(nuova[(ds, r)][1] for r in s if (ds, r) in nuova)
        mancano = sum((ds, r) not in nuova for r in s)
        print(f"{ds}: righe dell'elenco {len(s)}, nella lettura {sum(trovati.values())}, assenti {mancano}; date: "
              + ", ".join(f"{d}: {trovati[d]}" for d in sorted(trovati)))

    print("\n== 7. file con ultimo accesso piu' vecchio di 40 giorni alla data della lettura nuova (tutti i tipi)")
    if oggi:
        soglia = (datetime.date.fromisoformat(oggi) - datetime.timedelta(days=40)).isoformat()
        vecchi = collections.Counter((ds, tipo(rel)) for (ds, rel), (_, d) in nuova.items() if d < soglia)
        print(f"data della lettura meno 40 giorni: {soglia}; file con ultimo accesso prima di quel giorno: "
              + (", ".join(f"{k[0]} {k[1]}: {n}" for k, n in sorted(vecchi.items())) or "nessuno"))
        piu = min(d for _, d in nuova.values())
        print(f"ultimo accesso piu' vecchio fra tutti i file delle due cartelle: {piu} (40 giorni dal {piu40(piu)})")


if __name__ == "__main__":
    main()
