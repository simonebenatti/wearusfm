#!/usr/bin/env python3
"""Riconciliazione per sessione di `emg2pose` (EMG) e `emg2pose_pose` (pose e maschere), dalla lettura del 16/12 13:04-13:13.

Uso: riconcilia_emg2pose_sessioni.py <manifest.json.gz> <letture_decisione3_20261216_e.txt> [uscita JSON con i soli conteggi]
Solo file locali. Stampa SOLO conteggi (nessun nome di soggetto o di sessione).

Per ogni sessione del manifest di emg2pose (split pretraining, pretraining con peso 0, test) raccoglie i file delle due radici:
EMG (`data_int16.npy`, `metadata.json`, eventuale `metadata.pre_qc_revision.json`) e pose (`pose_200hz_f16.npy`,
`pose_valid.npy`, `pose_meta.json`). Un file e' esposto 40 giorni dopo il suo ultimo accesso (se la pulizia guarda
l'accesso). Una sessione e' «completa» se ci sono tutti i suoi file; e' «a rischio entro la data D» se almeno uno dei suoi
file ha ultimo accesso + 40 giorni <= D.

Insiemi stampati:
- A_emg: sessioni con l'array EMG letto l'ultima volta fra il 13/11 e il 30/11 (l'elenco da 5.837 di GPT, per il pretraining);
- A_pose: sessioni con l'array di posa letto fra il 13/11 e il 30/11 (l'elenco da 5.883);
- unione, intersezione, differenze, e il peso dei file completi (EMG + pose + maschere + sidecar) dell'unione;
- a rischio entro varie date (29/12, 08/01, 14/01, 25/01), con il peso della sessione completa.
"""
import collections
import datetime
import gzip
import json
import re
import sys

G = 2**30
EMG_FILES = ("data_int16.npy", "metadata.json", "metadata.pre_qc_revision.json")
POSE_FILES = ("pose_200hz_f16.npy", "pose_valid.npy", "pose_meta.json")
DATE_RISCHIO = ("2026-12-22", "2026-12-29", "2027-01-01", "2027-01-08", "2027-01-14", "2027-01-25")


def leggi_manifest(percorso):
    with gzip.open(percorso, "rt", encoding="utf-8") as f:
        m = json.load(f)
    ic = {c: i for i, c in enumerate(m["columns"])}
    sess = {}
    for r in m["rows"]:
        if r[ic["dataset"]] != "emg2pose":
            continue
        sp = r[ic["split"]]
        if sp == "pretraining" and not r[ic["weight"]]:
            sp = "pretraining (peso 0)"
        sess[(str(r[ic["subject"]]), str(r[ic["session"]]))] = sp
    return sess


def leggi_file(percorso):
    """{(radice, soggetto, sessione): {nome: (byte, accesso)}} e i file fuori schema."""
    out = collections.defaultdict(dict)
    altri = collections.Counter()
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
        pezzi = f[2].split("/")
        if len(pezzi) != 3:
            altri[(ds, len(pezzi))] += 1
            continue
        out[(ds, pezzi[0], pezzi[1])][pezzi[2]] = (int(f[0]), f[1])
    return out, altri


def piu40(data):
    return (datetime.date.fromisoformat(data) + datetime.timedelta(days=40)).isoformat()


def main():
    sess = leggi_manifest(sys.argv[1])
    files, altri = leggi_file(sys.argv[2])
    print(f"sessioni di emg2pose nel manifest: {len(sess)} ({dict(collections.Counter(sess.values()))})")
    print(f"file fuori dallo schema soggetto/sessione/file: {dict(altri)}")
    righe = {}
    per_split = collections.defaultdict(list)
    mancanti = collections.Counter()
    for k, sp in sess.items():
        e = files.get(("emg2pose",) + k, {})
        p = files.get(("emg2pose_pose",) + k, {})
        tutti = [("emg2pose", n, v) for n, v in e.items()] + [("emg2pose_pose", n, v) for n, v in p.items()]
        if "data_int16.npy" not in e or "metadata.json" not in e:
            mancanti[(sp, "EMG incompleto")] += 1
        if any(n not in p for n in POSE_FILES):
            mancanti[(sp, "pose incomplete")] += 1
        extra = [n for n in e if n not in EMG_FILES] + [n for n in p if n not in POSE_FILES]
        if extra:
            mancanti[(sp, "file inattesi")] += 1
        righe[k] = {
            "split": sp,
            "byte": sum(v[0] for _, _, v in tutti),
            "byte_emg": sum(v[0] for v in e.values()),
            "byte_pose": sum(v[0] for v in p.values()),
            "file": len(tutti),
            "acc_emg_array": e.get("data_int16.npy", (0, "9999-99-99"))[1],
            "acc_pose_array": p.get("pose_200hz_f16.npy", (0, "9999-99-99"))[1],
            "acc_min": min((v[1] for _, _, v in tutti), default="9999-99-99"),
        }
        per_split[sp].append(k)
    print(f"sessioni con file mancanti o inattesi: {dict(mancanti)}")
    tot = {}
    for sp, ks in sorted(per_split.items()):
        b = sum(righe[k]["byte"] for k in ks)
        n = sum(righe[k]["file"] for k in ks)
        tot[sp] = (len(ks), n, b)
        print(f"split {sp}: {len(ks)} sessioni, {n} file, {b / G:.3f} GiB (EMG {sum(righe[k]['byte_emg'] for k in ks) / G:.3f} + pose {sum(righe[k]['byte_pose'] for k in ks) / G:.3f})")
    print()
    risultato = {"sessioni_manifest": len(sess), "per_split": {}, "unione_13_30_novembre": {}, "a_rischio_entro": {}}
    for sp in ("pretraining", "pretraining (peso 0)", "test"):
        ks = per_split.get(sp, [])
        a_emg = {k for k in ks if "2026-11-13" <= righe[k]["acc_emg_array"] <= "2026-11-30"}
        a_pose = {k for k in ks if "2026-11-13" <= righe[k]["acc_pose_array"] <= "2026-11-30"}
        u = a_emg | a_pose
        def peso(insieme, campo="byte"):
            return sum(righe[k][campo] for k in insieme)
        print(f"[{sp}] array EMG letto 13-30/11: {len(a_emg)} sessioni; array di posa letto 13-30/11: {len(a_pose)}; "
              f"in entrambi: {len(a_emg & a_pose)}; solo EMG: {len(a_emg - a_pose)}; solo pose: {len(a_pose - a_emg)}; unione: {len(u)}")
        print(f"   peso dell'unione con le sessioni complete (EMG + pose + maschere + sidecar): {peso(u) / G:.3f} GiB "
              f"(EMG {peso(u, 'byte_emg') / G:.3f}, pose {peso(u, 'byte_pose') / G:.3f}); file {sum(righe[k]['file'] for k in u)}")
        print(f"   per confronto, i soli file letti 13-30/11: EMG {peso(a_emg, 'byte_emg') / G:.3f} + pose {peso(a_pose, 'byte_pose') / G:.3f} GiB")
        risultato["per_split"][sp] = {"sessioni": len(ks), "file": tot.get(sp, (0, 0, 0))[1], "byte": tot.get(sp, (0, 0, 0))[2]}
        risultato["unione_13_30_novembre"][sp] = {
            "sessioni_emg": len(a_emg), "sessioni_pose": len(a_pose), "entrambi": len(a_emg & a_pose), "unione": len(u),
            "byte_unione_completa": peso(u), "byte_emg_unione": peso(u, "byte_emg"), "byte_pose_unione": peso(u, "byte_pose"),
            "file_unione_completa": sum(righe[k]["file"] for k in u)}
        for d in DATE_RISCHIO:
            r = {k for k in ks if piu40(righe[k]["acc_min"]) <= d}
            risultato["a_rischio_entro"].setdefault(sp, {})[d] = {"sessioni": len(r), "byte": peso(r), "file": sum(righe[k]["file"] for k in r)}
            print(f"   a rischio entro il {d} (almeno un file della sessione con ultimo accesso + 40 giorni <= data): "
                  f"{len(r)} sessioni, {peso(r) / G:.3f} GiB complete")
        print()
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w", encoding="utf-8") as fh:
            json.dump(risultato, fh, ensure_ascii=False, indent=1)
        print(f"scritto {sys.argv[3]}")


if __name__ == "__main__":
    main()
