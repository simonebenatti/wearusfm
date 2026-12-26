#!/usr/bin/env python3
"""Controllo indipendente, sul Mac, della ricevuta e dei manifest di B (STORAGE-ARCHIVE-FAST-20261216-a1 = job 429667).

Uso: python3 -I sintesi_esito_B_20261227.py <cartella run_429667 copiata sul Mac> <elenco_congelato.tsv copiato sul Mac> <uscita>

Controlla:
  1. sha256, righe e byte dell'elenco congelato uguali a quelli della ricevuta;
  2. l'elenco scelto e' la selezione dell'elenco congelato secondo la regola della ricevuta: righe il cui file e' data_int16.npy o
     pose_200hz_f16.npy, tranne quelle sotto la cartella esclusa (kaifosh), nello stesso ordine; file e byte uguali alla ricevuta;
  3. il manifest delle copie (sha256_copie.txt) ha lo sha256 scritto nella ricevuta, una riga per file scelto, con gli stessi
     percorsi nello stesso ordine, sha256 di 64 cifre esadecimali, nessun percorso ripetuto;
  4. la ricevuta dice: esito COMPLETA (codice 0), problemi 0, copie presenti = file e byte scelti;
  5. (aggiunti dopo la seconda rilettura del 27/12) i valori firmati il 17/12, fissati qui: elenco congelato con sha256 e389ac1f...,
     24.579 righe e 52.510.454.365 byte; scelti 6.576 file e 37.094.420.418 byte; prima riga della ricevuta con il job 429667, il
     commit e lo sha256 dello script firmati.
Scrive solo conteggi, byte, sha256 ed esiti, piu' il numero di file per cartella di primo livello (nome del dataset) e per tipo di
array: nessun percorso di file.
"""
import hashlib
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path


FIRMATI = {"sha_elenco": "e389ac1f8417821ecb69d4136df63041fd3176a97895823cf29c116cbb87a394", "righe": 24579,
           "byte_elenco": 52510454365, "file_scelti": 6576, "byte_scelti": 37094420418}
RX_JOB = re.compile(r"^job: 429667 su \S+, \d{4}-\d\d-\d\d \d\d:\d\d:\d\d CET; commit atteso: e9c1a9dc68eb6228521bb699e719d76800515327; "
                    r"sha256 dello script: 05379c60e389588c8f468b0a227729e02a8ee078c903b9c28a19bce822bdfdfd$")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    run, cong, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    ric = (run / "ricevuta.txt").read_text(encoding="utf-8").split("\n")
    problemi = []
    if not RX_JOB.match(ric[0]):
        problemi.append("prima riga della ricevuta senza il job, il commit e lo sha256 dello script firmati")
    m = re.search(r"sha256 ([0-9a-f]{64}); (\d+) righe, (\d+) byte", ric[1])
    l_sha, l_rows, l_bytes = m.group(1), int(m.group(2)), int(m.group(3))
    m = re.search(r"^scelti: (\d+) file, (\d+) byte \(array data_int16\.npy e pose_200hz_f16\.npy, tranne (\S+)\)$", ric[2])
    s_files, s_bytes, escl = int(m.group(1)), int(m.group(2)), m.group(3)
    m = re.search(r"^in questo tentativo: copiati e verificati (\d+); gia' presenti e uguali (\d+); problemi (\d+)$", ric[4])
    copied, skipped, bad = (int(x) for x in m.groups())
    m = re.search(r"^copie presenti in tutto: (\d+) file, (\d+) byte; manifest sha256_copie\.txt: sha256 ([0-9a-f]{64})$", ric[5])
    p_files, p_bytes, man_sha = int(m.group(1)), int(m.group(2)), m.group(3)
    esito = ric[7]
    righe_c = [r for r in cong.read_text(encoding="utf-8", errors="surrogateescape").split("\n") if r]
    if sha_file(cong) != l_sha:
        problemi.append("sha256 dell'elenco congelato diverso dalla ricevuta")
    b_cong = 0
    sel_atteso = []
    for r in righe_c:
        size, rel = r.split("\t", 1)
        b_cong += int(size)
        nome = rel.rsplit("/", 1)[-1]
        if nome in ("data_int16.npy", "pose_200hz_f16.npy") and rel.split("/", 1)[0] != escl:
            sel_atteso.append((size, rel))
    if (len(righe_c), b_cong) != (l_rows, l_bytes):
        problemi.append(f"elenco congelato: {len(righe_c)} righe, {b_cong} byte; la ricevuta dice {l_rows}, {l_bytes}")
    scelto = [tuple(r.split("\t", 1)) for r in (run / "elenco_scelto.tsv").read_text(encoding="utf-8", errors="surrogateescape").split("\n") if r]
    if scelto != sel_atteso:
        problemi.append("elenco scelto diverso dalla selezione rifatta dall'elenco congelato")
    n_sel, b_sel = len(scelto), sum(int(s) for s, _ in scelto)
    if (n_sel, b_sel) != (s_files, s_bytes):
        problemi.append(f"elenco scelto: {n_sel} file, {b_sel} byte; la ricevuta dice {s_files}, {s_bytes}")
    man = [r for r in (run / "sha256_copie.txt").read_text(encoding="utf-8", errors="surrogateescape").split("\n") if r]
    if sha_file(run / "sha256_copie.txt") != man_sha:
        problemi.append("sha256 del manifest diverso dalla ricevuta")
    coppie = [(r[:64], r[66:]) for r in man]
    if any(not re.fullmatch(r"[0-9a-f]{64}", h) or r[64:66] != "  " for (h, _), r in zip(coppie, man)):
        problemi.append("righe del manifest non nel formato 'sha256  percorso'")
    if [rel for _, rel in coppie] != [rel for _, rel in scelto]:
        problemi.append("percorsi del manifest diversi (o in ordine diverso) da quelli dell'elenco scelto")
    if len(set(rel for _, rel in coppie)) != len(coppie):
        problemi.append("percorsi ripetuti nel manifest")
    if (len(man), p_files, p_bytes) != (n_sel, n_sel, b_sel):
        problemi.append("copie presenti diverse dai file scelti")
    if (copied, skipped, bad) != (n_sel, 0, 0):
        problemi.append(f"tentativo: copiati {copied}, gia' presenti {skipped}, problemi {bad}")
    if esito != "esito: COMPLETA (codice 0)":
        problemi.append(f"esito della ricevuta: {esito!r}")
    if (sha_file(cong), len(righe_c), b_cong) != (FIRMATI["sha_elenco"], FIRMATI["righe"], FIRMATI["byte_elenco"]):
        problemi.append("elenco congelato diverso da quello firmato (sha256, righe o byte)")
    if (n_sel, b_sel) != (FIRMATI["file_scelti"], FIRMATI["byte_scelti"]):
        problemi.append(f"scelti {n_sel} file, {b_sel} byte; firmati {FIRMATI['file_scelti']}, {FIRMATI['byte_scelti']}")
    per_ds = Counter(rel.split("/", 1)[0] for _, rel in scelto)
    per_tipo = Counter(rel.rsplit("/", 1)[-1] for _, rel in scelto)
    byte_ds = Counter()
    for s, rel in scelto:
        byte_ds[rel.split("/", 1)[0]] += int(s)
    r = ["# Controllo indipendente sul Mac della ricevuta e dei manifest di B (job 429667), sintesi_esito_B_20261227.py",
         f"# eseguito sul Mac: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
         f"elenco congelato: {len(righe_c)} righe, {b_cong} byte, sha256 {l_sha} (uguale alla ricevuta: {sha_file(cong) == l_sha})",
         f"regola della ricevuta: array data_int16.npy e pose_200hz_f16.npy, tranne {escl}",
         f"elenco scelto: {n_sel} file, {b_sel} byte; uguale alla selezione rifatta dall'elenco congelato: {scelto == sel_atteso}",
         "per cartella di primo livello (file, byte): " + "; ".join(f"{k} {per_ds[k]}, {byte_ds[k]}" for k in sorted(per_ds)),
         "per tipo di array (file): " + "; ".join(f"{k} {per_tipo[k]}" for k in sorted(per_tipo)),
         f"manifest delle copie: {len(man)} righe, sha256 {man_sha} (uguale alla ricevuta: {sha_file(run / 'sha256_copie.txt') == man_sha}); "
         f"stessi percorsi dell'elenco scelto, nello stesso ordine: {[x for _, x in coppie] == [x for _, x in scelto]}",
         f"ricevuta: copiati e verificati {copied}; gia' presenti {skipped}; problemi {bad}; presenti in tutto {p_files} file, {p_bytes} byte; {esito}",
         f"PROBLEMI: {len(problemi)}"] + problemi
    out.write_text("\n".join(r) + "\n", encoding="utf-8")
    print("\n".join(r))


if __name__ == "__main__":
    main()
