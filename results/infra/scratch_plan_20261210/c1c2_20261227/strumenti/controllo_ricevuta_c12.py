#!/usr/bin/env python3
"""Controllo sul Mac, in sola lettura, dell'esito di una copia di C1/C2 (PROPOSTA_C1C2.md, sezione 4, passo 5).

Confronta la ricevuta `sha256_copie.txt` scritta dal job di copia («sha256  percorso», da `sha256sum`, copiata sul Mac) con
l'elenco congelato della stessa cartella e con il log del job. Controlla:
- la ricevuta ha una riga per riga dell'elenco, con gli stessi percorsi nello stesso ordine (lo script la scrive cosi');
- ogni sha256 della ricevuta ha 64 cifre esadecimali;
- il log ha la riga «COPIATI n GIA_PRESENTI 0 PROBLEMI 0 SU n», con n uguale alle righe dell'elenco, e «ESITO: COPIA VERIFICATA»;
- il log ha la riga «RICEVUTA … righe n sha256 h», con n uguale alle righe dell'elenco e h uguale allo sha256 della ricevuta
  copiata sul Mac;
- nel log non ci sono righe «MANCA», «DIVERSO», «CANCELLO» o «ERRORE»;
- se dato, lo sha256 dell'elenco atteso (quello passato alla copia) e' quello dell'elenco copiato sul Mac.
Stampa solo conteggi e sha256: nessun percorso. Codice d'uscita: 0 se tutto torna, 1 altrimenti.

Uso: controllo_ricevuta_c12.py <elenco congelato> <ricevuta sha256_copie.txt> <log del job> [<sha256 atteso dell'elenco>]
"""
import hashlib
import re
import sys
from datetime import datetime
from pathlib import Path

el_p, ri_p, log_p = sys.argv[1], sys.argv[2], sys.argv[3]
atteso = sys.argv[4] if len(sys.argv) > 4 else None
el_b, ri_b = Path(el_p).read_bytes(), Path(ri_p).read_bytes()
log = Path(log_p).read_text(encoding="utf-8", errors="replace").splitlines()
print(f"# controllo_ricevuta_c12.py, eseguito sul Mac: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
problemi = []
el = [r.split(b"\t", 1)[1] for r in el_b.split(b"\n") if r]
ri = []
for i, r in enumerate(ri_b.split(b"\n"), 1):
    if not r:
        continue
    m = re.match(rb"^([0-9a-f]{64})  (.+)$", r)
    if not m:
        problemi.append(f"ricevuta, riga {i}: formato inatteso")
        continue
    ri.append((m.group(1), m.group(2)))
sha_el, sha_ri = hashlib.sha256(el_b).hexdigest(), hashlib.sha256(ri_b).hexdigest()
print(f"elenco congelato: righe {len(el)}, sha256 {sha_el}")
print(f"ricevuta: righe {len(ri)}, sha256 {sha_ri}, sha256 diversi fra le copie {len(set(h for h, _ in ri))}")
if atteso is not None and atteso != sha_el:
    problemi.append(f"sha256 dell'elenco {sha_el} diverso dall'atteso {atteso}")
if not ri_b.endswith(b"\n"):
    problemi.append("ricevuta: ultima riga senza a capo")
if len(ri) != len(el):
    problemi.append(f"ricevuta con {len(ri)} righe, elenco con {len(el)}")
diversi = sum(1 for (_, p), q in zip(ri, el) if p != q)
if diversi:
    problemi.append(f"{diversi} percorsi della ricevuta diversi da quelli dell'elenco, nello stesso ordine")
n = len(el)
riga_copiati = [r for r in log if r.startswith("COPIATI ")]
print(f"log, riga dei conteggi: {riga_copiati[-1] if riga_copiati else 'assente'}")
if riga_copiati != [f"COPIATI {n} GIA_PRESENTI 0 PROBLEMI 0 SU {n}"]:
    problemi.append(f"riga dei conteggi diversa da «COPIATI {n} GIA_PRESENTI 0 PROBLEMI 0 SU {n}»")
esito = [r for r in log if r.startswith("ESITO:")]
print(f"log, riga dell'esito: {esito[-1] if esito else 'assente'}")
if len(esito) != 1 or not esito[0].startswith("ESITO: COPIA VERIFICATA"):
    problemi.append("manca la riga «ESITO: COPIA VERIFICATA», o non e' l'unica riga d'esito")
ricevuta = [r for r in log if r.startswith("RICEVUTA ")]
m = re.match(r"^RICEVUTA \S+ righe (\d+) sha256 ([0-9a-f]{64})$", ricevuta[-1]) if ricevuta else None
if len(ricevuta) != 1 or not m:
    problemi.append("manca la riga «RICEVUTA … righe n sha256 h», o non e' l'unica")
else:
    print(f"log, ricevuta: righe {m.group(1)}, sha256 {m.group(2)}")
    if int(m.group(1)) != n:
        problemi.append(f"il log scrive {m.group(1)} righe nella ricevuta, l'elenco ne ha {n}")
    if m.group(2) != sha_ri:
        problemi.append("lo sha256 della ricevuta scritto nel log e' diverso da quello della copia sul Mac")
cattive = [r for r in log if r.startswith(("MANCA ", "DIVERSO ", "CANCELLO", "ERRORE"))]
print(f"log, righe MANCA/DIVERSO/CANCELLO/ERRORE: {len(cattive)}")
if cattive:
    problemi.append(f"{len(cattive)} righe MANCA/DIVERSO/CANCELLO/ERRORE nel log")
print(f"PROBLEMI: {len(problemi)}")
for p in problemi:
    print(f"  - {p}")
sys.exit(1 if problemi else 0)
