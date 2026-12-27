#!/usr/bin/env python3
"""Controllo del passo 3 di C1/C2 (PROPOSTA_C1C2.md, sezione 4), sul Mac e in sola lettura.

Confronta l'elenco congelato scritto dal job di elenco («byte<TAB>percorso», copiato sul Mac) con l'elenco previsto dalla lettura
delle 21:54 del 26/12 (previsione_elenchi_c1c2.py). Regole della proposta:
- ogni riga dell'elenco del job deve essere nell'elenco previsto, con gli stessi byte: una riga fuori ferma tutto;
- una riga prevista che manca va bene solo se il file c'e' ancora con accesso dal 28/11 in poi: qui si contano e si scrivono
  (solo sul Mac) i percorsi mancanti, da rileggere sui metadati con lo strumento delle 21:54;
- se gli elenchi coincidono, lo sha256 e' quello previsto.
Controlla anche righe malformate, percorsi ripetuti e ordine (LC_ALL=C sul percorso, come lo script). Stampa solo conteggi,
byte e sha256: nessun percorso (contengono i nomi di soggetti e sessioni).

Uso: controllo_elenco_c12.py <elenco del job> <elenco previsto> <file dei mancanti, sul Mac> [<sha256 stampato dal job>]
Codice d'uscita: 0 se coincidono; 4 se l'elenco del job e' un sottoinsieme (righe mancanti da rileggere); 1 se va fermato tutto.
"""
import hashlib
import sys
from datetime import datetime
from pathlib import Path


def leggi(p):
    dati = Path(p).read_bytes()
    righe, problemi = [], []
    if dati and not dati.endswith(b"\n"):
        problemi.append("ultima riga senza a capo")
    for i, r in enumerate(dati.split(b"\n")[:-1] if dati.endswith(b"\n") else dati.split(b"\n"), 1):
        f = r.split(b"\t")
        if len(f) != 2 or not f[0].isdigit() or not f[1]:
            problemi.append(f"riga {i} malformata")
            continue
        righe.append((f[1], int(f[0])))
    return dati, righe, problemi


job_p, prev_p, manc_p = sys.argv[1], sys.argv[2], Path(sys.argv[3])
sha_stampato = sys.argv[4] if len(sys.argv) > 4 else None
dati_j, job, prob_j = leggi(job_p)
dati_p, prev, prob_p = leggi(prev_p)
print(f"# controllo_elenco_c12.py, eseguito sul Mac: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
sha_j, sha_p = hashlib.sha256(dati_j).hexdigest(), hashlib.sha256(dati_p).hexdigest()
print(f"elenco del job: righe {len(job)}, byte {sum(b for _, b in job)}, sha256 {sha_j}")
print(f"elenco previsto: righe {len(prev)}, byte {sum(b for _, b in prev)}, sha256 {sha_p}")
fermo = []
if prob_j:
    fermo.append(f"elenco del job: {len(prob_j)} problemi di formato ({'; '.join(prob_j[:3])})")
if prob_p:
    fermo.append(f"elenco previsto: {len(prob_p)} problemi di formato")
pj = [p for p, _ in job]
if len(set(pj)) != len(pj):
    fermo.append(f"elenco del job: {len(pj) - len(set(pj))} percorsi ripetuti")
if pj != sorted(pj):
    fermo.append("elenco del job: non ordinato come LC_ALL=C sul percorso")
if sha_stampato is not None and sha_stampato != sha_j:
    fermo.append(f"sha256 stampato dal job {sha_stampato} diverso da quello della copia sul Mac")
prev_d = dict(prev)
fuori = [(p, b) for p, b in job if prev_d.get(p) != b]
job_s = set(pj)
mancanti = [p for p, _ in prev if p not in job_s]
print(f"righe fuori dall'elenco previsto (percorso assente o byte diversi): {len(fuori)}")
print(f"righe previste che mancano dall'elenco del job: {len(mancanti)}, byte {sum(prev_d[p] for p in mancanti)}")
manc_p.write_bytes(b"".join(p + b"\n" for p in mancanti))
print(f"percorsi mancanti scritti sul Mac: {len(mancanti)} righe")
if fuori:
    fermo.append(f"{len(fuori)} righe fuori dall'elenco previsto")
if fermo:
    print("ESITO: FERMO. " + "; ".join(fermo))
    sys.exit(1)
if not mancanti:
    print("ESITO: UGUALE all'elenco previsto" + ("" if sha_j == sha_p else " (ATTENZIONE: sha256 diverso)"))
    sys.exit(0 if sha_j == sha_p else 1)
print("ESITO: SOTTOINSIEME dell'elenco previsto: rileggere i metadati delle righe mancanti prima della copia")
sys.exit(4)
