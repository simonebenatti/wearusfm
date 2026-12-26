#!/usr/bin/env python3
"""Previsione degli elenchi congelati che scriverebbe preserve_stale_processed.sbatch (MODE=list) per C1/C2, dalla lettura _e.

Per ogni cartella (emg2pose, emg2pose_pose) scrive, SOLO sul Mac, l'elenco previsto «byte<TAB>percorso» ordinato come lo script
(LC_ALL=C sort sul percorso): array con ultimo accesso dopo il 12/11 (quelli fermi al 12/11 li copia B, che li rilegge) e prima
della soglia (data, ore 00:00 locali). Stampa per cartella righe, byte, GiB e sha256 dell'elenco previsto (niente nomi).
Se dopo la lettura nessun job rilegge questi array, l'elenco del job ha lo stesso sha256; altrimenti e' un sottoinsieme.

Uso: previsione_elenchi_c1c2.py <lettura _e> <soglia AAAA-MM-GG> <cartella di uscita sul Mac>
"""
import hashlib
import re
import sys
from pathlib import Path

ARRAY = ("data_int16.npy", "pose_200hz_f16.npy")
lettura, soglia, uscita = sys.argv[1], sys.argv[2], Path(sys.argv[3])
uscita.mkdir(parents=True, exist_ok=True)
righe = {"emg2pose": [], "emg2pose_pose": []}
ds = None
for r in open(lettura, encoding="utf-8", errors="replace"):
    r = r.rstrip("\n")
    m = re.match(r"^## (\S+): (.*)$", r)
    if m:
        ds = m.group(1) if m.group(2).startswith("tutti i file") else None
        continue
    if r.startswith("#") or ds not in righe:
        continue
    f = r.split("\t")
    if len(f) != 3 or not f[0].isdigit():
        continue
    byte, acc, rel = int(f[0]), f[1], f[2]
    if rel.rsplit("/", 1)[-1] in ARRAY and "2026-11-12" < acc < soglia:
        righe[ds].append((rel.encode("utf-8"), byte))
for ds, v in righe.items():
    v.sort()
    testo = b"".join(str(b).encode() + b"\t" + p + b"\n" for p, b in v)
    (uscita / f"elenco_previsto_{ds}_{soglia}.tsv").write_bytes(testo)
    tot = sum(b for _, b in v)
    print(f"{ds}: soglia {soglia} 00:00, righe {len(v)}, byte {tot}, GiB {tot / 2**30:.3f}, sha256 {hashlib.sha256(testo).hexdigest()}")
