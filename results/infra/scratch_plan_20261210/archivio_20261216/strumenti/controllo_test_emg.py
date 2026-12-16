#!/usr/bin/env python3
"""Controllo: byte degli array EMG di test di emg2pose per data di ultimo accesso (lettura delle 18:12). Solo conteggi.
Uso: controllo_test_emg.py <manifest.json.gz> <letture_e_sera.txt>"""
import collections
import sys

sys.path.insert(0, "/Users/simonebenatti/wearusfm_local/scratch_plan_20261210")
from split_array_fermi import manifest, righe, split_di  # noqa: E402

G = 2**30
sess = manifest(sys.argv[1])
per_data = collections.Counter()
n = collections.Counter()
for ds, byte, acc, rel in righe(sys.argv[2], "tutti i file"):
    if ds != "emg2pose" or not rel.endswith("/data_int16.npy"):
        continue
    if split_di(sess, ds, rel) != "test":
        continue
    per_data[acc] += byte
    n[acc] += 1
for d in sorted(per_data):
    print(f"{d}  file={n[d]:>6}  GiB={per_data[d] / G:8.3f}")
fin = sum(b for d, b in per_data.items() if "2026-11-13" <= d <= "2026-11-30")
print(f"letti fra il 13 e il 30/11: {fin / G:.3f} GiB")
tutti = 0
for ds, byte, acc, rel in righe(sys.argv[2], "tutti i file"):
    if ds == "emg2pose" and "2026-11-13" <= acc <= "2026-11-30" and split_di(sess, ds, rel) == "test":
        tutti += byte
print(f"tutti i file di emg2pose (array e metadata.json) delle sessioni di test letti fra il 13 e il 30/11: {tutti / G:.3f} GiB")
