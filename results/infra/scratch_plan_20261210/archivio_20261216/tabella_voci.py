#!/usr/bin/env python3
"""Tabella delle voci dell'archivio, generata dallo script e dall'elenco per file (nessun numero scritto a mano).

Uso: tabella_voci.py <scripts/slurm/archive_scratch_to_work.sbatch> <elenco_file_runs_e_copie.tsv> > voci_archivio.md
"""
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from simula_spazio import G, VARIANTI, leggi_specs, leggi_tsv, per_voce  # noqa: E402

SCRATCH = "/leonardo_scratch/large/userexternal/sbenatti"
ARCH = "/leonardo_work/IscrB_WearUsFM/wearusfm_runs/archivio_scratch_20261216"
REGOLE = {"contorno": "ogni file tranne `data_int16.npy` e `pose_200hz_f16.npy` (in emg2pose_pose anche `pose_stats.json`, che e' il file unico)",
          "tutti": "ogni file",
          "scelti": "ogni file che non finisce in `.pt`, piu' i `.pt` di `KEEP_PT`"}


def main():
    voci = leggi_specs(sys.argv[1])
    pt = leggi_tsv(sys.argv[2])
    varianti = [per_voce(voci, pt, s) for _, s in VARIANTI]
    print("# Voci dell'archivio (generato da `tabella_voci.py`, non modificare a mano)\n")
    print(f"Sorgente: `{SCRATCH}/<cartella>`. Destinazione: `{ARCH}/<cartella>` (stesso percorso relativo).")
    print("Il file unico `data/processed/emg2pose_pose/pose_stats.json` (7.377 byte, sha256 fissato) va in")
    print("`/leonardo_work/IscrB_WearUsFM/wearusfm_runs/results/storage_archive_20261216/ingressi_congelati/pose_stats.json`.\n")
    print("Regole: " + "; ".join(f"`{k}` = {v}" for k, v in REGOLE.items()) + ".\n")
    print("GiB da copiare secondo quanti gemelli e doppi sha256 conferma: A = 7 gemelli, B = 11 gemelli, C = 11 gemelli e 5 doppi.\n")
    print("| # | Voce | Cartella sotto le due radici | Regola | File | Byte | GiB scelti | .pt scelti | GiB da copiare A / B / C |")
    print("|---:|---|---|---|---:|---:|---:|---:|---|")
    tot_f = tot_b = 0
    for i, (nome, rel, regola, nfile, nbyte) in enumerate(voci):
        npt = sum(1 for p in pt if p.split("/")[0] == nome) if regola == "scelti" else 0
        abc = " / ".join(f"{varianti[k][i][1] / G:.2f}" for k in range(3))
        print(f"| {i + 1} | `{nome}` | `{rel}` | {regola} | {nfile} | {nbyte} | {nbyte / G:.3f} | {npt} | {abc} |")
        tot_f += nfile
        tot_b += nbyte
    abc = " / ".join(f"{sum(b for _, b in varianti[k]) / G:.2f}" for k in range(3))
    print(f"| | **Totale** | | | **{tot_f}** | **{tot_b}** | **{tot_b / G:.3f}** | **{len(pt)}** | **{abc}** |")


if __name__ == "__main__":
    main()
