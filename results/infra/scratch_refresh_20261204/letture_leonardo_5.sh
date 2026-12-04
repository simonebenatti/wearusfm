#!/bin/bash
# Quinta lettura di SOLA LETTURA su Leonardo (04/12/2026): quanto spazio occupa il perimetro del progetto su $SCRATCH, voce per voce.
# du per voce del primo livello, ciascuna con un tetto di tempo: quello che non finisce resta «non letto». Non scrive nulla sul cluster.
# Uso dal Mac:  ssh -o BatchMode=yes leonardo bash -s < letture_leonardo_5.sh > uscita.txt
set -u
S=/leonardo_scratch/large/userexternal/sbenatti
W=/leonardo_work/IscrB_WearUsFM
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"
echo "# formato: voce|MiB occupati (du -s --block-size=1M)|secondi; «non letto» = tetto di tempo superato"

misura() {  # $1 = percorso assoluto, $2 = etichetta, $3 = tetto in secondi
  local t0=$(date +%s) out
  out=$(timeout "$3" du -s --block-size=1M "$1" 2>/dev/null | awk '{print $1}')
  local dt=$(( $(date +%s) - t0 ))
  if [ -n "$out" ] && [ "$dt" -lt "$3" ]; then echo "$2|$out|$dt"; else echo "$2|non letto|$dt"; fi
}

echo "## bersagli piccoli"
for e in "$S"/wearusfm_runs/*; do misura "$e" "wearusfm_runs/$(basename "$e")" 120; done
misura "$S/external" "external" 60
misura "$S/data/external_benchmarks" "data/external_benchmarks" 120

echo "## dentro wearusfm_runs/results (uscite dei job e copie del 02/12)"
for e in "$S"/wearusfm_runs/results/*; do misura "$e" "wearusfm_runs/results/$(basename "$e")" 60; done
echo "-- link in \$WORK/wearusfm_runs/results che puntano a \$SCRATCH (primo livello):"
find "$W/wearusfm_runs/results" -maxdepth 1 -type l -printf '%f -> %l\n' 2>/dev/null | sort

echo "## data/raw, voce per voce"
for e in "$S"/data/raw/*; do misura "$e" "data/raw/$(basename "$e")" 150; done

echo "## data/processed, voce per voce"
for e in "$S"/data/processed/*; do misura "$e" "data/processed/$(basename "$e")" 240; done

echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
