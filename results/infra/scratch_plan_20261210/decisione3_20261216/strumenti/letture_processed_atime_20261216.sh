#!/bin/bash
# Lettura di SOLA LETTURA (16/12/2026): per ogni voce di data/processed su SCRATCH, quanti file e quanti GiB per data di
# ultimo accesso. Solo metadati (find -printf): nessun file viene aperto, quindi nessuna data di accesso cambia.
# Uso dal Mac:  bash sshl.sh 'bash -s' < letture_processed_atime_20261216.sh > uscita.txt
# Tempo massimo 150 secondi per voce: se una voce lo raggiunge, il suo conteggio e' parziale e la riga lo dice.
set -u
S=/leonardo_scratch/large/userexternal/sbenatti
P="$S/data/processed"
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"
echo "## 1) primo livello di data/processed su SCRATCH (tipo e nome)"
find "$P" -mindepth 1 -maxdepth 1 -printf '%y %f\n' 2>/dev/null | sort -k2
echo "## 2) per voce: file e GiB per data di ultimo accesso"
for d in "$P"/*; do
  n=$(basename "$d")
  [ -d "$d" ] || continue
  t0=$(date +%s)
  echo "-- $n"
  timeout 150 find "$d" -type f -printf '%AY-%Am-%Ad %s\n' 2>/dev/null \
    | awk '{c[$1]++; b[$1] += $2} END {for (k in c) printf "   %s file=%d GiB=%.2f\n", k, c[k], b[k] / 1073741824}' | sort
  t1=$(date +%s)
  el=$((t1 - t0))
  if [ "$el" -ge 149 ]; then echo "   ATTENZIONE: tempo massimo raggiunto ($el s), conteggio PARZIALE"; else echo "   letta in $el s"; fi
done
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
