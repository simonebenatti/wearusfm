#!/bin/bash
# Lettura di SOLA LETTURA (16/12/2026, sera): per ogni voce di data/raw su SCRATCH, quanti file e quanti GiB per data di ultimo
# accesso e per data di modifica. Solo metadati (find -printf): nessun file viene aperto, quindi nessuna data di accesso cambia.
# Uso dal Mac:  bash sshl.sh 'bash -s' < letture_raw_atime_20261216.sh > uscita.txt
# Tempo massimo 120 secondi per voce: se una voce lo raggiunge, il suo conteggio e' parziale e la riga lo dice.
set -u
S=/leonardo_scratch/large/userexternal/sbenatti
P="$S/data/raw"
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"
echo "## 1) primo livello di data/raw su SCRATCH (tipo e nome)"
find "$P" -mindepth 1 -maxdepth 1 -printf '%y %f\n' 2>/dev/null | sort -k2
echo "## 2) per voce: file e GiB per data di ultimo accesso (A) e di modifica (M)"
for d in "$P"/*; do
  n=$(basename "$d")
  [ -d "$d" ] || continue
  t0=$(date +%s)
  echo "-- $n"
  timeout 120 find "$d" -type f -printf '%AY-%Am-%Ad %TY-%Tm-%Td %s\n' 2>/dev/null \
    | awk '{a[$1]++; ab[$1] += $3; m[$2]++; mb[$2] += $3}
           END {for (k in a) printf "   A %s file=%d GiB=%.2f\n", k, a[k], ab[k] / 1073741824;
                for (k in m) printf "   M %s file=%d GiB=%.2f\n", k, m[k], mb[k] / 1073741824}' | sort
  t1=$(date +%s)
  el=$((t1 - t0))
  if [ "$el" -ge 119 ]; then echo "   ATTENZIONE: tempo massimo raggiunto ($el s), conteggio PARZIALE"; else echo "   letta in $el s"; fi
done
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
