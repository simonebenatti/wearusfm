#!/bin/bash
# Conteggio indipendente da date_accesso_c12.py (27/12/2026): dalla lettura _e (righe "byte<TAB>data<TAB>percorso"), senza il
# manifest e senza il codice di quello strumento, conta gli array per nome del file (data_int16.npy = EMG, pose_200hz_f16.npy =
# posa) e per data di ultimo accesso, e gli altri file per data. Stampa solo nomi dei due tipi di array, date e conteggi.
# Uso: bash conta_array_c12.sh <lettura _e>
set -euo pipefail
echo "# conta_array_c12.sh, sul Mac: conteggio indipendente per tipo e data, senza manifest; solo conteggi e date"
awk -F'\t' 'NF==3 && $1 ~ /^[0-9]+$/ { n = split($3, p, "/"); f = p[n]
  if (f == "data_int16.npy" || f == "pose_200hz_f16.npy") { c[f " " $2]++; t[f]++ } else o[$2]++; r++ }
  END { for (k in c) print "array " k " " c[k]; for (k in t) print "totale " k " " t[k]; for (k in o) print "non array " k " " o[k]
        print "righe di file " r }' "$1" | LC_ALL=C sort
