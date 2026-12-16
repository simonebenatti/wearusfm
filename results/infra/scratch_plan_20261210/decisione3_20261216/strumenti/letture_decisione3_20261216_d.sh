#!/bin/bash
# Letture di SOLA LETTURA su Leonardo (16/12/2026), quarta parte: per `emg2pose` e `emg2pose_pose` i NOMI e i byte dei file con
# ultimo accesso piu' vecchio di 30 giorni (fermi al giro del 12/11), nello stesso formato della terza parte, per confrontarli
# sul Mac con gli split del manifest. Solo metadati (`lfs find`, poi `stat` sui soli file trovati): nessun file viene aperto.
# L'uscita resta sul Mac: nel repo vanno i conteggi.
set -u
S=/leonardo_scratch/large/userexternal/sbenatti
P="$S/data/processed"
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"
for n in emg2pose emg2pose_pose; do
  d="$P/$n"
  t0=$(date +%s)
  echo "## $n: struttura (prime 4 voci al primo livello, poi 6 file qualunque)"
  find "$d" -mindepth 1 -maxdepth 1 -printf '   %y %f\n' 2>/dev/null | sort | head -n 4
  timeout 60 find "$d" -type f -printf '   es: %P\n' 2>/dev/null | head -n 6
  echo "## $n: file con ultimo accesso prima del 2026-11-16 (byte, data di accesso, percorso)"
  timeout 600 lfs find "$d" --type f --atime +30 -print0 2>/dev/null \
    | timeout 600 xargs -0 -r stat -c '%s	%x	%n' 2>/dev/null \
    | awk -F'\t' -v pre="$d/" '{split($2, a, " "); p = $3; sub(pre, "", p); print $1 "\t" a[1] "\t" p}' | sort -t "$(printf '\t')" -k3
  t1=$(date +%s)
  echo "## $n: fine in $((t1 - t0)) s"
  if [ $((t1 - t0)) -ge 590 ]; then echo "## $n: ATTENZIONE, tempo massimo raggiunto: elenco forse PARZIALE"; fi
done
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
