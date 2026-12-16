#!/bin/bash
# Letture di SOLA LETTURA su Leonardo (16/12/2026), quinta parte: per `emg2pose` e `emg2pose_pose` byte, data di ultimo accesso
# e percorso di TUTTI i file, per sapere sul Mac, split per split del manifest, quando ogni parte e' stata letta l'ultima volta.
# Solo metadati (`lfs find`, poi `stat`): nessun file viene aperto, nessuna data di accesso cambia.
# L'uscita resta sul Mac (contiene i nomi di soggetti e sessioni): nel repo vanno i conteggi.
set -u
S=/leonardo_scratch/large/userexternal/sbenatti
P="$S/data/processed"
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"
for n in emg2pose emg2pose_pose; do
  d="$P/$n"
  t0=$(date +%s)
  echo "## $n: tutti i file (byte, data di accesso, percorso)"
  timeout 900 lfs find "$d" --type f -print0 2>/dev/null \
    | timeout 900 xargs -0 -r stat -c '%s	%x	%n' 2>/dev/null \
    | awk -F'\t' -v pre="$d/" '{split($2, a, " "); p = $3; sub(pre, "", p); print $1 "\t" a[1] "\t" p}'
  t1=$(date +%s)
  echo "## $n: fine in $((t1 - t0)) s"
  if [ $((t1 - t0)) -ge 890 ]; then echo "## $n: ATTENZIONE, tempo massimo raggiunto: elenco forse PARZIALE"; fi
done
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
