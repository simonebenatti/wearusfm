#!/bin/bash
# Letture di SOLA LETTURA su Leonardo (16/12/2026), terza parte: i NOMI dei file di data/processed su SCRATCH con ultimo
# accesso anteriore al 16/11/2026 (cioe' fermi al giro del 12/11), per confrontarli sul Mac con gli split del manifest.
# Solo metadati (find -printf): nessun file viene aperto, nessuna data cambia. L'uscita resta sul Mac: nel repo vanno i conteggi.
set -u
S=/leonardo_scratch/large/userexternal/sbenatti
P="$S/data/processed"
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"
for n in emg2qwerty hyser kaifosh ninapro_db10 ninapro_db2 ninapro_db3 ninapro_db4 ninapro_db6 ninapro_db7 ninapro_db8 zhang2026; do
  d="$P/$n"
  t0=$(date +%s)
  echo "## $n: struttura (prime 6 voci al primo livello, poi 4 file qualunque)"
  find "$d" -mindepth 1 -maxdepth 1 -printf '   %y %f\n' 2>/dev/null | sort | head -n 6
  timeout 60 find "$d" -type f -printf '   es: %P\n' 2>/dev/null | head -n 4
  echo "## $n: file con ultimo accesso prima del 2026-11-16 (byte, data di accesso, percorso)"
  timeout 240 find "$d" -type f ! -newerat '2026-11-16 00:00:00' -printf '%s\t%AY-%Am-%Ad\t%P\n' 2>/dev/null | sort -t "$(printf '\t')" -k3
  t1=$(date +%s)
  echo "## $n: fine in $((t1 - t0)) s"
done
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
