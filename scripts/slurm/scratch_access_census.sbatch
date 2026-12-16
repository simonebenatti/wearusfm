#!/bin/bash
#SBATCH --account=IscrB_WearUsFM
#SBATCH --partition=lrd_all_serial
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=/leonardo_work/IscrB_WearUsFM/wearusfm_runs/logs/%x_%j.out
# Censimento in SOLA LETTURA delle date di ultimo accesso del corpus processato su $SCRATCH (linea 3, piano 49.046, punto P-1
# della review di Claude del 16/12/2026). Non scrive, non tocca e non apre nessun file dei dati: `find -printf` usa solo lstat,
# che non cambia la data di accesso. Uscita: una tabella per dataset e per giorno di ultimo accesso, sullo stdout del job.
set -euo pipefail
ROOT=/leonardo_scratch/large/userexternal/sbenatti/data/processed
echo "CENSIMENTO ACCESSI $(date '+%F %T') radice $ROOT"
for d in "$ROOT"/*/; do
  name=$(basename "$d")
  find "$d" -type f -printf '%A@ %s\n' | awk -v name="$name" '
    { day = strftime("%Y-%m-%d", int($1)); n[day]++; b[day] += $2; tot++; bytes += $2 }
    END { printf "DATASET %s file %d GiB %.1f\n", name, tot, bytes / 1073741824;
          k = asorti(n, s); for (i = 1; i <= k; i++) printf "  %s %s file %d GiB %.1f\n", name, s[i], n[s[i]], b[s[i]] / 1073741824 }'
done
echo "FINE $(date '+%F %T')"
