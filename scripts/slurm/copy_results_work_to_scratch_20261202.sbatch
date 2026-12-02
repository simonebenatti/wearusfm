#!/bin/bash
#SBATCH -A IscrB_WearUsFM
#SBATCH -p lrd_all_serial
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --time=04:00:00
#SBATCH -J COPY-WORK-SCRATCH-20261202
#SBATCH -o /leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/logs/copy_work_scratch_20261202_%j.out
#SBATCH -e /leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/logs/copy_work_scratch_20261202_%j.out
# 02/12/2026, Simone «Sì, sposta»: copia dei risultati diagnostici della linea 3 e di finetune15 da $WORK a $SCRATCH
# (liberare ~17 GB su $WORK per i cancelli della linea 1). QUESTO JOB NON CANCELLA NULLA: rsync + sha256 per file
# su sorgente e copia; la rimozione degli originali e' un passo separato dopo aver letto il verdetto.
set -uo pipefail
SRC="$WORK/wearusfm_runs/results"
DST="$SCRATCH/wearusfm_runs/results"
DIRS=(contrastive_targets_20261118 contrastive_common_diagnostics_20261118 contrastive_preflight_20261118_bf16 contrastive_preflight_20261118_mmap finetune15_20261105)
mkdir -p "$DST"
ok=0; bad=0
for d in "${DIRS[@]}"; do
  echo "=== $d ==="
  if [ -L "$SRC/$d" ] || [ ! -d "$SRC/$d" ]; then echo "SORGENTE ASSENTE O LINK: $d"; bad=$((bad+1)); continue; fi
  if [ -e "$DST/$d" ]; then echo "DESTINAZIONE GIA' ESISTENTE, non toccata: $d"; bad=$((bad+1)); continue; fi
  if ! rsync -a "$SRC/$d/" "$DST/$d/"; then echo "FALLITO rsync: $d"; bad=$((bad+1)); continue; fi
  a=$(cd "$SRC/$d" && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
  b=$(cd "$DST/$d" && find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
  n_a=$(find "$SRC/$d" -type f | wc -l); n_b=$(find "$DST/$d" -type f | wc -l)
  l_a=$(find "$SRC/$d" -type l | wc -l); l_b=$(find "$DST/$d" -type l | wc -l)
  if [ "$a" = "$b" ] && [ "$n_a" = "$n_b" ] && [ "$l_a" = "$l_b" ]; then echo "VERIFICATO $d: $n_a file, $l_a link, indice sha256 $a"; ok=$((ok+1)); else echo "MISMATCH $d: file $n_a/$n_b link $l_a/$l_b sha $a/$b"; bad=$((bad+1)); fi
done
echo "=== riepilogo: verificati=$ok problemi=$bad su ${#DIRS[@]} ==="
[ "$bad" = 0 ]
