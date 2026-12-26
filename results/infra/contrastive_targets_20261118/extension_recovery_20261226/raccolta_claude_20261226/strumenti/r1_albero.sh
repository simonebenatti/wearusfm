#!/bin/bash
# Lettura di sola lettura dell'albero del job 110748 (C0-39237). Nessuna scrittura su Leonardo.
export LC_ALL=C
W=/leonardo_work/IscrB_WearUsFM
S=/leonardo_scratch/large/userexternal/sbenatti
C=contrastive-extension-20261216
CELL=C0-39237
CTRL=$S/wearusfm_runs/$C/control/$CELL
RUN=$S/wearusfm_runs/$C/runs/$CELL
ARC=$W/wearusfm_runs/archive/$C
echo "# host $(hostname) data $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "## sacct 110748 (con i passi)"
sacct -n -P -j 110748 -o JobID,JobName%40,State,ExitCode,Submit,Start,End,ElapsedRaw,TotalCPU,MaxRSS,NodeList,AllocTRES
echo "## elenco control/$CELL"; ls -la --time-style=full-iso "$CTRL"
echo "## elenco runs/$CELL"; ls -la --time-style=full-iso "$RUN"
echo "## elenco archive/$C (WORK, ricorsivo)"; ls -laR --time-style=full-iso "$ARC" 2>&1
echo "## log SLURM"; ls -la --time-style=full-iso "$S"/wearusfm_runs/CONTRAST-49K-C0-39237-20261216_110748.*
echo "## contenuto dei JSON di control (fino a 300 KB l'uno)"
for f in "$CTRL"/*; do
  [ -f "$f" ] || continue
  n=$(stat -c %s "$f")
  echo "--- $f byte=$n"
  if [ "$n" -le 307200 ]; then cat "$f"; echo; else echo "(non stampato: troppo grande)"; fi
done
echo "## SHA-256"
sha256sum "$CTRL"/* 2>&1
for f in checkpoint.pt metrics.jsonl fixed_eval.jsonl pose_panel.jsonl config.json summary.json origin_sessions.json; do
  [ -f "$RUN/$f" ] && sha256sum "$RUN/$f"
done
sha256sum "$S"/wearusfm_runs/CONTRAST-49K-C0-39237-20261216_110748.out "$S"/wearusfm_runs/CONTRAST-49K-C0-39237-20261216_110748.err
[ -f "$ARC/C0/39237/phase_receipt.json" ] && { echo "--- ricevuta su WORK"; cat "$ARC/C0/39237/phase_receipt.json"; echo; sha256sum "$ARC"/C0/39237/*; }
echo "## fine $(date '+%H:%M:%S')"
