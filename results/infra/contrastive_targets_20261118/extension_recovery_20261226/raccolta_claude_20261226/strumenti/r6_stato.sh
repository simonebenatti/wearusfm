#!/bin/bash
# Sola lettura: stato degli scambi, delle nove cartelle, degli ingressi, degli archivi dei padri, dello spazio e dei vincoli.
export LC_ALL=C
W=/leonardo_work/IscrB_WearUsFM; S=/leonardo_scratch/large/userexternal/sbenatti
echo "# host $(hostname) data $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "## 1) nostri job dal 17/12 (senza quelli fuori perimetro)"
sacct -n -P -X -S 2026-12-17T00:00:00 -u "$USER" -o JobID,JobName%60,State,ExitCode,Elapsed,Start,End | grep -v -E '\|(mona_|t1_|t2_|evalf_|evalb_)'
echo "righe fuori perimetro escluse: $(sacct -n -P -X -S 2026-12-17T00:00:00 -u "$USER" -o JobName%60 | grep -c -E '^(mona_|t1_|t2_|evalf_|evalb_)')"
echo "## 2) coda adesso (solo nostri nomi in perimetro)"
squeue -h -u "$USER" -o '%i|%j|%T|%M|%l|%S|%R' | grep -v -E '\|(mona_|t1_|t2_|evalf_|evalb_)'
echo "righe totali in coda: $(squeue -h -u "$USER" | wc -l)"
echo "## 3) nove cartelle su WORK"
for r in contrastive_targets_20261118 contrastive_common_diagnostics_20261118 contrastive_preflight_20261118_bf16 contrastive_preflight_20261118_mmap finetune15_20261105 passo6/step2c_1410 passo6/step1_downstream_0910 passo6/step1_random_20261014_r3 passo6/step2a_20261014; do
  p=$W/wearusfm_runs/results/$r
  printf '%s | %s | %s | -> %s | file=%s\n' "$r" "$(stat -c '%F' "$p" 2>&1)" "$(stat -c '%y' "$p" 2>/dev/null | cut -c1-19)" "$(readlink "$p" 2>/dev/null)" "$(find -L "$p" -type f 2>/dev/null | wc -l)"
  for q in "$p".__*; do [ -e "$q" ] && printf '    accanto: %s | %s | %s | file=%s\n' "${q##*/}" "$(stat -c '%F' "$q")" "$(stat -c '%y' "$q" | cut -c1-19)" "$(find "$q" -type f | wc -l)"; done
done
echo "## 4) audit.json usato dalla release"
A=$W/wearusfm_runs/results/contrastive_targets_20261118/audit.json; stat -L -c '%n | %s byte | mod %y | acc %x' "$A" 2>&1; sha256sum "$A" 2>&1
echo "## 5) quattro ingressi congelati"
for f in $W/wearusfm_runs/results/passo6/derived_v1_1/manifest_v1_1_nested_1.json.gz $W/wearusfm_runs/results/passo6/loader_59623700/session_scales.json $W/wearusfm_runs/results/passo6/window_seconds_59425316.json $S/data/processed/emg2pose_pose/pose_stats.json; do stat -L -c '%n | %s byte | mod %y | acc %x' "$f" 2>&1; sha256sum "$f" 2>&1; done
echo "## 6) archivi dei padri a 19.618 su WORK"
for a in C0 CN CR; do d=$W/wearusfm_runs/archive/contrastive_targets_long_20261203/$a/19618; echo "-- $a: $(stat -c '%F' "$d" 2>&1), file=$(find "$d" -type f 2>/dev/null | wc -l)"; for f in phase_receipt.json checkpoint.pt summary.json release.json metrics.jsonl config.json; do sha256sum "$d/$f" 2>&1; done; done
echo "## 7) registri di pulizia nella HOME"
ls -la --time-style=full-iso "$HOME"/CLEAN_* 2>&1 | awk '{print $6, substr($7,1,8), $5, $9}'
for f in "$HOME"/CLEAN_*; do [ -f "$f" ] && printf '%s righe=%s con data/processed=%s con wearusfm_runs=%s\n' "${f##*/}" "$(wc -l < "$f")" "$(grep -c 'data/processed' "$f")" "$(grep -c 'wearusfm_runs' "$f")"; done
echo "## fine $(date '+%H:%M:%S')"
