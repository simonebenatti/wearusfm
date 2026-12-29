# Sola lettura: ultima rilettura prima di pubblicare il verdetto. Quota su WORK, coda, percorsi della campagna nuova,
# dimensione dei checkout di campagna gia' esistenti, job dell'utente mentre girava C0 a 19.618 (15/12), e presenza
# dei file dei pannelli nelle cartelle di lavoro dei genitori (solo metadati: nessun file viene aperto).
set -u
W=/leonardo_work/IscrB_WearUsFM
S=/leonardo_scratch/large/userexternal/$USER
echo "ora: $(date '+%d/%m/%Y %H:%M:%S %Z')"
echo "== coda dell'utente (senza MONALISA)"
squeue --me -h -o '%i|%j|%T|%r|%V|%l|%Q|%S' | grep -v -E '\|(mona_|t1_|t2_|evalf_)' || echo "(vuota)"
echo "== quota di progetto su WORK (kB e file)"
lfs quota -p 20147512 "$W" 2>&1 | tail -3
echo "== cartelle e ref della campagna nuova (attesi assenti)"
for p in "$W/wearusfm_campaigns/contrastive-finish-20261229" "$S/wearusfm_runs/contrastive-finish-20261229" "$W/wearusfm_runs/archive/contrastive-finish-20261229"; do
  [ -e "$p" ] && echo "ESISTE ${p##*/IscrB_WearUsFM/}" || echo "assente ${p##*/}"
done
git -C "$W/wearusfm" for-each-ref --format='%(refname) %(objectname)' 'refs/heads/deploy/contrastive-*'
echo "job con nome CONTRAST-FIN nella contabilita' dal 29/12: $(sacct -X -n -P -u "$USER" -S 2026-12-29 --format=JobName | grep -c CONTRAST-FIN)"
echo "== checkout di campagna gia' esistenti su WORK: kB occupati e numero di file"
for c in contrastive-c0-recovery-20261226 contrastive-extension-20261216; do
  d="$W/wearusfm_campaigns/$c"
  if [ -d "$d" ]; then echo "$c: $(du -sk "$d" | cut -f1) kB, $(du -s --inodes "$d" | cut -f1) file"; else echo "$c: assente"; fi
done
echo "== job dell'utente fra il 14/12 alle 17:00 e il 15/12 alle 10:00 (senza MONALISA): C0 a 19.618 girava il 15/12 dalle 05:43 alle 09:55"
sacct -X -n -P -u "$USER" -S 2026-12-14T17:00 -E 2026-12-15T10:00 -o JobIDRaw,JobName,State,Start,End,Elapsed,AllocTRES | grep -v -E '\|(mona_|t1_|t2_|evalf_)' | cut -c1-230
echo "== file dei pannelli nelle cartelle di lavoro dei genitori su SCRATCH (data di modifica, byte, nome)"
for d in "$S/wearusfm_runs/contrastive_targets_long_20261203/runs/C0" "$S/wearusfm_runs/contrastive_targets_long_20261203/runs/CN" "$S/wearusfm_runs/contrastive_targets_long_20261203/runs/CR" "$S/wearusfm_runs/contrastive-c0-recovery-20261226/runs/C0-39237"; do
  echo "-- ${d#$S/}"
  for f in fixed_eval_set.json pose_panel_set.json origin_sessions.json; do
    if [ -e "$d/$f" ]; then echo "$(stat -c %y "$d/$f" | cut -c1-19) $(stat -c %s "$d/$f") $f"; else echo "assente $f"; fi
  done
done
echo "fine: $(date '+%d/%m/%Y %H:%M:%S %Z')"
