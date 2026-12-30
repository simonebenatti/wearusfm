# Sola lettura, dopo la conferma di Simone del 30/12 e il rinnovo del certificato: quota su WORK, coda dell'utente,
# cartelle e ref della campagna nuova, job CONTRAST-FIN nella contabilita', stato di DELTA 513183.
set -u
W=/leonardo_work/IscrB_WearUsFM
S=/leonardo_scratch/large/userexternal/$USER
echo "ora: $(date '+%d/%m/%Y %H:%M:%S %Z')"
echo "== coda dell'utente (senza MONALISA)"
squeue --me -h -o '%i|%j|%T|%r|%V|%l|%Q|%S' | grep -v -E '\|(mona_|t1_|t2_|evalf_|evalb_)' || echo "(vuota)"
echo "== quota di progetto su WORK (kB e file)"
lfs quota -p 20147512 "$W" 2>&1 | tail -3
echo "== cartelle e ref della campagna nuova"
for p in "$W/wearusfm_campaigns/contrastive-finish-20261229" "$S/wearusfm_runs/contrastive-finish-20261229" "$W/wearusfm_runs/archive/contrastive-finish-20261229"; do
  [ -e "$p" ] && echo "ESISTE ${p##*/IscrB_WearUsFM/}" || echo "assente ${p##*/}"
done
git -C "$W/wearusfm" for-each-ref --format='%(refname) %(objectname)' 'refs/heads/deploy/contrastive-*'
echo "job con nome CONTRAST-FIN nella contabilita' dal 29/12: $(sacct -X -n -P -u "$USER" -S 2026-12-29 --format=JobName | grep -c CONTRAST-FIN)"
echo "== DELTA 513183 nella contabilita'"
sacct -X -n -P -j 513183 -o JobIDRaw,JobName,State,Submit,Start,End,Elapsed,AllocTRES | cut -c1-230
echo "== job dell'utente dal 29/12 alle 18:00 (senza MONALISA)"
sacct -X -n -P -u "$USER" -S 2026-12-29T18:00 -o JobIDRaw,JobName,State,Submit,Start,End,Elapsed | grep -v -E '\|(mona_|t1_|t2_|evalf_|evalb_)' | cut -c1-200 | tail -15
echo "fine: $(date '+%d/%m/%Y %H:%M:%S %Z')"
