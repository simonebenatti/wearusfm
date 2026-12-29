# Sola lettura: stato di coda, spazio e percorsi alla stesura del verdetto (stesse letture della 16, piu' tardi).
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
echo "== ricevuta del recupero su SCRATCH uguale a quella su WORK"
cmp -s "$S/wearusfm_runs/contrastive-c0-recovery-20261226/control/C0-39237/phase_receipt.json" "$W/wearusfm_runs/archive/contrastive-c0-recovery-20261226/C0/39237/phase_receipt.json" && echo "uguali" || echo "DIVERSE O MANCANTI"
echo "== prenotazioni attive o future"
scontrol show reservation | tr ' ' '\n' | grep -E '^(ReservationName|StartTime|EndTime|NodeCnt|PartitionName|State)=' | paste - - - - - - | cut -c1-200
echo "== nodi della partizione GPU per stato"
sinfo -h -p boost_usr_prod -o '%T %D' | sort | paste -sd' ' -
echo "== saldo"
saldo -b 2>/dev/null | grep -E 'IscrB_WearUsFM' | awk '{print $1, $2, $3, $4, $5, $6, $7}' | cut -c1-160
echo "fine: $(date '+%d/%m/%Y %H:%M:%S %Z')"
