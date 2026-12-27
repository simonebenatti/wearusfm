#!/bin/bash
# Review del candidato nuovo del recupero C0 (GPT 4ef65e40), letture su Leonardo in SOLA LETTURA.
# Nessun job creato (sbatch --test-only), nessuna scrittura, nessuna lettura di file su SCRATCH.
W=/leonardo_work/IscrB_WearUsFM
S=/leonardo_scratch/large/userexternal/$USER
pulisci() { sed -e "s/$USER/<utente>/g"; }
echo "ora del cluster: $(date '+%d/%m/%Y %H:%M:%S %Z')"
echo "== 1 coda dell'utente (senza i job di altri progetti)"
squeue -u "$USER" -h -o "%i|%j|%T|%r|%S|%l|%M|%V|%P|%b" | grep -v -E "\|(mona_|t1_|t2_|evalf_)" | pulisci
echo "== 2 job con nome CONTRAST-REC nella contabilita' dal 26/12 (attese 0 righe)"
sacct -u "$USER" -S 2026-12-26 -X -n -P -o JobIDRaw,JobName%60,State,Submit | grep 'CONTRAST-REC' | pulisci
echo "righe: $(sacct -u "$USER" -S 2026-12-26 -X -n -P -o JobIDRaw,JobName%60 | grep -c 'CONTRAST-REC')"
echo "== 3 destinazioni e riferimenti che non devono esistere"
for p in "$W/wearusfm_campaigns/contrastive-c0-recovery-20261226" "$S/wearusfm_runs/contrastive-c0-recovery-20261226" "$W/wearusfm_runs/archive/contrastive-c0-recovery-20261226"; do
  if [ -e "$p" ] || [ -L "$p" ]; then echo "ESISTE: $p"; else echo "non esiste: $p"; fi
done | pulisci
echo "ref di deploy con questo nome: $(git -C "$W/wearusfm" for-each-ref 'refs/heads/deploy/contrastive-c0-recovery*' | wc -l)"
echo "worktree con questo nome: $(git -C "$W/wearusfm" worktree list | grep -c 'contrastive-c0-recovery')"
for c in fc113746285f7b144efbf3c8622aa859063733c7 4ef65e40bed8e9edf4e8c453d82892a9fae5e28a; do
  echo "commit $c presente nel repo di Leonardo: $(git -C "$W/wearusfm" cat-file -e "$c^{commit}" 2>/dev/null && echo si || echo no)"
done
echo "== 4 quota di WORK, saldo"
lfs quota -hp 20147512 "$W" 2>&1 | tail -3
saldo -b 2>&1 | grep -E "IscrB_WearUsFM|account|start|budget" | head -6 | pulisci
echo "== 5 prenotazioni e manutenzioni"
scontrol show reservation 2>&1 | grep -E "ReservationName|StartTime|Flags" | sed -E 's/Users=[^ ]*//; s/Accounts=[^ ]*//' | cut -c1-220 | head -14
echo "== 6 sbatch --test-only con le scadenze nuove (nessun job creato)"
echo "-- fase GPU, scadenza 2027-01-05T23:30:00"
sbatch --test-only --job-name=REVIEW-TESTONLY-C0REC --account=IscrB_WearUsFM --nodes=1 --ntasks=1 --partition=boost_usr_prod --qos=normal \
  --no-requeue --deadline=2027-01-05T23:30:00 --signal=B:USR1@180 --cpus-per-task=32 --gres=gpu:4 --mem=240G --time=19:10:00 --wrap=true 2>&1 | pulisci
echo "uscita: $?"
echo "-- checkout, scadenza 2027-01-05T03:45:00"
sbatch --test-only --job-name=REVIEW-TESTONLY-CHK -A IscrB_WearUsFM -p lrd_all_serial --ntasks=1 \
  --no-requeue --deadline=2027-01-05T03:45:00 --cpus-per-task=4 --mem=2G --time=0:04:00 --wrap=true 2>&1 | pulisci
echo "uscita: $?"
echo "== 7 dopo la prova: coda dell'utente e job di prova nella contabilita' (attese 0 righe con REVIEW-TESTONLY)"
squeue -u "$USER" -h -o "%i|%j|%T" | grep -v -E "\|(mona_|t1_|t2_|evalf_)" | pulisci
echo "righe REVIEW-TESTONLY: $(sacct -u "$USER" -S 2026-12-27 -X -n -P -o JobIDRaw,JobName%40 | grep -c 'REVIEW-TESTONLY')"
echo "fine: $(date '+%H:%M:%S')"
