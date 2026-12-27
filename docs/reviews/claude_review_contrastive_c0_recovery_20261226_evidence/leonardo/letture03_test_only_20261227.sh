#!/bin/bash
# Review del recupero C0 (GPT fc113746), 27/12/2026. SOLA LETTURA.
# `sbatch --test-only` non crea alcun job: chiede allo scheduler se le opzioni sono accettate e una stima della partenza.
# Opzioni copiate da scripts/release/c0_recovery.py (submit_arguments) e dalle intestazioni dei due launcher.
# Uso dal Mac: ssh -o BatchMode=yes -o ProxyCommand=none -o ConnectTimeout=20 leonardo 'bash -ls' < questo_file
echo "ora del cluster: $(date '+%d/%m/%Y %H:%M:%S %Z')"
echo "=== 1. fase GPU, scadenza del candidato (28/12 23:30)"
sbatch --test-only --job-name=REVIEW-TESTONLY-C0REC --account=IscrB_WearUsFM --nodes=1 --ntasks=1 --partition=boost_usr_prod --qos=normal \
  --no-requeue --deadline=2026-12-28T23:30:00 --signal=B:USR1@180 --cpus-per-task=32 --gres=gpu:4 --mem=240G --time=19:10:00 --wrap=true 2>&1 | sed "s/$USER/<utente>/g"
echo "uscita: ${PIPESTATUS[0]}"
echo "=== 2. fase GPU, stesse risorse, scadenza piu' larga (02/01/2027 23:30) solo per confronto"
sbatch --test-only --job-name=REVIEW-TESTONLY-C0REC --account=IscrB_WearUsFM --nodes=1 --ntasks=1 --partition=boost_usr_prod --qos=normal \
  --no-requeue --deadline=2027-01-02T23:30:00 --signal=B:USR1@180 --cpus-per-task=32 --gres=gpu:4 --mem=240G --time=19:10:00 --wrap=true 2>&1 | sed "s/$USER/<utente>/g"
echo "uscita: ${PIPESTATUS[0]}"
echo "=== 3. fase GPU, senza scadenza, solo per confronto"
sbatch --test-only --job-name=REVIEW-TESTONLY-C0REC --account=IscrB_WearUsFM --nodes=1 --ntasks=1 --partition=boost_usr_prod --qos=normal \
  --no-requeue --signal=B:USR1@180 --cpus-per-task=32 --gres=gpu:4 --mem=240G --time=19:10:00 --wrap=true 2>&1 | sed "s/$USER/<utente>/g"
echo "uscita: ${PIPESTATUS[0]}"
echo "=== 4. checkout, scadenza del candidato (28/12 03:45)"
sbatch --test-only --job-name=REVIEW-TESTONLY-CHK -A IscrB_WearUsFM -p lrd_all_serial --ntasks=1 \
  --no-requeue --deadline=2026-12-28T03:45:00 --cpus-per-task=4 --mem=2G --time=0:04:00 --wrap=true 2>&1 | sed "s/$USER/<utente>/g"
echo "uscita: ${PIPESTATUS[0]}"
sleep 5
echo "=== 5. nessun job creato: coda dell'utente e contabilita' degli ultimi 10 minuti"
squeue -u "$USER" -h -o '%i|%j|%T|%l|%S' | grep -v -E '\|(mona_|t1_|t2_|evalf_)'
echo "righe in contabilita' con nome REVIEW-TESTONLY: $(sacct -X -n -P -S now-10minutes -o JobIDRaw,JobName,State | grep -c REVIEW-TESTONLY)"
echo "fine: $(date '+%H:%M:%S')"
