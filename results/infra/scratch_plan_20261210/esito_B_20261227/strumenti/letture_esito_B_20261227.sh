#!/bin/bash
# Letture in sola lettura dopo l'esito di B (STORAGE-ARCHIVE-FAST-20261216-a1 = job 429667), decisione 3 firmata il 17/12/2026.
# Si esegue dal Mac: bash sshl.sh 'bash -s' < letture_esito_B_20261227.sh
# Stampa solo stati, conteggi, righe di riepilogo e di problema del log, la ricevuta (percorsi di cartella, non di file), il numero
# di righe e lo sha256 del manifest delle copie e le quote di FAST e WORK. Non stampa i percorsi dei singoli array (nomi di sessioni).
set -u
W=/leonardo_work/IscrB_WearUsFM
OUT=$W/wearusfm_runs/results/storage_archive_fast_20261216
LOG=$W/wearusfm_runs/logs/archive_stale_arrays_to_fast_429667.out
echo "# Letture su Leonardo (sola lettura), $(date '+%F %T %Z'), nodo $(hostname -s)"
echo "## sacct (id|nome|stato|uscita|inizio|fine|durata|limite)"
timeout 30 sacct -j 429667 -X -n -P -o JobID,JobName,State,ExitCode,Start,End,Elapsed,Timelimit
echo "## coda dell'utente (id|nome|stato|tempo|limite|motivo)"
timeout 30 squeue --me -h -o '%i|%j|%T|%M|%l|%R'
echo "## log: righe con testo; righe di problema (COPIA FALLITA, COPIA DIVERSA, DESTINAZIONE COMPARSA, RINOMINA FALLITA, STATO FINALE, CARTELLA, RICEVUTE, MANCA, SORGENTE)"
grep -c . "$LOG"
grep -c -e '^COPIA FALLITA' -e '^COPIA DIVERSA' -e '^DESTINAZIONE COMPARSA' -e '^RINOMINA FALLITA' -e '^STATO FINALE' -e '^CARTELLA' -e '^RICEVUTE' -e '^MANCA' -e '^SORGENTE' "$LOG"
echo "## log: righe che cominciano con ===, autotest, quota, copia"
grep -e '^===' -e '^autotest' -e '^AUTOTEST:' -e '^quota' -e '^copia di' -e '^job' "$LOG" | cut -c1-300
echo "## log: ultime 14 righe"
tail -n 14 "$LOG" | cut -c1-300
echo "## cartelle dei tentativi"
ls "$OUT"
echo "## ricevuta del tentativo 429667"
cat "$OUT/run_429667/ricevuta.txt"
echo "## manifest delle copie: righe e sha256"
wc -l < "$OUT/run_429667/sha256_copie.txt"
sha256sum "$OUT/run_429667/sha256_copie.txt" | cut -c1-64
echo "## file nella cartella del tentativo"
ls -la "$OUT/run_429667" | cut -c1-200
echo "## quota FAST (progetto 22147512, kB)"
timeout 30 lfs quota -p 22147512 /leonardo_scratch/fast 2>&1 | tail -n 2
echo "## quota WORK (progetto 20147512, kB)"
timeout 30 lfs quota -p 20147512 /leonardo_work 2>&1 | tail -n 2
echo "# fine letture, $(date '+%F %T %Z')"
