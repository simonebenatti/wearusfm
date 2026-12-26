#!/bin/bash
# Letture in sola lettura dopo l'esito di A (STORAGE-ARCHIVE-20261216-a1 = job 426432), decisione 3 firmata il 17/12/2026.
# Si esegue dal Mac: bash sshl.sh 'bash -s' < letture_esito_A_20261226.sh
# Stampa solo stati, conteggi, le prime righe delle ricevute, quali manifest contengono i sei sha256 registrati (PROPOSTA.md
# del 16/12, sezione 6) e la quota di WORK. Non stampa i percorsi dei file delle voci di contorno (nomi di sessioni).
set -u
W=/leonardo_work/IscrB_WearUsFM
OUT=$W/wearusfm_runs/results/storage_archive_20261216
LOG=$W/wearusfm_runs/logs/archive_scratch_to_work_426432.out
echo "# Letture su Leonardo (sola lettura), $(date '+%F %T %Z'), nodo $(hostname -s)"
echo "## sacct (id|nome|stato|uscita|inizio|fine|durata|limite)"
timeout 30 sacct -j 426432 -X -n -P -o JobID,JobName,State,ExitCode,Start,End,Elapsed,Timelimit
echo "## coda dell'utente (id|nome|stato|tempo|limite|motivo)"
timeout 30 squeue --me -h -o '%i|%j|%T|%M|%l|%R'
echo "## log: righe con testo; righe che cominciano con ARCHIVIATA; righe che cominciano con COPIATO"
grep -c . "$LOG"; grep -c '^ARCHIVIATA: ' "$LOG"; grep -c '^COPIATO: ' "$LOG"
echo "## log: riepilogo e righe di fermo"
grep -e '^=== riepilogo' -e '^=== mi fermo' -e '^=== fotografia fallita' -e '^=== fermato' -e '^FALLIT' -e '^STATO FINALE' -e '^ELENCO FINALE' "$LOG" | cut -c1-400
echo "## log: voci archiviate (nome, file copiati, byte, gia' su WORK, doppi)"
grep '^ARCHIVIATA: ' "$LOG" | sed -e 's/; cartella .*$//' | cut -c1-200
echo "## log: ultime 4 righe"
tail -n 4 "$LOG" | cut -c1-300
echo "## ricevute delle voci: quante, e prima riga"
ls "$OUT"/*.archive.receipt.txt 2>/dev/null | wc -l
for f in "$OUT"/*.archive.receipt.txt; do [ -e "$f" ] && head -n 1 "$f"; done | sort | uniq -c
echo "## ricevuta del file unico: prima riga"
head -n 1 "$OUT/file_unico_pose_stats.receipt.txt"
echo "## sha256 registrati: manifest che li contengono (.copy.sha256, .twins, .doppi)"
for h in 96f87035520e291e1d96920722ae89bd440b4e5c5cbb335b7a04d65e75bfc229 \
         ee78d2a96264322258f73b2b3b249c800b76276fb557f5023c5d76830b243e29 \
         a31c895061c1f273eaac2d796fc00cf76cffa4318b521a20be4d6ba65b63a056 \
         5369425f92096f5e4763da5137f1983a3809ef15433c4811736ce287a3eaa5e1 \
         bfa6141fc2ed6505d2f582a46f0c04f36fd35f867e8cff2b11555b241947a490 \
         37279995d0d484e241b032eb9b6b23a31c16a5947a0e2cf0c575da0cb70641aa; do
  m=$(grep -l -F "$h" "$OUT"/*.copy.sha256 "$OUT"/*.twins "$OUT"/*.doppi 2>/dev/null | xargs -r -n 1 basename | tr '\n' ' ')
  echo "${h:0:8} ${m:-NESSUNO}"
done
echo "## quota WORK (progetto 20147512, kB)"
timeout 30 lfs quota -p 20147512 /leonardo_work 2>&1 | tail -n 2
echo "# fine letture, $(date '+%F %T %Z')"
