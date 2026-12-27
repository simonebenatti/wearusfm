#!/bin/bash
# Letture in SOLA LETTURA dopo un job di C1/C2 (elenco o copia; firmata da Simone il 27/12/2026 alle 16:30:26).
# Stampa:
#   - sacct del job;
#   - i job del progetto in coda (gli altri solo contati);
#   - le righe del log, senza quelle per soggetto (cominciano con due spazi: nomi dei soggetti), e quante sono;
#   - il contenuto di primo livello della cartella madre e della destinazione (tipo, nome, byte: nessun nome di soggetto);
#   - righe, byte e sha256 dell'elenco congelato, e righe e sha256 della ricevuta delle copie, se c'e';
#   - la quota di $WORK calcolata come la calcola lo script (free_kb).
# Non legge nulla su $SCRATCH. Gira sul nodo di login, su stdin:
#   bash sshl.sh 'JOB=<id> CART=<emg2pose|emg2pose_pose> bash -s' < letture_dopo_c12.sh > letture_dopo_<nome>_<ora>.txt
export LC_ALL=C
: "${JOB:?manca JOB}" "${CART:?manca CART}"
W=/leonardo_work/IscrB_WearUsFM
M=$W/data/processed_exposed_from_scratch_20261226
D=$M/$CART
echo "@@QUANDO"
date '+%Y-%m-%d %H:%M:%S %Z'
hostname -s
echo "@@SACCT (job $JOB)"
sacct -j "$JOB" -X -n -P -o JobID,JobName%40,State,ExitCode,Start,End,Elapsed,NodeList,AllocCPUS,ReqMem,CPUTimeRAW
sacct -j "$JOB" -n -P -o JobID,State,ExitCode,MaxRSS,Elapsed
echo "@@CODA_UTENTE"
squeue -u "$USER" -h -o '%i|%T|%r|%j' > /tmp/.cd_$$ 2>&1 || echo "squeue: errore"
echo "job attivi dell'utente: $(wc -l < /tmp/.cd_$$)"
grep -E '\|(CONTRAST-|STORAGE-|SCRATCH-PRESERVE-|DELTA-|CE19-)' /tmp/.cd_$$ || true
rm -f /tmp/.cd_$$
echo "@@LOG (senza le righe per soggetto)"
LOG=$(ls "$W"/wearusfm_runs/logs/*_"$JOB".out 2>/dev/null | head -1)
echo "log: ${LOG:-assente}"
if [ -n "$LOG" ]; then
  grep -v '^  ' "$LOG" || true
  echo "righe del log per soggetto: $(grep -c '^  ' "$LOG")"
  echo "sha256 del log: $(sha256sum < "$LOG" | cut -d' ' -f1)"
fi
echo "@@DESTINAZIONE"
stat -c '%F %n' "$M" "$D" 2>&1
find "$M" -maxdepth 1 -printf '%y %f %s\n' 2>&1 | sort
find "$D" -maxdepth 1 -printf '%y %f %s\n' 2>&1 | sort
echo "@@ELENCO"
if [ -f "$D/elenco_congelato.tsv" ]; then
  echo "righe $(wc -l < "$D/elenco_congelato.tsv") byte $(awk -F '\t' '{s += $1} END {printf "%d", s}' "$D/elenco_congelato.tsv") sha256 $(sha256sum < "$D/elenco_congelato.tsv" | cut -d' ' -f1)"
else echo "nessun elenco"; fi
echo "@@RICEVUTA"
if [ -f "$D/sha256_copie.txt" ]; then
  echo "righe $(wc -l < "$D/sha256_copie.txt") sha256 $(sha256sum < "$D/sha256_copie.txt" | cut -d' ' -f1)"
else echo "nessuna ricevuta"; fi
echo "@@QUOTA_WORK (come free_kb dello script)"
pid=$(lfs project -d $W | awk '{print $1}')
timeout 30 lfs quota -q -p "$pid" $W | tr '\n' ' ' | awk '{for (i = 1; i < NF; i++) if ($i ~ /^[0-9]+\*?$/) {u = $i; q = $(i + 1); break}
  gsub(/\*/, "", u); print "usati kB " u " quota kB " q " liberi kB " q - u}'
echo "@@END"
