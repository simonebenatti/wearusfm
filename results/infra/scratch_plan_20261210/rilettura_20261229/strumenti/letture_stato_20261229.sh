#!/bin/bash
# Letture in SOLA LETTURA su Leonardo (29/12/2026), per la rilettura fissata nel piano di salvaguardia (sezione 4) e per
# l'interblocco con lo storage della tranche della linea 3: coda dell'utente, quota di $WORK calcolata come free_kb dello script
# di conservazione, le nove voci della campagna infra_storage_20261210 (link o cartella, bersaglio, che cosa c'e' accanto, numero
# di file e date di ultimo accesso del bersaglio e della copia), destinazione di C1/C2, registri CLEAN_* della HOME, riga del
# messaggio del giorno sulla pulizia.
# Solo metadati: date, hostname, squeue, lfs project, lfs quota, readlink, test, find -printf, ls, stat, wc e grep -c sui soli
# registri CLEAN_* della HOME. Nessun file sotto $SCRATCH o $WORK viene aperto, quindi nessuna data di accesso cambia.
# Nessuna scrittura, nessun job, nessun file temporaneo. La radice dello scratch si ricava da $USER sul nodo di login.
# Uso dal Mac:  bash sshl.sh 'bash -s' < letture_stato_20261229.sh > letture_stato_<ora>.txt
# Per nome stampa solo i job di questo progetto (CONTRAST-, STORAGE-, SCRATCH-PRESERVE-, DELTA-, CE19-); degli altri solo il
# conteggio per stato.
export LC_ALL=C
set -u
W=/leonardo_work/IscrB_WearUsFM
S=/leonardo_scratch/large/userexternal/$USER
SEL='\|(CONTRAST-|STORAGE-|SCRATCH-PRESERVE-|DELTA-|CE19-)'
echo "@@QUANDO"
date '+%Y-%m-%d %H:%M:%S %Z'
hostname -s
echo "@@CODA_UTENTE (id|stato|motivo|nome|limite|invio|avvio previsto)"
coda=$(timeout 60 squeue -u "$USER" -h -o '%i|%T|%r|%j|%l|%V|%S' 2>&1) || echo "squeue: errore"
if [ -n "$coda" ]; then n=$(printf '%s\n' "$coda" | wc -l); else n=0; fi
echo "job attivi dell'utente: $n"
printf '%s\n' "$coda" | grep -E "$SEL" || true
echo "@@ALTRI (solo conteggio per stato)"
printf '%s\n' "$coda" | grep -v -E "$SEL" | awk -F'|' 'NF > 1 {print $2}' | sort | uniq -c
echo "@@QUOTA_WORK (come free_kb dello script)"
pid=$(lfs project -d $W | awk '{print $1}')
echo "progetto $pid"
timeout 30 lfs quota -q -p "$pid" $W | tr '\n' ' ' | awk '{for (i = 1; i < NF; i++) if ($i ~ /^[0-9]+\*?$/) {u = $i; q = $(i + 1); break}
  gsub(/\*/, "", u); print "usati kB " u " quota kB " q " liberi kB " q - u}'
echo "@@VOCI (le nove voci: tipo e bersaglio; poi che cosa c'e' accanto)"
conta() {  # numero di file e date di ultimo accesso (solo metadati), tempo massimo 60 s
  timeout 60 find "$1" -type f -printf '%AY-%Am-%Ad %s\n' 2>/dev/null \
    | awk '{c[$1]++; b[$1] += $2; n++; t += $2} END {printf "file=%d byte=%.0f;", n, t; for (k in c) printf " %s:%d", k, c[k]; printf "\n"}'
}
for rel in \
  wearusfm_runs/results/contrastive_targets_20261118 \
  wearusfm_runs/results/contrastive_common_diagnostics_20261118 \
  wearusfm_runs/results/contrastive_preflight_20261118_bf16 \
  wearusfm_runs/results/contrastive_preflight_20261118_mmap \
  wearusfm_runs/results/finetune15_20261105 \
  wearusfm_runs/results/passo6/step2c_1410 \
  wearusfm_runs/results/passo6/step1_downstream_0910 \
  wearusfm_runs/results/passo6/step1_random_20261014_r3 \
  wearusfm_runs/results/passo6/step2a_20261014
do
  d="$W/$rel"
  if [ -L "$d" ]; then
    b=$(readlink "$d")
    if [ "$b" = "$S/$rel" ]; then att=BERSAGLIO_ATTESO; else att=BERSAGLIO_DIVERSO; fi
    if [ -d "$b" ]; then es=bersaglio_presente; else es=BERSAGLIO_ASSENTE; fi
    echo "VOCE|$rel|link|$b|$att|$es"
    echo "DATE_BERSAGLIO|$rel|$(conta "$b")"
  elif [ -d "$d" ]; then echo "VOCE|$rel|cartella|"
  else echo "VOCE|$rel|assente|"; fi
  ls -d "$d"* 2>/dev/null | while IFS= read -r p; do
    if [ -L "$p" ]; then k=link; elif [ -d "$p" ]; then k=cartella; else k=altro; fi
    echo "ACCANTO|$rel|$k|$p"
  done
  c="$d.__copia_work_20261210"
  if [ -d "$c" ] && [ ! -L "$c" ]; then echo "DATE_COPIA|$rel|$(conta "$c")"; else echo "DATE_COPIA|$rel|COPIA_ASSENTE"; fi
done
echo "@@DESTINAZIONE_C12 (primo livello e numero di file per cartella)"
D=$W/data/processed_exposed_from_scratch_20261226
if [ -d "$D" ]; then
  find "$D" -mindepth 1 -maxdepth 1 -printf '%y %f\n' | sort -k2
  for n in emg2pose emg2pose_pose; do
    echo "$n: file $(timeout 120 find "$D/$n" -type f 2>/dev/null | wc -l)"
  done
else echo "destinazione ASSENTE"; fi
echo "@@CLEAN (registri CLEAN_* nella HOME: byte e data, nome, righe, righe con il percorso dello scratch del progetto)"
trovati=0
for f in "$HOME"/CLEAN_*; do
  if [ -f "$f" ]; then
    trovati=1
    echo "$(stat -c '%s %y' "$f" | cut -c1-30)|$(basename "$f")|righe=$(wc -l < "$f")|righe dello scratch del progetto=$(grep -c -E "/$USER/(data|wearusfm_runs|external)/" "$f")"
  fi
done
[ "$trovati" = 1 ] || echo "nessun file CLEAN_* nella HOME"
echo "@@MOTD (solo le righe sulla pulizia)"
grep -i -A1 'cleaning' /etc/motd 2>/dev/null || echo "nessuna riga sulla pulizia in /etc/motd"
echo "@@END"
date '+%Y-%m-%d %H:%M:%S %Z'
