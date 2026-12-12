#!/bin/bash
# Lettura, in SOLA LETTURA, dell'esito di un job di copia della campagna infra_storage_20261210
# (STORAGE-RESTORE-COPY-20261210-aN). Gira sul nodo di login, passato su stdin:
#   bash sshl.sh 'bash -s -- <jobid>' < esito_copia_remoto.sh > esito_copia_<jobid>_<data>.txt
# Comandi usati: date, hostname, sacct, squeue, ls, wc, cat, readlink, lfs quota. Nessuna scrittura, nessuna azione sui job.
# Non legge nulla su $SCRATCH (una lettura li' cambierebbe la data di accesso dei file).
# Dei job dell'utente stampa solo il numero e le righe di questa campagna: i nomi degli altri job non escono.
export LC_ALL=C
J="${1:?manca il job id}"
case "$J" in *[!0-9]*|'') echo "job id non valido: $J"; exit 2 ;; esac
W=/leonardo_work/IscrB_WearUsFM
OUT=$W/wearusfm_runs/results/storage_restore_20261210
LOG=$W/wearusfm_runs/logs/restore_scratch_to_work_$J.out

blocco() {  # intestazione nel formato dell'esito del 06/11, poi il contenuto
  echo "## $(basename "$1") ($(wc -c < "$1") bytes, $(wc -l < "$1") lines)"
  cat "$1"
}

echo "@@QUANDO"
date '+%Y-%m-%d %H:%M:%S %Z'
hostname -s
echo "@@SACCT"
sacct -j "$J" -X -P -o JobID,JobName%60,State,ExitCode,Submit,Start,End,Elapsed,AllocCPUS,ReqMem,NodeList,Partition
echo "@@SACCT_PASSI"
sacct -j "$J" -P -o JobID,State,ExitCode,Elapsed,TotalCPU,MaxRSS
echo "@@CODA"
echo "job attivi dell'utente: $(squeue -u "$USER" -h -o '%i' | wc -l)"
squeue -u "$USER" -h -o '%i|%T|%r|%j' | grep -F 'STORAGE-RESTORE' || true
echo "@@LOG"
if [ -f "$LOG" ]; then blocco "$LOG"; else echo "ASSENTE: $LOG"; fi
echo "@@OUT"
if [ -d "$OUT" ]; then
  ls -la "$OUT"
  if [ -d "$OUT/tentativi" ]; then ls -la "$OUT/tentativi"; fi
  if [ -d "$OUT/vecchi_link" ]; then ls -la "$OUT/vecchi_link"; fi
else
  echo "ASSENTE: $OUT"
fi
echo "@@RECEIPTS"
for f in "$OUT"/*.receipt.txt; do [ -f "$f" ] || continue; blocco "$f"; done
echo "@@MANIFESTS"
for est in source.sha256 copy.sha256 source.sizes copy.sizes source.dirs copy.dirs; do
  for f in "$OUT"/*."$est"; do [ -f "$f" ] || continue; blocco "$f"; done
done
echo "@@VOCI"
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
  if [ -L "$d" ]; then echo "VOCE|$rel|link|$(readlink "$d")"
  elif [ -d "$d" ]; then echo "VOCE|$rel|cartella|"
  else echo "VOCE|$rel|assente|"; fi
  ls -d "$d"* 2>/dev/null | while IFS= read -r p; do
    if [ -L "$p" ]; then k=link; elif [ -d "$p" ]; then k=cartella; else k=altro; fi
    echo "ACCANTO|$rel|$k|$p"
  done
done
echo "@@QUOTA"
lfs quota -p 20147512 "$W" 2>&1 | tail -n 2
echo "@@END"
