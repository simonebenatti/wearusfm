#!/bin/bash
# Seconda lettura di SOLA LETTURA su Leonardo per il piano del 10/12/2026, da eseguire alla riapertura dei nodi di login,
# PRIMA di inviare il job di copia. Non scrive nulla sul cluster. Bersagli piccoli (poche centinaia di file ciascuno).
# Uso dal Mac:  ssh -o BatchMode=yes leonardo bash -s < letture_leonardo_2.sh > uscita.txt
# L'uscita grezza NON va committata com'e': prima si tolgono eventuali nomi di altri lavori (la sezione 6 li filtra gia').
# Le letture di contenuto (sha256sum di un file, head dei manifest) aggiornano la data di accesso di quei pochi file: sono
# letture vere di file che servono, non un modo per allungarne la conservazione.
set -u
S=/leonardo_scratch/large/userexternal/sbenatti
W=/leonardo_work/IscrB_WearUsFM
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"

echo "## 0) ambiente del nodo di login e quota di progetto di WORK cosi' come la stampa lfs (lo script ne legge i campi 2 e 3)"
echo "TMPDIR nella shell non interattiva del login: ${TMPDIR-non impostata}"
echo "strumenti: $(command -v lfs squeue sha256sum timeout 2>&1 | tr '\n' ' ')"
lfs quota -q -p 20147512 "$W" 2>&1 | sed 's/^/   /'

echo "## 1) cartella dei run su SCRATCH (462 file il 04/12): ogni file con byte, data di modifica, data di accesso, percorso"
echo "file totali: $(timeout 300 find "$S/wearusfm_runs/runs" -type f 2>/dev/null | wc -l)"
echo "-- elenco (al massimo 2000 righe)"
timeout 300 find "$S/wearusfm_runs/runs" -type f -printf '%s\t%TY-%Tm-%Td\t%AY-%Am-%Ad\t%P\n' 2>/dev/null | sort -t "$(printf '\t')" -k4 | head -n 2000
echo "-- per run (due livelli): file, byte, accesso piu' vecchio"
timeout 300 find "$S/wearusfm_runs/runs" -type f -printf '%P\t%s\t%A@\n' 2>/dev/null | awk -F'\t' '
  { n = split($1, a, "/"); k = (n >= 3) ? a[1] "/" a[2] : a[1]; c[k]++; b[k] += $2; if (!(k in x) || $3 < x[k]) x[k] = $3 }
  END { for (k in c) printf "%s|file=%d|byte=%d|atime_min=%s\n", k, c[k], b[k], strftime("%Y-%m-%d", x[k]) }' | sort

echo "## 2) uscite nuove sotto SCRATCH/wearusfm_runs dal 04/12 (primo livello, tipo e nome, data di modifica)"
find "$S/wearusfm_runs" -mindepth 1 -maxdepth 1 -newermt '2026-12-04 00:00:00' -printf '%y %TY-%Tm-%Td %f\n' 2>/dev/null | sort -k3

echo "## 3) copie su WORK date per esistenti dal registro: file e byte"
conta() { if [ -d "$1" ] && [ ! -L "$1" ]; then echo "$2|cartella vera|file=$(find "$1" -type f | wc -l)|byte=$(find "$1" -type f -printf '%s\n' | awk '{s += $1} END {printf "%.0f", s + 0}')"; elif [ -L "$1" ]; then echo "$2|LINK -> $(readlink "$1")"; else echo "$2|ASSENTE"; fi; }
conta "$W/wearusfm_runs/results/consolidation_long_20261105" "results/consolidation_long_20261105 (attesi 354 file, 21062138097 byte al 07/11)"
conta "$W/wearusfm_runs/results/consolidation_20261104/continuation/checkpoints" "results/consolidation_20261104/continuation/checkpoints"
conta "$W/wearusfm_runs/results/scaling_49046_20261118/archive" "results/scaling_49046_20261118/archive"
conta "$W/wearusfm_runs/results/tokenizer_probe_20261103/19618/T100-G" "results/tokenizer_probe_20261103/19618/T100-G (attesi 26 file)"
conta "$W/wearusfm_runs/results/storage_move_20261106" "results/storage_move_20261106 (manifest del 06/11)"
conta "$W/wearusfm_runs/results/storage_restore_20261210" "results/storage_restore_20261210 (ricevute di questo piano: attesa ASSENTE prima del job)"
ls -l "$W/models" 2>/dev/null | awk 'NR > 1 {print "models|" $5 "|" $NF}'
echo "-- manifest del 06/11 che il job di copia confronta per le quattro cartelle di passo6: nomi, righe, prime due righe"
ls -l "$W/wearusfm_runs/results/storage_move_20261106" 2>&1 | awk 'NR > 1 {print $5, $6, $7, $8, $NF}'
for t in step2c_1410 step1_downstream_0910 step1_random_20261014_r3 step2a_20261014; do
  m="$W/wearusfm_runs/results/storage_move_20261106/wearusfm_runs_results_passo6_$t.source.sha256"
  if [ -f "$m" ]; then echo "$t|righe=$(wc -l < "$m")"; head -n 2 "$m" | sed 's/^/   /'; else echo "$t|MANIFEST ASSENTE: $m"; fi
done
echo "-- cartella dei log dei job su WORK (deve essere una cartella vera e scrivibile: il job di copia ci scrive il suo log)"
if [ -L "$W/wearusfm_runs/logs" ]; then echo "logs|LINK -> $(readlink "$W/wearusfm_runs/logs")"; elif [ -d "$W/wearusfm_runs/logs" ]; then echo "logs|cartella vera|scrivibile=$([ -w "$W/wearusfm_runs/logs" ] && echo si || echo no)"; else echo "logs|ASSENTE"; fi

echo "## 4) le nove voci: cartelle che le contengono su WORK (devono essere cartelle vere sotto WORK), stato del percorso, copie provvisorie"
for d in "$W" "$W/wearusfm_runs" "$W/wearusfm_runs/results" "$W/wearusfm_runs/results/passo6"; do
  if [ -L "$d" ]; then k="LINK -> $(readlink "$d")"; elif [ -d "$d" ]; then k="cartella vera"; else k="ASSENTE"; fi
  echo "$d|$k|percorso fisico: $(cd -P -- "$d" 2>/dev/null && pwd -P)"
done
echo "-- percorsi fisici delle aree vere: lo script riconosce un'area vera dal prefisso /leonardo oppure da questi percorsi,"
echo "   che legge da solo a ogni avvio e stampa nel log; se qui non cominciano con /leonardo, il controllo passa da li'"
for d in /leonardo_work /leonardo_scratch "$S" "$S/wearusfm_runs" "$S/wearusfm_runs/results" "$S/wearusfm_runs/results/passo6"; do
  if [ -L "$d" ]; then k="LINK -> $(readlink "$d")"; elif [ -d "$d" ]; then k="cartella vera"; else k="ASSENTE"; fi
  echo "$d|$k|percorso fisico: $(cd -P -- "$d" 2>/dev/null && pwd -P)"
done
for rel in wearusfm_runs/results/contrastive_targets_20261118 wearusfm_runs/results/contrastive_common_diagnostics_20261118 \
           wearusfm_runs/results/contrastive_preflight_20261118_bf16 wearusfm_runs/results/contrastive_preflight_20261118_mmap \
           wearusfm_runs/results/finetune15_20261105 wearusfm_runs/results/passo6/step2c_1410 \
           wearusfm_runs/results/passo6/step1_downstream_0910 wearusfm_runs/results/passo6/step1_random_20261014_r3 \
           wearusfm_runs/results/passo6/step2a_20261014; do
  if [ -L "$W/$rel" ]; then t="link -> $(readlink "$W/$rel")"; elif [ -d "$W/$rel" ]; then t="cartella vera"; else t="ASSENTE"; fi
  if [ -e "$W/$rel.__copia_work_20261210" ]; then c="copia provvisoria PRESENTE"; else c="nessuna copia provvisoria"; fi
  echo "$rel|WORK: $t|$c|SCRATCH: file=$(find "$S/$rel" -type f 2>/dev/null | wc -l) atime_min=$(find "$S/$rel" -type f -printf '%AY-%Am-%Ad\n' 2>/dev/null | sort | head -n 1) mtime_min=$(find "$S/$rel" -type f -printf '%TY-%Tm-%Td\n' 2>/dev/null | sort | head -n 1)"
  # La copia deve contenere solo file regolari e cartelle: un link o un file speciale nella sorgente ferma il job di copia
  # (controllo fallito, codice 1). Meglio saperlo prima di inviarlo. Attesi: 0.
  echo "   link o file speciali nella sorgente (attesi 0): $(timeout 60 find "$S/$rel" -mindepth 1 ! -type f ! -type d 2>/dev/null | wc -l); cartelle: $(timeout 60 find "$S/$rel" -type d 2>/dev/null | wc -l)"
  # La copia conserva proprietario, gruppo e modi della sorgente (cp -p): se il gruppo della sorgente e' diverso da quello
  # della cartella che la conterra' su WORK, gli altri utenti del progetto potrebbero non leggerla. Si decide prima.
  echo "   proprietario:gruppo e modi: sorgente $(stat -c '%U:%G %A' "$S/$rel" 2>&1); gruppi dei file dentro: $(find "$S/$rel" -printf '%g\n' 2>/dev/null | sort | uniq -c | tr -s ' \n' ' '); cartella su WORK che la conterra' $(stat -c '%U:%G %A' "$(dirname "$W/$rel")" 2>&1)"
done

echo "## 5) log del job di copia del 02/12 (indici sha256 per cartella) e ingresso congelato della linea 3"
ls -l "$S"/wearusfm_runs/logs/copy_work_scratch_20261202_*.out 2>&1 | awk '{print $5, $6, $7, $8, $NF}'
grep -h -E '^(VERIFICATO|MISMATCH|=== riepilogo)' "$S"/wearusfm_runs/logs/copy_work_scratch_20261202_*.out 2>/dev/null
ls -l "$S/data/processed/emg2pose_pose/pose_stats.json" 2>&1 | awk '{print $5, $6, $7, $8, $NF}'
sha256sum "$S/data/processed/emg2pose_pose/pose_stats.json" 2>&1 | cut -c1-64

echo "## 6) prenotazioni attive o future che toccano le partizioni usate (solo inizio, fine, numero di nodi, partizione)"
scontrol show reservation 2>/dev/null | awk 'BEGIN { RS = "" }
  { s = ""; n = split($0, a, /[ \n\t]+/)
    for (i = 1; i <= n; i++) if (a[i] ~ /^(StartTime|EndTime|NodeCnt|PartitionName|State)=/) s = s " " a[i]
    print "prenotazione:" s }'
echo
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
