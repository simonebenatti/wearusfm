#!/bin/bash
# Letture di SOLA LETTURA su Leonardo per la decisione 3 del piano storage (16/12/2026). Non scrive nulla sul cluster.
# Uso dal Mac:  bash sshl.sh 'bash -s' < letture_decisione3_20261216.sh > uscita.txt
# Solo metadati (find, stat, ls, lfs quota, squeue, sacct) e il conteggio delle righe dei file CLEAN_* della HOME:
# nessun file di SCRATCH viene aperto, quindi nessuna data di accesso cambia.
# L'uscita grezza NON va committata com'e'.
set -u
S=/leonardo_scratch/large/userexternal/sbenatti
W=/leonardo_work/IscrB_WearUsFM
F=/leonardo_scratch/fast/IscrB_WearUsFM
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"

echo "## 0) quote in kB: WORK (progetto 20147512) e FAST (progetto 22147512); campi: usati, quota, limite, -, file"
lfs quota -q -p 20147512 "$W" 2>&1 | sed 's/^/   /'
lfs quota -q -p 22147512 "$F" 2>&1 | sed 's/^/   /'

echo "## 1) cartella dei run su SCRATCH: ogni file con byte, data di modifica, data di accesso, percorso"
echo "file totali: $(timeout 300 find "$S/wearusfm_runs/runs" -type f 2>/dev/null | wc -l)"
echo "-- elenco (al massimo 3000 righe)"
timeout 300 find "$S/wearusfm_runs/runs" -type f -printf '%s\t%TY-%Tm-%Td\t%AY-%Am-%Ad\t%P\n' 2>/dev/null | sort -t "$(printf '\t')" -k4 | head -n 3000
echo "-- link o file speciali sotto runs (attesi 0): $(timeout 120 find "$S/wearusfm_runs/runs" -mindepth 1 ! -type f ! -type d 2>/dev/null | wc -l); cartelle: $(timeout 120 find "$S/wearusfm_runs/runs" -type d 2>/dev/null | wc -l)"

echo "## 2) primo livello di SCRATCH/wearusfm_runs: tipo, data di modifica, nome (solo cartelle)"
find "$S/wearusfm_runs" -mindepth 1 -maxdepth 1 -type d -printf '%y %TY-%Tm-%Td %f\n' 2>/dev/null | sort -k3

echo "## 3) copie dei checkpoint gia' su WORK: byte, data di modifica, percorso"
for d in results/consolidation_20261104/continuation/checkpoints results/scaling_49046_20261118/archive; do
  echo "-- $d"
  find "$W/wearusfm_runs/$d" -type f -printf '%s\t%TY-%Tm-%Td\t%P\n' 2>/dev/null | sort -t "$(printf '\t')" -k3
done
echo "-- esiste gia' una cartella runs su WORK?"
if [ -L "$W/wearusfm_runs/runs" ]; then echo "runs|LINK -> $(readlink "$W/wearusfm_runs/runs")"; elif [ -d "$W/wearusfm_runs/runs" ]; then echo "runs|cartella vera"; else echo "runs|ASSENTE"; fi
echo "-- primo livello di WORK/wearusfm_runs: tipo e nome"
find "$W/wearusfm_runs" -mindepth 1 -maxdepth 1 -printf '%y %f\n' 2>/dev/null | sort -k2

echo "## 4) file CLEAN_* nella HOME (secondo la guida, uno per ogni giorno di cancellazioni): byte, data, nome, righe, righe del progetto"
for f in "$HOME"/CLEAN_*; do
  if [ -f "$f" ]; then
    echo "$(stat -c '%s %y' "$f" | cut -c1-30)|$(basename "$f")|righe=$(wc -l < "$f")|righe con il percorso dello scratch del progetto=$(grep -c -E '/sbenatti/(data|wearusfm_runs|external)/' "$f")"
  else
    echo "nessun file CLEAN_* nella HOME"
  fi
done

echo "## 5) i due job della linea 3 nominati da Simone (solo questi due ID)"
squeue -h -j 21714,21716 -o '%i|%j|%T|%r|%S|%l' 2>&1 | sed 's/^/   squeue: /'
sacct -X -n -P -j 21714,21716 --format=JobID,JobName,State,ExitCode,Elapsed,Submit,Start,End 2>&1 | sed 's/^/   sacct: /'

echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
