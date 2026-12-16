#!/bin/bash
# Letture di SOLA LETTURA su Leonardo per la decisione 3 (16/12/2026), seconda parte. Non scrive nulla sul cluster e non apre file.
#  1) che cosa c'e' gia' nella cartella `runs` su WORK (destinazione possibile della copia);
#  2) per le due voci di data/processed rimaste parziali: file totali e file con ultimo accesso piu' vecchio di 30 giorni
#     (cioe' fermi al giro del 12/11: fra il 12/11 e il 19/11 non ci sono altre date nelle letture gia' fatte).
# `lfs find` chiede i metadati al server dei metadati: e' piu' rapido di `find -printf` e non cambia nessuna data.
set -u
S=/leonardo_scratch/large/userexternal/sbenatti
W=/leonardo_work/IscrB_WearUsFM
P="$S/data/processed"
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"
echo "## 1) WORK/wearusfm_runs/runs: tipo, byte, data di modifica, percorso (al massimo 3 livelli, 400 righe)"
echo "file totali: $(timeout 120 find "$W/wearusfm_runs/runs" -type f 2>/dev/null | wc -l); link: $(timeout 120 find "$W/wearusfm_runs/runs" -type l 2>/dev/null | wc -l)"
timeout 120 find "$W/wearusfm_runs/runs" -mindepth 1 -maxdepth 3 -printf '%y\t%s\t%TY-%Tm-%Td\t%P\n' 2>/dev/null | sort -t "$(printf '\t')" -k4 | head -n 400
echo "-- du della cartella (kB)"
timeout 120 du -sk "$W/wearusfm_runs/runs" 2>/dev/null | cut -f1
echo "## 2) versione di lfs"
lfs --version 2>&1 | head -n 1
echo "## 3) voci rimaste parziali: file totali e file con ultimo accesso oltre 30 giorni fa"
for n in emg2pose_pose emg2pose zhang2026 kaifosh; do
  d="$P/$n"
  t0=$(date +%s)
  tot=$(timeout 400 lfs find "$d" --type f 2>/dev/null | wc -l)
  t1=$(date +%s)
  vecchi=$(timeout 500 lfs find "$d" --type f --atime +30 2>/dev/null | wc -l)
  t2=$(date +%s)
  echo "-- $n: file totali $tot (in $((t1 - t0)) s); con accesso oltre 30 giorni fa $vecchi (in $((t2 - t1)) s)"
  if [ $((t1 - t0)) -ge 399 ] || [ $((t2 - t1)) -ge 499 ]; then echo "   ATTENZIONE: tempo massimo raggiunto, conteggio PARZIALE"; fi
done
echo "## 4) byte dei file con accesso oltre 30 giorni fa, dove lfs sa stamparli (altrimenti riga vuota)"
for n in emg2pose_pose emg2pose; do
  d="$P/$n"
  t0=$(date +%s)
  timeout 500 lfs find "$d" --type f --atime +30 --printf '%s\n' 2>/dev/null | awk -v n="$n" '{c++; b += $1} END {printf "-- %s: file=%d GiB=%.2f\n", n, c, b / 1073741824}'
  t1=$(date +%s)
  echo "   in $((t1 - t0)) s"
done
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
