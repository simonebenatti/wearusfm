#!/bin/bash
# Letture in SOLA LETTURA su Leonardo per la proposta definitiva della decisione 3 (16/12/2026 sera).
# Solo metadati (lfs quota, ls, stat, find -printf, test -w), piu' lo sha256 di UN file su $WORK (il manifest dei training,
# su WORK non c'e' pulizia). Nessun file di $SCRATCH viene aperto, nessuna scrittura.
# Uso dal Mac:  bash sshl.sh 'bash -s' < letture_definitiva_20261216_b.sh > uscita.txt 2> uscita.err
export LC_ALL=C
S=/leonardo_scratch/large/userexternal/sbenatti
W=/leonardo_work/IscrB_WearUsFM
F=/leonardo_scratch/fast/IscrB_WearUsFM
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"
echo "## 1) quote di progetto (kB): WORK 20147512, FAST 22147512"
lfs quota -q -p 20147512 "$W" | tr '\n' ' '; echo
lfs quota -q -p 22147512 "$F" | tr '\n' ' '; echo
echo "## 2) FAST: radice (modo, gruppo), progetto, scrivibile da questo utente (prova senza scrivere), primo livello"
ls -ld "$F" | awk '{print $1, $4}'
lfs project -d "$F" 2>&1 | awk '{print $1, $2}'
if [ -w "$F" ]; then echo "radice di FAST scrivibile da questo utente"; else echo "radice di FAST NON scrivibile da questo utente"; fi
timeout 60 ls -l "$F" | awk 'NR > 1 {print $1, $4, $NF}'
echo "-- primo livello: cartelle con il proprio progetto (lfs project -d)"
for d in "$F"/*; do [ -d "$d" ] && echo "$(lfs project -d "$d" 2>/dev/null | awk '{print $1, $2}') ${d##*/}"; done
echo "## 3) WORK: primo livello di wearusfm_runs, contenuto di archive (due livelli), destinazioni previste"
timeout 60 ls -l "$W/wearusfm_runs" | awk 'NR > 1 {print $1, $4, $NF}'
timeout 120 find "$W/wearusfm_runs/archive" -maxdepth 2 -printf '%y %s %TY-%Tm-%Td %P\n' 2>&1 | head -60
for q in "$W/wearusfm_runs/archivio_scratch_20261216" "$W/wearusfm_runs/results/storage_archive_20261216"; do
  if [ -L "$q" ]; then echo "$q | LINK"; elif [ -e "$q" ]; then echo "$q | ESISTE"; else echo "$q | assente"; fi
done
echo "## 4) manifest dei training su WORK: tipo, byte, sha256 del file"
m="$W/wearusfm_runs/results/passo6/derived_v1_1/manifest_v1_1_nested_1.json.gz"
for d in "$W/wearusfm_runs/results/passo6" "$W/wearusfm_runs/results/passo6/derived_v1_1"; do
  if [ -L "$d" ]; then echo "$d | LINK -> $(readlink "$d")"; elif [ -d "$d" ]; then echo "$d | cartella vera"; else echo "$d | ASSENTE"; fi
done
if [ -L "$m" ]; then echo "manifest: LINK"; fi
stat -c '%s byte | modifica %y' "$m" 2>&1 | cut -c1-70
timeout 120 sha256sum "$m" 2>&1 | cut -d' ' -f1
echo "## 5) WORK data/processed: per dataset file e byte (solo metadati)"
for d in "$W/data/processed"/*; do
  [ -d "$d" ] || continue
  n=$(timeout 120 find "$d" -type f 2>/dev/null | wc -l | tr -d ' ')
  b=$(timeout 120 find "$d" -type f -printf '%s\n' 2>/dev/null | awk '{s += $1} END {printf "%.0f", s + 0}')
  if [ -L "$d" ]; then t="LINK"; else t="cartella"; fi
  echo "${d##*/} | $t | file $n | byte $b"
done
echo "## 6) runs su SCRATCH: ogni file con byte, modifica, accesso, modo, percorso"
timeout 300 find "$S/wearusfm_runs/runs" -type f -printf '%s\t%TY-%Tm-%Td\t%AY-%Am-%Ad\t%m\t%P\n' | sort -t$'\t' -k5
echo "-- link o file speciali; cartelle vuote; modi delle cartelle"
timeout 120 find "$S/wearusfm_runs/runs" -mindepth 1 ! -type f ! -type d -printf '%y %P\n'
timeout 120 find "$S/wearusfm_runs/runs" -type d -empty -printf '%P\n'
timeout 120 find "$S/wearusfm_runs/runs" -type d -printf '%m\n' | sort | uniq -c
echo "## 7) piccole copie uniche (sezione C): tipo, file, cartelle, altro, byte, modifica piu' recente; elenco dei file"
for rel in wearusfm_runs/logs wearusfm_runs/results/pose_temponet_diag_20261123 wearusfm_runs/rami_diagnostica_20261021 wearusfm_runs/baseline_td_20261023; do
  p="$S/$rel"
  if [ -L "$p" ]; then t="LINK -> $(readlink "$p")"; elif [ -d "$p" ]; then t="cartella"; else t="ASSENTE"; fi
  nf=$(timeout 60 find "$p" -type f 2>/dev/null | wc -l | tr -d ' ')
  nd=$(timeout 60 find "$p" -type d 2>/dev/null | wc -l | tr -d ' ')
  no=$(timeout 60 find "$p" -mindepth 1 ! -type f ! -type d 2>/dev/null | wc -l | tr -d ' ')
  ne=$(timeout 60 find "$p" -type d -empty 2>/dev/null | wc -l | tr -d ' ')
  by=$(timeout 60 find "$p" -type f -printf '%s\n' 2>/dev/null | awk '{s += $1} END {printf "%.0f", s + 0}')
  mt=$(timeout 60 find "$p" -type f -printf '%TY-%Tm-%Td %TH:%TM\n' 2>/dev/null | sort | tail -n 1)
  echo "$rel | $t | file $nf | cartelle $nd (vuote $ne) | altro $no | byte $by | modifica piu' recente $mt"
  timeout 60 find "$p" -type f -printf '   %s\t%TY-%Tm-%Td %TH:%TM\t%AY-%Am-%Ad\t%m\t%P\n' 2>/dev/null | sort -t$'\t' -k5 | head -400
done
echo "-- dove stanno i log CONTRAST-LONG-checkout-20261203_*"
timeout 120 find "$S/wearusfm_runs" -maxdepth 3 -name 'CONTRAST-LONG-checkout-20261203_*' -printf '   SCRATCH %y %s %TY-%Tm-%Td %P\n' 2>/dev/null
timeout 120 find "$W/wearusfm_runs" -maxdepth 2 -name 'CONTRAST-LONG-checkout-20261203_*' -printf '   WORK %y %s %TY-%Tm-%Td %P\n' 2>/dev/null
echo "## 8) pose_stats.json"
p="$S/data/processed/emg2pose_pose/pose_stats.json"
if [ -L "$p" ]; then echo "LINK -> $(readlink "$p")"; fi
stat -c '%s byte | modifica %y | accesso %x' "$p" 2>&1 | cut -c1-100
echo "## 9) coda dell'utente (id|nome|stato|tempo|limite): resta sul Mac, nel repo solo le righe filtrate"
squeue -a -h -u "$USER" -o '%i|%j|%T|%M|%l' 2>&1
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
