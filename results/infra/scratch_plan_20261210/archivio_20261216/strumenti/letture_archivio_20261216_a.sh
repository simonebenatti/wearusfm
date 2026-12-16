#!/bin/bash
# Letture in SOLA LETTURA su Leonardo per preparare il job di copia d'archivio dei checkpoint (16/12/2026).
# Solo metadati (ls, stat, find, lfs quota, readlink): nessun file viene aperto, nessuna scrittura.
# Uso dal Mac:  bash sshl.sh 'bash -s' < letture_archivio_20261216_a.sh > uscita.txt 2> uscita.err
export LC_ALL=C
S=/leonardo_scratch/large/userexternal/sbenatti
W=/leonardo_work/IscrB_WearUsFM
RS="$S/wearusfm_runs/runs"
RW="$W/wearusfm_runs/runs"
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"
echo "## 0) strumenti del nodo"
echo "bash: $BASH_VERSION"
stat --version 2>/dev/null | head -n 1
find --version 2>/dev/null | head -n 1
cp --version 2>/dev/null | head -n 1
mv --version 2>/dev/null | head -n 1
sha256sum --version 2>/dev/null | head -n 1
echo "umask: $(umask)"
echo "TMPDIR: ${TMPDIR:-non impostata}"
echo "## 1) quota di progetto di WORK (kB usati, quota) e di FAST"
lfs quota -q -p 20147512 "$W" | tr '\n' ' '; echo
lfs quota -q -p 22147512 /leonardo_scratch/fast/IscrB_WearUsFM | tr '\n' ' '; echo
echo "## 2) percorsi fisici"
for d in /leonardo_work /leonardo_scratch "$W" "$S" "$W/wearusfm_runs" "$RW" "$W/wearusfm_runs/results" "$S/wearusfm_runs" "$RS"; do
  p=$(cd -P -- "$d" 2>/dev/null && pwd -P)
  if [ -L "$d" ]; then t="link -> $(readlink "$d")"; else t="non link"; fi
  echo "$d | fisico: ${p:-NON LEGGIBILE} | $t"
done
echo "## 3) cartella dei run su WORK: modo, proprietario numerico tolto, gruppo, nome (primo livello)"
ls -ld "$RW" | awk '{print $1, $4, $NF}'
timeout 60 ls -l "$RW" | awk 'NR > 1 {print $1, $4, $NF}'
echo "-- progetto e attributi della cartella (lfs project -d)"
lfs project -d "$RW" 2>&1 | awk '{print $1, $2}'
echo "## 4) le 11 cartelle: su SCRATCH tipo, modo, gruppo, file, cartelle, altro (link o speciali), byte; su WORK esiste?"
for c in scaling_300m_20261104 scaling_49046_20261118 tokenizer_20261103 consolidation_20261104 logsquare_20261105 w1cal pilot_obiettivi w1arm pilot_posa step1_ab_0810 sanity_0410; do
  src="$RS/$c"
  if [ -L "$src" ]; then tipo="LINK"; elif [ -d "$src" ]; then tipo="cartella"; else tipo="ASSENTE"; fi
  nf=$(timeout 120 find "$src" -type f 2>/dev/null | wc -l | tr -d ' ')
  nd=$(timeout 120 find "$src" -type d 2>/dev/null | wc -l | tr -d ' ')
  no=$(timeout 120 find "$src" -mindepth 1 ! -type f ! -type d 2>/dev/null | wc -l | tr -d ' ')
  by=$(timeout 120 find "$src" -type f -exec stat -c %s {} + 2>/dev/null | awk '{s += $1} END {printf "%.0f", s + 0}')
  vuote=$(timeout 120 find "$src" -type d -empty 2>/dev/null | wc -l | tr -d ' ')
  modi=$(timeout 120 find "$src" -type d -exec stat -c '%a %G' {} + 2>/dev/null | sort | uniq -c | tr '\n' ';')
  modif=$(timeout 120 find "$src" -type f -exec stat -c '%a %G' {} + 2>/dev/null | sort | uniq -c | tr '\n' ';')
  dw="$RW/$c"
  if [ -L "$dw" ]; then ew="LINK -> $(readlink "$dw")"; elif [ -e "$dw" ]; then ew="ESISTE"; else ew="assente"; fi
  resti=$(ls -d "$RW/$c".__* 2>/dev/null | wc -l | tr -d ' ')
  echo "$c | $tipo | file $nf | cartelle $nd (vuote $vuote) | altro $no | byte $by | modi cartelle: $modi | modi file: $modif | su WORK: $ew | resti accanto: $resti"
done
echo "## 5) i sette file su WORK candidati gemelli: tipo, byte, modo, gruppo, data di modifica"
for f in results/consolidation_20261104/continuation/checkpoints/checkpoint_postdecay.pt \
         results/consolidation_20261104/continuation/checkpoints/checkpoint_predecay.pt \
         results/consolidation_20261104/continuation/checkpoints/checkpoint_step0030000.pt \
         results/consolidation_20261104/continuation/checkpoints/checkpoint_step0019618.pt \
         results/scaling_49046_20261118/archive/checkpoint_19618.pt \
         results/scaling_49046_20261118/archive/checkpoint_39237.pt \
         results/scaling_49046_20261118/archive/checkpoint_49046.pt; do
  p="$W/wearusfm_runs/$f"
  if [ -L "$p" ]; then t="LINK -> $(readlink "$p")"; elif [ -f "$p" ]; then t="file"; else t="ASSENTE"; fi
  pd=$(cd -P -- "$(dirname "$p")" 2>/dev/null && pwd -P)
  echo "$f | $t | $(stat -c '%s byte | %a | %G | %y' "$p" 2>/dev/null | cut -c1-60) | cartella fisica: ${pd:-NON LEGGIBILE}"
done
echo "-- le due cartelle che li contengono sono link?"
for d in results/consolidation_20261104 results/consolidation_20261104/continuation results/consolidation_20261104/continuation/checkpoints results/scaling_49046_20261118 results/scaling_49046_20261118/archive; do
  p="$W/wearusfm_runs/$d"
  if [ -L "$p" ]; then echo "$d | LINK -> $(readlink "$p")"; elif [ -d "$p" ]; then echo "$d | cartella vera"; else echo "$d | ASSENTE"; fi
done
echo "## 6) i sette file su SCRATCH con un gemello e i quattro checkpoint.pt: byte"
for f in consolidation_20261104/T100-G/checkpoint_postdecay.pt consolidation_20261104/T100-G/checkpoint_predecay.pt \
         consolidation_20261104/T100-G/checkpoint_step0030000.pt tokenizer_20261103/T100-G/checkpoint_step0019618.pt \
         scaling_300m_20261104/T100-G-300M-19618-from5000-v3/checkpoint_step0019618.pt \
         scaling_49046_20261118/T100-G-300M-39237/checkpoint_predecay.pt scaling_49046_20261118/T100-G-300M-49046/checkpoint_postdecay.pt \
         consolidation_20261104/T100-G/checkpoint.pt scaling_300m_20261104/T100-G-300M-19618-from5000-v3/checkpoint.pt \
         scaling_49046_20261118/T100-G-300M-39237/checkpoint.pt scaling_49046_20261118/T100-G-300M-49046/checkpoint.pt; do
  echo "$f | $(stat -c '%s byte | accesso %x' "$RS/$f" 2>/dev/null | cut -c1-40)"
done
echo "## 7) pose_stats.json su SCRATCH e possibili copie su WORK: tipo, byte, date"
p="$S/data/processed/emg2pose_pose/pose_stats.json"
if [ -L "$p" ]; then echo "LINK -> $(readlink "$p")"; fi
stat -c '%s byte | modifica %y | accesso %x' "$p" 2>/dev/null | cut -c1-90
for q in "$W/data/processed/emg2pose_pose" "$W/data/processed/emg2pose_pose/pose_stats.json" "$W/data/processed"; do
  if [ -L "$q" ]; then echo "$q | LINK -> $(readlink "$q")"; elif [ -e "$q" ]; then echo "$q | esiste"; else echo "$q | assente"; fi
done
echo "## 8) cartelle delle ricevute: esistono?"
for q in "$W/wearusfm_runs/results/storage_archive_20261216" "$W/wearusfm_runs/results/storage_restore_20261210" "$W/wearusfm_runs/logs"; do
  if [ -L "$q" ]; then echo "$q | LINK -> $(readlink "$q")"; elif [ -d "$q" ]; then echo "$q | cartella vera | $(ls -ld "$q" | awk '{print $1, $4}')"; else echo "$q | assente"; fi
done
echo "## 9) /tmp del nodo: spazio libero (kB) e tipo"
df -k /tmp 2>/dev/null | awk 'NR == 2 {print $4, $1}'
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
