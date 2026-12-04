date "+%d/%m/%Y %H:%M:%S"; hostname
echo "== sola lettura (nessun job creato, nessun file scritto): stato delle prime fasi subito prima di pubblicare la review di G-1"
echo "== nostra coda, solo campagna contrastive-long: id, nome, stato, motivo, QOS, limite, tempo usato, nodi, inizio previsto"
squeue -u $USER -h -o "%i|%j|%T|%r|%q|%l|%M|%D|%S" | grep -E "\|CONTRAST-LONG-" ; echo "(fine coda)"
echo "== accounting degli stessi job (dalle 20:00 del 03/12): id, nome, stato, uscita, invio, inizio, fine, durata"
sacct -X -n -P -S 2026-12-03T20:00:00 -o JobIDRaw,JobName,State,ExitCode,Submit,Start,End,Elapsed | grep -E "\|CONTRAST-LONG-" ; echo "(fine accounting)"
echo "== radici della campagna: esistono? che cosa contengono?"
for d in /leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/contrastive_targets_long_20261203 /leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/contrastive_targets_long_20261203/runs /leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/contrastive_targets_long_20261203/control /leonardo_work/IscrB_WearUsFM/wearusfm_runs/archive/contrastive_targets_long_20261203; do
  if [ -d "$d" ]; then echo "esiste: $d, voci: $(ls -A "$d" | wc -l)"; else echo "non esiste: $d"; fi
done
date "+%H:%M:%S"
