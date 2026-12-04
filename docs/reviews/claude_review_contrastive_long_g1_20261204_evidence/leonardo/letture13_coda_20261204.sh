date "+%d/%m/%Y %H:%M:%S"; hostname
echo "== sola lettura (nessun job creato, nessun file scritto): stato delle prime fasi della campagna contrastive-long-20261203"
echo "== nostra coda, solo campagna contrastive-long: id, nome, stato, motivo, QOS, limite, tempo usato, nodi, inizio previsto"
squeue -u $USER -h -o "%i|%j|%T|%r|%q|%l|%M|%D|%S" | grep -E "\|CONTRAST-LONG-" ; echo "(fine coda)"
echo "== accounting degli stessi job (dalle 20:00 del 03/12): id, nome, stato, uscita, invio, inizio, fine, durata"
sacct -X -n -P -S 2026-12-03T20:00:00 -o JobIDRaw,JobName,State,ExitCode,Submit,Start,End,Elapsed | grep -E "\|CONTRAST-LONG-" ; echo "(fine accounting)"
echo "== cartelle di esecuzione e d'archivio della campagna (se non esistono, nessuna fase e' partita)"
ls -d /leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/contrastive_targets_long_20261203/runs/* 2>&1 | sed 's/^ls: cannot access/assente:/'
ls -d /leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/contrastive_targets_long_20261203/control/* 2>&1 | sed 's/^ls: cannot access/assente:/'
ls -d /leonardo_work/IscrB_WearUsFM/wearusfm_runs/archive/contrastive_targets_long_20261203/* 2>&1 | sed 's/^ls: cannot access/assente:/'
date "+%H:%M:%S"
