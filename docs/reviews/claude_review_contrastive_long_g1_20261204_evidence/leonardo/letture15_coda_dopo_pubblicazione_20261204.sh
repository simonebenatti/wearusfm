date "+%d/%m/%Y %H:%M:%S"; hostname
echo "== sola lettura: stato delle prime fasi dopo la pubblicazione della review di G-1"
echo "== nostra coda, solo campagna contrastive-long: id, nome, stato, motivo, tempo usato, inizio previsto dallo scheduler, nodo"
squeue -u $USER -h -o "%i|%j|%T|%r|%M|%S|%N" | grep -E "\|CONTRAST-LONG-" ; echo "(fine coda)"
echo "== accounting delle prime fasi: id, nome, stato, uscita, inizio, durata"
sacct -X -n -P -S 2026-12-03T20:00:00 -o JobIDRaw,JobName,State,ExitCode,Start,Elapsed | grep -E "\|CONTRAST-LONG-.*-5000" ; echo "(fine accounting)"
date "+%H:%M:%S"
