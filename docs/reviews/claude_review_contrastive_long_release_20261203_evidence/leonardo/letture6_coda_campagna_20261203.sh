date "+%d/%m/%Y %H:%M:%S"; hostname
echo "== nostra coda, solo campagna contrastive-long e sonda: id, nome, stato, motivo, partenza stimata, QOS, limite, nodi"
squeue -u $USER -h -o "%i|%j|%T|%r|%S|%q|%l|%D" | grep -E "\|(CONTRAST-LONG-|SONDA-)" ; echo "(fine coda)"
echo "== accounting degli stessi job (dalle 20:00 del 03/12): id, nome, stato, uscita, invio, inizio, fine, durata"
sacct -X -n -P -S 2026-12-03T20:00:00 -o JobIDRaw,JobName,State,ExitCode,Submit,Start,End,Elapsed | grep -E "\|(CONTRAST-LONG-|SONDA-)" ; echo "(fine accounting)"
echo "== job nostri in boost_qos_dbg: $(squeue -u $USER -h -q boost_qos_dbg -o "%i" | wc -l)"
echo "== priorita' dei job della campagna in attesa (sprio): id, priorita', eta', fairshare, dimensione, QOS"
for J in $(squeue -u $USER -h -t PD -o "%i|%j" | grep -E "\|CONTRAST-LONG-" | cut -d"|" -f1); do sprio -h -j "$J" -o "%i|%Y|%A|%F|%J|%Q" 2>/dev/null; done; echo "(fine priorita')"
date "+%H:%M:%S"
