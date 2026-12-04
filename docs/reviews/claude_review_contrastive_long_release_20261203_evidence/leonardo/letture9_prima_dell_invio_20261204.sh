date "+%d/%m/%Y %H:%M:%S"; hostname
echo "== letture subito prima dell'invio della sonda, sola lettura (nessun job creato, nessun file scritto)"
echo "== nostra coda, solo campagna contrastive-long e sonda: id, nome, stato, motivo, QOS, limite, tempo usato, nodi"
squeue -u $USER -h -o "%i|%j|%T|%r|%q|%l|%M|%D" | grep -E "\|(CONTRAST-LONG-|SONDA-)" ; echo "(fine coda)"
echo "== accounting degli stessi job (dalle 20:00 del 03/12): id, nome, stato, uscita, invio, inizio, fine, durata"
sacct -X -n -P -S 2026-12-03T20:00:00 -o JobIDRaw,JobName,State,ExitCode,Submit,Start,End,Elapsed | grep -E "\|(CONTRAST-LONG-|SONDA-)" ; echo "(fine accounting)"
echo "== job dell'utente in QOS di debug, solo il numero (limiti letti il 03/12: 4 inviati, 2 in esecuzione): $(squeue -u $USER -h -q boost_qos_dbg -o "%i" | wc -l)"
echo "== job con il nome della sonda: in coda $(squeue -u $USER -h --name=SONDA-SACCT-NODO-20261203 -o "%i" | wc -l), in accounting dal 03/12 $(sacct -X -n -P -S 2026-12-03 --name=SONDA-SACCT-NODO-20261203 -o JobIDRaw | wc -l) (attesi 0 e 0 prima dell'invio)"
echo "== cartella dei log della sonda (deve esistere: sbatch non la crea)"
ls -ld /leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/logs 2>&1 | awk '{print $1, $NF}'
echo "== riga di riferimento letta dal login (attesa: 65366639|CONTRAST-CN-RESTART545-20261121|COMPLETED|0:0)"
sacct -X -n -P -j 65366639 -o JobIDRaw,JobName,State,ExitCode; echo "uscita di sacct: $?"
date "+%H:%M:%S"
