# Comandi di sola lettura eseguiti sul nodo di login il 04/12/2026 intorno all'invio della sonda, ciascuno con una
# chiamata ssh separata dal Mac (ssh -o BatchMode=yes -o ProxyCommand=none -o ConnectTimeout=20 leonardo '<comando>').
# Sono riportati qui come sono stati eseguiti. Nessun job creato o cancellato, nessun file scritto su Leonardo.

# 1) 15:53:24, subito prima dell'invio -> squeue_subito_prima_invio_20261204.out.txt
date "+%d/%m/%Y %H:%M:%S"; squeue -u $USER -h -o "%i|%j|%T|%r|%q" | grep -E "\|(CONTRAST-LONG-|SONDA-)"; echo "(fine coda)"; echo "job in debug: $(squeue -u $USER -h -q boost_qos_dbg -o "%i" | wc -l)"

# 2) 15:53:47, subito dopo l'invio -> letture10_dopo_invio_20261204.out.txt
#    (la coda del job e' vuota perche' il job era gia' concluso)
date "+%d/%m/%Y %H:%M:%S"; echo "== coda: id, nome, stato, motivo, QOS, limite, partenza stimata, nodi o motivo, CPU, TRES richieste"; squeue -h -j 66191620 -o "%i|%j|%T|%r|%q|%l|%S|%R|%C|%b"; echo "== accounting: id, nome, stato, uscita, invio, inizio, partizione, QOS, TRES richieste, commento"; sacct -X -n -P -j 66191620 -o JobIDRaw,JobName,State,ExitCode,Submit,Start,Partition,QOS,ReqTRES,Comment; echo "== job dell utente in debug: $(squeue -u $USER -h -q boost_qos_dbg -o "%i" | wc -l)"; echo "== campagna:"; squeue -u $USER -h -o "%i|%j|%T|%r" | grep -E "\|CONTRAST-LONG-"

# 3) 15:54:04, consuntivo -> letture11_consuntivo_sonda_20261204.out.txt
#    (nella riga del file di log wc stampa prima le righe, 34, poi i byte, 2842)
date "+%d/%m/%Y %H:%M:%S"; echo "== accounting del job di prova: id, nome, stato, uscita, invio, inizio, fine, durata, nodo, CPU allocate, TRES allocate, TotalCPU, QOS"; sacct -X -n -P -j 66191620 -o JobIDRaw,JobName,State,ExitCode,Submit,Start,End,Elapsed,NodeList,AllocCPUS,AllocTRES,TotalCPU,QOS; echo "== passi del job: id, stato, uscita, MaxRSS"; sacct -n -P -j 66191620 -o JobID,State,ExitCode,MaxRSS; echo "== file di log: byte e righe"; wc -c -l /leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/logs/SONDA-SACCT-NODO-20261203_66191620.out | sed "s#/leonardo_scratch.*logs/##"; sha256sum /leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/logs/SONDA-SACCT-NODO-20261203_66191620.out | cut -d" " -f1

# 4) 15:53:5x, copia del log -> SONDA-SACCT-NODO-20261203_66191620.out.txt
cat /leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/logs/SONDA-SACCT-NODO-20261203_66191620.out
