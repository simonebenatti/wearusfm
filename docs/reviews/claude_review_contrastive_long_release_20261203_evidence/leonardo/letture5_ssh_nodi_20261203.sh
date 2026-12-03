date "+%d/%m/%Y %H:%M:%S"; hostname
echo "== configurazione ssh di sito sul login"
cat /etc/ssh/ssh_config.d/01-cineca.conf | sed -E "s/[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+/x.x.x.x/g"
echo "== configurazione effettiva del client ssh verso un nodo di calcolo (ssh -G: nessuna connessione)"
ssh -G lrdn3000 2>/dev/null | grep -iE "^(hostname|canonicalizehostname|stricthostkeychecking|hostbasedauthentication|pubkeyauthentication|passwordauthentication|kbdinteractiveauthentication|gssapiauthentication|enablesshkeysign|updatehostkeys|forwardagent|batchmode) "
echo "== chiavi note globali: solo tipo di riga, nomi e tipo di chiave"
awk '{ if ($1 ~ /^@/) print $1, $2, $3; else print $1, $2 }' /etc/ssh/ssh_known_hosts | cut -c1-200 | sed -E "s/[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+/x.x.x.x/g"
echo "== cartella ~/.ssh su Leonardo (solo nomi)"
ls -1a ~/.ssh 2>&1 | head -20
echo "== SLURM: contenimento dei job e accounting"
scontrol show config | grep -E "^(PrologFlags|ProctrackType|TaskPlugin|AccountingStorageHost|AccountingStoragePort|AccountingStorageType|AuthType) "
echo "== partizione boost_usr_prod"
scontrol show partition boost_usr_prod | tr " " "\n" | grep -E "^(AllowQos|AllowAccounts|DefaultTime|MaxTime|MinNodes|MaxNodes|DefMemPerCPU|QoS|State)="
sinfo -h -p boost_usr_prod -o "%P|%a|%l|%D|%c|%m|%G" | head -3
echo "== QOS: nome, priorita', durata massima, minimi, massimi, massimi per utente, job inviati per utente, job in esecuzione per utente, flag"
sacctmgr -n -P show qos boost_usr_prod,boost_qos_dbg,normal format=Name,Priority,MaxWall,MinTRES,MaxTRES,MaxTRESPU,MaxSubmitPU,MaxJobsPU,Flags
echo "== nostri job su boost_usr_prod RICHIESTI senza GPU dal 01/09 (ReqTRES: vale anche per i job in attesa): conteggio per stato"
OUT=$(sacct -X -n -P -S 2026-09-01 -o JobIDRaw,JobName,Partition,ReqTRES,State 2>/dev/null); echo "uscita di sacct: $?; righe lette: $(echo "$OUT" | grep -c .); su boost_usr_prod, esclusi i job di altri progetti (mona_, evalf_, evalb_, t1_, t2_): $(echo "$OUT" | awk -F"|" '$3=="boost_usr_prod" && $2 !~ /^(mona_|evalf_|evalb_|t1_|t2_)/' | grep -c .)"
echo "$OUT" | awk -F"|" '$3=="boost_usr_prod" && $4 !~ /gres\/gpu/ && $2 !~ /^(mona_|evalf_|evalb_|t1_|t2_)/ {n[$5]++} END {for (s in n) print n[s], s; if (length(n)==0) print "nessuno"}'
echo "== riga di riferimento letta dal login (job concluso della linea 3, 27/11)"
sacct -X -n -P -j 65366639 -o JobIDRaw,JobName,State,ExitCode; echo "uscita sacct: $?"
echo "== lo stesso job: partizione, QOS, risorse, invio, inizio e fine"
sacct -X -n -P -j 65366639 -o JobIDRaw,Partition,QOS,AllocTRES,Submit,Start,End
echo "== cio' che il job di prova leggera'"
ls -ld /leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/logs | awk '{print $1, $NF}'
ls -l /leonardo_work/IscrB_WearUsFM/venv_wearusfm/bin/activate | awk '{print $1, $NF}'
/leonardo_work/IscrB_WearUsFM/venv_wearusfm/bin/python3 --version
echo "python3 di sistema: $(command -v python3) $(python3 --version 2>&1)"
type module 2>&1 | head -1
command -v timeout sacct scontrol getent mktemp
echo "== nostra coda: job della campagna e job di debug"
squeue -u $USER -h -o "%i|%j|%T|%M|%N" | grep -E "CONTRAST-LONG-|SONDA-" ; echo "(fine coda)"
echo "job nostri in boost_qos_dbg: $(squeue -u $USER -h -q boost_qos_dbg -o "%i" | wc -l)"
date "+%H:%M:%S"
