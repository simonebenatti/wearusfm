#!/bin/bash
# Terza lettura di SOLA LETTURA su Leonardo per il giro di rinfresco di $SCRATCH: solo operazioni leggere (conteggi senza stat, link,
# date della sola cartella fuori perimetro). Le due versioni precedenti (lfs find a otto passate; find -printf sull'intero perimetro)
# erano troppo lente e sono state fermate: lezione gia' scritta il 12/11. Non scrive nulla sul cluster.
# Uso dal Mac:  ssh -o BatchMode=yes leonardo bash -s < letture_leonardo_3.sh > uscita.txt
set -u
S=/leonardo_scratch/large/userexternal/sbenatti
W=/leonardo_work/IscrB_WearUsFM
NOW=$(date +%s)
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"

echo "## conteggi per bersaglio (find -type f / -type d / -type l, senza stat)"
tot=0
for t in data/raw data/processed data/external_benchmarks wearusfm_runs external; do
  n=$(find "$S/$t" -type f 2>/dev/null | wc -l); d=$(find "$S/$t" -type d 2>/dev/null | wc -l); l=$(find "$S/$t" -type l 2>/dev/null | wc -l)
  v=$(find "$S/$t" -mindepth 1 -maxdepth 1 2>/dev/null | wc -l)
  echo "$t|file=$n|cartelle=$d|link=$l|voci_al_primo_livello=$v"
  tot=$((tot + n))
done
echo "totale file nei cinque bersagli: $tot"

echo "## link sotto i cinque bersagli, con destinazione"
for t in data/raw data/processed data/external_benchmarks wearusfm_runs external; do
  find "$S/$t" -type l -printf '%p -> %l\n' 2>/dev/null | head -n 60
done
echo "fine elenco dei link"

echo "## data/external_benchmarks (fuori dal perimetro storico): primo livello e distribuzione delle date di modifica"
ls -la --time-style=long-iso "$S/data/external_benchmarks" 2>&1 | head -n 12
find "$S/data/external_benchmarks" -type f -printf '%T@ %A@ %C@\n' 2>/dev/null | awk -v now="$NOW" '
  { n++; am = int((now - $1) / 86400); aa = int((now - $2) / 86400); ac = int((now - $3) / 86400);
    if (am >= 40) m40++; if (am >= 22) m22++; if (aa >= 40) a40++; if (ac >= 40) c40++;
    if (minm == "" || $1 < minm) minm = $1; if (maxm == "" || $1 > maxm) maxm = $1;
    if (mina == "" || $2 < mina) mina = $2; if (minc == "" || $3 < minc) minc = $3; if (maxc == "" || $3 > maxc) maxc = $3 }
  END { printf "file=%d|mtime>=22g=%d|mtime>=40g=%d|atime>=40g=%d|ctime>=40g=%d|mtime da %s a %s|atime_min=%s|ctime da %s a %s\n", n, m22, m40, a40, c40,
        strftime("%Y-%m-%d", minm), strftime("%Y-%m-%d", maxm), strftime("%Y-%m-%d", mina), strftime("%Y-%m-%d", minc), strftime("%Y-%m-%d", maxc) }'

echo "## prova sul purge: file sciolti al primo livello di \$SCRATCH, fuori dal perimetro (mtime | atime | ctime | byte)"
find "$S" -maxdepth 1 -type f -printf '%TY-%Tm-%Td | %AY-%Am-%Ad | %CY-%Cm-%Cd | %s\n' 2>/dev/null

echo "## consuntivo dei due giri precedenti (sacct)"
sacct -j 64280872,60643323 -P --format=JobID,JobName%30,State,ExitCode,Elapsed,TotalCPU,AllocCPUS,ReqMem,MaxRSS,Start,End,AllocTRES%60

echo "## log del giro del 12/11 (job 64280872)"
ls -la --time-style=long-iso "$W/wearusfm_runs/logs/refresh_scratch_64280872.out" 2>&1
cat "$W/wearusfm_runs/logs/refresh_scratch_64280872.out" 2>&1

echo "## cartelle dei log e dei risultati su \$SCRATCH"
ls -ld --time-style=long-iso "$S/wearusfm_runs/logs" "$S/wearusfm_runs/results" 2>&1

echo "## coda dell'utente (senza i nomi fuori perimetro mona_, t1_, t2_, evalf_, evalb_): id|nome|stato|trascorso|limite|inizio previsto|partizione|motivo"
Q=$(squeue -u "$USER" -h -o "%i|%j|%T|%M|%l|%S|%P|%r")
echo "$Q" | grep -v -E '^[^|]*\|(mona_|t1_|t2_|evalf_|evalb_)'
echo "job fuori perimetro esclusi dall'elenco: $(echo "$Q" | grep -c -E '^[^|]*\|(mona_|t1_|t2_|evalf_|evalb_)')"

echo "## partizione seriale: stato e carico (job di tutti gli utenti: in esecuzione, in attesa)"
sinfo -p lrd_all_serial -h -o "%P|%a|%l|%D|%t"
echo "in esecuzione: $(squeue -p lrd_all_serial -h -t RUNNING -o '%T' | wc -l) | in attesa: $(squeue -p lrd_all_serial -h -t PENDING -o '%T' | wc -l)"

echo "## prenotazioni (solo nome, inizio, fine, numero di nodi, partizione)"
scontrol show reservation 2>/dev/null | grep -o -E "ReservationName=[^ ]+|StartTime=[^ ]+|EndTime=[^ ]+|NodeCnt=[^ ]+|PartitionName=[^ ]+" | paste -sd' ' | sed 's/ ReservationName=/\nReservationName=/g'
echo
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
