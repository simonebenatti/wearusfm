# Sola lettura: componenti della priorita' dei nostri job, pesi dello scheduler e priorita' alla partenza dei job
# a un nodo con 4 GPU partiti nelle ultime ore nella partizione (solo conteggi e valori aggregati, nessun nome).
set -u
echo "ora: $(date '+%d/%m/%Y %H:%M:%S %Z')"
echo "== componenti della priorita' (sprio)"
sprio -h -j 513183,667737,667772,667776 -o '%i|%Y|%A|%F|%J|%P|%Q|%T' 2>&1 | cut -c1-200
echo "(colonne: job|priorita'|eta'|fairshare|dimensione|partizione|qos|tres)"
echo "== pesi e parametri"
scontrol show config 2>/dev/null | grep -E '^(PriorityType|PriorityMaxAge|PriorityWeight[A-Za-z]+|PriorityDecayHalfLife|PriorityCalcPeriod|PriorityFlags|SchedulerType|SchedulerParameters)' | tr -s ' ' | cut -c1-260
echo "== job in esecuzione nella partizione a 1 nodo con 4 GPU, per ora di partenza (conteggi e priorita')"
squeue -h -p boost_usr_prod -t R -o '%Q|%S|%D|%l|%b' > /tmp/run_$$.txt 2>/dev/null
echo "in esecuzione in tutto: $(wc -l < /tmp/run_$$.txt)"
awk -F'|' '$3==1 && $5 ~ /gpu:4/' /tmp/run_$$.txt | sort -t'|' -k2,2 > /tmp/run4_$$.txt
echo "a 1 nodo con 4 GPU: $(wc -l < /tmp/run4_$$.txt)"
echo "-- partiti dal 30/12 alle 00:00: ora di partenza|priorita'|limite"
awk -F'|' '$2 >= "2026-12-30T00:00:00" {print $2"|"$1"|"$4}' /tmp/run4_$$.txt | tail -40
echo "-- partiti il 29/12: quanti, priorita' minima e massima"
awk -F'|' '$2 >= "2026-12-29T00:00:00" && $2 < "2026-12-30T00:00:00" {n++; if(min==""||$1<min)min=$1; if($1>max)max=$1} END{print n+0, min, max}' /tmp/run4_$$.txt
rm -f /tmp/run_$$.txt /tmp/run4_$$.txt
echo "== nodi della partizione (allocati/liberi/altri/totale)"
sinfo -h -p boost_usr_prod -o '%F'
echo "fine: $(date '+%d/%m/%Y %H:%M:%S %Z')"
