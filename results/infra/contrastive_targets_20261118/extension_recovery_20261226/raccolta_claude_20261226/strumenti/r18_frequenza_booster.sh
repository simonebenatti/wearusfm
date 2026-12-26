# Sola lettura. Gli stessi conteggi di r16 e r17 sui soli nodi della partizione boost_usr_prod. Nessun nome di nodo o di job in uscita.
echo "# $(date '+%Y-%m-%d %H:%M:%S %Z')"
sinfo -h -N -p boost_usr_prod -o %N | sort -u > /dev/shm/n.$$; echo "nodi in partizione $(wc -l < /dev/shm/n.$$)"
timeout 70 sacctmgr -n -P show event start=2026-10-01T00:00:00 end=2026-12-22T00:00:00 format=nodename,start,end,state,reason | grep '^lrdn' | sed -E 's/\(JobId=[0-9]+ StepId=[^)]*\)//; s/JobId=[0-9]+//' | awk -F'|' -v L=/dev/shm/n.$$ 'BEGIN{while((getline x < L)>0) b[x]=1} ($1 in b)' > /dev/shm/e.$$
echo "eventi $(wc -l < /dev/shm/e.$$)"
echo "## Kill task failed (stato DRAIN) iniziati dal 01/10 al 21/12: eventi, nodi distinti, nodi con almeno due"
awk -F'|' '$2>="2026-10-01" && $4=="DRAIN" && $5 ~ /^Kill task failed/ {n++; c[$1]++} END {for(k in c){d++; if(c[k]>1)m++} print n, d, m}' /dev/shm/e.$$
echo "## di cui lrdn0146"; awk -F'|' '$1=="lrdn0146" && $4=="DRAIN" && $5 ~ /^Kill task failed/' /dev/shm/e.$$ | wc -l
echo "## Kill task failed iniziati il 22/11: nodi"; awk -F'|' '$2 ~ /^2026-11-22/ && $4=="DRAIN" && $5 ~ /^Kill task failed/ {print $1}' /dev/shm/e.$$ | sort -u | wc -l
echo "## riavvii improvvisi fra le 09:30 e le 10:30, nodi per giorno"; for d in 07 08 09 10 14 15 16 17 18 19 20 21; do printf '%s/12 ' $d; awk -F'|' -v d=2026-12-$d '$2>=d"T09:30:00" && $2<d"T10:30:00" && $5 ~ /unexpectedly rebooted/ {print $1}' /dev/shm/e.$$ | sort -u | wc -l; done
echo "## riavvii improvvisi il 16/12: nodi distinti"; awk -F'|' '$2 ~ /^2026-12-16/ && $5 ~ /unexpectedly rebooted/ {print $1}' /dev/shm/e.$$ | sort -u | wc -l
echo "## qualunque evento iniziato fra le 09:55 e le 10:15 del 17/12: nodi e motivi"; awk -F'|' '$2>="2026-12-17T09:55:00" && $2<"2026-12-17T10:15:00" {print substr($2,12,8), $4, substr($5,1,60)}' /dev/shm/e.$$ | sort | uniq -c
rm -f /dev/shm/n.$$ /dev/shm/e.$$; echo "# fine $(date '+%H:%M:%S')"
