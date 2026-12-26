# Sola lettura. Eventi dei nodi booster il 16 e 17/12 per ora e motivo (solo conteggi), e variabili del modulo nccl caricato da cineca-ai.
echo "# $(date '+%Y-%m-%d %H:%M:%S %Z')"
source /etc/profile >/dev/null 2>&1; module load profile/deeplrn >/dev/null 2>&1; module show cineca-ai/4.3.0 > /dev/null 2>&1; module load cineca-ai/4.3.0 >/dev/null 2>&1
echo "## variabili NCCL_* e TORCH_* dopo il caricamento del modulo"; env | grep -E '^(NCCL|TORCH)' | cut -c1-140; echo "fine elenco"
E=$(timeout 60 sacctmgr -n -P show event start=2026-12-16T00:00:00 end=2026-12-18T00:00:00 format=nodename,start,end,state,reason | grep '^lrdn' | sed -E 's/\(JobId=[0-9]+ StepId=[^)]*\)//; s/JobId=[0-9]+//')
echo "## 17/12, 00:00-12:00: nodi distinti per ora e motivo"
echo "$E" | awk -F'|' '$2>="2026-12-17T00:00:00" && $2<"2026-12-17T12:00:00" {k=substr($2,12,2)"h "substr($5,1,48); if(!((k,$1) in v)){v[k,$1]=1; n[k]++}} END {for(k in n) print k": "n[k]}' | sort
echo "## 17/12, 09:30-10:30: ora di ogni evento, senza nomi dei nodi"
echo "$E" | awk -F'|' '$2>="2026-12-17T09:30:00" && $2<"2026-12-17T10:30:00" {print substr($2,12,8), $4, substr($5,1,60)}' | sort | uniq -c
echo "## 16/12: riavvii improvvisi per ora (nodi distinti)"
echo "$E" | awk -F'|' '$2>="2026-12-16T00:00:00" && $2<"2026-12-17T00:00:00" && $5 ~ /unexpectedly rebooted/ {k=substr($2,12,2); if(!((k,$1) in v)){v[k,$1]=1; n[k]++}} END {for(k in n) print k"h", n[k]}' | sort
echo "## 17/12: riavvii improvvisi per ora (nodi distinti)"
echo "$E" | awk -F'|' '$2>="2026-12-17T00:00:00" && $5 ~ /unexpectedly rebooted/ {k=substr($2,12,2); if(!((k,$1) in v)){v[k,$1]=1; n[k]++}} END {for(k in n) print k"h", n[k]}' | sort
echo "# fine $(date '+%H:%M:%S')"
