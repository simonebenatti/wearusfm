#!/bin/bash
# Letture del 26/12 dalle 20:00 alle 20:03, in sola lettura: controllo di torchrun, soglia di Slurm, eventi del nodo. Da eseguire sul login.
E=/leonardo/prod/opt/libraries/cineca-ai/4.3.0/none/cineca-ai-env/lib/python3.11/site-packages/torch/distributed
grep -n -A6 "monitor_interval" "$E/run.py" | head -24
grep -n -E "time.sleep\(monitor_interval\)|monitor_interval = " "$E/elastic/agent/server/api.py"
scontrol show config | grep -i -E "^(SlurmdTimeout|HealthCheckInterval|HealthCheckNodeState) "
sacctmgr -n -P show event where node=lrdn0146 start=2026-10-01 end=2026-12-26T23:59:59 format=nodename,start,end,state,reason | sed -E 's/JobId=[0-9]+/JobId=<tolto>/'
for g in "2026-12-11T20:00:00 2026-12-11T21:10:00" "2026-12-17T09:30:00 2026-12-17T10:30:00" "2026-12-22T00:00:00 2026-12-22T23:59:59" "2026-12-23T00:00:00 2026-12-23T23:59:59"; do
  set -- $g; echo "## $1 $2: nodi distinti per motivo"
  sacctmgr -n -P show event start="$1" end="$2" format=nodename,start,state,reason |
    awk -F'|' -v a="$1" -v b="$2" '$1!="" && $2>=a && $2<=b {k=$4; sub(/\(.*/,"",k); k=substr(k,1,60); if(!((k,$1) in v)){v[k,$1]=1; n[k]++}} END {for(k in n) print n[k], k}' | sort -rn | head -8
done
