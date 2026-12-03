date "+%d/%m/%Y %H:%M:%S"
echo "== forma dei campi letti dal controller in 'scontrol show job -o' per job IN ESECUZIONE a un nodo e 32 CPU su boost_usr_prod (solo i campi di risorsa; nessun identificativo)"
for J in $(squeue -h -p boost_usr_prod -t RUNNING -o '%i|%D|%C' | awk -F'|' '$2==1 && $3==32 {print $1}' | head -3); do
  scontrol show job -o "$J" | tr ' ' '\n' | grep -E '^(NumNodes|NumCPUs|NumTasks|CPUs/Task|QOS|TimeLimit|Partition|ReqTRES|AllocTRES|TRES|TresPerNode|MinMemoryNode|MinMemoryCPU)=' | tr '\n' ' '; echo
done
echo "== quante coppie chiave=valore ripetono una chiave usata dal controller (deve essere 1 ciascuna)"
J=$(squeue -h -p boost_usr_prod -t RUNNING -o '%i|%D|%C' | awk -F'|' '$2==1 && $3==32 {print $1}' | head -1)
[ -n "$J" ] && scontrol show job -o "$J" | tr ' ' '\n' | grep -E '=' | cut -d= -f1 | grep -E '^(JobId|JobName|NumNodes|NumCPUs|Partition|QOS|TimeLimit|AllocTRES)$' | sort | uniq -c | tr '\n' ' '; echo
date "+%H:%M:%S"
