# Sola lettura, riscontro dopo gli invii del coordinamento GPT del 30/12: checkout di campagna, parametri dei tre job
# in coda come li vede SLURM, quanti job in attesa hanno priorita' piu' alta (solo conteggi), seconda lettura della quota.
set -u
W=/leonardo_work/IscrB_WearUsFM
S=/leonardo_scratch/large/userexternal/$USER
D=$W/wearusfm_campaigns/contrastive-finish-20261229
echo "ora: $(date '+%d/%m/%Y %H:%M:%S %Z')"
echo "== checkout di campagna"
echo "HEAD: $(git --no-optional-locks -C "$D" rev-parse HEAD)"
echo "righe di git status (attese 0): $(git --no-optional-locks -C "$D" status --porcelain --untracked-files=all | wc -l)"
echo "permessi: $(stat -c '%A' "$D") radice, $(stat -c '%A' "$D/src") src, $(stat -c '%A' "$D/scripts/release/finish_49046.py") finish_49046.py"
echo "occupazione: $(du -sk "$D" | cut -f1) kB, $(du -s --inodes "$D" | cut -f1) file"
echo "vincolo nel checkout: $(sha256sum "$D/results/infra/contrastive_targets_20261118/finish_49046_20261229/release_binding.json" | cut -d' ' -f1)"
echo "ref di deploy: $(git -C "$W/wearusfm" for-each-ref --format='%(objectname)' refs/heads/deploy/contrastive-finish-20261229)"
echo "== checkout 667705 nella contabilita'"
sacct -X -n -P -j 667705 -o JobIDRaw,JobName,State,ExitCode,Elapsed,Start,End,AllocTRES,Partition,QOS | cut -c1-240
echo "== i tre job come li vede SLURM"
for j in 667737 667772 667776; do
  echo "-- $j"
  scontrol show job "$j" | tr ' ' '\n' | grep -E '^(JobName|JobState|Reason|Priority|QOS|Account|Requeue|Restarts|SubmitTime|EligibleTime|StartTime|Deadline|TimeLimit|TimeMin|Partition|NumNodes|NumCPUs|NumTasks|CPUs/Task|ReqTRES|MinMemoryNode|MinMemoryCPU|Features|Dependency|Reservation|Comment|Command|WorkDir|StdOut|StdErr|TresPerNode|ExcNodeList|ReqNodeList)=' | sed -e "s#$USER#<utente>#g" | paste -sd' ' - | fold -w 235
done
echo "== stima di avvio dello scheduler"
squeue --start -h -j 513183,667737,667772,667776 -o '%i|%j|%T|%S|%r' 2>&1 | cut -c1-160
echo "== job in attesa nella partizione boost_usr_prod: solo conteggi"
squeue -h -p boost_usr_prod -t PD -o '%Q|%r' > /tmp/coda_$$.txt 2>/dev/null
echo "in attesa in tutto: $(wc -l < /tmp/coda_$$.txt)"
for p in 145888 139984 139978 139977; do echo "con priorita' maggiore di $p: $(awk -F'|' -v p=$p '$1+0>p' /tmp/coda_$$.txt | wc -l)"; done
echo "in attesa con motivo Priority o Resources: $(grep -c -E '\|(Priority|Resources)$' /tmp/coda_$$.txt)"
rm -f /tmp/coda_$$.txt
echo "== quota di progetto su WORK (kB e file)"
lfs quota -p 20147512 "$W" 2>&1 | tail -1
echo "== cartelle della campagna nuova su SCRATCH e archivio su WORK"
for p in "$S/wearusfm_runs/contrastive-finish-20261229" "$W/wearusfm_runs/archive/contrastive-finish-20261229"; do
  [ -e "$p" ] && echo "ESISTE ${p##*/IscrB_WearUsFM/}" || echo "assente ${p##*/}"
done
echo "fine: $(date '+%d/%m/%Y %H:%M:%S %Z')"
