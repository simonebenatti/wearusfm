# Sola lettura. Impronte dei tre file piccoli rimasti da confrontare, variabili del modulo, corpo di isCompleted, frequenza dei guasti.
echo "# $(date '+%Y-%m-%d %H:%M:%S %Z')"
R=/leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/contrastive-extension-20261216/runs/C0-39237
echo "## impronte su SCRATCH"; for f in fixed_eval_set.json pose_panel_set.json pose_provenance.json pose_panel.jsonl; do (cd $R && sha256sum $f); done
echo "## tempi di Slurm"; scontrol show config | grep -E '^(OverTimeLimit|KillWait|UnkillableStepTimeout|SlurmdTimeout) '
echo "## variabili del modulo cineca-ai/4.3.0 (NCCL, TORCH, CUDA)"
source /etc/profile >/dev/null 2>&1; module load profile/deeplrn >/dev/null 2>&1; module show cineca-ai/4.3.0 > /dev/shm/m.$$ 2>&1; echo "righe $(wc -l < /dev/shm/m.$$)"; grep -i -E 'nccl|torch_|cuda_launch' /dev/shm/m.$$ | cut -c1-160; echo "fine elenco"; rm -f /dev/shm/m.$$
F=/leonardo/prod/build/libraries/cineca-ai/4.3.0/none/BA_WORK/cineca-ai-4.3.0/work-dir/000002/000000_cineca-ai/work/sources/pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp
echo "## $(sha256sum $F | cut -c1-64)"
for n in 'bool ProcessGroupNCCL::WorkNCCL::isCompleted()' 'bool ProcessGroupNCCL::WorkNCCL::finishedGPUExecutionInternal()'; do L=$(grep -n -F "$n" $F | head -1 | cut -d: -f1); sed -n "${L},$((L+14))p" $F | awk -v s=$L '{print s+NR-1": "$0}'; done
E=$(timeout 70 sacctmgr -n -P show event start=2026-10-01T00:00:00 end=2026-12-26T00:00:00 format=nodename,start,end,state,reason | grep '^lrdn' | sed -E 's/\(JobId=[0-9]+ StepId=[^)]*\)//; s/JobId=[0-9]+//')
echo "## eventi letti dal 01/10: $(echo "$E" | wc -l)"
echo "## Kill task failed dal 01/10 al 21/12: eventi e nodi distinti"; K=$(echo "$E" | awk -F'|' '$2<"2026-12-22" && $4=="DRAIN" && $5 ~ /^Kill task failed/'); echo "$K" | wc -l; echo "$K" | cut -d'|' -f1 | sort -u | wc -l
echo "## nodi per numero di Kill task failed (volte, nodi)"; echo "$K" | cut -d'|' -f1 | sort | uniq -c | awk '{print $1}' | sort -n | uniq -c | awk '{print $2, $1}'
echo "## Kill task failed iniziati il 22/11"; echo "$K" | awk -F'|' '$2 ~ /^2026-11-22/' | cut -d'|' -f1 | sort -u | wc -l
echo "## riavvii improvvisi iniziati fra le 09:30 e le 10:30, per giorno"; for d in 07 08 09 10 14 15 16 17 18 19 20 21; do printf '%s/12 %s\n' $d "$(echo "$E" | awk -F'|' -v d=2026-12-$d '$2>=d"T09:30:00" && $2<d"T10:30:00" && $5 ~ /unexpectedly rebooted/' | cut -d'|' -f1 | sort -u | wc -l)"; done
echo "# fine $(date '+%H:%M:%S')"
