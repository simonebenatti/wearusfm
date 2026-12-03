date "+%d/%m/%Y %H:%M:%S"; hostname
echo "== variabili d'ambiente in una shell ssh non interattiva"
echo "WORK=${WORK:-<non definita>} | SCRATCH=${SCRATCH:-<non definita>} | CINECA_SCRATCH=${CINECA_SCRATCH:-<non definita>} | FAST=${FAST:-<non definita>}"
W=/leonardo_work/IscrB_WearUsFM
SC=/leonardo_scratch/large/userexternal/sbenatti
echo "== percorsi reali (link simbolici?)"
readlink -f "$W"; readlink -f "$SC"; readlink -f "$W/wearusfm_campaigns"
echo "== cartelle della campagna: devono essere ASSENTI"
for p in "$W/wearusfm_campaigns/contrastive-long-20261203" "$SC/wearusfm_runs/contrastive_targets_long_20261203" "$W/wearusfm_runs/archive/contrastive_targets_long_20261203"; do if [ -e "$p" ]; then echo "ESISTE $p"; else echo "assente $p"; fi; done
echo "== cartelle che devono ESISTERE (uscite SLURM su SCRATCH, archivio su WORK)"
ls -ld "$SC/wearusfm_runs" "$W/wearusfm_runs/archive" "$W/wearusfm_campaigns" 2>&1 | awk '{print $1, $3, $6, $7, $8, $9}'
echo "== ingressi congelati delle sei celle"
for p in "$W/wearusfm_runs/results/contrastive_targets_20261118/audit.json" "$W/wearusfm_runs/results/passo6/derived_v1_1/manifest_v1_1_nested_1.json.gz" "$W/wearusfm_runs/results/passo6/loader_59623700/session_scales.json" "$W/wearusfm_runs/results/passo6/window_seconds_59425316.json" "$SC/data/processed/emg2pose_pose/pose_stats.json"; do ls -l --time-style=long-iso "$p" 2>&1 | awk '{print $5, $6, $7, $8}'; done
ls -ld "$W/data/processed" "$SC/data/processed" 2>&1 | awk '{print $1, $9}'
echo "== sha256 dei quattro ingressi piccoli"
sha256sum "$W/wearusfm_runs/results/passo6/derived_v1_1/manifest_v1_1_nested_1.json.gz" "$W/wearusfm_runs/results/passo6/loader_59623700/session_scales.json" "$W/wearusfm_runs/results/passo6/window_seconds_59425316.json" "$SC/data/processed/emg2pose_pose/pose_stats.json" 2>&1 | awk '{print $1, $2}'
echo "== versione di SLURM"
scontrol --version
echo "== nomi dei campi di 'scontrol show job -o' su un job in esecuzione nella partizione di produzione (solo nomi, nessun valore)"
J=$(squeue -h -p boost_usr_prod -t RUNNING -o '%i' | head -1)
if [ -n "$J" ]; then scontrol show job -o "$J" | tr ' ' '\n' | cut -d= -f1 | tr '\n' ' '; echo; fi
echo "== forma di AllocTRES e della memoria per un job a 4 GPU (solo la forma, dal nostro storico)"
sacct -X -n -P -j 65017240,65366639 -o JobIDRaw,JobName,AllocTRES,ReqTRES,ReqMem,QOS,Partition,Timelimit,AllocCPUS,NNodes
echo "== forma di 'scontrol show job -o' per un NOSTRO job, se in coda o in esecuzione (campi che il controller confronta)"
MJ=$(squeue -u "$USER" -h -o '%i|%j' | grep -vE '\|(mona_|t1_|t2_|evalf_|evalb_)' | head -1 | cut -d'|' -f1)
if [ -n "$MJ" ]; then scontrol show job -o "$MJ" | tr ' ' '\n' | grep -E '^(JobId|JobName|NumNodes|NumCPUs|Partition|QOS|TimeLimit|AllocTRES|ReqTRES|TRES)=' ; else echo "nessun nostro job in coda"; fi
echo "== durata dei checkout di campagna passati"
sacct -X -n -P -u "$USER" -S 2026-10-09 -o JobIDRaw,JobName,Partition,Elapsed,Timelimit,State,ReqCPUS,Start | grep -iE 'checkout' | tail -25
echo "== quota di WORK (progetto)"
PID=$(lfs project -d "$W" | awk '{print $1}' | head -1); lfs quota -hp "$PID" "$W" | tail -1
echo "== saldo del progetto"
saldo -b 2>&1 | grep -E "IscrB_WearUsFM"
echo "== nostri job in coda (senza quelli di un altro progetto)"
squeue -u "$USER" -h -o '%i|%j|%T|%r|%P|%q|%l|%M' | grep -vE '^[0-9_]+\|(mona_|t1_|t2_|evalf_|evalb_)' | head -15
echo "== limiti della qos normal"
sacctmgr -nP show qos normal format=Name,MaxWall,MaxSubmitPU,MaxJobsPU,MaxTRESPU | head -2
echo "== prenotazioni"
scontrol show reservation | grep -E "^ReservationName|Flags=" | sed -E "s/ Nodes=[^ ]*//; s/ Features=[^ ]*//" | awk '{print $1, $2, $3, $4}'
echo "== python e torch del cluster: API del riduttore DDP (senza importare torch)"
cat "$W/venv_wearusfm/pyvenv.cfg" 2>&1 | head -6
module load profile/deeplrn >/dev/null 2>&1; module load cineca-ai/4.3.0 >/dev/null 2>&1; source $W/venv_wearusfm/bin/activate
TP=$(python3 -c "import importlib.util as u; print(u.find_spec('torch').submodule_search_locations[0])")
echo "torch in: $TP"; cat "$TP/version.py" 2>/dev/null | grep -E "^__version__|^git_version" 
python3 --version
echo "-- stub di GradBucket"
grep -n "class GradBucket" -A 9 "$TP/_C/_distributed_c10d.pyi" 2>&1 | head -14
echo "-- uso di _get_zeros_like_grad_buckets e firma di all_gather_object"
grep -n "_get_zeros_like_grad_buckets\|self.reducer = \|find_unused_parameters=\|def _get_ddp_logging_data" "$TP/nn/parallel/distributed.py" | head -8
grep -n "^def all_gather_object" "$TP/distributed/distributed_c10d.py"
strings "$TP/lib/libtorch_python.so" 2>/dev/null | grep -c "_get_zeros_like_grad_buckets"
echo "== sacct e scontrol dentro un job: tracce nei log storici"
grep -lE "sacct|scontrol show job" "$W"/wearusfm/scripts/slurm/*.sbatch 2>/dev/null | head -5
echo "== rinfresco di SCRATCH: date di modifica dei file della posa"
find "$SC/data/processed/emg2pose_pose" -maxdepth 1 -type f -printf '%TY-%Tm-%Td\n' 2>/dev/null | sort | uniq -c | head -5
echo "== dimensione dei checkpoint dei benchmark (per lo spazio d'archivio su WORK)"
ls -l "$W/wearusfm_runs/results/contrastive_targets_20261118/benchmark/CN/checkpoint.pt" 2>&1 | awk '{print $5}'
echo "== ref di deploy e hook del canonico"
git -C "$W/wearusfm" for-each-ref --format='%(refname)' 'refs/heads/deploy/*' 'refs/tags/deploy/*' | tail -5
ls "$W/wearusfm/.git/hooks" | grep -v sample | head
git -C "$W/wearusfm" config --get receive.denyCurrentBranch; git -C "$W/wearusfm" cat-file -t d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545 2>&1 | head -1
date "+%H:%M:%S"
