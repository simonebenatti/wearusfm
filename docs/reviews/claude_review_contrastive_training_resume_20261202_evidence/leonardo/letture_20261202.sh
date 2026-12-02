date "+%d/%m/%Y %H:%M:%S"; hostname
W=/leonardo_work/IscrB_WearUsFM
B=$W/wearusfm_runs/results/contrastive_targets_20261118
SC=/leonardo_scratch/large/userexternal/sbenatti
echo "== accounting dei tre benchmark da 576 passi"
sacct -X -n -P -j 65017240,65017310,65020151 -o JobIDRaw,JobName,State,ExitCode,ElapsedRaw,AllocCPUS,TimelimitRaw,AllocTRES,NodeList,Start,End
echo "== checkpoint dei tre bracci (continuo a 576 e fork a 544)"
for a in C0 CN CR; do ls -l "$B/benchmark/$a/checkpoint.pt" "$B/benchmark/$a/checkpoint_step0000544.pt" 2>&1 | awk '{print $5, $6, $7, $8, $9}'; done
echo "== cartelle delle riprese storiche"; ls "$B/reloads" 2>&1 | tr '\n' ' '; echo
echo "== quota di WORK"
PID=$(lfs project -d "$W" | awk '{print $1}' | head -1); lfs quota -hp "$PID" "$W" | tail -1
echo "== SCRATCH: cartelle delle uscite e quota dell'utente"
ls -ld "$SC/wearusfm_runs/results" "$SC/wearusfm_runs/logs" 2>&1 | awk '{print $1, $6, $7, $8, $9}'
lfs quota -hu "$USER" /leonardo_scratch/large 2>&1 | tail -2
echo "== saldo del progetto"
saldo -b 2>&1 | grep -E "IscrB_WearUsFM"
echo "== job dell'utente (senza quelli di un altro progetto)"
squeue -u "$USER" -h -o '%i|%j|%T|%r|%P|%q|%l|%M' | grep -vE '^[0-9_]+\|(mona_|t1_|t2_|evalf_|evalb_)' | head -12
echo "== limiti della partizione di produzione e della qos normal"
scontrol show partition boost_usr_prod | grep -oE "MaxTime=[^ ]+|DefaultTime=[^ ]+|State=[^ ]+" | tr '\n' ' '; echo
sacctmgr -nP show qos normal format=Name,MaxWall,MaxSubmitPU,MaxJobsPU,MaxTRESPU | head -2
echo "== prenotazioni (nome, inizio, fine; nodi, partizione, flag)"
scontrol show reservation | grep -E "^ReservationName|Flags=" | sed -E "s/ Nodes=[^ ]*//; s/ Features=[^ ]*//" | awk '{print $1, $2, $3, $4}'
echo "== torch del cluster"
module load profile/deeplrn >/dev/null 2>&1; module load cineca-ai/4.3.0 >/dev/null 2>&1; source $W/venv_wearusfm/bin/activate; python3 -c "import torch, sys; print('python', sys.version.split()[0], '| torch', torch.__version__)"
echo "== dati su SCRATCH: data di modifica di alcuni file della posa"
ls -l --time-style=long-iso "$SC/data/processed/emg2pose_pose/pose_stats.json" 2>&1 | awk '{print $5, $6, $7, $8}'
find "$SC/data/processed/emg2pose_pose" -maxdepth 1 -type f -printf '%TY-%Tm-%Td\n' 2>/dev/null | sort | uniq -c | head -5
