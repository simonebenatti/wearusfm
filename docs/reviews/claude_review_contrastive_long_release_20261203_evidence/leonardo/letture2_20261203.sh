date "+%d/%m/%Y %H:%M:%S"; hostname
W=/leonardo_work/IscrB_WearUsFM
SC=/leonardo_scratch/large/userexternal/sbenatti
echo "== accounting e controller di SLURM (dove risponde sacct)"
scontrol show config | grep -iE '^(AccountingStorageHost|AccountingStorageBackupHost|AccountingStoragePort|AccountingStorageType|AccountingStorageExternalHost|SlurmctldHost|ClusterName|SlurmctldParameters|PrologFlags)' | sed -E 's/ +/ /g'
echo "== dove stanno i comandi SLURM sul login"
command -v sacct scontrol sbatch squeue srun
rpm -qf "$(command -v sacct)" "$(command -v scontrol)" 2>&1 | sort -u
echo "== nostri job passati su boost_usr_prod con QOS normal (precedenti)"
sacct -X -n -P -u "$USER" -S 2026-10-20 -o JobIDRaw,JobName,Partition,QOS,Timelimit,Elapsed,AllocTRES,State | grep -E '\|boost_usr_prod\|normal\|' | grep -vE '^[0-9_]+\|(mona_|t1_|t2_|evalf_|evalb_)' | tail -8
echo "-- conteggio per QOS dei nostri job su boost_usr_prod dal 20/10 (senza quelli di un altro progetto)"
sacct -X -n -P -u "$USER" -S 2026-10-20 -o JobName,Partition,QOS | grep -E '\|boost_usr_prod\|' | grep -vE '^(mona_|t1_|t2_|evalf_|evalb_)' | cut -d'|' -f3 | sort | uniq -c
echo "== associazione dell'utente al progetto: QOS ammesse"
sacctmgr -nP show assoc where user="$USER" account=IscrB_WearUsFM format=Account,Partition,QOS,DefaultQOS | cut -c1-400
echo "== limiti della partizione"
scontrol show partition boost_usr_prod | tr ' ' '\n' | grep -E '^(MaxTime|DefaultTime|QoS|AllowQos|MaxNodes|DefMemPerCPU|MaxMemPerCPU|State)=' | tr '\n' ' '; echo
echo "== ambiente del launcher sul login: risoluzione dei moduli python 'release' e 'contrastive_prepare' e comandi di sistema"
module purge >/dev/null 2>&1; module load profile/deeplrn >/dev/null 2>&1; module load cineca-ai/4.3.0 >/dev/null 2>&1; source $W/venv_wearusfm/bin/activate
python3 -c "
import importlib.util as u, sys
for name in ('release', 'contrastive_prepare', 'contrastive_run'):
    try:
        s = u.find_spec(name)
    except Exception as e:
        s = 'ERR %r' % (e,)
    print(name, '->', None if s is None else (getattr(s, 'origin', s), list(getattr(s, 'submodule_search_locations', None) or [])))
"
command -v sacct scontrol git python3
echo "== quota di WORK adesso"
PID=$(lfs project -d "$W" | awk '{print $1}' | head -1); lfs quota -hp "$PID" "$W" | tail -1; lfs quota -p "$PID" "$W" | tail -1
echo "== nostri job in coda adesso (senza quelli di un altro progetto)"
squeue -u "$USER" -h -o '%i|%j|%T|%r|%P|%q|%l|%M' | grep -vE '^[0-9_]+\|(mona_|t1_|t2_|evalf_|evalb_)' | head -15
echo "(fine elenco)"
echo "== checkout di campagna esistenti (nomi) e dimensione dell'ultimo contrastivo"
ls -1 "$W/wearusfm_campaigns" | tail -8
du -sh "$W/wearusfm_campaigns/contrastive-cn-restart545-20261121" 2>/dev/null || true
echo "== rinfresco di SCRATCH: date della posa e delle radici dei dati (primo livello)"
find "$SC/data/processed/emg2pose_pose" -maxdepth 1 -type f -printf '%TY-%Tm-%Td\n' 2>/dev/null | sort | uniq -c | head -5
ls -ld --time-style=long-iso "$SC/data/processed"/* 2>/dev/null | awk '{print $6, $7, $8}' | head -20
date "+%H:%M:%S"
