# Letture in sola lettura per la review delle cinque continuazioni a 49.046 (candidato 79077c9f).
# Nessuna scrittura, nessun touch, nessuna lettura di massa su SCRATCH (solo una ricevuta piccola del 29/12).
set -u
W=/leonardo_work/IscrB_WearUsFM
S=/leonardo_scratch/large/userexternal/$USER
echo "ora: $(date '+%d/%m/%Y %H:%M:%S %Z')"
echo "== 1 accounting dei genitori (formato del documento)"
sacct -n -X -P -j 474339,21714,21716,67014911 -o JobIDRaw,JobName,State,ExitCode
echo "== 1b con tempi"
sacct -n -X -P -j 474339,21714,21716,67014911,110748,474182 -o JobIDRaw,JobName,State,ExitCode,ElapsedRaw,Start,End
echo "== 2 coda dell'utente (senza i job di un altro progetto)"
squeue --me -h -o '%i|%j|%T|%r|%S|%l|%b|%V|%Q' | grep -v -E '\|(mona_|t1_|t2_|evalf_)'
echo "righe in coda: $(squeue --me -h | wc -l)"
echo "== 3 percorsi che devono essere liberi"
for p in $W/wearusfm_campaigns/contrastive-finish-20261229 $S/wearusfm_runs/contrastive-finish-20261229 $W/wearusfm_runs/archive/contrastive-finish-20261229; do if [ -e "$p" ] || [ -L "$p" ]; then echo "ESISTE $p"; else echo "libero $p"; fi; done
echo "== 3b riferimenti di deploy sul repo di Leonardo"
git -C $W/wearusfm for-each-ref --format='%(refname) %(objectname)' refs/heads/deploy/ | grep -E 'finish|recovery|extension'
echo "== 3c log con il nome nuovo gia' presenti"
ls -1 $S/wearusfm_runs/ | grep -c 'CONTRAST-FIN'
echo "== 3d checkout di campagna esistenti (contrastive)"
ls -1d $W/wearusfm_campaigns/contrastive-* 2>/dev/null
echo "== 4 genitori a 5.000 e 19.618: impronte su WORK"
for arm in C0 CN CR; do
  d=$W/wearusfm_runs/archive/contrastive_targets_long_20261203/$arm/5000; echo "-- $arm 5000 ($(ls -1 $d | wc -l) file)"; (cd $d && sha256sum phase_receipt.json)
  d=$W/wearusfm_runs/archive/contrastive_targets_long_20261203/$arm/19618; echo "-- $arm 19618 ($(ls -1 $d | wc -l) file)"; (cd $d && sha256sum phase_receipt.json checkpoint.pt summary.json release.json metrics.jsonl config.json)
done
echo "== 5 recupero a 39.237: impronte su WORK"
d=$W/wearusfm_runs/archive/contrastive-c0-recovery-20261226/C0/39237
(cd $d && sha256sum phase_receipt.json checkpoint.pt checkpoint_predecay.pt first_update.json input_check.json metrics.jsonl summary.json release.json allocation.json)
echo "-- elenco ($(ls -1 $d | wc -l) file)"; ls -1 $d
echo "== 5b ricevuta del recupero: SCRATCH uguale a WORK"
cmp $d/phase_receipt.json $S/wearusfm_runs/contrastive-c0-recovery-20261226/control/C0-39237/phase_receipt.json && echo "uguali"
echo "== 5c contenuti che il controller nuovo confronta"
python3 - <<'PY'
import json
d="/leonardo_work/IscrB_WearUsFM/wearusfm_runs/archive/contrastive-c0-recovery-20261226/C0/39237/"
s=json.load(open(d+"input_check.json"))
print("input_check:", {k:(v if not isinstance(v,(dict,list)) else type(v).__name__+":"+str(len(v))) for k,v in s.items()})
r=json.load(open(d+"phase_receipt.json"))
print("chiavi observations:", sorted(r["observations"].keys()))
print("O-A della fase:", json.dumps(r["observations"]["O-A"], sort_keys=True)[:900])
f=json.load(open(d+"first_update.json"))
print("first_update chiavi:", sorted(f.keys()))
print("first_update O-A:", json.dumps(f["O-A"], sort_keys=True)[:900])
print("first_update O-C:", sorted(f["O-C"].keys()))
print("first_update profiles:", sorted(f["profiles"].keys()))
print("first_update altri campi:", {k:f[k] for k in f if k not in ("O-A","O-C","profiles")})
for arm in ("C0","CN","CR"):
    p=json.load(open("/leonardo_work/IscrB_WearUsFM/wearusfm_runs/archive/contrastive_targets_long_20261203/%s/19618/phase_receipt.json" % arm))
    print(arm, "19618 O-A:", json.dumps(p["observations"]["O-A"], sort_keys=True)[:500], "| job", p["slurm_job_id"], "| file", len(p["files"]))
PY
echo "== 6 quota e saldo"
lfs quota -hp 20147512 /leonardo_work/IscrB_WearUsFM | tail -3
lfs quota -p 20147512 /leonardo_work/IscrB_WearUsFM | tail -2
saldo -b | grep -E 'IscrB_WearUsFM|account'
echo "== 7 parametri dello scheduler"
scontrol show config | grep -E '^(OverTimeLimit|KillWait|PrivateData|DefaultTime) '
echo "== 8 reservation"
scontrol show reservation | grep -E 'ReservationName' | sed -e 's/ Duration.*//' | head -20
echo "== 9 limiti di QoS e associazione"
sacctmgr -n -P show qos normal format=Name,MaxWall,MaxTRESPU,MaxJobsPU,MaxSubmitPU,MaxTRESPA,GrpTRES
sacctmgr -n -P show assoc user=$USER format=Account,Partition,QOS,MaxJobs,MaxSubmit,GrpTRES 2>/dev/null | grep -i wearusfm | head -5
echo "== 10 partizione"
sinfo -h -p boost_usr_prod -o '%P|%a|%l|%D|%T' | head -12
echo "fine: $(date '+%d/%m/%Y %H:%M:%S %Z')"
