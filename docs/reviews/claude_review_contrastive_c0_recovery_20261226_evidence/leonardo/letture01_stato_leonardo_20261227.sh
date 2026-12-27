#!/bin/bash
# Review del recupero C0 (GPT fc113746), letture su Leonardo in SOLA LETTURA.
# Nessun job, nessuna scrittura, nessuna lettura di massa su SCRATCH: solo contabilita',
# coda, quota, e file dell'archivio su WORK. Uso dal Mac:
#   ssh -o BatchMode=yes -o ProxyCommand=none -o ConnectTimeout=20 leonardo 'bash -s' < questo_file
set -u
W=/leonardo_work/IscrB_WearUsFM
S=/leonardo_scratch/large/userexternal/$USER
pulisci() { sed -e "s/$USER/<utente>/g"; }
echo "ora del cluster: $(date '+%d/%m/%Y %H:%M:%S %Z')"

echo "== 1 coda dell'utente (senza i job di altri progetti)"
squeue -u "$USER" -h -o "%i|%j|%T|%r|%S|%l|%M|%V|%P|%b" | grep -v -E "\|(mona_|t1_|t2_|evalf_)" | pulisci

echo "== 2 contabilita': i tre comandi che il codice del recupero esegue"
echo "-- check_failed_attempt (deve essere una sola riga, uguale a incident.json)"
sacct -X -n -P -j 110748 -o JobIDRaw,JobName,State,ExitCode,ElapsedRaw
echo "-- check_accounting dei genitori (una riga ciascuno, COMPLETED 0:0)"
sacct -X -n -P -j 66101775 -o JobIDRaw,JobName,State,ExitCode
sacct -X -n -P -j 67014911 -o JobIDRaw,JobName,State,ExitCode
echo "-- dettaglio"
sacct -X -n -P -j 110551,110748,66101775,67014911 -o JobIDRaw,JobName,State,ExitCode,Submit,Start,End,Elapsed,Timelimit,NodeList

echo "== 3 destinazioni e riferimenti che non devono esistere"
for p in "$W/wearusfm_campaigns/contrastive-c0-recovery-20261226" "$S/wearusfm_runs/contrastive-c0-recovery-20261226" "$W/wearusfm_runs/archive/contrastive-c0-recovery-20261226"; do
  if [ -e "$p" ] || [ -L "$p" ]; then echo "ESISTE: $p"; else echo "non esiste: $p"; fi
done | pulisci
echo "ref di deploy con questo nome: $(git -C "$W/wearusfm" for-each-ref 'refs/heads/deploy/contrastive-c0-recovery*' | wc -l)"
echo "worktree con questo nome: $(git -C "$W/wearusfm" worktree list | grep -c 'contrastive-c0-recovery')"
echo "candidato fc113746 gia' presente nel repo di Leonardo: $(git -C "$W/wearusfm" cat-file -e fc113746285f7b144efbf3c8622aa859063733c7^{commit} 2>/dev/null && echo si || echo no)"

echo "== 4 archivio del genitore C0 a 19.618 su WORK"
A="$W/wearusfm_runs/archive/contrastive_targets_long_20261203/C0/19618"
ls -l --time-style=long-iso "$A" | awk 'NR>1 {print $5, $6, $7, $8}'
( cd "$A" && sha256sum phase_receipt.json checkpoint.pt summary.json release.json config.json metrics.jsonl )
echo "-- ricevuta: campi principali"
python3 - "$A/phase_receipt.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print({k: r.get(k) for k in ("cell", "arm", "endpoint", "status", "slurm_job_id", "errors")})
print("binding:", r.get("binding"))
print("observations.status:", (r.get("observations") or {}).get("status"))
print("file nella ricevuta:", len(r.get("files", {})))
for k in ("checkpoint.pt", "summary.json", "metrics.jsonl", "config.json", "release.json"):
    print("  ", k, r["files"].get(k))
print("archive_copy_verify_s:", r.get("archive_copy_verify_s"))
PY

echo "== 5 archivio del tentativo fallito (C0 39.237 del 16/12) su WORK"
F="$W/wearusfm_runs/archive/contrastive-extension-20261216/C0/39237"
ls -l --time-style=long-iso "$F" | awk 'NR>1 {print $5, $6, $7, $8}'
( cd "$F" && sha256sum phase_receipt.json input_check.json allocation.json release.json )
echo "-- input_check.json"; cat "$F/input_check.json"; echo
echo "-- ricevuta"
python3 - "$F/phase_receipt.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print({k: r.get(k) for k in ("cell", "arm", "endpoint", "status", "slurm_job_id")})
print("binding.deployment_commit:", (r.get("binding") or {}).get("deployment_commit"))
print("errors:", json.dumps(r.get("errors"))[:900])
print("file nella ricevuta:", len(r.get("files", {})))
for k, v in sorted(r.get("files", {}).items()):
    print("  ", k, v)
print("archive_copy_verify_s:", r.get("archive_copy_verify_s"), "walltime_notice:", r.get("slurm_walltime_notice"))
PY
echo "-- le altre celle della campagna del 16/12 (cartelle presenti)"
ls "$W/wearusfm_runs/archive/contrastive-extension-20261216" 2>/dev/null
ls "$W/wearusfm_runs/archive/contrastive-extension-20261216/C0" 2>/dev/null

echo "== 6 quota di WORK, saldo"
lfs quota -hp 20147512 "$W" 2>&1 | tail -3
saldo -b 2>&1 | grep -E "IscrB_WearUsFM|account|start|budget" | head -6 | pulisci

echo "== 7 prenotazioni e manutenzioni"
scontrol show reservation 2>&1 | grep -E "ReservationName|StartTime|Flags" | sed -E 's/Users=[^ ]*//; s/Accounts=[^ ]*//' | head -12

echo "== 8 job DELTA in corsa"
scontrol show job 421898 2>&1 | tr ' ' '\n' | grep -E "^(JobState|RunTime|TimeLimit|SubmitTime|StartTime|EndTime|Deadline|NodeList|NumCPUs|JobName)=" | pulisci

echo "== 9 pressione sulla partizione GPU (solo conteggi)"
echo "in attesa: $(squeue -p boost_usr_prod -h -t PD -o '%i' | wc -l)   in corsa: $(squeue -p boost_usr_prod -h -t R -o '%i' | wc -l)"
sinfo -p boost_usr_prod -h -o "%D|%T" | sort -t'|' -k2 | tr '\n' ' '; echo
echo "nodo del tentativo fallito: $(sinfo -n lrdn0146 -h -o '%n|%T' | head -1)"

echo "== 10 attese in coda dei nostri job a 4 GPU dal 01/12 (inviato, partito, limite)"
sacct -X -n -P -S 2026-12-01 -u "$USER" -r boost_usr_prod -o JobIDRaw,JobName,Submit,Start,Elapsed,Timelimit,State,ReqTRES \
  | grep "gres/gpu=4" | grep -v -E "\|(mona_|t1_|t2_|evalf_)" | cut -d'|' -f1-7
echo "fine: $(date '+%H:%M:%S')"
