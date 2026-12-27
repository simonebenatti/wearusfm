#!/bin/bash
# Riscontro dopo l'invio del recupero C0 (chat di lancio, 27/12 sera), letture su Leonardo in SOLA LETTURA.
# Nessun job creato, nessuna scrittura, nessuna lettura di file di dati su SCRATCH.
W=/leonardo_work/IscrB_WearUsFM
S=/leonardo_scratch/large/userexternal/$USER
C="$W/wearusfm_campaigns/contrastive-c0-recovery-20261226"
D=a18fe524e3d2d3c41497c6055db9ae61dbd884b5
pulisci() { sed -e "s/$USER/<utente>/g"; }
echo "ora del cluster: $(date '+%d/%m/%Y %H:%M:%S %Z')"
echo "== 1 coda dell'utente (senza i job di altri progetti)"
squeue -u "$USER" -h -o "%i|%j|%T|%r|%S|%l|%M|%V|%P|%b" | grep -v -E "\|(mona_|t1_|t2_|evalf_)" | pulisci
echo "== 2 contabilita' dei due job del recupero"
sacct -j 474182,474339 -X -n -P -o JobIDRaw,JobName%60,State,ExitCode,Submit,Start,End,Elapsed,Timelimit,Partition,QOS,ReqTRES%80,Comment%60 | pulisci
echo "righe con nome CONTRAST-REC dal 26/12: $(sacct -u "$USER" -S 2026-12-26 -X -n -P -o JobIDRaw,JobName%60 | grep -c 'CONTRAST-REC')"
echo "== 3 job GPU in coda: scadenza, stima, motivo, risorse"
scontrol show job 474339 2>&1 | grep -E "JobId=|JobState=|Deadline=|SubmitTime=|StartTime=|TimeLimit=|Requeue=|Partition=|QOS=|ReqTRES=|TresPerNode=|Comment=|Reason=" | sed -E 's/UserId=[^ ]*//; s/GroupId=[^ ]*//' | pulisci | cut -c1-260
echo "== 4 checkout di campagna"
if [ -d "$C" ]; then
  echo "esiste: si"
  echo "HEAD: $(git -C "$C" rev-parse HEAD)"
  echo "HEAD uguale al commit di deploy: $([ "$(git -C "$C" rev-parse HEAD)" = "$D" ] && echo si || echo no)"
  echo "HEAD staccata: $(git -C "$C" symbolic-ref -q HEAD >/dev/null 2>&1 && echo no || echo si)"
  echo "righe di git status: $(git -C "$C" status --porcelain | wc -l)"
  echo "genitore di HEAD: $(git -C "$C" rev-parse HEAD^)"
  echo "file cambiati rispetto al genitore: $(git -C "$C" diff --name-status HEAD^ HEAD | tr '\n' ' ')"
  echo "DEADLINE nel codice: $(grep -n 'DEADLINE = ' "$C/scripts/release/c0_recovery.py")"
  echo "campi del binding:"; grep -E '"(reviewed_commit|review_commit)"' "$C/results/infra/contrastive_targets_20261118/c0_recovery_20261226/release_binding.json"
else
  echo "esiste: no"
fi | pulisci
echo "== 5 riferimenti nel repo di Leonardo"
git -C "$W/wearusfm" for-each-ref | grep -E "a18fe524|c0-recovery|contrastive-c0" | pulisci
echo "commit di deploy presente: $(git -C "$W/wearusfm" cat-file -e "$D^{commit}" 2>/dev/null && echo si || echo no)"
echo "HEAD del repo canonico di Leonardo: $(git -C "$W/wearusfm" rev-parse HEAD) | righe di git status: $(git -C "$W/wearusfm" status --porcelain | wc -l)"
echo "== 6 cartelle del recupero (solo elenco)"
for p in "$S/wearusfm_runs/contrastive-c0-recovery-20261226" "$W/wearusfm_runs/archive/contrastive-c0-recovery-20261226"; do
  if [ -e "$p" ]; then echo "ESISTE: $p"; find "$p" -maxdepth 3 | head -30; else echo "non esiste: $p"; fi
done | pulisci
echo "== 7 log del checkout 474182"
for f in "$S"/wearusfm_runs/CONTRAST-REC-checkout-20261226_474182.out "$S"/wearusfm_runs/CONTRAST-REC-checkout-20261226_474182.err; do
  echo "-- $(basename "$f") ($(wc -c < "$f" 2>/dev/null) byte)"; tail -n 15 "$f" 2>/dev/null | cut -c1-240
done | pulisci
echo "== 8 quota di WORK"
lfs quota -hp 20147512 "$W" 2>&1 | tail -2
echo "fine: $(date '+%H:%M:%S')"
