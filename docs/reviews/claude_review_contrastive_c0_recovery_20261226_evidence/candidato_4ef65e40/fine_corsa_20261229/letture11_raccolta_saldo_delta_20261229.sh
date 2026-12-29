set -u
echo "== ora Leonardo: $(date '+%d/%m/%Y %H:%M:%S %Z')"
R="/leonardo_scratch/large/userexternal/${USER}/wearusfm_runs"
C="${R}/contrastive-c0-recovery-20261226"
W="/leonardo_work/IscrB_WearUsFM"
A="${W}/wearusfm_runs/archive/contrastive-c0-recovery-20261226/C0/39237"
echo "== quanti file: corsa, controllo, archivio"
ls "${C}/runs/C0-39237" | wc -l; ls "${C}/control/C0-39237" | wc -l; ls "${A}" | wc -l
echo "== file della corsa o del controllo che non sono in archivio (byte, nome)"
comm -23 <( (ls "${C}/runs/C0-39237"; ls "${C}/control/C0-39237") | sort -u ) <( ls "${A}" | sort -u ) | while read -r f; do
  for d in "${C}/runs/C0-39237" "${C}/control/C0-39237"; do
    if [ -f "${d}/${f}" ]; then echo "$(stat -c '%s' "${d}/${f}") $(basename "$(dirname "${d}")")/${f}"; fi
  done
done
echo "== file in archivio che non sono in corsa o controllo"
comm -13 <( (ls "${C}/runs/C0-39237"; ls "${C}/control/C0-39237") | sort -u ) <( ls "${A}" | sort -u )
echo "== ricevuta contro archivio (solo dimensioni, nessun ricalcolo degli SHA)"
python3 -c 'import json,os,sys
a=sys.argv[1]
d=json.load(open(os.path.join(a,"phase_receipt.json")))
f=d["files"]
ok=sum(1 for k,v in f.items() if isinstance(v,dict) and os.path.isfile(os.path.join(a,k)) and os.path.getsize(os.path.join(a,k))==v.get("bytes"))
print("file nella ricevuta:", len(f), "| presenti in archivio con la stessa dimensione:", ok)
print("in archivio ma non nella ricevuta:", sorted(set(os.listdir(a))-set(f)))
for k in ("checkpoint.pt","checkpoint_predecay.pt","metrics.jsonl","summary.json"):
    v=f.get(k)
    print(k, "=", json.dumps(v))
o=d["observations"]
print("observations: chiavi =", sorted(o.keys()))
for k,v in o.items():
    s=json.dumps(v, ensure_ascii=False)
    print("  ", k, "=", s if len(s)<=200 else s[:200]+" ...")
b=d["binding"]
print("binding:", {k:b[k] for k in ("deployment_commit","reviewed_commit","review_commit") if k in b})' "${A}" 2>&1
echo "== progress.json"
cat "${A}/progress.json"; echo
echo "== saldo"
saldo -b 2>&1 | grep -i -E "IscrB_WearUsFM|account|start|budget|---" | head -8
echo "== DELTA 513183"
scontrol show job 513183 2>&1 | tr ' ' '\n' | grep -E '^(JobState|Reason|SubmitTime|Deadline|TimeLimit|Comment|Dependency|Priority|StartTime)='
squeue -j 513183 -h -o '%i|%j|%T|%r|%P|%Q|%b' 2>&1
P=$(squeue -j 513183 -h -o '%Q' 2>/dev/null); PART=$(squeue -j 513183 -h -o '%P' 2>/dev/null)
if [ -n "${P}" ]; then
  squeue -p "${PART}" -t PD -h -o '%Q %r' | awk -v p="${P}" '{n++; if ($1>p) hi++; if ($2=="Priority"||$2=="Resources") {q++; if ($1>p) hq++}} END {print "in attesa in tutto:", n+0, "| con priorita piu alta:", hi+0, "| fermi per Priority o Resources:", q+0, "| di questi con priorita piu alta:", hq+0}'
fi
