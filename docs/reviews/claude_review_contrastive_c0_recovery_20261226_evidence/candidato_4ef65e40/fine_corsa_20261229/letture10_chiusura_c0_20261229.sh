set -u
echo "== ora Leonardo: $(date '+%d/%m/%Y %H:%M:%S %Z')"
R="/leonardo_scratch/large/userexternal/${USER}/wearusfm_runs"
C="${R}/contrastive-c0-recovery-20261226"
W="/leonardo_work/IscrB_WearUsFM"
A="${W}/wearusfm_runs/archive/contrastive-c0-recovery-20261226/C0/39237"
L="${R}/CONTRAST-REC-C0-39237-20261226_474339"
echo "== log: righe che non sono 'passo'"
grep -n -v '^passo ' "${L}.out" | cut -c1-500
echo "== log: quante righe 'passo', prima e ultima"
grep -c '^passo ' "${L}.out"; grep '^passo ' "${L}.out" | sed -n '1p;$p' | cut -c1-120
echo "== file degli errori: dimensione, data, righe"
ls -l --time-style=long-iso "${L}.err" 2>&1 | awk '{print $5, $6, $7}'; wc -l < "${L}.err"; tail -n 12 "${L}.err" | cut -c1-300
echo "== cartella di controllo"
ls -l --time-style=long-iso "${C}/control/C0-39237" 2>&1 | awk '{print $5, $6, $7, $8}'
echo "== cartella della corsa"
ls -l --time-style=long-iso "${C}/runs/C0-39237" 2>&1 | awk '{print $5, $6, $7, $8}' | head -40
echo "== archivio su WORK"
ls -l --time-style=long-iso "${A}" 2>&1 | awk '{print $5, $6, $7, $8}'
du -sh "${A}" 2>&1 | awk '{print "totale archivio:", $1}'
for f in "${C}/control/C0-39237/first_update.json" "${C}/control/C0-39237/input_check.json" "${A}/phase_receipt.json" "${A}/summary.json"; do
  echo "== $(basename "$f")"
  if [ -f "$f" ]; then
    python3 -c 'import json,sys
d=json.load(open(sys.argv[1]))
if isinstance(d, dict):
    for k,v in d.items():
        s=json.dumps(v, ensure_ascii=False)
        print(k, "=", s if len(s)<=260 else s[:260]+" ...("+str(len(s))+" caratteri)")
else:
    print(json.dumps(d)[:600])' "$f" 2>&1 | head -60
  else
    echo "assente: $f"
  fi
done
echo "== quota di WORK"
lfs quota -hp 20147512 "${W}" 2>&1 | tail -2
echo "== coda (nostri job)"
squeue -u "$USER" -h -o '%i|%j|%T|%r|%S|%M|%l' | grep -v -E '\|(mona_|t1_|t2_|evalf_)'
