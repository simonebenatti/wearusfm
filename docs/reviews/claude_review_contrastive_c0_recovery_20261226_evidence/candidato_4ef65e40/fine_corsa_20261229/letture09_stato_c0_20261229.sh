set -u
echo "== ora Leonardo: $(date '+%d/%m/%Y %H:%M:%S %Z')"
echo "== coda (nostri job)"
squeue -u "$USER" -h -o '%i|%j|%T|%r|%S|%M|%l|%N' | grep -v -E '\|(mona_|t1_|t2_|evalf_)'
echo "== nostri job dal 27/12 alle 19:00"
sacct -u "$USER" -S 2026-12-27T19:00:00 -X -n -P --format=JobID,JobName%50,State,ExitCode,Start,End,Elapsed 2>&1 | grep -v -E '\|(mona_|t1_|t2_|evalf_)'
echo "== sacct 474339 (con i passi)"
sacct -j 474339 -n -P --format=JobID,JobName%45,State,ExitCode,Submit,Start,End,Elapsed,Timelimit,NodeList 2>&1
echo "== scontrol 474339"
J=$(scontrol show job 474339 2>&1)
echo "$J" | tr ' ' '\n' | grep -E '^(JobState|Reason|StartTime|EndTime|Deadline|RunTime|TimeLimit|NodeList|Priority|LastSchedEval)='
ST=$(squeue -j 474339 -h -o '%T' 2>/dev/null)
if [ "${ST}" = "PENDING" ]; then
  P=$(squeue -j 474339 -h -o '%Q'); PART=$(squeue -j 474339 -h -o '%P')
  echo "== componenti della priorita'"; sprio -j 474339 -l 2>&1 | head -3
  echo "== in attesa su ${PART} (solo conteggi)"
  squeue -p "${PART}" -t PD -h -o '%Q %r' | awk -v p="${P}" '{n++; if ($1>p) hi++; if ($2=="Priority"||$2=="Resources") {q++; if ($1>p) hq++}} END {print "in attesa in tutto:", n+0, "| con priorita piu alta:", hi+0, "| fermi per Priority o Resources:", q+0, "| di questi con priorita piu alta:", hq+0}'
  echo "== stima di partenza"; squeue -j 474339 --start -h -o '%i|%T|%S|%r' 2>&1
fi
OUT=$(echo "$J" | tr ' ' '\n' | sed -n 's/^StdOut=//p')
[ -n "${OUT}" ] || OUT="/leonardo_scratch/large/userexternal/${USER}/wearusfm_runs/CONTRAST-REC-C0-39237-20261226_474339.out"
if [ -f "${OUT}" ]; then
  echo "== log: dimensione, data, righe"; ls -l --time-style=long-iso "${OUT}" | awk '{print $5, $6, $7}'; wc -l < "${OUT}"
  echo "== log: prime 30 righe"; head -n 30 "${OUT}" | cut -c1-320
  echo "== log: ultime 30 righe"; tail -n 30 "${OUT}" | cut -c1-320
else
  echo "== log non presente: ${OUT}"
fi
