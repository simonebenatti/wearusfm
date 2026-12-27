# Sola lettura. Manuale di sbatch e di squeue sulla scadenza (--deadline) e coda dell'utente prima di pubblicare la review.
echo "== inizio $(date '+%Y-%m-%d %H:%M:%S') su $(hostname -s | sed 's/[0-9]*$//')"
echo "== 1 manuale di sbatch: --deadline"
man sbatch 2>/dev/null | col -b | grep -n -A3 -e '--deadline=' | head -8
echo "== 2 manuale di squeue: stato DEADLINE"
man squeue 2>/dev/null | col -b | grep -n -B1 -A2 -E '^ +DL +DEADLINE|DEADLINE' | head -10
echo "== 3 versione di SLURM"
sbatch --version
echo "== 4 coda dell'utente (senza i job di altri progetti)"
squeue -u "$USER" -h -o '%i|%j|%T|%S|%l|%M|%V' | grep -v -E '\|(mona_|t1_|t2_|evalf_)' | sed "s/$USER/<utente>/g"
echo "== 5 job con nome CONTRAST-REC nella contabilita' dal 26/12 (attese 0 righe)"
sacct -u "$USER" -S 2026-12-26 -X -n -P -o JobID,JobName%60,State,Submit | grep -c 'CONTRAST-REC' 
echo "== fine $(date '+%Y-%m-%d %H:%M:%S')"
