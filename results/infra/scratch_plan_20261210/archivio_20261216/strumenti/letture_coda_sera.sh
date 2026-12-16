#!/bin/bash
# Sola lettura: coda di Simone (senza i job di altri progetti), job conclusi dalle 17:00 e quota di progetto di $WORK.
echo "# $(date '+%Y-%m-%d %H:%M:%S %Z') $(hostname)"
squeue -a -h -u "$USER" -o '%i|%j|%T|%M|%l|%S|%e|%r' 2>&1 | grep -v -E '\|(mona_|t1_|t2_|evalf_|evalb_)'
echo "## sacct dalle 17:00"
sacct -n -P -X -S 2026-12-16T17:00:00 -o JobID,JobName%40,State,ExitCode,Start,End,Elapsed,Timelimit 2>&1 | grep -v -E '\|(mona_|t1_|t2_|evalf_|evalb_)'
echo "## quota WORK"
lfs quota -p 20147512 /leonardo_work 2>&1 | tail -n 2
