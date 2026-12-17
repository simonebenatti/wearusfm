#!/bin/bash
# Letture di SOLA LETTURA su Leonardo (17/12/2026, dopo la firma della decisione 3): coda e job dell'utente dal 16/12 alle 19:00
# (solo nome, stato, tempi; tolti i job di MONALISA, fuori perimetro), quote di progetto di $WORK e $FAST, date dell'account
# (saldo -b). Nessun file aperto sotto $SCRATCH, nessuna scrittura, nessun job.
# Uso dal Mac:  bash sshl.sh 'bash -s' < letture_firma_20261217.sh > uscita.txt
set -u
F='\|(mona_|t1_|t2_|evalf_|evalb_)'
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"
echo "## coda dell'utente (id|nome|stato|tempo|limite|motivo)"
timeout 60 squeue -a -h -u "$USER" -o '%i|%j|%T|%M|%l|%R' 2>&1 | grep -v -E "$F" | sort
echo "## sacct dell'utente dal 16/12 alle 19:00 (id|nome|stato|uscita|inizio|fine|durata|limite)"
timeout 60 sacct -X -n -P -u "$USER" -S 2026-12-16T19:00:00 -o JobID,JobName%60,State,ExitCode,Start,End,Elapsed,Timelimit 2>&1 | grep -v -E "$F"
echo "## quota WORK (progetto 20147512, kB)"
timeout 30 lfs quota -p 20147512 /leonardo_work 2>&1 | tail -n 2
echo "## quota FAST (progetto 22147512, kB)"
timeout 30 lfs quota -p 22147512 /leonardo_scratch/fast 2>&1 | tail -n 2
echo "## saldo -b (account e date)"
timeout 60 saldo -b 2>&1 | head -n 12
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
