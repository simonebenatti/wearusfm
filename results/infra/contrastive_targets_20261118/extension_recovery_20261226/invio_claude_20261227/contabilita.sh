#!/bin/bash
# Uso: contabilita.sh ID[,ID] FILE   scrive in FILE solo l'uscita di sacct, senza gli avvisi di ssh
set -u
ssh -o BatchMode=yes -o ConnectTimeout=20 -o ProxyCommand=none -o ControlMaster=no leonardo "sacct -X -n -P -j $1 -o JobIDRaw,JobName,State,ExitCode,ElapsedRaw" 2>/dev/null > "$2"
echo "uscita ssh $?, $(date '+%H:%M:%S')"; cat "$2"
