#!/bin/bash
# Sul Mac. Stima dello scheduler (`sbatch --test-only`, NESSUN job creato) per la forma di una prima fase dei training:
# un nodo, 32 core, 4 GPU, 240 GB, QOS normal, 2 ore e 55 minuti. Serve solo a capire quando potrebbe arrivare la prima
# continuazione rispetto alla risposta della sonda. E' una stima, non una garanzia.
# Uso: bash stima_scheduler_training_20261203.sh > stima_scheduler_training_20261203.out.txt
set -uo pipefail
SSH=(ssh -o BatchMode=yes -o ProxyCommand=none -o ConnectTimeout=20 leonardo)
"${SSH[@]}" 'date "+%d/%m/%Y %H:%M:%S"; sbatch --test-only --account=IscrB_WearUsFM --partition=boost_usr_prod --qos=normal --nodes=1 --ntasks=1 --cpus-per-task=32 --gres=gpu:4 --mem=240G --time=02:55:00 --job-name=STIMA-FORMA-TRAINING --no-requeue --wrap=hostname; echo "uscita di sbatch --test-only: $?"; echo "== nessun job creato: righe in coda e in accounting con quel nome (attese 0 e 0)"; squeue -u $USER -h --name=STIMA-FORMA-TRAINING -o "%i" | wc -l; sacct -X -n -P -S 2026-12-03 --name=STIMA-FORMA-TRAINING -o JobIDRaw | wc -l; echo "== priorita: nostro account nella partizione (fattori, solo il nostro utente)"; sshare -h -P -U -u $USER -A IscrB_WearUsFM -o Account,RawShares,NormShares,RawUsage,EffectvUsage,FairShare 2>&1 | head -3; date "+%H:%M:%S"' < /dev/null 2>&1
