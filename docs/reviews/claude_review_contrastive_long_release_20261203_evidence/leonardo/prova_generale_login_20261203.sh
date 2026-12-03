#!/bin/bash
# Prova generale dello script della sonda SUL NODO DI LOGIN, in sola lettura: NON e' la misura (che va fatta da un nodo di
# calcolo) e non invia alcun job. Lo script viene eseguito come un normale script bash, non con sbatch. Serve a vedere, con
# la bash, gli strumenti GNU, i moduli e il venv veri di Leonardo, che le due letture funzionano e che l'esito stampato e'
# quello che la regola prevede fuori da un nodo di calcolo: ESITO_SONDA=N.
# Nessun file scritto su Leonardo: `mktemp` e' sostituito da una funzione che fallisce, quindi lo stderr di Q1 va in /dev/null.
# Uso, dal Mac, dalla radice del worktree: bash <questo file>
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "impronta dello script eseguito: $(shasum -a 256 "$HERE/sonda_sacct_nodo_job.sbatch" | cut -c1-64)"
ssh -o BatchMode=yes -o ProxyCommand=none -o ConnectTimeout=20 leonardo \
  'mktemp() { return 1; }; export -f mktemp; echo "login: $(hostname); bash $BASH_VERSION; WORK=${WORK:-non definita}"; bash -s' \
  < "$HERE/sonda_sacct_nodo_job.sbatch" 2>&1
echo "uscita di ssh: $?"
