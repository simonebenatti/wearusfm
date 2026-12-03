#!/bin/bash
# Sul Mac. Chiede allo scheduler una stima con `sbatch --test-only` per il job di sonda: NESSUN job viene creato
# (controllato alla fine in coda e in accounting). Serve a sapere se la forma senza GPU e' accettata e quando partirebbe.
# Uso: bash stima_scheduler_20261203.sh > stima_scheduler_20261203.out.txt
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; JOB="$HERE/sonda_sacct_nodo_job.sbatch"
SSH=(ssh -o BatchMode=yes -o ProxyCommand=none -o ConnectTimeout=20 leonardo)
for Q in boost_qos_dbg normal; do
  echo "== QOS $Q"
  "${SSH[@]}" "date '+%d/%m/%Y %H:%M:%S'; sbatch --test-only --qos=$Q --job-name=SONDA-SACCT-NODO-20261203 --no-requeue; echo \"uscita di sbatch --test-only: \$?\"" < "$JOB" 2>&1
done
echo "== nessun job creato: righe in coda e in accounting con quel nome (attese 0 e 0)"
"${SSH[@]}" 'squeue -u $USER -h --name=SONDA-SACCT-NODO-20261203 -o "%i" | wc -l; sacct -X -n -P -S 2026-12-03 --name=SONDA-SACCT-NODO-20261203 -o JobIDRaw | wc -l; date "+%H:%M:%S"' < /dev/null
