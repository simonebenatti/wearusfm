#!/bin/bash
# ssh finto che risponde come uno sbatch che rifiuta il job: nessun ID, errore esplicito, uscita 1. Non apre connessioni.
{ echo "=== chiamata rifiutata"; printf 'ARG: %s\n' "$@"; cat > /dev/null; } >> "$LOG_SSH"
echo "sbatch: error: Batch job submission failed: Invalid generic resource (gres) specification" >&2
exit 1
