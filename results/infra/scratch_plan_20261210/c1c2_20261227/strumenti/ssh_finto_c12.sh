#!/bin/bash
# ssh FINTO per la prova a secco dei comandi di C1/C2: non si collega a niente e non invia nulla.
# Scrive in $PROVA_DIR gli argomenti del comando remoto come li dividerebbe la shell remota (uno per riga, fra < >) e lo sha256
# dello stdin (lo script che andrebbe a sbatch); stampa un ID finto, come farebbe `sbatch --parsable`.
set -euo pipefail
n=$(find "$PROVA_DIR" -name 'remoto_*.argv' | wc -l | tr -d ' ')
python3 -I -c 'import shlex, sys; print("\n".join("<" + a + ">" for a in shlex.split(sys.argv[1])))' "$1" > "$PROVA_DIR/remoto_$n.argv"
shasum -a 256 | cut -d' ' -f1 > "$PROVA_DIR/remoto_$n.stdin_sha256"
echo $((900000 + n))
