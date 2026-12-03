#!/bin/bash
# ssh finto: registra argomenti e stdin, risponde con un ID di job inventato. Non apre connessioni.
N=$(cat "$CONTATORE" 2>/dev/null || echo 990000); N=$((N+1)); echo "$N" > "$CONTATORE"
{ echo "=== chiamata $N"; printf 'ARG: %s\n' "$@"; echo "--- stdin (prime righe e conteggio)"; cat > "$STDIN_TMP"; head -3 "$STDIN_TMP"; wc -l < "$STDIN_TMP"; } >> "$LOG_SSH"
echo "$N"
