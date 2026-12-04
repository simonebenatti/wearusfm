#!/bin/bash
# Prova a secco del comando DEFINITIVO d'invio della sonda, con lo SHA vero: registro TEMPORANEO e ssh FINTO.
# Nessuna connessione, nessun job, nessuna scrittura nel registro comune (impronta confrontata prima e dopo).
# Uso, dalla radice del worktree: bash prova_invio_definitivo_20261204.sh <SHA di 40 caratteri> <cartella temporanea nuova>
set -uo pipefail
SHA="$1"; TMP="$2"
case "$SHA" in *[!0-9a-f]*) echo "SHA non valido"; exit 2;; esac
[ "${#SHA}" -eq 40 ] || { echo "SHA non di 40 caratteri"; exit 2; }
case "$TMP" in /private/tmp/claude-501/*/scratchpad/?*) ;; *) echo "cartella temporanea non ammessa: $TMP"; exit 2;; esac
mkdir "$TMP" || { echo "la cartella temporanea esiste gia'"; exit 2; }
E=docs/reviews/claude_review_contrastive_long_release_20261203_evidence
JOB="$E/leonardo/sonda_sacct_nodo_job.sbatch"
ID=SONDA-SACCT-NODO-20261203
REAL="$HOME/wearusfm_local/jobs"
impronta() { echo "cartelle: $(find "$REAL" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' '); righe del ledger: $(wc -l < "$REAL/ledger.tsv" | tr -d ' '); ledger: $(shasum -a 256 "$REAL/ledger.tsv" | cut -c1-16); voci SONDA: $(grep -c "SONDA-" "$REAL/ledger.tsv")"; }
export CONTATORE="$TMP/contatore" STDIN_TMP="$TMP/stdin" LOG_SSH="$TMP/ssh.log"; : > "$LOG_SSH"
echo "prova a secco del $(date '+%d/%m/%Y %H:%M:%S'), SHA $SHA"
echo "registro comune prima: $(impronta)"
python3 scripts/submit_job.py --registro "$TMP/jobs" --ssh "bash $PWD/$E/prova_a_secco/ssh_finto.sh" \
  --id "$ID" --agente claude --campagna sonda-sacct-nodo-20261203 --gpu-ore 0 \
  --script-stdin "$JOB" -- --no-requeue "--export=ALL,EXPECTED_SHA=$SHA"; echo "uscita del submitter: $?"
python3 -c 'import json, sys; s = json.load(open(sys.argv[1])); print("stato:", s["stato"], "| job:", s.get("job_slurm"), "| agente:", s["agente"], "| campagna:", s["campagna"], "| gpu_ore_stimate:", s["gpu_ore_stimate"], "| codice_sha:", s["codice_sha"]); print("sbatch:", " ".join(s["sbatch"])); print("script_stdin_sha256:", s["script_stdin_sha256"]); print("storia:", " -> ".join(h["stato"] for h in s["storia"]))' "$TMP/jobs/$ID/state.json"
echo "ledger temporaneo: $(tail -1 "$TMP/jobs/ledger.tsv" | cut -f2-8 | tr '\t' '|')"
echo "comando remoto ricevuto dall'ssh finto:"; grep '^ARG: ' "$LOG_SSH" | sed 's/^/  /'
echo "script ricevuto su stdin: $(wc -l < "$STDIN_TMP" | tr -d ' ') righe, sha256 $(shasum -a 256 "$STDIN_TMP" | cut -d' ' -f1)"
echo "file nel worktree:        $(wc -l < "$JOB" | tr -d ' ') righe, sha256 $(shasum -a 256 "$JOB" | cut -d' ' -f1)"
echo "registro comune dopo:  $(impronta)"
