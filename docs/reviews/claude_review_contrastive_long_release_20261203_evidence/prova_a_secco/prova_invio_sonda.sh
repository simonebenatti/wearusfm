#!/bin/bash
# Prova a secco dell'invio del job di sonda: registro TEMPORANEO e ssh FINTO. Nessuna connessione, nessun job,
# nessuna scrittura nel registro comune (~/wearusfm_local/jobs), di cui si confronta l'impronta prima e dopo.
# Uso: bash prova_invio_sonda.sh <cartella temporanea>   (da lanciare dalla radice del worktree)
set -uo pipefail
TMP="$1"; HERE="$(cd "$(dirname "$0")" && pwd)"
case "$TMP" in /private/tmp/claude-501/*/scratchpad/?*) ;; *) echo "cartella temporanea non ammessa: $TMP"; exit 2;; esac
JOB="docs/reviews/claude_review_contrastive_long_release_20261203_evidence/leonardo/sonda_sacct_nodo_job.sbatch"
ID=SONDA-SACCT-NODO-20261203; CAMP=sonda-sacct-nodo-20261203; SHA=0123456789abcdef0123456789abcdef01234567
REAL="$HOME/wearusfm_local/jobs"
impronta() { echo "cartelle: $(find "$REAL" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' '); ledger: $(shasum -a 256 "$REAL/ledger.tsv" | cut -c1-16); voci SONDA: $(grep -c "SONDA-" "$REAL/ledger.tsv")"; }
/bin/rm -rf "$TMP"; mkdir -p "$TMP"
export CONTATORE="$TMP/contatore" STDIN_TMP="$TMP/stdin" LOG_SSH="$TMP/ssh.log"; : > "$LOG_SSH"
echo "registro comune prima: $(impronta)"
mostra() {  # $1 = registro temporaneo
  python3 -c 'import json, sys; s = json.load(open(sys.argv[1])); print("  stato:", s["stato"], "| job:", s.get("job_slurm"), "| agente:", s["agente"], "| campagna:", s["campagna"], "| gpu_ore_stimate:", s["gpu_ore_stimate"], "| codice_sha:", s["codice_sha"]); print("  sbatch:", " ".join(s["sbatch"])); print("  script_stdin_sha256:", s["script_stdin_sha256"]); print("  storia:", " -> ".join(h["stato"] for h in s["storia"]))' "$1/$ID/state.json"
  echo "  ledger temporaneo: $(tail -1 "$1/ledger.tsv" | cut -f2-7 | tr '\t' '|')"
}

echo; echo "##### 1. invio accettato (comando previsto, senza GPU)"
python3 scripts/submit_job.py --registro "$TMP/jobs_a" --ssh "bash $HERE/ssh_finto.sh" --id "$ID" --agente claude --campagna "$CAMP" \
  --gpu-ore 0 --script-stdin "$JOB" -- --no-requeue "--export=ALL,EXPECTED_SHA=$SHA"; echo "  uscita del submitter: $?"
mostra "$TMP/jobs_a"
echo "  sha256 del file inviato: $(shasum -a 256 "$JOB" | cut -d' ' -f1)"
echo "  comando remoto ricevuto dall'ssh finto:"; grep '^ARG: ' "$LOG_SSH" | sed 's/^/    /'
echo "  righe di script ricevute su stdin: $(wc -l < "$STDIN_TMP" | tr -d ' ') (file: $(wc -l < "$JOB" | tr -d ' '))"

echo; echo "##### 2. secondo invio con lo stesso ID: deve essere rifiutato dal submitter, senza chiamare ssh"
N0=$(grep -c '^=== ' "$LOG_SSH")
python3 scripts/submit_job.py --registro "$TMP/jobs_a" --ssh "bash $HERE/ssh_finto.sh" --id "$ID" --agente claude --campagna "$CAMP" \
  --gpu-ore 0 --script-stdin "$JOB" -- --no-requeue "--export=ALL,EXPECTED_SHA=$SHA" 2>&1 | sed 's/^/  /'; echo "  uscita del submitter: ${PIPESTATUS[0]}; nuove chiamate a ssh: $(( $(grep -c '^=== ' "$LOG_SSH") - N0 ))"

echo; echo "##### 3. sbatch rifiuta il job senza GPU, poi lo stesso ID con una GPU e --dopo-rifiuto"
: > "$LOG_SSH"
python3 scripts/submit_job.py --registro "$TMP/jobs_b" --ssh "bash $HERE/ssh_finto_rifiuto.sh" --id "$ID" --agente claude --campagna "$CAMP" \
  --gpu-ore 0 --script-stdin "$JOB" -- --no-requeue "--export=ALL,EXPECTED_SHA=$SHA" 2>&1 | sed 's/^/  /'; echo "  uscita del submitter: ${PIPESTATUS[0]}"
mostra "$TMP/jobs_b"
python3 scripts/submit_job.py --registro "$TMP/jobs_b" --ssh "bash $HERE/ssh_finto.sh" --id "$ID" --agente claude --campagna "$CAMP" \
  --gpu-ore 0.084 --dopo-rifiuto --script-stdin "$JOB" -- --no-requeue --gres=gpu:1 "--export=ALL,EXPECTED_SHA=$SHA"; echo "  uscita del submitter: $?"
mostra "$TMP/jobs_b"
echo "  senza --dopo-rifiuto lo stesso ID rifiutato non si reinvia:"
python3 scripts/submit_job.py --registro "$TMP/jobs_c" --ssh "bash $HERE/ssh_finto_rifiuto.sh" --id "$ID" --agente claude --campagna "$CAMP" \
  --gpu-ore 0 --script-stdin "$JOB" -- --no-requeue "--export=ALL,EXPECTED_SHA=$SHA" > /dev/null 2>&1
python3 scripts/submit_job.py --registro "$TMP/jobs_c" --ssh "bash $HERE/ssh_finto.sh" --id "$ID" --agente claude --campagna "$CAMP" \
  --gpu-ore 0.084 --script-stdin "$JOB" -- --no-requeue --gres=gpu:1 "--export=ALL,EXPECTED_SHA=$SHA" 2>&1 | sed 's/^/    /'; echo "    uscita del submitter: ${PIPESTATUS[0]}"

echo; echo "registro comune dopo:  $(impronta)"
