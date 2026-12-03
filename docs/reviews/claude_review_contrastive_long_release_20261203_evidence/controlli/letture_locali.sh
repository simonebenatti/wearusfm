#!/bin/bash
# Letture locali della review, tutte in sola lettura:
# 1. punta del ramo di GPT su origin;
# 2. statistiche del diff operativo fra la base e il commit esaminato;
# 3. registro dei job del Mac: voci della campagna e voci del rinfresco di SCRATCH;
# 4. comando di lettura anticipata di O-B, alla lettera, dal clone del commit esaminato.
# Uso: bash letture_locali.sh
set -uo pipefail
S=/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad
W=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-training-engine
C=$S/rev_release/clone
LEDGER=/Users/simonebenatti/wearusfm_local/jobs/ledger.tsv
BASE=6aa43199594c4e6f035544985f2fc9548b053e45
CAND=d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545
RUNS=$S/rev_release/prova_lettura_anticipata/runs

echo "== ora del Mac"
date "+%d/%m/%Y %H:%M:%S"

echo "== 1. punta del ramo di GPT su origin (commit esaminato: $CAND)"
git -C "$W" ls-remote origin refs/heads/codex/contrastive-target-windows-20261118

echo "== 2. diff operativo $BASE..$CAND"
echo "clone del commit esaminato: HEAD $(git -C "$C" rev-parse HEAD), file modificati o non tracciati: $(git -C "$C" status --porcelain | wc -l | tr -d ' ')"
git -C "$C" diff --shortstat "$BASE" "$CAND"
echo "file toccati: $(git -C "$C" diff --name-only "$BASE" "$CAND" | wc -l | tr -d ' ')"

echo "== 3. registro dei job del Mac (ledger.tsv)"
echo "voci CONTRAST-LONG: $(grep -c 'CONTRAST-LONG' "$LEDGER" || true)"
echo "voci del rinfresco di SCRATCH (quando, id, stato, job):"
grep -E "	refresh_scratch_" "$LEDGER" | cut -f1,2,5,6
echo "voci del rinfresco con data 2026-12-03: $(grep -E "	refresh_scratch_" "$LEDGER" | grep -c '^2026-12-03' || true)"

echo "== 4. comando di lettura anticipata di O-B, alla lettera, dal clone del commit esaminato"
cd "$C" || exit 1
export PATH=/Users/simonebenatti/.venvs/wearusfm-tok/bin:$PATH
for ARM in C0 CN; do
  echo "-- $ARM: file di prova di $(wc -l < "$RUNS/$ARM/metrics.jsonl" | tr -d ' ') righe (copia del benchmark allungata o accorciata)"
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -c 'import json,sys; sys.path.insert(0,"scripts"); from release import contrastive_long_readout as R; arm=sys.argv[1]; pin=R.read(R.PROPOSAL/"estimate.json")["arms"][arm]["metrics_sha256"]; print(json.dumps(R.prefix_gradients(R.Path(sys.argv[2])/arm/"metrics.jsonl", R.BENCHMARK/arm/"metrics.jsonl", pin)))' "$ARM" "$RUNS" 2>&1 | tail -1
done
echo "clone dopo la prova: file modificati o non tracciati: $(git -C "$C" status --porcelain | wc -l | tr -d ' ')"
