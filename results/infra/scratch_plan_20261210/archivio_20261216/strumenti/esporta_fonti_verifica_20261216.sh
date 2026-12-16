#!/bin/bash
# Esporta in file locali le fonti che i verificatori in sola lettura (solo Read) non possono leggere da git o dai log.
set -eu
W=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet
V=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210/verifica_20261216
mkdir -p "$V"
git -C "$W" show origin/claude/scaling-49046-ops-20261123:docs/claude_GPT_shared | sed -n '6440,6500p' > "$V/registro_linea3_6440_6500.txt"
git -C "$W" log -1 --format='%H %ci' origin/claude/scaling-49046-ops-20261123 > "$V/registro_linea3_commit.txt"
git -C "$W" log -1 --format='%H %ci %s' 8a9c99babe43b77533229a10abf00c9668ca9050 > "$V/parere_gpt_commit.txt"
sed -n '8346,8372p' "$W/docs/decisioni.md" > "$V/decisioni_8346_8372.txt"
sed -n '195,230p' "$W/scripts/submit_job.py" > "$V/submit_job_195_230.txt"
tail -n 25 /Users/simonebenatti/wearusfm_local/logs/attesa_coda_vuota_20261214b.txt > "$V/attesa_coda_vuota_ultime_righe.txt"
cp -p /Users/simonebenatti/wearusfm_local/scratch_plan_20261210/gpt_review_storage_decisione3_8a9c99ba.md "$V/"
cp -p /Users/simonebenatti/wearusfm_local/scratch_plan_20261210/gpt_scenarios_8a9c99ba.json "$V/"
ls -la "$V"
