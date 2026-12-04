#!/bin/bash
# Sul Mac, dalla radice del worktree, dopo `git fetch origin`. Sola lettura.
# Che cosa e' cambiato sul ramo di GPT dopo la release rivista d58b12f0 (review 8e5514c0).
# Uso: bash <questo file> > emendamento_gpt_20261204.out.txt
BASE=d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545
TIP=e8463320fb1cd73626be139eca7d9fab8a5945f9
echo "lettura del $(date '+%d/%m/%Y %H:%M:%S')"
echo "== punta su origin del ramo codex/contrastive-target-windows-20261118"
git ls-remote origin refs/heads/codex/contrastive-target-windows-20261118
echo "== commit dopo la release rivista: SHA, data del commit (non della pubblicazione), titolo"
git log --format='%H %cI %s' "$BASE..$TIP"
echo "== file cambiati"
git diff --stat "$BASE" "$TIP"
echo "== file di codice cambiati (tutto cio' che non sta sotto docs/; atteso: nessuno)"
git diff --name-only "$BASE" "$TIP" | grep -v '^docs/' ; echo "(fine elenco)"
echo "== differenze nel protocollo e in decisioni.md"
git diff "$BASE" "$TIP" -- docs/contrastive_long_release_20261203.md docs/decisioni.md
echo "== differenze nel registro condiviso"
git diff "$BASE" "$TIP" -- docs/claude_GPT_shared
