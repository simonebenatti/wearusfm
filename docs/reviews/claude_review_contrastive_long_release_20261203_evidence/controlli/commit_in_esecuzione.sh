#!/bin/bash
# Il commit messo in esecuzione dalla chat di lancio (EXPECTED_SHA delle prime fasi nel ledger comune) rispetto alla
# release rivista: genitori, file cambiati, e uguaglianza dei tre file da cui dipende la lettura di sacct.
# Solo git locale, dopo `git fetch origin`. Uso: bash commit_in_esecuzione.sh   (dalla radice del worktree)
set -uo pipefail
REL=d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545
DEP=08f9281177517a81c6564e59b2cdb7667507ebe6
echo "release rivista:      $REL"
echo "commit in esecuzione: $DEP ($(git cat-file -t "$DEP" 2>&1))"
echo "titolo: $(git log -1 --format=%s "$DEP")"
echo "genitori: $(git log -1 --format=%P "$DEP")"
echo "rami remoti che lo contengono: $(git branch -r --contains "$DEP" | tr -s ' \n' ' ')"
echo "== file cambiati fra release e commit in esecuzione"
git diff --stat "$REL" "$DEP" | cat
echo "== i tre file della lettura (controllore, launcher dei training, lib_code_dir) sono uguali?"
if git diff --quiet "$REL" "$DEP" -- scripts/release/contrastive_long_jobs.py scripts/slurm/contrastive_long_training.sbatch scripts/slurm/lib_code_dir.sh; then echo "uguali"; else echo "DIVERSI"; fi
echo "== EXPECTED_SHA delle prime fasi nel ledger comune (valori distinti)"
grep -E "CONTRAST-LONG-(C0|CN|CR)-5000-20261203" "$HOME/wearusfm_local/jobs/ledger.tsv" | cut -f8 | sort -u
