#!/bin/bash
# Prova a secco del binding: tutto dentro un clone privato, niente push, niente registro dei job.
set -euo pipefail
D="$1"; REL=d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545
cd "$D"
git clone --shared --no-checkout -q /Users/simonebenatti/dev/wearusfm clone
cd clone
gc() { git -c user.name=prova-a-secco -c user.email=prova@example.invalid "$@"; }
echo "ramo del revisore nel clone di prova: $(git rev-parse refs/remotes/origin/worktree-claude-training-engine)"
git checkout -q --detach "$REL"
python3 scripts/release/contrastive_long_binding.py describe > "$D/blocco_describe.txt"
git checkout -q -b prova-review refs/remotes/origin/worktree-claude-training-engine
mkdir -p docs/reviews
{ echo "# Review di PROVA A SECCO (non pubblicata)"; echo; echo "Testo prima del blocco."; echo; cat "$D/blocco_describe.txt"; echo; echo "Testo dopo il blocco."; } > docs/reviews/claude_review_contrastive_long_release_20261203.md
git add docs/reviews/claude_review_contrastive_long_release_20261203.md
gc commit -q -m "PROVA A SECCO: review fittizia, mai pubblicata"
REVIEW=$(git rev-parse HEAD); echo "review di prova: $REVIEW"
git update-ref refs/remotes/origin/worktree-claude-training-engine "$REVIEW"
git checkout -q --detach "$REL"
echo "-- bind-review"; python3 scripts/release/contrastive_long_binding.py bind-review "$REVIEW"
git status --porcelain
git add results/infra/contrastive_targets_20261118/training_release_20261203/release_binding.json
gc commit -q -m "PROVA A SECCO: binding"
DEPLOY=$(git rev-parse HEAD); echo "deploy di prova: $DEPLOY"
echo "-- check"; python3 scripts/release/contrastive_long_binding.py check
echo "$REVIEW" > "$D/review.sha"; echo "$DEPLOY" > "$D/deploy.sha"
ls -l results/infra/contrastive_targets_20261118/training_release_20261203/release_binding.json | awk '{print $5, "byte"}'
echo "-- secondo bind sullo stesso checkout (deve rifiutare)"; python3 scripts/release/contrastive_long_binding.py bind-review "$REVIEW" 2>&1 | tail -1 || true
