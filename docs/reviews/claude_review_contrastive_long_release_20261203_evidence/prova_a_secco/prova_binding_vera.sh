#!/bin/bash
# Prova del binding con il commit VERO della review, nel clone privato di prova.
# Niente push, niente registro dei job, niente Leonardo: il commit figlio resta locale e alla fine il clone torna pulito.
# Uso: bash prova_binding_vera.sh <sha completo del commit della review>
set -uo pipefail
D=/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_release/dry
W=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-training-engine
REL=d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545
REVIEW="$1"
B=results/infra/contrastive_targets_20261118/training_release_20261203/release_binding.json
cd "$D/clone" || exit 9
gc() { git -c user.name=prova-a-secco -c user.email=prova@example.invalid "$@"; }

echo "== ora del Mac: $(date '+%d/%m/%Y %H:%M:%S')"
echo "== commit della review: $REVIEW"
git fetch -q "$W" worktree-claude-training-engine || exit 8
echo "punta del ramo del revisore acquisita nel clone: $(git rev-parse FETCH_HEAD)"
[ "$(git rev-parse FETCH_HEAD)" = "$REVIEW" ] || { echo "la punta acquisita non e' il commit della review"; exit 7; }
git update-ref refs/remotes/origin/worktree-claude-training-engine "$REVIEW"
git checkout -q -f --detach "$REL"; git clean -fdq
echo "checkout del commit esaminato: HEAD $(git rev-parse HEAD), file modificati o non tracciati: $(git status --porcelain | wc -l | tr -d ' ')"

echo "== bind-review con il commit vero della review"
python3 scripts/release/contrastive_long_binding.py bind-review "$REVIEW"
echo "uscita di bind-review: $?"
echo "file nuovi nel checkout:"
git status --porcelain

echo "== campi del binding"
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(json.dumps({k: (v if not isinstance(v,(dict,list)) else "<%s con %d voci>" % (type(v).__name__, len(v))) for k,v in d.items()}, indent=1, ensure_ascii=False))' "$B"

echo "== commit figlio che aggiunge solo il binding (locale, mai pubblicato), poi check"
git add "$B"; gc commit -q -m "PROVA A SECCO: binding con la review vera"
echo "figlio $(git rev-parse HEAD), padre $(git rev-parse HEAD^)"
python3 scripts/release/contrastive_long_binding.py check
echo "uscita di check: $?"

echo "== check senza il ramo del revisore nel clone (come nel checkout congelato su Leonardo)"
git update-ref -d refs/remotes/origin/worktree-claude-training-engine
python3 scripts/release/contrastive_long_binding.py check
echo "uscita di check: $?"

git checkout -q -f --detach "$REL"; git clean -fdq
echo "== stato finale del clone: HEAD $(git rev-parse HEAD), file modificati o non tracciati: $(git status --porcelain | wc -l | tr -d ' ')"
