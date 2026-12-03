#!/bin/bash
# Rifiuti del binding: tutto nel clone privato di prova, niente push, niente registro dei job.
set -uo pipefail
D="$1"; REL=d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545; BASE=6aa43199594c4e6f035544985f2fc9548b053e45
cd "$D/clone" || exit 9
gc() { git -c user.name=prova-a-secco -c user.email=prova@example.invalid "$@"; }
REAL_TIP=$(git -C /Users/simonebenatti/dev/wearusfm rev-parse refs/remotes/origin/worktree-claude-training-engine)
P=docs/reviews/claude_review_contrastive_long_release_20261203.md
B=results/infra/contrastive_targets_20261118/training_release_20261203/release_binding.json
BLOCK="$D/blocco_describe.txt"
reset_rel() { git checkout -q -f --detach "$REL"; git clean -fdq; }
make_review() { # $1 etichetta, $2 percorso del file nel repo; contenuto da stdin; stampa lo sha
  git checkout -q -f --detach "$REAL_TIP"; git clean -fdq; mkdir -p "$(dirname "$2")"; cat > "$2"; git add "$2"; gc commit -q -m "PROVA A SECCO: $1"; git rev-parse HEAD; }
try_bind() { # $1 etichetta, $2 sha della review, $3 = ref|noref
  reset_rel
  if [ "${3:-ref}" = ref ]; then git update-ref refs/remotes/origin/worktree-claude-training-engine "$2"; else git update-ref refs/remotes/origin/worktree-claude-training-engine "$REAL_TIP"; fi
  out=$(python3 scripts/release/contrastive_long_binding.py bind-review "$2" 2>&1); rc=$?
  if [ $rc -eq 0 ]; then echo "ACCETTATO  $1"; else echo "RIFIUTATO  $1: $(echo "$out" | tail -1 | cut -c1-170)"; fi; }
text() { echo "# Review di PROVA A SECCO (non pubblicata)"; echo; echo "Testo prima."; echo; cat; echo; echo "Testo dopo."; }

R_OK=$(text < "$BLOCK" | make_review "review buona" "$P")
try_bind "review col blocco esatto, sul ramo del revisore" "$R_OK"
try_bind "stessa review, ma non contenuta nel ramo del revisore" "$R_OK" noref
R=$(sed "s/$REL/$BASE/" "$BLOCK" | text | make_review "altro commit" "$P");            try_bind "blocco che nomina un altro commit" "$R"
R=$(sed 's/APPROVED_FOR_DEPLOY/REJECTED/' "$BLOCK" | text | make_review "verdetto" "$P"); try_bind "verdetto diverso da APPROVED_FOR_DEPLOY" "$R"
R=$( { cat "$BLOCK"; echo; echo "ripetizione:"; echo; cat "$BLOCK"; } | text | make_review "due blocchi" "$P"); try_bind "blocco presente due volte" "$R"
R=$(echo "nessun blocco" | text | make_review "nessun blocco" "$P");                     try_bind "review senza blocco" "$R"
R=$( { cat "$BLOCK"; echo; echo '````text'; cat "$BLOCK"; echo '````'; } | text | make_review "blocco citato" "$P"); try_bind "blocco vero piu' lo stesso blocco citato in un recinto piu' lungo" "$R"
R=$(sed 's/^/  /' "$BLOCK" | text | make_review "rientrato" "$P");                        try_bind "blocco rientrato di due spazi" "$R"
R=$(sed 's/$/\r/' "$BLOCK" | text | make_review "crlf" "$P");                             try_bind "blocco con fine riga CRLF" "$R"
R=$(sed 's/"decision_sha256": "b/"decision_sha256": "c/' "$BLOCK" | text | make_review "decisione" "$P"); try_bind "impronta delle decisioni alterata nel blocco" "$R"
R=$(sed 's/"budget_sha256": "0/"budget_sha256": "1/' "$BLOCK" | text | make_review "budget" "$P");       try_bind "impronta del preventivo alterata nel blocco" "$R"
R=$(text < "$BLOCK" | make_review "altro percorso" "docs/reviews/altra_review.md");       try_bind "blocco esatto ma in un altro file" "$R"
R=$( { cat "$BLOCK"; echo "riga attaccata al blocco"; } | text | make_review "attaccata" "$P"); try_bind "blocco esatto seguito subito da testo" "$R"

echo "== check sul commit di deploy"
check() { out=$(python3 scripts/release/contrastive_long_binding.py check 2>&1); rc=$?; if [ $rc -eq 0 ]; then echo "ACCETTATO  $1"; else echo "RIFIUTATO  $1: $(echo "$out" | tail -1 | cut -c1-170)"; fi; }
reset_rel; git update-ref refs/remotes/origin/worktree-claude-training-engine "$R_OK"
python3 scripts/release/contrastive_long_binding.py bind-review "$R_OK" >/dev/null 2>&1; cp "$B" "$D/binding_buono.json"
git add "$B"; gc commit -q -m "PROVA A SECCO: binding"; GOOD=$(git rev-parse HEAD); check "figlio del commit rivisto che aggiunge solo il binding"
git update-ref refs/remotes/origin/worktree-claude-training-engine "$REAL_TIP"; check "stesso commit, senza il ramo del revisore nel clone (come su Leonardo)"
echo x > non_tracciato.txt; check "stesso commit con un file non tracciato nel checkout"; rm -f non_tracciato.txt
reset_rel; cp "$D/binding_buono.json" "$B"; echo "x" > docs/altro_file_di_prova.md; git add "$B" docs/altro_file_di_prova.md; gc commit -q -m "PROVA: binding + altro file"; check "commit di deploy che aggiunge anche un altro file"
reset_rel; cp "$D/binding_buono.json" "$B"; echo "# x" >> scripts/release/contrastive_long_jobs.py; git add -A; gc commit -q -m "PROVA: binding + modifica al codice"; check "commit di deploy che modifica anche il costruttore"
reset_rel; python3 - "$D/binding_buono.json" "$B" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); 
def bump(o):
    for k, v in (o.items() if isinstance(o, dict) else []):
        if isinstance(v, str) and len(v) == 40 and all(c in "0123456789abcdef" for c in v): o[k] = v[:-1] + ("0" if v[-1] != "0" else "1"); return True
        if isinstance(v, dict) and bump(v): return True
    return False
assert bump(d); json.dump(d, open(sys.argv[2], "w"), indent=2)
PY
git add "$B"; gc commit -q -m "PROVA: binding alterato"; check "binding con uno SHA alterato"
git checkout -q -f --detach "$BASE"; git clean -fdq; mkdir -p "$(dirname "$B")"; cp "$D/binding_buono.json" "$B"; git add "$B"; gc commit -q -m "PROVA: binding su altro padre"; check "binding buono ma sopra un commit diverso da quello rivisto"
reset_rel; check "commit rivisto senza binding"
git checkout -q -f --detach "$GOOD"; git clean -fdq; gc commit -q --allow-empty -m "PROVA: nipote"; check "nipote del commit rivisto (un commit in piu' sopra il binding)"
git checkout -q -f --detach "$GOOD"; git clean -fdq; echo "stato finale: HEAD=$(git rev-parse --short HEAD), modifiche $(git status --porcelain | wc -l | tr -d ' ')"
