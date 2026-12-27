#!/bin/bash
# Prova del percorso dell'operatore in una copia usa e getta: registro dei job e ssh sono finti, su Leonardo non parte nulla.
# Uso: prova_percorso.sh CANDIDATO REVIEW   (REVIEW = commit vero della review, oppure "finta" per crearne una dal blocco di describe)
set -u; C=$1; REV=$2
T=$(mktemp -d /private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/a3a79795-3e40-4a64-ad24-2de4e704d76d/scratchpad/percorso.XXXXXX)
OPS=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-scaling-49046-ops; PY=/Users/simonebenatti/.venvs/wearusfm-tok/bin/python; VERO=/Users/simonebenatti/wearusfm_local/jobs
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; NOTA=docs/reviews/claude_review_contrastive_c0_recovery_20261226.md; REF=refs/remotes/origin/claude/scaling-49046-ops-20261123
pulisci() { sed -e "s#$T#<prova>#g" -e 's#/leonardo_scratch/large/userexternal/[a-z]*#$SCRATCH#g' -e 's#/leonardo_work/IscrB_WearUsFM#$WORK#g'; }
prova() {
  git clone -q --shared --no-checkout "$OPS" "$T/c" && cd "$T/c" || return 1
  git config user.name prova; git config user.email prova@example.invalid; git config commit.gpgsign false
  git checkout -q --detach "$C"; echo "candidato $(git rev-parse HEAD)"
  $PY scripts/release/c0_review.py describe > "$T/blocco.txt"
  if [ "$REV" = finta ]; then
    git checkout -q --detach b15a29a67a1f10b90dbe4109910058a1a25cc184; { echo "# prova"; echo; cat "$T/blocco.txt"; } > $NOTA; git add $NOTA; git commit -q -m "review finta"; REV=$(git rev-parse HEAD); git checkout -q --detach "$C"
  else
    git show "$REV:$NOTA" | awk '/^```contrastive-c0-recovery-review$/{p=1} p{print} p&&/^```$/{exit}' | cmp -s - "$T/blocco.txt" && echo "blocco nella review vera: identico a describe" || echo "ATTENZIONE: blocco diverso da describe"
    echo "blocchi nella review vera: $(git show "$REV:$NOTA" | grep -c '^```contrastive-c0-recovery-review$')"
  fi
  git update-ref $REF "$REV"
  $PY scripts/release/c0_review.py bind-review "$REV"; echo "bind-review: uscita $?"
  git add results; git commit -q -m "binding"; DEP=$(git rev-parse HEAD); echo "binding: $(git diff-tree --no-commit-id --name-status -r HEAD)"
  $PY scripts/release/c0_review.py check > "$T/check.txt"; echo "check: uscita $?"
  H="$T/home"; G="$H/Documents/ChatGPT/FM per EMG/wearusfm-gpt-science/scripts"; mkdir -p "$H/wearusfm_local/jobs" "$G" "$H/.venvs" "$T/bin"
  cp "/Users/simonebenatti/Documents/ChatGPT/FM per EMG/wearusfm-gpt-science/scripts/submit_job.py" "$G/"; ln -s /Users/simonebenatti/.venvs/wearusfm-tok "$H/.venvs/wearusfm-tok"
  cp -R $VERO/CONTRAST-49K-C0-39237-20261216 "$H/wearusfm_local/jobs/"
  cat > "$T/bin/ssh" <<'FINE'
#!/bin/bash
d=$(dirname "$0"); n=$(( $(cat "$d/n" 2>/dev/null || echo 999000) + 1 )); echo $n > "$d/n"; printf '%s\n' "${@: -1}" > "$d/remoto_$n.txt"; echo "$n"
FINE
  chmod +x "$T/bin/ssh"
  cat > "$T/invio.py" <<'FINE'
import json, shlex, subprocess, sys, os
t, f = sys.argv[1:3]; c = json.load(open(f)); a = shlex.split(c["cmd"]); assert a[1].startswith(t)
a[2:2] = ["--registro", f"{t}/home/wearusfm_local/jobs", "--ssh", f"{t}/bin/ssh finto"]
r = subprocess.run(a, cwd=c["workdir"], env={**os.environ, "HOME": f"{t}/home", "PATH": f"{t}/bin:" + os.environ["PATH"]}, capture_output=True, text=True)
print("invio finto: uscita", r.returncode, "|", (r.stdout + r.stderr).strip()[:200])
FINE
  R=scripts/release/c0_recovery.py; A='110748|CONTRAST-49K-C0-39237-20261216|FAILED|1:0|33174'
  echo "$A" > "$T/a1"; HOME="$H" $PY $R command checkout --sha "$DEP" --accounting "$T/a1" > "$T/k1"; echo "command checkout: uscita $?"; $PY -I "$T/invio.py" "$T" "$T/k1"; cat "$T/bin/remoto_999001.txt"
  printf '%s\n%s\n' "$A" '999001|CONTRAST-REC-checkout-20261226|FAILED|1:0|61' > "$T/a3"; echo "checkout fallito -> $(HOME="$H" $PY $R command C0-39237 --sha "$DEP" --accounting "$T/a3" 2>&1 | tail -1)"
  printf '%s\n%s\n' "$A" '999001|CONTRAST-REC-checkout-20261226|COMPLETED|0:0|61' > "$T/a2"; HOME="$H" $PY $R command C0-39237 --sha "$DEP" --accounting "$T/a2" > "$T/k2"; echo "command C0-39237: uscita $?"; $PY -I "$T/invio.py" "$T" "$T/k2"; cat "$T/bin/remoto_999002.txt"
  echo "stesso ID una seconda volta -> $(HOME="$H" $PY $R command C0-39237 --sha "$DEP" --accounting "$T/a2" 2>&1 | tail -1)"
  echo "registro vero: righe CONTRAST-REC $(grep -c CONTRAST-REC $VERO/ledger.tsv), cartelle $(find $VERO -maxdepth 1 -name 'CONTRAST-REC*' | wc -l | tr -d ' ')"
}
( prova 2>&1 | pulisci ); echo "$T"
