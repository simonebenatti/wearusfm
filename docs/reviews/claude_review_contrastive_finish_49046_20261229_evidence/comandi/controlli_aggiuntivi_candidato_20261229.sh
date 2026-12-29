#!/bin/bash
# Controlli aggiuntivi del revisore sul candidato 79077c9f, tutti locali e in sola lettura.
# Argomenti: $1 = clone pulito e staccato del candidato; $2 = worktree del revisore (per i commit di origin).
# Uso: bash controlli_aggiuntivi_candidato_20261229.sh <clone> <worktree> > uscite/06_controlli_aggiuntivi.txt
set -u
C="$1"
W="$2"
CAND=79077c9f1a49cde5be995b886c30a81e4c5b17fb
BASE=4ef65e40bed8e9edf4e8c453d82892a9fae5e28a
REC=a18fe524e3d2d3c41497c6055db9ae61dbd884b5
A="$C/results/infra/contrastive_targets_20261118"
echo "ora: $(date '+%d/%m/%Y %H:%M:%S')"
echo "== 1. candidato"
echo "HEAD del clone: $(git -C "$C" rev-parse HEAD) | stato (vuoto = pulito): [$(git -C "$C" status --porcelain)]"
echo "genitori del candidato: $(git -C "$W" rev-list --parents -n 1 $CAND)"
echo "data del commit: $(git -C "$W" log -1 --format=%cI $CAND)"
echo "file cambiati rispetto a $BASE: $(git -C "$W" diff --name-only $BASE $CAND | wc -l | tr -d ' ') | sotto src/: $(git -C "$W" diff --name-only $BASE $CAND -- src | wc -l | tr -d ' ')"
echo "== 2. identita' del trainer con il deploy del recupero ($REC): righe di differenza per percorso (atteso 0)"
for p in src scripts/contrastive_run.py scripts/contrastive_prepare.py scripts/contrastive_release.py \
         scripts/release/contrastive_extension_recipe.py scripts/release/contrastive_long_evidence.py \
         scripts/release/contrastive_extension_readout.py scripts/release/contrastive_long_readout.py \
         scripts/release/contrastive_long_jobs.py scripts/release/contrastive_long_sources.py \
         scripts/release/contrastive_extension_binding.py scripts/release/contrastive_long_binding.py \
         scripts/release/c0_recovery.py scripts/release/c0_review.py \
         scripts/submit_job.py scripts/mac_launcher_command.py scripts/slurm/campaign_checkout.sbatch scripts/slurm/lib_code_dir.sh; do
  if git -C "$W" cat-file -e "$CAND:$p" 2>/dev/null; then
    echo "  $(git -C "$W" diff $REC $CAND -- "$p" | wc -l | tr -d ' ')  $p"
  else
    echo "  (assente nel candidato)  $p"
  fi
done
echo "file diversi fra il deploy del recupero e il candidato: $(git -C "$W" diff --name-only $REC $CAND | wc -l | tr -d ' ')"
git -C "$W" diff --name-status $REC $CAND | sed 's/^/  /'
echo "== 3. impronta del controllo del coordinamento citata nel piano (attesa b17eef52...)"
shasum -a 256 "$A/finish_49046_20261229/preflight_coordinamento.json" | cut -c1-64
echo "== 4. tracce DDP storiche di CN e CR e costanti del trainer"
for arm in CN CR; do for r in 0 1 2 3; do
  f=$(find "$C/results" -path "*benchmark*" -path "*/${arm}/trace-${r}.ddp.jsonl" | head -1)
  echo "  ${arm} rank ${r}: $(shasum -a 256 "$f" | cut -c1-64)"
done; done
echo "  costanti in src/wearusfm/training/ddp_layout.py:"
grep -A 5 'HISTORICAL_RANK_SHA256 = ' "$C/src/wearusfm/training/ddp_layout.py" | grep -o '"[0-9a-f]\{64\}"' | sed 's/^/    /'
echo "== 5. ricevute a 5.000 copiate nel candidato (lette da receipt_for)"
(cd "$C" && find results/infra/contrastive_targets_20261118 -path '*parents*' -name '*-5000.json' | sort | while read -r f; do echo "  $(shasum -a 256 "$f" | cut -c1-64)  $f"; done)
echo "== 6. ricevuta del recupero copiata nel candidato e pin dei genitori"
python3 -B - "$C" <<'PY'
import json, re, sys
from pathlib import Path
C = Path(sys.argv[1]); A = C / "results/infra/contrastive_targets_20261118"
rec = json.loads((A / "finish_49046_20261229/parents/C0-39237.json").read_text())
print("  chiavi:", sorted(rec))
for k in ("cell", "arm", "endpoint", "status", "errors", "slurm_job_id"):
    print("  %s = %r (%s)" % (k, rec[k], type(rec[k]).__name__))
print("  observations.status =", rec["observations"]["status"], "| file elencati:", len(rec["files"]))
print("  binding:", {k: (v if k != "parent_pins" else sorted(v)) for k, v in rec["binding"].items()})
pins = json.loads((A / "c0_recovery_20261226/original_binding.json").read_text())["parent_pins"]
print("  pin dei genitori nel vincolo originale: bracci", sorted(pins), "| chiavi per braccio:", sorted(pins["CN"]))
PY
echo "== 7. preparatore e submitter usati dal Mac"
P=/Users/simonebenatti/dev/wearusfm/scripts/mac_launcher_command.py
echo "  preparatore sul disco (percorso scritto in finish_submit.py): $(shasum -a 256 "$P" | cut -c1-64)"
echo "  preparatore su origin/main:                                   $(git -C "$W" show origin/main:scripts/mac_launcher_command.py | shasum -a 256 | cut -c1-64)"
echo "  ultima modifica del file sul disco: $(stat -f '%Sm' -t '%d/%m/%Y %H:%M:%S' "$P") | ultimo commit che lo tocca su origin/main: $(git -C "$W" log -1 --format='%h %cI' origin/main -- scripts/mac_launcher_command.py)"
for b in $CAND $REC; do
  printf '  nel commit %s: ' "$(echo $b | cut -c1-8)"
  git -C "$W" cat-file -e "$b:scripts/mac_launcher_command.py" 2>/dev/null && echo presente || echo "assente (il preparatore sta fuori dal candidato e dal suo inventario)"
done
echo "  submitter nel candidato:   $(git -C "$W" show $CAND:scripts/submit_job.py | shasum -a 256 | cut -c1-64)"
echo "  submitter condiviso:       $(shasum -a 256 "$HOME/Documents/ChatGPT/FM per EMG/wearusfm-gpt-science/scripts/submit_job.py" | cut -c1-64)"
echo "== 8. opzioni di sbatch scritte dal preparatore dei comandi"
grep -n -E -- '--deadline|--no-requeue|--time=|--time-min|--signal' "$C/scripts/release/finish_submit.py" | cut -c1-200 | sed 's/^/  /'
echo "  occorrenze di --time-min: $(grep -c -- '--time-min' "$C/scripts/release/finish_submit.py")"
echo "== 9. vecchia via del 16/12"
echo "  worktree sul Mac fermi al deploy a63d9e27:"
git -C "$W" worktree list --porcelain | awk '/^worktree /{w=$2} /^HEAD a63d9e27/{print "    " w}'
echo "  ID storici delle cinque celle nel ledger comune (atteso 0): $(ls -1 "$HOME/wearusfm_local/jobs" | grep -c -E '^CONTRAST-49K-(C0-49046|CN-39237|CR-39237|CN-49046|CR-49046)-20261216$')"
echo "  ID nuovi nel ledger comune (atteso 0): $(ls -1 "$HOME/wearusfm_local/jobs" | grep -c '^CONTRAST-FIN-')"
echo "== 10. copie nel candidato della ricevuta e della prova del recupero (attese 8cf9618f... e 8ea90faf..., come su WORK)"
for f in C0-39237.json C0-19619.json recovery_binding.json; do
  echo "  $(shasum -a 256 "$A/finish_49046_20261229/parents/$f" | cut -c1-64)  parents/$f"
done
echo "fine: $(date '+%d/%m/%Y %H:%M:%S')"
