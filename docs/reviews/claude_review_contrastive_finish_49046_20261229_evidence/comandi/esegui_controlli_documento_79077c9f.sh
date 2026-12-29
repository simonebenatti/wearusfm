#!/bin/bash
# Controlli della sezione «Review e pubblicazione» di
# docs/contrastive_finish_49046_20261229.md, eseguiti da un clone pulito e staccato
# del candidato 79077c9f. I cinque comandi sono quelli del documento, alla lettera.
# Prima e dopo: impronta del riepilogo del ledger comune e numero delle sue voci,
# per mostrare che i test non lo toccano.
set -u
C=/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_finish/clone
O=/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_finish/uscite
L="$HOME/wearusfm_local/jobs"
mkdir -p "$O"
cd "$C" || exit 9
{
  echo "inizio: $(date '+%d/%m/%Y %H:%M:%S')"
  echo "== comando 1 (git rev-parse HEAD)"
  git rev-parse HEAD
  echo "stato (vuoto = pulito): [$(git status --porcelain)]"
  echo "python del progetto: $(~/.venvs/wearusfm-tok/bin/python -c 'import sys, torch, numpy; print(sys.version.split()[0], "torch", torch.__version__, "numpy", numpy.__version__)' 2>&1 | tail -1)"
  echo "python3 di sistema: $(python3 -c 'import sys; print(sys.executable, sys.version.split()[0])' 2>&1 | tail -1)"
  echo "ledger prima: $(shasum -a 256 "$L/ledger.tsv" | cut -d' ' -f1) voci $(ls -1 "$L" | wc -l | tr -d ' ')"
} > "$O/00_intestazione.txt" 2>&1

echo "== comando 2 (bash -n)" > "$O/02_bash_n.txt"
bash -n scripts/slurm/finish_49046.sbatch >> "$O/02_bash_n.txt" 2>&1
echo "uscita bash -n: $?" >> "$O/02_bash_n.txt"

echo "== comando 3 (pytest)" > "$O/03_pytest.txt"
/usr/bin/time -p env PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo0 ~/.venvs/wearusfm-tok/bin/python -B -m pytest -q -p no:cacheprovider tests/cpu/test_contrastive_c0_*.py tests/cpu/test_contrastive_extension_*.py tests/cpu/test_contrastive_finish_*.py --tb=short >> "$O/03_pytest.txt" 2>&1
echo "uscita pytest: $?" >> "$O/03_pytest.txt"

echo "== comando 4 (matrix)" > "$O/04_matrix.err.txt"
python3 -B scripts/release/finish_submit.py matrix > "$O/04_matrix.json" 2>> "$O/04_matrix.err.txt"
echo "uscita matrix: $?" >> "$O/04_matrix.err.txt"

echo "== comando 5 (describe)" > "$O/05_describe.err.txt"
python3 -B scripts/release/finish_review.py describe > "$O/05_describe.txt" 2>> "$O/05_describe.err.txt"
echo "uscita describe: $?" >> "$O/05_describe.err.txt"

{
  echo "fine: $(date '+%d/%m/%Y %H:%M:%S')"
  echo "stato dopo (vuoto = pulito): [$(git status --porcelain)]"
  echo "file non tracciati o ignorati dopo: [$(git status --porcelain --ignored | head -5)]"
  echo "ledger dopo: $(shasum -a 256 "$L/ledger.tsv" | cut -d' ' -f1) voci $(ls -1 "$L" | wc -l | tr -d ' ')"
} >> "$O/00_intestazione.txt" 2>&1
