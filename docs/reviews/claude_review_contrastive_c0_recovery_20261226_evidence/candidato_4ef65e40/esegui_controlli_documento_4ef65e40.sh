#!/bin/bash
# Controlli della sezione «Review tecnica di Claude» di
# docs/contrastive_c0_recovery_release_20261226.md, eseguiti da un clone pulito e
# staccato del candidato nuovo 4ef65e40. I tre comandi sono quelli del documento, alla lettera.
set -u
C=/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_c0/clone2
O=/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_c0/uscite2
mkdir -p "$O"
cd "$C" || exit 9
{
  echo "inizio: $(date '+%d/%m/%Y %H:%M:%S')"
  echo "HEAD: $(git rev-parse HEAD)"
  echo "stato (vuoto = pulito): [$(git status --porcelain)]"
  echo "python: $(~/.venvs/wearusfm-tok/bin/python -c 'import sys, torch, numpy; print(sys.version.split()[0], "torch", torch.__version__, "numpy", numpy.__version__)' 2>&1 | tail -1)"
} > "$O/00_intestazione.txt" 2>&1

echo "== comando 1 (pytest)" > "$O/01_pytest.txt"
/usr/bin/time -p env GLOO_SOCKET_IFNAME=lo0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src:scripts ~/.venvs/wearusfm-tok/bin/python -B -m pytest -q -p no:cacheprovider tests/cpu/test_contrastive_c0_*.py tests/cpu/test_contrastive_extension_*.py -rA >> "$O/01_pytest.txt" 2>&1
echo "uscita pytest: $?" >> "$O/01_pytest.txt"

echo "== comando 2 (bash -n)" > "$O/02_bash_n.txt"
bash -n scripts/slurm/c0_recovery.sbatch >> "$O/02_bash_n.txt" 2>&1
echo "uscita bash -n: $?" >> "$O/02_bash_n.txt"

echo "== comando 3 (describe)" > "$O/03_describe.txt"
PYTHONPATH=src:scripts python3 -B scripts/release/c0_review.py describe >> "$O/03_describe.txt" 2> "$O/03_describe.err.txt"
echo "uscita describe: $?" >> "$O/03_describe.err.txt"

{
  echo "fine: $(date '+%d/%m/%Y %H:%M:%S')"
  echo "stato dopo (vuoto = pulito): [$(git status --porcelain)]"
} >> "$O/00_intestazione.txt" 2>&1
