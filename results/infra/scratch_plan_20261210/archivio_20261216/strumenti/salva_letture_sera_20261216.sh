#!/bin/bash
# Porta nel repo le letture della sera del 16/12 (solo conteggi, nessun nome di sessione), gli script che le hanno prodotte e
# l'esito della rilettura in sola lettura (sei verificatori). Uso: bash salva_letture_sera_20261216.sh <file di uscita del workflow>
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
R=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet/results/infra/scratch_plan_20261210
A="$R/archivio_20261216"
WF="$1"
{
  echo "# Lettura in sola lettura dal Mac (sshl.sh, strumenti/letture_raw_atime_20261216.sh): file e GiB di data/raw su SCRATCH per data di ultimo accesso (A) e di modifica (M), solo metadati. Tempo massimo 120 s per voce: tre voci contate in parte (riga ATTENZIONE). Le righe «M  file=1» e «M 2 file=1» sono righe spezzate dal tempo massimo, non date."
  cat "$L/letture_raw_atime_20261216.txt"
} > "$A/letture_raw_atime_20261216.txt"
{
  echo "# Lettura in sola lettura dal Mac (sshl.sh, strumenti/letture_work_dataset_20261216.sh): i sei dataset del manifest su \$WORK/data/processed, tipo e conteggi (nessun nome di sessione)."
  cat "$L/letture_work_dataset_20261216.txt"
} > "$A/letture_work_dataset_20261216.txt"
cp -p "$L/letture_raw_atime_20261216.sh" "$L/letture_work_dataset_20261216.sh" "$L/salva_letture_sera_20261216.sh" \
  "$L/esporta_fonti_verifica_20261216.sh" "$A/strumenti/"
python3 - "$WF" "$A/rilettura_20261216.json" <<'EOF'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
d = json.load(open(src, encoding="utf-8"))
out = {"nota": "Rilettura in sola lettura del 16/12/2026 sera: sei verificatori fact-checker (solo Read) sui quattro documenti "
               "e sulla guida, contro i file di prova. Rilievi corretti prima del commit; nessun secondo giro.",
       "risultato": d["result"]}
json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
EOF
ls -la "$A/letture_raw_atime_20261216.txt" "$A/letture_work_dataset_20261216.txt" "$A/rilettura_20261216.json"
