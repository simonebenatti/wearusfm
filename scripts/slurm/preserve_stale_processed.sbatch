#!/bin/bash
#SBATCH --account=IscrB_WearUsFM
#SBATCH --partition=lrd_all_serial
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=/leonardo_work/IscrB_WearUsFM/wearusfm_runs/logs/%x_%j.out
# Copia di conservazione su $WORK dei file del corpus processato su $SCRATCH che nessuno legge dal 12/11/2026 (censimento
# 91886, linea 3, punto P-1). Decisione di Simone del 16/12/2026: «Sì, prepara la copia».
# Non cancella, non sposta, non crea link e non cambia nessuna data di proposito: gli originali restano dove sono.
#   MODE=list  elenca i file con ultimo accesso prima di CUTOFF, scrive l'elenco congelato in DEST e stampa i totali. Non copia.
#   MODE=copy  copia i file dell'elenco congelato (che deve esistere), confronta ogni copia byte per byte con l'originale e
#              scrive gli sha256 delle copie. Si puo' rilanciare: salta i file gia' copiati e verificati.
# L'elenco si congela prima perche' la copia stessa legge gli originali e ne rinnova la data di accesso.
set -euo pipefail
MODE=${MODE:-list}
ROOT=${ROOT:-/leonardo_scratch/large/userexternal/sbenatti/data/processed}
DEST=${DEST:-/leonardo_work/IscrB_WearUsFM/data/processed_stale_from_scratch_20261216}
CUTOFF=${CUTOFF:-2026-11-13 00:00:00}
MIN_FREE_GIB=${MIN_FREE_GIB:-40}
FIND=${FIND:-find}
LIST="$DEST/elenco_congelato.tsv"

free_kb() {
  if [ -n "${FAKE_FREE_KB:-}" ]; then echo "$FAKE_FREE_KB"; return; fi
  local pid; pid=$(lfs project -d /leonardo_work/IscrB_WearUsFM | awk '{print $1}')
  lfs quota -q -p "$pid" /leonardo_work/IscrB_WearUsFM | tr '\n' ' ' | awk '{for (i = 1; i < NF; i++) if ($i ~ /^[0-9]+\*?$/) {u = $i; q = $(i + 1); break}
    gsub(/\*/, "", u); if (q !~ /^[0-9]+$/ || q + 0 == 0) exit 1; print q - u}'
}

echo "PRESERVE-STALE modo=$MODE radice=$ROOT destinazione=$DEST soglia=$CUTOFF $(date '+%F %T')"
case "$MODE" in
list)
  if [ -e "$LIST" ]; then echo "ERRORE: $LIST esiste gia': l'elenco congelato non si riscrive"; exit 1; fi
  mkdir -p "$DEST"
  ( cd "$ROOT" && "$FIND" . -type f ! -newerat "$CUTOFF" -printf '%s\t%P\n' | LC_ALL=C sort -t "$(printf '\t')" -k2 ) > "$LIST.tmp"
  mv "$LIST.tmp" "$LIST"
  awk -F '\t' '{split($2, a, "/"); n[a[1]]++; b[a[1]] += $1; tn++; tb += $1}
    END {for (d in n) printf "  %s file %d GiB %.2f\n", d, n[d], b[d] / 1073741824;
         printf "TOTALE file %d byte %d GiB %.2f\n", tn, tb, tb / 1073741824}' "$LIST" | LC_ALL=C sort
  free=$(free_kb); need=$(awk -F '\t' '{s += $1} END {printf "%d", s / 1024}' "$LIST")
  echo "WORK liberi kB $free; dopo la copia $(( (free - need) / 1048576 )) GiB; soglia $MIN_FREE_GIB GiB"
  echo "ELENCO sha256 $(sha256sum < "$LIST" | cut -d' ' -f1)"
  ;;
copy)
  [ -s "$LIST" ] || { echo "ERRORE: manca l'elenco congelato $LIST"; exit 1; }
  if [ -n "${EXPECTED_LIST_SHA256:-}" ]; then
    got=$(sha256sum < "$LIST" | cut -d' ' -f1)
    [ "$got" = "$EXPECTED_LIST_SHA256" ] || { echo "ERRORE: sha256 dell'elenco $got diverso dall'atteso"; exit 1; }
  else echo "ERRORE: serve EXPECTED_LIST_SHA256"; exit 1; fi
  free=$(free_kb); need=$(awk -F '\t' '{s += $1} END {printf "%d", s / 1024}' "$LIST")
  if [ $(( (free - need) / 1048576 )) -lt "$MIN_FREE_GIB" ]; then
    echo "CANCELLO: liberi $free kB, servono $need kB, resterebbero meno di $MIN_FREE_GIB GiB. Niente copiato."; exit 3; fi
  copied=0; skipped=0; bad=0
  while IFS=$'\t' read -r size rel; do
    src="$ROOT/$rel"; dst="$DEST/files/$rel"
    if [ ! -f "$src" ]; then echo "MANCA $rel"; bad=$((bad + 1)); continue; fi
    if [ -f "$dst" ] && cmp -s "$src" "$dst"; then skipped=$((skipped + 1)); continue; fi
    mkdir -p "$(dirname "$dst")"
    cp "$src" "$dst.__in_copia"
    if cmp -s "$src" "$dst.__in_copia" && [ "$(stat -c %s "$dst.__in_copia")" = "$size" ]; then
      mv "$dst.__in_copia" "$dst"; copied=$((copied + 1))
    else echo "DIVERSO $rel"; rm -f "$dst.__in_copia"; bad=$((bad + 1)); fi
  done < "$LIST"
  echo "COPIATI $copied GIA_PRESENTI $skipped PROBLEMI $bad SU $(wc -l < "$LIST")"
  if [ "$bad" -ne 0 ]; then echo "ESITO: COPIA INCOMPLETA"; exit 2; fi
  ( cd "$DEST/files" && cut -f2 "$LIST" | tr '\n' '\0' | xargs -0 sha256sum ) > "$DEST/sha256_copie.txt.tmp"
  mv "$DEST/sha256_copie.txt.tmp" "$DEST/sha256_copie.txt"
  echo "RICEVUTA $DEST/sha256_copie.txt righe $(wc -l < "$DEST/sha256_copie.txt") sha256 $(sha256sum < "$DEST/sha256_copie.txt" | cut -d' ' -f1)"
  echo "ESITO: COPIA VERIFICATA; WORK liberi kB $(free_kb)"
  ;;
*) echo "ERRORE: MODE=$MODE non previsto"; exit 1 ;;
esac
echo "FINE $(date '+%F %T')"
