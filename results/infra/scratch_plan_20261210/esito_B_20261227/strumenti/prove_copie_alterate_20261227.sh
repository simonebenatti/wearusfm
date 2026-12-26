#!/bin/bash
# Prove dei due controlli indipendenti sul Mac (sintesi_esito_A_20261226.py e sintesi_esito_B_20261227.py) su copie alterate delle
# ricevute, dei manifest, degli elenchi e dei log di A (job 426432) e di B (job 429667), in una cartella temporanea che si cancella
# alla fine. Per ogni prova scrive i difetti introdotti e le righe dell'uscita da 'PROBLEMI:' in poi. Le copie sul Mac non si
# toccano; nessun accesso a Leonardo. I nomi nelle righe dei problemi sono nomi di voce (gli stessi della tabella della sintesi).
# Uso: bash prove_copie_alterate_20261227.sh <file d'uscita>
set -eu
I=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210/riapertura_20261226
SA=$I/sintesi_esito_A_20261226.py
SB=$I/sintesi_esito_B_20261227.py
RA=$I/esito_A_426432/storage_archive_20261216
LA=$I/esito_A_426432/archive_scratch_to_work_426432.out
RB=$I/esito_B_429667/storage_archive_fast_20261216/run_429667
EB=$I/esito_B_429667/elenco_congelato.tsv
OUT=$1
T=$(mktemp -d "${TMPDIR:-/tmp}/prove_copie_alterate.XXXXXX")
trap 'rm -rf -- "$T"' EXIT

problemi() { sed -n '/^PROBLEMI: /,$p' "$1"; }
copia_A() { mkdir -p "$T/$1"; cp -R "$RA" "$T/$1/ric"; cp "$LA" "$T/$1/log.out"; }
prova_A() {
  python3 -I "$SA" "$T/$1/ric" "$T/$1/log.out" "$T/$1/uscita.txt" > /dev/null
  echo "## A, prova $1: $2"; problemi "$T/$1/uscita.txt"; echo
}
copia_B() { mkdir -p "$T/$1"; cp -R "$RB" "$T/$1/run"; cp "$EB" "$T/$1/elenco.tsv"; }
prova_B() {
  python3 -I "$SB" "$T/$1/run" "$T/$1/elenco.tsv" "$T/$1/uscita.txt" > /dev/null
  echo "## B, prova $1: $2"; problemi "$T/$1/uscita.txt"; echo
}

{
echo "# Prove dei controlli sul Mac su copie alterate: $(date '+%Y-%m-%d %H:%M:%S %Z'), prove_copie_alterate_20261227.sh"
echo "# sha256 dei controlli provati: A $(shasum -a 256 "$SA" | cut -c1-64), B $(shasum -a 256 "$SB" | cut -c1-64)"
echo "# Per ogni prova: i difetti introdotti in una copia temporanea e le righe dell'uscita da 'PROBLEMI:' in poi."
echo

copia_A 0
prova_A 0 "copia senza modifiche (atteso: PROBLEMI: 0)"

copia_A 1; R=$T/1/ric
sed -i '' '/^file scelti della sorgente/d' "$R/w1gd_1410.archive.receipt.txt"
sed -i '' 's#  ./T100-G-300M-5000/checkpoint.pt  #  ./T100-G-300M-5000/altro.pt  #' "$R/scaling_300m_20261104.doppi"
sed -i '' 's/^byte: 7377;/byte: 7378;/' "$R/file_unico_pose_stats.receipt.txt"
echo "1 ./finto" >> "$R/w1pf_1510.source.sizes"
prova_A 1 "quattro difetti: (a) tolta la riga dei conteggi dalla ricevuta di w1gd_1410; (b) in .doppi di scaling_300m_20261104 il doppio rimanda a un file che non e' fra i copiati; (c) nella ricevuta del file unico 7378 byte invece di 7377; (d) una riga in piu' in .source.sizes di w1pf_1510 (anche il totale della sorgente cambia)"

copia_A 2; R=$T/2/ric
sed -i '' 's#checkpoints/checkpoint_predecay.pt  454381728#checkpoints/checkpoint_altro.pt  454381728#' "$R/consolidation_20261104.twins"
grep -v '^voce w1cal ' "$LA" > "$T/2/log.out"
prova_A 2 "due difetti: (a) in .twins di consolidation_20261104 un gemello rimanda a una copia d'archivio che non e' nel log; (b) tolta dal log la riga 'voce ... DA COPIARE' di w1cal"

copia_A 3; R=$T/3/ric
sed -i '' 's/^voce w1cal /voce w1gd_1410 /' "$T/3/log.out"
sed -i '' '2s/^job: 426432 /job: 426433 /' "$R/pilot_posa.archive.receipt.txt"
sed -i '' "/^gemelli: copia d'archivio /s/5369425f92096f5e4763da5137f1983a3809ef15433c4811736ce287a3eaa5e1/0369425f92096f5e4763da5137f1983a3809ef15433c4811736ce287a3eaa5e1/" "$T/3/log.out"
prova_A 3 "tre difetti per i controlli aggiunti dopo la seconda rilettura: (a) nel log la riga 'voce ... DA COPIARE' di w1cal porta il nome di w1gd_1410 (nome ripetuto, w1cal mancante); (b) nella seconda riga della ricevuta di pilot_posa il job 426433 invece di 426432; (c) nel log lo sha256 della copia d'archivio checkpoint_predecay.pt cambiato in una cifra"

copia_B 0
prova_B 0 "copia senza modifiche (atteso: PROBLEMI: 0)"

copia_B 1
sed -i '' '2d' "$T/1/run/sha256_copie.txt"
sed -i '' '5d' "$T/1/run/elenco_scelto.tsv"
prova_B 1 "due difetti: (a) tolta la seconda riga del manifest delle copie; (b) tolta la quinta riga dell'elenco scelto"

copia_B 2
sed -i '' '1s/^job: 429667 /job: 429668 /' "$T/2/run/ricevuta.txt"
printf '1\tkaifosh/finto.txt\n' >> "$T/2/elenco.tsv"
NS=$(shasum -a 256 "$T/2/elenco.tsv" | cut -c1-64)
NR=$(grep -c . "$T/2/elenco.tsv")
NB=$(awk -F'\t' '{s += $1} END {printf "%.0f", s}' "$T/2/elenco.tsv")
sed -i '' "2s/sha256 [0-9a-f]\{64\}; [0-9]* righe, [0-9]* byte/sha256 $NS; $NR righe, $NB byte/" "$T/2/run/ricevuta.txt"
prova_B 2 "due difetti per i controlli aggiunti dopo la seconda rilettura: (a) nella prima riga della ricevuta il job 429668 invece di 429667; (b) una riga in piu' (non scelta) nell'elenco congelato, con sha256, righe e byte della ricevuta aggiornati: coerenti fra loro, diversi dai valori firmati"
} > "$OUT"
grep -e '^## ' -e '^PROBLEMI: ' "$OUT"
