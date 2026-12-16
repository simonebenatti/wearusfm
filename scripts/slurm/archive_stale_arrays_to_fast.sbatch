#!/bin/bash
#SBATCH -A IscrB_WearUsFM
#SBATCH -p lrd_all_serial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH -J archive_stale_arrays_to_fast
#SBATCH -o /leonardo_work/IscrB_WearUsFM/wearusfm_runs/logs/archive_stale_arrays_to_fast_%j.out
#SBATCH -e /leonardo_work/IscrB_WearUsFM/wearusfm_runs/logs/archive_stale_arrays_to_fast_%j.out
#
# Copia d'archivio su $FAST degli ARRAY del corpus processato fermi al 12/11 (decisione 3 dello storage, proposta del
# 16/12/2026, parte B; la parte A e' scripts/slurm/archive_scratch_to_work.sbatch).
#
# Che cosa copia. Dall'elenco congelato della copia di conservazione preparata per la linea 3 (job 106486 del 16/12: i file
# di $SCRATCH/data/processed con ultimo accesso prima del 13/11, 24.579 righe "byte<TAB>percorso", sha256 fissato qui sotto)
# prende i soli array `data_int16.npy` e `pose_200hz_f16.npy`, tranne quelli di `kaifosh`: 6.576 file, 37.094.420.418 byte
# (34,55 GiB). Il resto dell'elenco (sidecar, etichette, maschere, pose_meta: 17.903 file, 0,64 GiB) lo copia su $WORK la
# parte A (regola `contorno`); gli array di kaifosh (100 file, 13,72 GiB) restano fuori.
# Dove. $FAST/wearusfm_archivio_scratch_20261216/data/processed/<stesso percorso che sotto $SCRATCH/data/processed>: per
# rimettere un file al suo posto basta cambiare il prefisso. Ricevute ed elenco scelto (contengono i nomi delle sessioni:
# restano su $WORK e sul Mac, mai nel repo) in $WORK/wearusfm_runs/results/storage_archive_fast_20261216/run_<job>/.
# Non cancella, non sposta, non sovrascrive e non cambia nessun percorso esistente; non tocca le date di proposito. Copiare
# una sorgente la legge, e su $SCRATCH la sua data di accesso diventa quella del job: e' un effetto della copia, non una
# protezione.
#
# Modi (FAST_MODE):
#   dry-run  (predefinito) sola lettura e solo metadati: elenco congelato (sha256, righe, byte, percorsi validi), scelta (file e
#            byte contro quelli fissati), sorgenti (stat: presenti, file regolari, stessi byte dell'elenco), quante copie ci sono
#            gia', quota di progetto di $FAST e spazio dopo la copia, job dello storage in esecuzione. Non scrive nulla.
#   copy     identita' dello script (sha256 del file eseguito = EXPECTED_SCRIPT_SHA256), autotest, cancello, controlli, poi
#            copia file per file: copia provvisoria accanto alla destinazione, confronto byte per byte con la sorgente,
#            rinomina; ogni 2 GiB rilegge la quota di $FAST. Alla fine sha256 di tutte le copie presenti e ricevuta.
#            Si puo' ripetere: una copia gia' presente e uguale alla sorgente si salta.
#   selftest prova completa in un albero finto sotto TMPDIR (o /tmp): non tocca le aree vere. `copy` la esegue da se' prima dei
#            dati veri.
#
# Codici d'uscita:
#   0  tutti i file scelti sono su $FAST, uguali alle sorgenti, con il manifest sha256 e la ricevuta
#   1  un controllo fallito (elenco, sorgente, destinazione, copia): le copie gia' verificate restano, nulla si sovrascrive;
#      una copia provvisoria rimasta resta per l'ispezione e blocca quel file nei tentativi successivi
#   2  uso non valido (sha256 dello script diverso o mancante, modo o variabili sbagliate)
#   3  cancello, prima di copiare: un altro job dello storage in esecuzione, oppure coda o quota di $FAST non lette
#   4  autotest fallito sul nodo: nulla e' stato copiato
#   5  fermato dallo spazio: su $FAST resterebbero meno di 10 GiB liberi (prima di copiare, o a meta': le copie gia' verificate
#      restano), oppure la quota non si legge piu' a meta' copia
#
# Invio (solo con la firma di Simone; ID STORAGE-ARCHIVE-FAST-20261216-aN, dopo la parte A):
#   python3 scripts/submit_job.py --id STORAGE-ARCHIVE-FAST-20261216-a1 --agente claude --campagna infra_storage_archive_20261216 \
#     --gpu-ore 0 --script-stdin scripts/slurm/archive_stale_arrays_to_fast.sbatch -- --partition=lrd_all_serial --nodes=1 \
#     --ntasks=1 --cpus-per-task=2 --mem=4G --time=02:00:00 --no-requeue \
#     '--export=ALL,FAST_MODE=copy,EXPECTED_SCRIPT_SHA256=<sha256 del file>,EXPECTED_SHA=<commit>'
# Prova locale (anche sul Mac):  FAST_MODE=selftest bash scripts/slurm/archive_stale_arrays_to_fast.sbatch

set -uo pipefail
export LC_ALL=C

MODE="${FAST_MODE:-dry-run}"
case "$MODE" in dry-run|copy|selftest) ;; *) echo "FAST_MODE non valido: $MODE"; exit 2 ;; esac

# Elenco congelato (job 106486) e scelta, contati sul Mac dalle letture del 16/12/2026 (solo metadati, 12:40-12:53): il job
# li ricontrolla sull'elenco vero e si ferma se non tornano.
LIST_SHA=e389ac1f8417821ecb69d4136df63041fd3176a97895823cf29c116cbb87a394
LIST_FILES=24579
LIST_BYTES=52510454365
SEL_FILES=6576
SEL_BYTES=37094420418
EXCLUDE_TOP=kaifosh

REAL_S_ROOT=/leonardo_scratch/large/userexternal/sbenatti
REAL_W_ROOT=/leonardo_work/IscrB_WearUsFM
REAL_F_ROOT=/leonardo_scratch/fast/IscrB_WearUsFM
REAL_F_FS=/leonardo_scratch/fast
SRC_REL=data/processed
LIST_REL=data/processed_stale_from_scratch_20261216/elenco_congelato.tsv
DEST_REL=wearusfm_archivio_scratch_20261216/data/processed
OUT_REL=wearusfm_runs/results/storage_archive_fast_20261216
TMP_SUFFIX=.__in_copia_20261216
FAST_PROJECT_ID=22147512
FLOOR_KB=10485760         # 10 GiB in kB: spazio che deve restare libero nella quota di progetto di $FAST
CHECK_EVERY_KB=2097152    # 2 GiB in kB: ogni quanto rileggere la quota durante la copia
# Job dello storage che non devono girare insieme a questa copia (nomi dei job o ID logici del submitter).
CAMPAIGN_JOBS='^(STORAGE-ARCHIVE-|STORAGE-RESTORE-|SCRATCH-PRESERVE-|archive_runs_to_work|archive_scratch_to_work|archive_stale_arrays_to_fast|restore_scratch_to_work|preserve_stale_processed)'

if command -v sha256sum >/dev/null 2>&1; then SHA_CMD="sha256sum"; else SHA_CMD="shasum -a 256"; fi
if mv --version >/dev/null 2>&1; then MV_T="-T"; else MV_T=""; fi
if stat -c %s / >/dev/null 2>&1; then STAT_SIZE=(-c '%s'); else STAT_SIZE=(-f '%z'); fi
SELF="$0"

# ----------------------------------------------------------------------------------------------------- funzioni di base

phys() { (cd -P -- "$1" 2>/dev/null && pwd -P); }
under() {  # 0 se la cartella $1 sta fisicamente dentro la cartella $2 (o e' la stessa); 1 se sta altrove o non si legge
  local a b
  a=$(phys "$1"); b=$(phys "$2")
  [ -n "$a" ] && [ -n "$b" ] || return 1
  case "$a/" in "$b"/*) return 0 ;; esac
  return 1
}
REAL_PHYS=()
for _d in /leonardo_work /leonardo_scratch "$REAL_W_ROOT" "$REAL_S_ROOT" "$REAL_F_ROOT"; do
  _p=$(phys "$_d"); if [ -n "$_p" ] && [ "$_p" != / ]; then REAL_PHYS[${#REAL_PHYS[@]}]="$_p"; fi
done
in_real_areas() {  # 0 se il percorso, com'e' scritto o risolto fisicamente (link), sta nelle aree vere di Leonardo
  local p r
  case "$1" in /leonardo*) return 0 ;; esac
  p=$(phys "$1"); [ -n "$p" ] || return 1
  case "$p" in /leonardo*) return 0 ;; esac
  for r in ${REAL_PHYS[@]+"${REAL_PHYS[@]}"}; do case "$p/" in "$r"/*) return 0 ;; esac; done
  return 1
}
selftest_base() {  # dove creare l'albero finto: TMPDIR, oppure /tmp se TMPDIR manca, non esiste o sta nelle aree vere
  local b="${TMPDIR:-/tmp}"
  if [ ! -d "$b" ] || in_real_areas "$b"; then b=/tmp; fi
  printf '%s\n' "$b"
}
size_of() { stat "${STAT_SIZE[@]}" "$1"; }
sha_of() {  # sha256 di un file (64 cifre); 1 se non si calcola
  local h
  [ -f "$1" ] || return 1
  h=$($SHA_CMD < "$1" | cut -d' ' -f1) || return 1
  [ "${#h}" = 64 ] || return 1
  printf '%s\n' "$h"
}
write_new() { ( set -C; cat > "$1" ) 2>/dev/null; }   # scrive lo standard input in un file NUOVO: fallisce se esiste gia'

# Legge l'uscita di `lfs quota -q -p` (percorso, kB usati, quota, limite, ...; il percorso lungo manda a capo la riga) e
# stampa quota - usati. Accetta solo numeri: un valore inaffidabile fra parentesi quadre ("[123]") letto come 0 farebbe
# sembrare libera tutta la quota. Gli usati oltre la quota hanno un asterisco.
quota_free() {
  tr '\n' ' ' | awk '{ if ($2 !~ /^[0-9]+[*]?$/ || $3 !~ /^[0-9]+$/ || $3 + 0 <= 0) exit 1; printf "%.0f\n", $3 - $2 }'
}

# --------------------------------------------------------------------------------------- radici (vere o della prova)

TEST=0
if [ -n "${FAST_TEST_ROOT:-}" ]; then
  TEST=1
  case "$FAST_TEST_ROOT" in /*) ;; *) echo "FAST_TEST_ROOT deve essere un percorso assoluto"; exit 2 ;; esac
  if in_real_areas "$FAST_TEST_ROOT"; then echo "FAST_TEST_ROOT sta nelle aree vere: rifiutato"; exit 2; fi
  S="$FAST_TEST_ROOT/scratch"; W="$FAST_TEST_ROOT/work"; F="$FAST_TEST_ROOT/fast"
  for _d in "$S" "$W" "$F"; do
    if in_real_areas "$_d"; then echo "una radice della prova porta nelle aree vere ($_d): rifiutato"; exit 2; fi
  done
  LIST_SHA="${FAST_TEST_LIST_SHA:-$LIST_SHA}"
  read -r LIST_FILES LIST_BYTES SEL_FILES SEL_BYTES <<< "${FAST_TEST_EXPECT:-$LIST_FILES $LIST_BYTES $SEL_FILES $SEL_BYTES}"
  CHECK_EVERY_KB="${FAST_TEST_CHECK_EVERY_KB:-$CHECK_EVERY_KB}"
  FLOOR_KB="${FAST_TEST_FLOOR_KB:-$FLOOR_KB}"
  # nella prova l'identificativo viene dalla prova: dentro un job vero SLURM_JOB_ID e' lo stesso per tutte le prove
  RUNID="${FAST_TEST_RUNID:-${SLURM_JOB_ID:-prova$$}}"
else
  S="$REAL_S_ROOT"; W="$REAL_W_ROOT"; F="$REAL_F_ROOT"
  RUNID="${SLURM_JOB_ID:-prova$$}"
fi
SRC="$S/$SRC_REL"; LIST="$W/$LIST_REL"; DEST="$F/$DEST_REL"; OUT="$W/$OUT_REL"

free_kb() {  # kB liberi nella quota di progetto di $FAST (quota - usati); 1 se la quota non si legge con certezza
  local n v pid
  if [ "$TEST" = 1 ]; then
    if [ -n "${FAST_TEST_QUOTA_LINE:-}" ]; then printf '%s\n' "$FAST_TEST_QUOTA_LINE" | quota_free; return; fi
    # la k-esima lettura da' il k-esimo valore della sequenza (l'ultimo si ripete); un valore non numerico = lettura fallita
    n=$(cat "$FAST_TEST_ROOT/.letture_quota" 2>/dev/null || echo 0); n=$((n + 1)); echo "$n" > "$FAST_TEST_ROOT/.letture_quota"
    v=$(printf '%s\n' "${FAST_TEST_FREE_KB_SEQ:-999999999999}" | tr ';' '\n' | awk -v n="$n" '{ last = $0; if (NR == n) { print; f = 1 } } END { if (!f) print last }')
    case "$v" in ''|*[!0-9]*) return 1 ;; esac
    echo "$v"; return 0
  fi
  pid=$(lfs project -d "$F" 2>/dev/null | awk 'NR == 1 { print $1 }')
  [ "$pid" = "$FAST_PROJECT_ID" ] || return 1
  lfs quota -q -p "$FAST_PROJECT_ID" "$REAL_F_FS" | quota_free
}

queue_lines() {  # righe "id|nome|stato" dei job attivi dell'utente; 1 se la coda non risponde
  if [ "$TEST" = 1 ]; then
    if [ "${FAST_TEST_RUNNING_FAIL:-0}" = 1 ]; then return 1; fi
    printf '%s\n' "${FAST_TEST_RUNNING:-}" | tr ';' '\n'
    return 0
  fi
  squeue -a -h -u "${USER:-$(id -un)}" -o '%i|%j|%T'
}
# Altri job dello storage in esecuzione o in avvio; quelli in coda e quelli che stanno solo chiudendo non fermano la copia.
campaign_running() {  # stampa "nome (stato)"; 1 se la coda non risponde
  local out
  out=$(queue_lines) || return 1
  printf '%s\n' "$out" | awk -F'|' -v me="${SLURM_JOB_ID:-}" -v camp="$CAMPAIGN_JOBS" '
    NF >= 2 && $1 != me && $2 ~ camp {
      st = (NF >= 3 && $NF != "") ? $NF : "RUNNING"
      if (st != "PENDING" && st != "COMPLETING") print $2 " (" st ")"
    }'
}

# ------------------------------------------------------------------------------------------------ elenco e scelta

# Controlla l'elenco congelato e stampa le righe scelte ("byte<TAB>percorso", nell'ordine dell'elenco). 1 (con il motivo su
# stderr) se l'elenco manca, e' un link, ha un altro sha256, righe o byte diversi da quelli fissati, righe non valide,
# percorsi ripetuti, o se la scelta non ha i file e i byte fissati.
list_selection() {
  local h stats sel n b
  if [ -L "$LIST" ] || [ ! -f "$LIST" ]; then echo "ELENCO assente o non file regolare: $LIST" >&2; return 1; fi
  h=$(sha_of "$LIST") || { echo "ELENCO: sha256 non calcolato" >&2; return 1; }
  if [ "$h" != "$LIST_SHA" ]; then echo "ELENCO: sha256 $h diverso dal fissato $LIST_SHA" >&2; return 1; fi
  # percorsi relativi validi: niente / iniziale, niente componenti vuote, . o .., niente caratteri di controllo o \
  stats=$(awk -F'\t' '
    { if (NF != 2 || $1 !~ /^[0-9]+$/ || $2 == "" || $2 ~ /^\// || $2 ~ /\/\// || $2 ~ /\/$/ || \
          $2 ~ /(^|\/)[.][.]?(\/|$)/ || $2 ~ /[[:cntrl:]]/ || index($2, "\\") > 0) bad++
      n++; b += $1 }
    END { printf "%d %.0f %d\n", n, b, bad + 0 }' "$LIST")
  set -- $stats
  if [ "$3" != 0 ]; then echo "ELENCO: $3 righe non valide" >&2; return 1; fi
  if [ "$1" != "$LIST_FILES" ] || [ "$2" != "$LIST_BYTES" ]; then
    echo "ELENCO: $1 righe e $2 byte, fissati $LIST_FILES e $LIST_BYTES" >&2; return 1
  fi
  if [ -n "$(cut -f2 "$LIST" | sort | uniq -d | head -n 1)" ]; then echo "ELENCO: percorsi ripetuti" >&2; return 1; fi
  sel=$(awk -F'\t' -v ex="$EXCLUDE_TOP" '
    { k = split($2, a, "/"); if (a[1] != ex && (a[k] == "data_int16.npy" || a[k] == "pose_200hz_f16.npy")) print }' "$LIST")
  n=$(printf '%s\n' "$sel" | awk 'NF' | wc -l | tr -d ' ')
  b=$(printf '%s\n' "$sel" | awk -F'\t' 'NF { s += $1 } END { printf "%.0f", s + 0 }')
  if [ "$n" != "$SEL_FILES" ] || [ "$b" != "$SEL_BYTES" ]; then
    echo "SCELTA: $n file e $b byte, fissati $SEL_FILES e $SEL_BYTES" >&2; return 1
  fi
  printf '%s\n' "$sel"
}

dest_base_problem() {  # perche' la radice di $FAST o la cartella d'archivio non sono una destinazione sicura; niente se va bene
  local d
  if [ -L "$F" ] || [ ! -d "$F" ]; then echo "la radice di FAST non e' una cartella: $F"; return 0; fi
  d="$DEST"
  while [ "$d" != "$F" ] && [ "${#d}" -gt "${#F}" ]; do
    if [ -L "$d" ] || { [ -e "$d" ] && [ ! -d "$d" ]; }; then echo "nel percorso dell'archivio c'e' un link o un file: $d"; return 0; fi
    d="${d%/*}"
  done
  return 0
}
link_in_path() {  # 0 se fra la cartella $2 (esclusa) e il percorso $1 (compreso) c'e' gia' un link o qualcosa che non e' una cartella
  local d="$1"
  while [ "${#d}" -gt "${#2}" ]; do
    if [ -L "$d" ] || { [ -e "$d" ] && [ ! -d "$d" ]; }; then return 0; fi
    d="${d%/*}"
  done
  return 1
}
out_problem() {  # perche' le ricevute su $WORK non sono una destinazione sicura; niente se va bene
  local d="$OUT" stop="$W/wearusfm_runs/results"
  if [ -L "$stop" ] || [ ! -d "$stop" ]; then echo "manca la cartella dei risultati su WORK: $stop"; return 0; fi
  while [ "$d" != "$stop" ] && [ "${#d}" -gt "${#stop}" ]; do
    if [ -L "$d" ] || { [ -e "$d" ] && [ ! -d "$d" ]; }; then echo "nel percorso delle ricevute c'e' un link o un file: $d"; return 0; fi
    d="${d%/*}"
  done
  return 0
}

# Stato di sorgenti e destinazioni, solo metadati: una riga "PROBLEMA: ..." per ogni problema, poi l'ultima riga
# "RISULTATO presenti mancanti kB_da_copiare problemi_sorgenti problemi_destinazioni".
scan() {
  local size rel src dst ok=0 todo=0 kb=0 sp=0 dp=0
  while IFS=$'\t' read -r size rel; do
    [ -n "$rel" ] || continue
    src="$SRC/$rel"; dst="$DEST/$rel"
    if [ -L "$src" ] || [ ! -f "$src" ]; then echo "PROBLEMA: SORGENTE NON VALIDA (assente, link o non file regolare): $rel"; sp=$((sp + 1))
    elif [ "$(size_of "$src")" != "$size" ]; then echo "PROBLEMA: SORGENTE CAMBIATA (byte diversi dall'elenco): $rel"; sp=$((sp + 1)); fi
    if [ -L "$dst" ] || { [ -e "$dst" ] && [ ! -f "$dst" ]; }; then echo "PROBLEMA: DESTINAZIONE NON VALIDA: $rel"; dp=$((dp + 1))
    elif [ -f "$dst" ]; then ok=$((ok + 1))
    else todo=$((todo + 1)); kb=$((kb + (size + 1023) / 1024)); fi
    if [ -e "$dst$TMP_SUFFIX" ] || [ -L "$dst$TMP_SUFFIX" ]; then echo "PROBLEMA: COPIA PROVVISORIA RIMASTA: $rel"; dp=$((dp + 1)); fi
  done
  echo "RISULTATO $ok $todo $kb $sp $dp"
}

# --------------------------------------------------------------------------------------------------------- dry-run

main_dryrun() {
  local sel out res free names p np rc=0
  echo "=== dry-run (sola lettura, solo metadati): job ${SLURM_JOB_ID:-nessuno}, $(date '+%Y-%m-%d %H:%M:%S %Z'), $(hostname) ==="
  echo "elenco: $LIST"
  sel=$(list_selection 2>&1) || { printf '%s\n' "$sel"; echo "=== riepilogo (dry-run): ELENCO O SCELTA NON VALIDI; nessuna scrittura ==="; return 1; }
  echo "elenco: sha256, righe ($LIST_FILES) e byte ($LIST_BYTES) come fissati; scelti $SEL_FILES file e $SEL_BYTES byte, come fissati"
  p=$(dest_base_problem); if [ -n "$p" ]; then echo "DESTINAZIONE: $p"; rc=1; fi
  out=$(printf '%s\n' "$sel" | scan)
  np=$(printf '%s\n' "$out" | grep -c '^PROBLEMA: ')
  printf '%s\n' "$out" | grep '^PROBLEMA: ' | head -n 40 | sed 's/^/   /'
  if [ "$np" -gt 40 ]; then echo "   ... e altri $((np - 40))"; fi
  res=$(printf '%s\n' "$out" | sed -n 's/^RISULTATO //p')
  set -- $res
  echo "copie gia' presenti: $1; da copiare: $2 file, $3 kB; sorgenti con problemi: $4; destinazioni con problemi: $5"
  if [ "$4" != 0 ] || [ "$5" != 0 ]; then rc=1; fi
  if free=$(free_kb); then
    echo "quota di progetto di FAST: $free kB liberi; dopo la copia ne resterebbero $((free - $3)) (soglia $FLOOR_KB)"
    if [ $((free - $3)) -lt "$FLOOR_KB" ]; then echo "ATTENZIONE: sotto la soglia: copy si fermerebbe prima di copiare (codice 5)"; fi
  else
    echo "quota di progetto di FAST: non letta con certezza (copy si fermerebbe con il codice 3)"
  fi
  if names=$(campaign_running); then
    if [ -n "$names" ]; then echo "job dello storage in esecuzione ora (copy si fermerebbe con il codice 3):"; printf '%s\n' "$names" | sed 's/^/   /'
    else echo "nessun altro job dello storage in esecuzione ora"; fi
  else echo "coda non letta (copy si fermerebbe con il codice 3)"; fi
  echo "=== riepilogo (dry-run): presenti=$1 da_copiare=$2 problemi_sorgenti=$4 problemi_destinazioni=$5; nessuna scrittura ==="
  return "$rc"
}

# ------------------------------------------------------------------------------------------------------------ copy

main_copy() {
  local self_sha out rc sel res free names p run size rel src dst tmp par kb copied=0 skipped=0 bad=0 stopped=0 since=0
  local remaining n_ok b_ok man_sha outcome code
  echo "=== copy: job $RUNID, $(date '+%Y-%m-%d %H:%M:%S %Z'), $(hostname); commit atteso: ${EXPECTED_SHA:-} ==="
  if [ "$TEST" = 0 ]; then
    if [ -z "${EXPECTED_SCRIPT_SHA256:-}" ]; then echo "USO: manca EXPECTED_SCRIPT_SHA256"; return 2; fi
    self_sha=$(sha_of "$SELF") || { echo "USO: lo script non e' un file leggibile ($SELF): identita' non verificabile"; return 2; }
    if [ "$self_sha" != "$EXPECTED_SCRIPT_SHA256" ]; then echo "USO: sha256 dello script $self_sha diverso dall'atteso $EXPECTED_SCRIPT_SHA256"; return 2; fi
    echo "identita': sha256 dello script $self_sha, come atteso"
    out=$(env -u FAST_TEST_ROOT FAST_MODE=selftest bash "$SELF" 2>&1); rc=$?
    printf '%s\n' "$out" | sed 's/^/   | /'
    if [ "$rc" != 0 ]; then echo "AUTOTEST FALLITO (codice $rc): nulla copiato"; return 4; fi
    echo "autotest riuscito"
  else
    self_sha=$(sha_of "$SELF" 2>/dev/null || echo prova)
  fi
  if ! names=$(campaign_running); then echo "CANCELLO: coda non letta; nulla copiato"; return 3; fi
  if [ -n "$names" ]; then echo "CANCELLO: altro job dello storage in esecuzione: $names; nulla copiato"; return 3; fi
  sel=$(list_selection) || { echo "ELENCO O SCELTA NON VALIDI: nulla copiato"; return 1; }
  p=$(dest_base_problem); if [ -n "$p" ]; then echo "DESTINAZIONE: $p; nulla copiato"; return 1; fi
  p=$(out_problem); if [ -n "$p" ]; then echo "RICEVUTE: $p; nulla copiato"; return 1; fi
  res=$(printf '%s\n' "$sel" | scan | sed -n 's/^RISULTATO //p')
  set -- $res
  remaining="$3"
  if ! free=$(free_kb); then echo "CANCELLO: quota di FAST non letta con certezza; nulla copiato"; return 3; fi
  echo "quota di FAST: $free kB liberi; da copiare $remaining kB; dopo ne resterebbero $((free - remaining)) (soglia $FLOOR_KB)"
  if [ $((free - remaining)) -lt "$FLOOR_KB" ]; then echo "SOGLIA: resterebbero meno di $FLOOR_KB kB su FAST: nulla copiato (codice 5)"; return 5; fi
  mkdir -p -- "$DEST" "$OUT" || { echo "CARTELLE non create: nulla copiato"; return 1; }
  p=$(dest_base_problem); if [ -n "$p" ] || ! under "$DEST" "$F"; then echo "DESTINAZIONE fuori posto dopo la creazione: nulla copiato"; return 1; fi
  run="$OUT/run_$RUNID"
  if ! mkdir -- "$run" 2>/dev/null; then echo "RICEVUTE: la cartella $run esiste gia' o non si crea: nulla copiato"; return 1; fi
  printf '%s\n' "$sel" | write_new "$run/elenco_scelto.tsv" || { echo "RICEVUTE: elenco scelto non scritto"; return 1; }
  echo "copia di $SEL_FILES file (gia' presenti: $1)"
  while IFS=$'\t' read -r size rel; do
    [ -n "$rel" ] || continue
    src="$SRC/$rel"; dst="$DEST/$rel"; tmp="$dst$TMP_SUFFIX"; kb=$(( (size + 1023) / 1024 ))
    if [ -L "$src" ] || [ ! -f "$src" ]; then echo "SORGENTE NON VALIDA (assente, link o non file regolare): $rel"; bad=$((bad + 1)); continue; fi
    if [ "$(size_of "$src")" != "$size" ]; then echo "SORGENTE CAMBIATA (byte diversi dall'elenco): $rel"; bad=$((bad + 1)); continue; fi
    if [ -L "$dst" ] || { [ -e "$dst" ] && [ ! -f "$dst" ]; }; then echo "DESTINAZIONE NON VALIDA: $rel"; bad=$((bad + 1)); continue; fi
    if [ -e "$tmp" ] || [ -L "$tmp" ]; then echo "COPIA PROVVISORIA RIMASTA (non toccata): $rel"; bad=$((bad + 1)); continue; fi
    if [ -f "$dst" ]; then
      if cmp -s -- "$src" "$dst"; then skipped=$((skipped + 1)); continue; fi
      echo "DESTINAZIONE DIVERSA dalla sorgente (non sovrascritta): $rel"; bad=$((bad + 1)); continue
    fi
    if [ "$since" -ge "$CHECK_EVERY_KB" ]; then
      since=0
      if ! free=$(free_kb); then echo "QUOTA di FAST non letta a meta' copia: fermo qui (codice 5)"; stopped=1; break; fi
      if [ $((free - remaining)) -lt "$FLOOR_KB" ]; then
        echo "SOGLIA: FAST $free kB liberi, ancora da copiare $remaining kB: fermo qui (codice 5)"; stopped=1; break
      fi
    fi
    par="${dst%/*}"
    if link_in_path "$par" "$DEST" || ! mkdir -p -- "$par" || ! under "$par" "$DEST"; then
      echo "CARTELLA fuori dall'archivio o non creata (link nel percorso?): $rel"; bad=$((bad + 1)); continue
    fi
    if ! cp -p -- "$src" "$tmp"; then echo "COPIA FALLITA (l'eventuale copia provvisoria resta): $rel"; bad=$((bad + 1)); continue; fi
    if [ -L "$tmp" ] || [ ! -f "$tmp" ] || [ "$(size_of "$tmp")" != "$size" ] || ! cmp -s -- "$src" "$tmp"; then
      echo "COPIA DIVERSA dalla sorgente (copia provvisoria lasciata per l'ispezione): $rel"; bad=$((bad + 1)); continue
    fi
    if [ -e "$dst" ] || [ -L "$dst" ]; then echo "DESTINAZIONE COMPARSA durante la copia (copia provvisoria lasciata): $rel"; bad=$((bad + 1)); continue; fi
    if ! mv $MV_T -- "$tmp" "$dst"; then echo "RINOMINA FALLITA (copia provvisoria lasciata): $rel"; bad=$((bad + 1)); continue; fi
    # la rinomina nella stessa cartella non cambia il contenuto, gia' confrontato: qui bastano tipo e byte
    if [ -e "$tmp" ] || [ -L "$dst" ] || [ ! -f "$dst" ] || [ "$(size_of "$dst")" != "$size" ]; then echo "STATO FINALE INATTESO: $rel"; bad=$((bad + 1)); continue; fi
    copied=$((copied + 1)); since=$((since + kb)); remaining=$((remaining - kb))
  done <<< "$sel"
  # manifest delle copie presenti (verificate in questo tentativo o in uno precedente), nell'ordine dell'elenco scelto
  printf '%s\n' "$sel" | awk -F'\t' 'NF { print $2 }' | while IFS= read -r rel; do
    if [ -f "$DEST/$rel" ] && [ ! -L "$DEST/$rel" ]; then printf '%s\0' "$rel"; fi
  done | (cd "$DEST" && xargs -0 -r $SHA_CMD) | write_new "$run/sha256_copie.txt" || { echo "RICEVUTE: manifest sha256 non scritto"; bad=$((bad + 1)); }
  n_ok=$(wc -l < "$run/sha256_copie.txt" 2>/dev/null | tr -d ' ')
  b_ok=$(awk '{ print substr($0, 67) }' "$run/sha256_copie.txt" 2>/dev/null | while IFS= read -r rel; do size_of "$DEST/$rel"; done | awk '{ s += $1 } END { printf "%.0f", s + 0 }')
  man_sha=$(sha_of "$run/sha256_copie.txt" || echo nessuno)
  if [ "$bad" != 0 ]; then outcome="CON PROBLEMI"; code=1
  elif [ "$stopped" != 0 ]; then outcome="FERMATA DALLO SPAZIO"; code=5
  elif [ "${n_ok:-0}" = "$SEL_FILES" ] && [ "$b_ok" = "$SEL_BYTES" ]; then outcome="COMPLETA"; code=0
  else outcome="INCOMPLETA SENZA MOTIVO NOTO"; code=1; fi
  free=$(free_kb 2>/dev/null || echo "non letta")
  {
    echo "job: $RUNID su $(hostname), $(date '+%Y-%m-%d %H:%M:%S %Z'); commit atteso: ${EXPECTED_SHA:-}; sha256 dello script: $self_sha"
    echo "elenco congelato: $LIST; sha256 $LIST_SHA; $LIST_FILES righe, $LIST_BYTES byte"
    echo "scelti: $SEL_FILES file, $SEL_BYTES byte (array data_int16.npy e pose_200hz_f16.npy, tranne $EXCLUDE_TOP)"
    echo "destinazione: $DEST"
    echo "in questo tentativo: copiati e verificati $copied; gia' presenti e uguali $skipped; problemi $bad"
    echo "copie presenti in tutto: ${n_ok:-0} file, $b_ok byte; manifest sha256_copie.txt: sha256 $man_sha"
    echo "quota di FAST alla fine: $free kB liberi"
    echo "esito: $outcome (codice $code)"
  } | write_new "$run/ricevuta.txt" || { echo "RICEVUTE: ricevuta non scritta"; code=1; }
  sed 's/^/   /' "$run/ricevuta.txt" 2>/dev/null
  echo "=== riepilogo (copy): copiati=$copied gia_presenti=$skipped problemi=$bad presenti_in_tutto=${n_ok:-0} su $SEL_FILES; esito $outcome; $(date '+%H:%M:%S') ==="
  return "$code"
}

# ------------------------------------------------------------------------------------------------------- autotest

ST_PASS=0; ST_FAIL=0; ST_RC=0; ST_OUT=""; ST_N=0
st_ok() { ST_PASS=$((ST_PASS + 1)); echo "  ok       $1"; }
st_ko() { ST_FAIL=$((ST_FAIL + 1)); echo "  FALLITO  $1"; printf '%s\n' "$ST_OUT" | tail -n 8 | sed 's/^/           | /'; }
st_rc() { if [ "$ST_RC" = "$1" ]; then st_ok "$2 (codice $ST_RC)"; else st_ko "$2: codice $ST_RC, atteso $1"; fi; }
st_check() { local d="$1"; shift; if "$@"; then st_ok "$d"; else st_ko "$d"; fi; }
st_has() { case "$ST_OUT" in *"$1"*) return 0 ;; esac; return 1; }

# albero finto: sorgenti ("percorso:byte", una per riga), elenco congelato come quello del job 106486 (byte<TAB>percorso,
# ordinato per percorso), radici. T_SEL: i file che la scelta deve prendere, uno per riga.
T_FILES="emg2qwerty/u1/s1/data_int16.npy:300
emg2qwerty/u1/s1/metadata.json:20
emg2qwerty/u1/s2/data_int16.npy:5000
hyser/h 2/s1/data_int16.npy:700
kaifosh/k1/s1/data_int16.npy:900
kaifosh/k1/s1/metadata.json:15
emg2pose_pose/p1/s1/pose_200hz_f16.npy:1200
emg2pose_pose/p1/s1/pose_valid.npy:60
emg2pose_pose/p1/s1/pose_meta.json:30
emg2pose/p1/s1/data_int16.npy:2500
emg2pose/p1/s1/metadata.json:25"
T_SEL="emg2qwerty/u1/s1/data_int16.npy
emg2qwerty/u1/s2/data_int16.npy
hyser/h 2/s1/data_int16.npy
emg2pose_pose/p1/s1/pose_200hz_f16.npy
emg2pose/p1/s1/data_int16.npy"

st_build() {  # $1 = radice della prova: albero nuovo
  local t="$1" spec rel n
  rm -rf -- "$t/scratch" "$t/work" "$t/fast" "$t/.letture_quota"
  mkdir -p "$t/scratch/$SRC_REL" "$t/work/wearusfm_runs/results" "$t/fast" "$t/work/${LIST_REL%/*}"
  printf '%s\n' "$T_FILES" | while IFS= read -r spec; do
    rel="${spec%:*}"; n="${spec##*:}"
    mkdir -p "$t/scratch/$SRC_REL/${rel%/*}"
    awk -v n="$n" -v r="$rel" 'BEGIN { for (i = 0; i < n; i++) printf "%c", 65 + (i * 7 + length(r)) % 26 }' > "$t/scratch/$SRC_REL/$rel"
  done
  st_list "$t" > "$t/work/$LIST_REL"
}
st_list() {  # elenco "byte<TAB>percorso" di tutti i file sotto le sorgenti della prova, ordinato per percorso
  (cd "$1/scratch/$SRC_REL" && find . -type f | sed 's|^\./||' | sort | while IFS= read -r rel; do printf '%s\t%s\n' "$(size_of "$rel")" "$rel"; done)
}
st_env() {  # "sha256|righe byte scelti byte_scelti" dell'elenco della prova com'e' ora (calcolati dall'elenco, non dalle sorgenti)
  local t="$1" h
  h=$(sha_of "$t/work/$LIST_REL")
  printf '%s|' "$h"
  ST_SELSET="$T_SEL" awk -F'\t' '
    BEGIN { n = split(ENVIRON["ST_SELSET"], a, "\n"); for (i = 1; i <= n; i++) s[a[i]] = 1 }
    { lf++; lb += $1; if ($2 in s) { sf++; sb += $1 } }
    END { printf "%d %.0f %d %.0f\n", lf, lb, sf, sb }' "$t/work/$LIST_REL"
}
st_run() {  # $1 = radice, $2 = modo, poi assegnazioni extra (VAR=valore); risultato in ST_RC e ST_OUT
  local t="$1" m="$2" e; shift 2
  e=$(st_env "$t"); ST_N=$((ST_N + 1))
  ST_OUT=$(env FAST_TEST_ROOT="$t" FAST_MODE="$m" FAST_TEST_LIST_SHA="${e%%|*}" FAST_TEST_EXPECT="${e#*|}" \
    FAST_TEST_RUNID="t$(printf '%04d' "$ST_N")" "$@" bash "$SELF" 2>&1); ST_RC=$?
}
st_same_sel() {  # 0 se ogni file scelto e' copiato uguale e nient'altro e' sotto l'archivio della prova
  local t="$1" rel n
  while IFS= read -r rel; do cmp -s -- "$t/scratch/$SRC_REL/$rel" "$t/fast/$DEST_REL/$rel" || return 1; done <<< "$T_SEL"
  n=$(cd "$t/fast/$DEST_REL" && find . -type f | wc -l | tr -d ' ')
  [ "$n" = "$(printf '%s\n' "$T_SEL" | wc -l | tr -d ' ')" ]
}
st_count_files() { if [ -d "$1" ]; then find "$1" -type f | wc -l | tr -d ' '; else echo 0; fi; }
st_tree_sha() { (cd "$1" && find . -type f -print0 | sort -z | xargs -0 -r $SHA_CMD) | $SHA_CMD | cut -d' ' -f1; }
st_last_run() { ls -d "$1/work/$OUT_REL"/run_t* 2>/dev/null | sort | tail -n 1; }   # identificativi t0001, t0002, ...

selftest_main() {
  local base T s1 s2 d out rels
  base=$(selftest_base)
  T=$(mktemp -d "$base/fast_selftest.XXXXXX") || { echo "AUTOTEST: cartella non creata in $base"; return 1; }
  if in_real_areas "$T"; then echo "AUTOTEST: la cartella della prova sta nelle aree vere: fermo"; return 1; fi
  echo "AUTOTEST in $T ($(uname -s), bash $BASH_VERSION, $SHA_CMD, mv ${MV_T:-senza -T})"
  echo "AUTOTEST dello script con sha256 $(sha_of "$SELF" || echo 'non calcolato')"

  echo "- 1. percorso normale"
  st_build "$T"; s1=$(st_tree_sha "$T/scratch")
  st_run "$T" dry-run; st_rc 0 "dry-run su albero nuovo"
  st_check "dry-run: scelti 5 file" st_has "scelti 5 file"
  st_check "dry-run: da copiare 5 file" st_has "da copiare: 5 file"
  st_check "dry-run: niente scritto nell'archivio" [ "$(st_count_files "$T/fast")" = 0 ]
  st_check "dry-run: niente scritto nelle ricevute" [ ! -e "$T/work/$OUT_REL" ]
  st_run "$T" copy; st_rc 0 "copy su albero nuovo"
  st_check "copy: ogni array scelto copiato uguale, nient'altro nell'archivio" st_same_sel "$T"
  st_check "copy: array di kaifosh non copiato" [ ! -e "$T/fast/$DEST_REL/kaifosh/k1/s1/data_int16.npy" ]
  st_check "copy: sidecar non copiati" [ ! -e "$T/fast/$DEST_REL/emg2qwerty/u1/s1/metadata.json" ]
  st_check "copy: percorso con uno spazio copiato" [ -f "$T/fast/$DEST_REL/hyser/h 2/s1/data_int16.npy" ]
  st_check "copy: sorgenti invariate" [ "$(st_tree_sha "$T/scratch")" = "$s1" ]
  d=$(st_last_run "$T")
  st_check "copy: ricevuta COMPLETA" grep -q "esito: COMPLETA (codice 0)" "$d/ricevuta.txt"
  st_check "copy: manifest con 5 righe" [ "$(wc -l < "$d/sha256_copie.txt" | tr -d ' ')" = 5 ]
  st_check "copy: manifest uguale agli sha256 delle sorgenti" [ "$( (cd "$T/scratch/$SRC_REL" && awk '{ print substr($0, 67) }' "$d/sha256_copie.txt" | tr '\n' '\0' | xargs -0 $SHA_CMD) )" = "$(cat "$d/sha256_copie.txt")" ]
  st_check "copy: elenco scelto con 5 righe" [ "$(wc -l < "$d/elenco_scelto.tsv" | tr -d ' ')" = 5 ]
  st_check "copy: nessuna copia provvisoria rimasta" [ -z "$(find "$T/fast" -name "*$TMP_SUFFIX")" ]
  st_run "$T" copy; st_rc 0 "copy ripetuto"
  st_check "copy ripetuto: tutto gia' presente" st_has "copiati=0 gia_presenti=5 problemi=0"
  st_check "copy ripetuto: ricevuta in una cartella nuova" [ "$(ls -d "$T/work/$OUT_REL"/run_* | wc -l | tr -d ' ')" = 2 ]

  echo "- 2. elenco e scelta"
  st_build "$T"
  ST_OUT=$(env FAST_TEST_ROOT="$T" FAST_MODE=copy FAST_TEST_LIST_SHA=0000000000000000000000000000000000000000000000000000000000000000 \
    FAST_TEST_EXPECT="$(st_env "$T" | cut -d'|' -f2)" bash "$SELF" 2>&1); ST_RC=$?
  st_rc 1 "sha256 dell'elenco diverso"; st_check "sha256 diverso: nulla scritto" [ "$(st_count_files "$T/fast")" = 0 ]
  ST_OUT=$(env FAST_TEST_ROOT="$T" FAST_MODE=copy FAST_TEST_LIST_SHA="$(st_env "$T" | cut -d'|' -f1)" FAST_TEST_EXPECT="11 0 5 0" bash "$SELF" 2>&1); ST_RC=$?
  st_rc 1 "righe e byte dell'elenco diversi dai fissati"
  printf '7\temg2qwerty/../x/data_int16.npy\n' >> "$T/work/$LIST_REL"
  st_run "$T" copy; st_rc 1 "riga con .. nell'elenco"; st_check "riga con ..: nulla scritto" [ "$(st_count_files "$T/fast")" = 0 ]
  st_build "$T"; printf '7\t/assoluto/data_int16.npy\n' >> "$T/work/$LIST_REL"
  st_run "$T" copy; st_rc 1 "percorso assoluto nell'elenco"
  st_build "$T"; tail -n 1 "$T/work/$LIST_REL" >> "$T/work/$LIST_REL"
  st_run "$T" copy; st_rc 1 "percorso ripetuto nell'elenco"
  st_build "$T"; printf 'x\temg2qwerty/u9/s9/data_int16.npy\n' >> "$T/work/$LIST_REL"
  st_run "$T" copy; st_rc 1 "byte non numerici nell'elenco"
  st_build "$T"; mv "$T/work/$LIST_REL" "$T/work/elenco_vero.tsv"; ln -s "$T/work/elenco_vero.tsv" "$T/work/$LIST_REL"
  st_run "$T" dry-run; st_rc 1 "elenco che e' un link"

  echo "- 3. sorgenti"
  st_build "$T"; mv "$T/scratch/$SRC_REL/emg2qwerty/u1/s2/data_int16.npy" "$T/scratch/$SRC_REL/emg2qwerty/u1/s2/spostato"
  st_run "$T" dry-run; st_rc 1 "dry-run con una sorgente assente"
  st_run "$T" copy; st_rc 1 "copy con una sorgente assente"
  st_check "sorgente assente: le altre 4 copiate" [ "$(st_count_files "$T/fast")" = 4 ]
  st_check "sorgente assente: ricevuta CON PROBLEMI" grep -q "esito: CON PROBLEMI" "$(st_last_run "$T")/ricevuta.txt"
  st_build "$T"; printf 'Z' >> "$T/scratch/$SRC_REL/hyser/h 2/s1/data_int16.npy"
  st_run "$T" copy; st_rc 1 "sorgente cambiata (byte)"
  st_check "sorgente cambiata: non copiata" [ ! -e "$T/fast/$DEST_REL/hyser/h 2/s1/data_int16.npy" ]
  st_build "$T"; mv "$T/scratch/$SRC_REL/emg2pose/p1/s1/data_int16.npy" "$T/fuori.npy"
  ln -s "$T/fuori.npy" "$T/scratch/$SRC_REL/emg2pose/p1/s1/data_int16.npy"
  st_run "$T" copy; st_rc 1 "sorgente che e' un link"
  st_check "sorgente link: non seguita" [ ! -e "$T/fast/$DEST_REL/emg2pose/p1/s1/data_int16.npy" ]
  rm -f -- "$T/fuori.npy"

  echo "- 4. destinazioni"
  st_build "$T"; mkdir -p "$T/fast/$DEST_REL/emg2qwerty/u1/s1"; printf 'altro' > "$T/fast/$DEST_REL/emg2qwerty/u1/s1/data_int16.npy"
  st_run "$T" copy; st_rc 1 "copia gia' presente e diversa"
  st_check "copia diversa: non sovrascritta" [ "$(cat "$T/fast/$DEST_REL/emg2qwerty/u1/s1/data_int16.npy")" = altro ]
  st_build "$T"; mkdir -p "$T/fast/$DEST_REL/emg2pose_pose/p1/s1"; printf 'mezza' > "$T/fast/$DEST_REL/emg2pose_pose/p1/s1/pose_200hz_f16.npy$TMP_SUFFIX"
  st_run "$T" copy; st_rc 1 "copia provvisoria rimasta"
  st_check "copia provvisoria: non toccata" [ "$(cat "$T/fast/$DEST_REL/emg2pose_pose/p1/s1/pose_200hz_f16.npy$TMP_SUFFIX")" = mezza ]
  st_check "copia provvisoria: quel file non copiato" [ ! -e "$T/fast/$DEST_REL/emg2pose_pose/p1/s1/pose_200hz_f16.npy" ]
  st_build "$T"; mkdir -p "$T/fast/$DEST_REL" "$T/altrove"; ln -s "$T/altrove" "$T/fast/$DEST_REL/emg2qwerty"
  st_run "$T" copy; st_rc 1 "link dentro l'archivio"
  st_check "link dentro l'archivio: niente scritto dietro il link, nemmeno cartelle" [ -z "$(ls -A "$T/altrove")" ]
  st_check "link dentro l'archivio: gli altri tre copiati" [ "$(st_count_files "$T/fast")" = 3 ]
  rm -rf -- "$T/altrove"
  st_build "$T"; mkdir -p "$T/altrove2"; mkdir -p "$T/fast/${DEST_REL%%/*}"; ln -s "$T/altrove2" "$T/fast/${DEST_REL%%/*}/data"
  st_run "$T" copy; st_rc 1 "link nel percorso della cartella d'archivio"
  st_check "link nel percorso: niente scritto dietro il link, nemmeno cartelle" [ -z "$(ls -A "$T/altrove2")" ]
  st_run "$T" dry-run; st_rc 1 "dry-run con un link nel percorso della cartella d'archivio"
  rm -rf -- "$T/altrove2"
  st_build "$T"; mkdir -p "$T/work/$OUT_REL"; mkdir "$T/work/$OUT_REL/run_fisso"
  st_run "$T" copy FAST_TEST_RUNID=fisso
  st_rc 1 "cartella delle ricevute di questo job gia' presente"
  st_check "ricevute gia' presenti: nulla copiato" [ "$(st_count_files "$T/fast")" = 0 ]

  echo "- 5. spazio e quota"
  st_build "$T"; st_run "$T" copy FAST_TEST_FLOOR_KB=1000 FAST_TEST_FREE_KB_SEQ=1005
  st_rc 5 "spazio insufficiente prima di copiare"; st_check "spazio insufficiente: nulla copiato" [ "$(st_count_files "$T/fast")" = 0 ]
  st_build "$T"; st_run "$T" copy FAST_TEST_FLOOR_KB=1000 FAST_TEST_CHECK_EVERY_KB=1 "FAST_TEST_FREE_KB_SEQ=2000;2000;1001"
  st_rc 5 "spazio che finisce a meta' copia"
  st_check "a meta': due file copiati e verificati" [ "$(st_count_files "$T/fast")" = 2 ]
  st_check "a meta': ricevuta FERMATA DALLO SPAZIO" grep -q "esito: FERMATA DALLO SPAZIO (codice 5)" "$(st_last_run "$T")/ricevuta.txt"
  st_run "$T" copy; st_rc 0 "nuovo tentativo con spazio"
  st_check "nuovo tentativo: due gia' presenti, tre copiati" st_has "copiati=3 gia_presenti=2 problemi=0"
  st_check "nuovo tentativo: tutto uguale" st_same_sel "$T"
  st_build "$T"; st_run "$T" copy FAST_TEST_FREE_KB_SEQ=x; st_rc 3 "quota non letta prima di copiare"
  st_check "quota non letta: nulla copiato" [ "$(st_count_files "$T/fast")" = 0 ]
  st_build "$T"; st_run "$T" copy FAST_TEST_FLOOR_KB=1000 FAST_TEST_CHECK_EVERY_KB=1 "FAST_TEST_FREE_KB_SEQ=999999;999999;x"
  st_rc 5 "quota non letta a meta' copia"
  st_check "quota non letta a meta': due file copiati" [ "$(st_count_files "$T/fast")" = 2 ]
  st_check "quota non letta a meta': il motivo e' la quota" st_has "QUOTA di FAST non letta a meta' copia"
  st_build "$T"; st_run "$T" copy
  st_check "soglia vera (10 GiB) con la quota finta predefinita: copia completa" [ "$ST_RC" = 0 ]
  out=$(printf '/leonardo_scratch/fast\n                1022449200  1073741824       0       - 6069355       0       0       -\n' | quota_free)
  st_check "quota vera di FAST del 16/12 18:05: 51292624 kB liberi" [ "$out" = 51292624 ]
  out=$(printf '/leonardo_scratch/fast [1022449200] 1073741824 0 - 6069355 0 0 -\n' | quota_free); st_check "valore fra parentesi quadre rifiutato" [ -z "$out" ]
  out=$(printf '/leonardo_scratch/fast 1073741900* 1073741824 0 - 1 0 0 -\n' | quota_free); st_check "usati oltre la quota: liberi negativi" [ "$out" = -76 ]

  echo "- 6. cancello"
  st_build "$T"; st_run "$T" copy "FAST_TEST_RUNNING=1|STORAGE-ARCHIVE-20261216-a1|RUNNING"; st_rc 3 "archivio su WORK in esecuzione"
  st_check "cancello: nulla copiato" [ "$(st_count_files "$T/fast")" = 0 ]
  st_run "$T" copy "FAST_TEST_RUNNING=2|SCRATCH-PRESERVE-COPY-20261216|RUNNING"; st_rc 3 "copia di conservazione in esecuzione"
  st_run "$T" copy FAST_TEST_RUNNING_FAIL=1; st_rc 3 "coda non letta"
  st_run "$T" copy "FAST_TEST_RUNNING=3|STORAGE-RESTORE-SWAP-20261210-g1-a1|PENDING;4|CONTRAST-49K-C0-39237-20261216|RUNNING"
  st_rc 0 "scambio in coda e job di un'altra linea in esecuzione: la copia procede"
  st_build "$T"; st_run "$T" copy SLURM_JOB_ID=77 "FAST_TEST_RUNNING=77|STORAGE-ARCHIVE-FAST-20261216-a1|RUNNING"
  st_rc 0 "il job stesso non ferma la copia"

  echo "- 7. uso"
  ST_OUT=$(env FAST_MODE=nessuno bash "$SELF" 2>&1); ST_RC=$?; st_rc 2 "modo non valido"
  ST_OUT=$(env FAST_TEST_ROOT=relativo FAST_MODE=dry-run bash "$SELF" 2>&1); ST_RC=$?; st_rc 2 "radice della prova relativa"
  if [ -e /leonardo_work ] || [ -e /leonardo_scratch ]; then
    echo "  (aree vere presenti: le prove d'identita' in modo vero non girano qui)"
  else
    ST_OUT=$(env -u FAST_TEST_ROOT -u EXPECTED_SCRIPT_SHA256 FAST_MODE=copy bash "$SELF" 2>&1); ST_RC=$?; st_rc 2 "copy senza EXPECTED_SCRIPT_SHA256"
    ST_OUT=$(env -u FAST_TEST_ROOT FAST_MODE=copy EXPECTED_SCRIPT_SHA256=0000 bash "$SELF" 2>&1); ST_RC=$?; st_rc 2 "copy con lo sha256 sbagliato"
    ST_OUT=$(env -u FAST_TEST_ROOT FAST_MODE=copy EXPECTED_SCRIPT_SHA256="$(sha_of "$SELF")" bash -s < "$SELF" 2>&1); ST_RC=$?
    st_rc 2 "copy con lo script letto da stdin"
  fi

  echo "AUTOTEST: $ST_PASS controlli riusciti, $ST_FAIL falliti"
  if [ "$ST_FAIL" = 0 ]; then rm -rf -- "$T"; return 0; fi
  echo "AUTOTEST: cartella della prova lasciata per l'ispezione: $T"
  return 1
}

# ------------------------------------------------------------------------------------------------------------- avvio

case "$MODE" in
  selftest)
    if [ "$TEST" = 1 ]; then echo "selftest non si avvia dentro una prova"; exit 2; fi
    selftest_main; exit $? ;;
  dry-run) main_dryrun; exit $? ;;
  copy) main_copy; exit $? ;;
esac
