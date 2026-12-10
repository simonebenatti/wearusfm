#!/bin/bash
#SBATCH -A IscrB_WearUsFM
#SBATCH -p lrd_all_serial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH -J restore_scratch_to_work
#SBATCH -o /leonardo_work/IscrB_WearUsFM/wearusfm_runs/logs/restore_scratch_to_work_%j.out
#SBATCH -e /leonardo_work/IscrB_WearUsFM/wearusfm_runs/logs/restore_scratch_to_work_%j.out

# Ritorno verificato da $SCRATCH a $WORK di nove cartelle che oggi esistono SOLO su $SCRATCH e a cui si arriva anche da
# $WORK attraverso un link allo stesso percorso relativo (piano del 10/12/2026, results/infra/scratch_plan_20261210/).
# Motivo: la guida CINECA cancella da $SCRATCH i file non usati da 40 giorni e sanziona l'uso di `touch` per allungare
# la conservazione (verificato alla fonte il 04/12/2026, results/infra/scratch_refresh_20261204/LEGGIMI.md): i giri di
# rinfresco non si fanno piu', quindi cio' che non si puo' rifare deve tornare su un'area permanente.
#
# Elenco CHIUSO (ALL_SPECS qui sotto):
#   - le cinque cartelle copiate su $SCRATCH il 02/12/2026 (job 65934853; Simone ha poi tolto gli originali da $WORK
#     lasciando un link): quattro `contrastive_*_20261118` della linea 3 e `finetune15_20261105` della linea 2;
#   - le quattro cartelle di feature di sonda di ottobre dentro `passo6`, spostate il 06/11/2026 (job 63695632).
# Per ogni voce sono fissati i file attesi (quelli dei due job che le hanno portate su $SCRATCH) e, dove sono noti, i
# byte: se la sorgente non li ha piu' (file cancellati dalla pulizia) o ne ha di nuovi (un job ci ha scritto attraverso
# il link) lo script si ferma prima di copiare e serve una decisione. Il confronto si fa all'inizio del job e di nuovo
# subito prima di copiare ogni voce.
#
# Tre modi, scelti con RESTORE_MODE:
#   dry-run (predefinito): solo letture. Stato di ogni voce, testo dei link, manifest storici, spazio, quota, job attivi.
#   copy:  per ogni voce copia la sorgente in una cartella provvisoria ACCANTO al link su $WORK
#          (`<percorso>.__copia_work_20261210`) con `cp -R -p` (modi e date copiati, non riverificati file per file), e
#          la verifica: elenco dei file regolari, dimensioni, albero delle cartelle e sha256 di OGNI file; la copia deve
#          contenere solo file regolari e cartelle. La sorgente viene riletta per intero (elenco, albero, sha256, assenza
#          di link e file speciali) anche DOPO la copia: se intanto e' cambiata, la copia non viene dichiarata
#          verificata. Per le quattro cartelle di `passo6` la sorgente deve anche coincidere con il manifest sha256
#          scritto dal job del 06/11: se quel manifest manca o elenca altri file, la copia non parte. Non parte nemmeno
#          se da copiare ci sono piu' di 50 GiB (la stima dei tempi vale per 34,8 GiB) o se la quota di progetto non si
#          legge con certezza; tetto e soglia si ricontrollano voce per voce con i byte della sorgente letti in quel
#          momento, rispetto alla quota letta all'inizio del job (non riletta).
#          NON cambia nessun percorso: link e sorgente restano come sono, quindi non interferisce con i job.
#          Rifiuta solo se un altro job di questa campagna e' in esecuzione.
#   swap:  per ogni voce gia' copiata ricontrolla ricevuta, copia e sorgente contro i manifest della copia (elenco dei
#          file, dimensioni, albero delle cartelle, sha256, assenza di link e file speciali; NON modi, date, proprietari
#          e attributi estesi: se cambiano sulla sorgente dopo la copia, la copia resta com'era uscita da `cp`), poi
#          sostituisce il link su $WORK con la cartella vera (due rinomine: il link va in `$OUT/vecchi_link/`, la copia
#          prende il nome definitivo). Rifiuta se un altro job dell'utente e' attivo (in esecuzione, in avvio o in
#          coda): molti script del progetto registrano inode, device e ctime degli ingressi e si fermerebbero se il
#          percorso cambiasse sotto di loro. Il cancello si controlla due volte: subito e dopo i controlli costosi.
# La sorgente su $SCRATCH non viene MAI rinominata, modificata o rimossa; ricevute e manifest definitivi si creano solo
# se non esistono (mai sovrascritti); niente `touch`; lo script non cancella nulla sui percorsi veri. Ogni rinomina e
# la copia sono precedute dal controllo che la destinazione non esista: resta l'istante fra il controllo e l'operazione.
# Se proprio li' un altro processo crea quel nome: la rinomina del link sostituisce un file o un link, quella della copia
# una cartella VUOTA; se il nome e' quello della copia provvisoria ed e' una cartella o un link a una cartella, `cp` copia
# la' dentro (i confronti successivi lo scoprono e la copia non viene dichiarata verificata, ma la scrittura e' gia'
# avvenuta).
# Un controllo fallito ferma il job con un codice diverso da zero e lascia tutto dov'e' per l'ispezione: nessun retry
# automatico, serve una nuova decisione. I file di lavoro di ogni job stanno in `$OUT/tentativi/<job>/`: un tentativo
# fermato prima della copia non lascia nulla che blocchi il successivo.
#
# Prima di toccare i dati veri, `copy` e `swap` rieseguono questo stesso file con RESTORE_MODE=selftest: l'intera
# sequenza (copia, verifiche, alterazioni che devono essere scoperte, cancelli dei job, scambio, interruzioni,
# ripristino) gira in una cartella finta sotto $TMPDIR (sotto /tmp se TMPDIR manca, non esiste o sta nelle aree vere) con gli
# strumenti del nodo; se un solo controllo fallisce il job esce con 4.
#
# Altre variabili:
#   RESTORE_ITEMS=nome1:nome2        sottoinsieme dell'elenco chiuso (ultimo componente del percorso); nomi separati da
#                                    due punti (o da virgole, ma NON con `sbatch --export`, dove la virgola separa le
#                                    variabili). Predefinito: tutte.
#   RESTORE_SWAP_IGNORE_PREFIXES=p1:p2  solo per swap: PREFISSI letterali dei nomi dei job attivi che l'operatore
#                                    dichiara estranei alle voci scelte (finiscono nella ricevuta), separati da due
#                                    punti. Un job e' estraneo solo se il suo nome COMINCIA con uno dei prefissi. Ogni
#                                    prefisso: almeno 4 caratteri fra lettere, cifre, `_`, `.` e `-`; altrimenti il job
#                                    esce con 2. Non sono espressioni regolari, dove un `|` o un'ancora mancante
#                                    allargano il cancello senza che si veda. Predefinito: nessuno, ogni job blocca.
#                                    I job di questa campagna (STORAGE-RESTORE-*) bloccano sempre.
#   RESTORE_SWAP_SOURCE=ignore       solo per swap: non controlla la sorgente. Serve se la pulizia ha gia' cancellato
#                                    file su $SCRATCH DOPO una copia verificata. Predefinito: require.
#   RESTORE_REF_MANIFEST=ifpresent   solo per copy: copia le cartelle di `passo6` anche se il manifest del 06/11 manca
#                                    (il confronto con il 06/11 allora non si fa). Predefinito: require.
#   EXPECTED_SCRIPT_SHA256=<sha256>  sha256 del file approvato. OBBLIGATORIO per copy e swap: il job calcola lo sha256
#                                    del file che sta eseguendo e, se e' diverso, esce con 2 senza fare nulla.
#   EXPECTED_SHA=<commit>            commit del repo da cui viene lo script: finisce nel log e nelle ricevute.
# Codici d'uscita: 0 riuscito; 1 controllo fallito; 2 uso non valido (anche: sha256 dello script diverso dall'atteso, e
# copy o swap con lo script letto da stdin, che non ha un file di cui calcolare lo sha256); 3 rifiutato dal cancello dei
# job (nessun percorso e' cambiato); 4 autotest fallito o impossibile (nulla e' cambiato). Altri codici (137, 143, ...):
# job interrotto dal sistema; si leggono il log e lo stato delle voci con il dry-run.
#
# Uso (dal Mac, con il submitter comune; lo script va a sbatch su stdin):
#   python3 scripts/submit_job.py --id <ID> --agente claude --campagna infra_storage_20261210 --gpu-ore 0 \
#     --script-stdin scripts/slurm/restore_scratch_to_work.sbatch -- --partition=lrd_all_serial --nodes=1 --ntasks=1 \
#     --cpus-per-task=2 --mem=4G --time=01:00:00 --no-requeue \
#     --export=ALL,RESTORE_MODE=copy,EXPECTED_SCRIPT_SHA256=<sha256 del file>,EXPECTED_SHA=<commit>
# I comandi completi li stampa results/infra/scratch_plan_20261210/stampa_comandi.sh.
# Prova locale (anche sul Mac):  RESTORE_MODE=selftest bash scripts/slurm/restore_scratch_to_work.sbatch

set -uo pipefail
export LC_ALL=C

MODE="${RESTORE_MODE:-dry-run}"
case "$MODE" in dry-run|copy|swap|selftest) ;; *) echo "RESTORE_MODE non valido: $MODE"; exit 2 ;; esac
SWAP_SOURCE="${RESTORE_SWAP_SOURCE:-require}"
case "$SWAP_SOURCE" in require|ignore) ;; *) echo "RESTORE_SWAP_SOURCE non valido: $SWAP_SOURCE"; exit 2 ;; esac
REF_POLICY="${RESTORE_REF_MANIFEST:-require}"
case "$REF_POLICY" in require|ifpresent) ;; *) echo "RESTORE_REF_MANIFEST non valido: $REF_POLICY"; exit 2 ;; esac
# I job estranei si dichiarano con PREFISSI letterali del nome, non con un'espressione regolare: un prefisso vuoto o
# troppo corto accetterebbe (quasi) ogni nome e spegnerebbe il cancello dello scambio, quindi il job esce con 2.
if [ -n "${RESTORE_SWAP_IGNORE_PREFIXES:-}" ]; then
  _rest="$RESTORE_SWAP_IGNORE_PREFIXES:"
  while [ -n "$_rest" ]; do
    _p="${_rest%%:*}"; _rest="${_rest#*:}"
    case "$_p" in
      ""|?|??|???) echo "RESTORE_SWAP_IGNORE_PREFIXES: prefisso vuoto o piu' corto di 4 caratteri ('$_p'): nessuna operazione"; exit 2 ;;
      *[!A-Za-z0-9_.-]*) echo "RESTORE_SWAP_IGNORE_PREFIXES: caratteri non ammessi in '$_p' (solo lettere, cifre, _ . -): nessuna operazione"; exit 2 ;;
    esac
  done
fi

# Elenco chiuso: percorso relativo (uguale sotto $SCRATCH e sotto $WORK) | file attesi | byte attesi (0 = non fissati).
# File: registro del 02/12 (275/129/76/19/110) e log del job 63695632 del 06/11 (201/37/23/41, con i byte).
ALL_SPECS=(
  "wearusfm_runs/results/contrastive_targets_20261118|275|0"
  "wearusfm_runs/results/contrastive_common_diagnostics_20261118|129|0"
  "wearusfm_runs/results/contrastive_preflight_20261118_bf16|76|0"
  "wearusfm_runs/results/contrastive_preflight_20261118_mmap|19|0"
  "wearusfm_runs/results/finetune15_20261105|110|0"
  "wearusfm_runs/results/passo6/step2c_1410|201|13864508239"
  "wearusfm_runs/results/passo6/step1_downstream_0910|37|2443563572"
  "wearusfm_runs/results/passo6/step1_random_20261014_r3|23|1676205962"
  "wearusfm_runs/results/passo6/step2a_20261014|41|1422892105"
)
REAL_S_ROOT=/leonardo_scratch/large/userexternal/sbenatti
REAL_W_ROOT=/leonardo_work/IscrB_WearUsFM
STAGE_SUFFIX=".__copia_work_20261210"
PROJECT_ID=20147512
MIN_FREE_KB=41943040   # 40 GiB in kB: spazio che deve restare libero nella quota di progetto di $WORK DOPO la copia
MAX_COPY_KB=52428800   # 50 GiB in kB: oltre, la stima dei tempi (34,8 GiB attesi, limite di un'ora) non vale e copy si ferma
CAMPAIGN_JOBS='^(STORAGE-RESTORE-|restore_scratch_to_work)'   # nomi dei job di questa campagna (ID logici del submitter)

if command -v sha256sum >/dev/null 2>&1; then SHA_CMD="sha256sum"; else SHA_CMD="shasum -a 256"; fi
# GNU mv con -T non entra mai DENTRO una cartella che esiste gia': la rinomina fallisce se la destinazione e' una cartella
# non vuota; se e' una cartella vuota la sostituisce (rename(2)); un link o un file spostati sopra un file lo
# sostituiscono. Per questo ogni rinomina e' preceduta dal controllo che la destinazione non esista. Il mv di BSD non
# ha l'opzione.
if mv --version >/dev/null 2>&1; then MV_T="-T"; else MV_T=""; fi
RUNID="${SLURM_JOB_ID:-${RESTORE_TEST_RUNID:-prova$$}}"
SELF="$0"

# ----------------------------------------------------------------------------------------------------- funzioni di base

tag_of() { printf '%s' "$1" | tr '/ ' '__'; }

listing() {  # "byte percorso" di ogni file, percorsi relativi, in ordine; 1 se un file non si legge
  (cd "$1" && find . -type f -exec sh -c 'for f in "$@"; do s=$(wc -c < "$f") || exit 1; printf "%s %s\n" "${s##* }" "$f"; done' sh {} + | sort -k2)
}

hashes() {  # sha256 di ogni file, percorsi relativi, in ordine (stesso formato dei manifest del 06/11)
  (cd "$1" && find . -type f -print0 | sort -z | xargs -0 $SHA_CMD)
}

folders() {  # albero delle cartelle, percorsi relativi, in ordine
  (cd "$1" && find . -type d | sort)
}

phys() { (cd -P -- "$1" 2>/dev/null && pwd -P); }
# Percorsi fisici delle aree vere, letti una volta: se /leonardo_work o /leonardo_scratch fossero a loro volta link verso
# un altro prefisso (per esempio /lustre/...), un percorso risolto non comincerebbe con /leonardo.
REAL_PHYS=()
for _d in /leonardo_work /leonardo_scratch "$REAL_W_ROOT" "$REAL_S_ROOT"; do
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
count_lines() { wc -l < "$1" | tr -d ' '; }
sum_bytes() { awk '{s += $1} END {printf "%.0f", s + 0}' "$1"; }
write_new() { ( set -C; cat > "$1" ) 2>/dev/null; }   # scrive lo standard input in un file NUOVO: fallisce se esiste gia'

src_problem() {  # stampa il motivo per cui la sorgente non e' copiabile; niente se va bene
  local src="$1"
  if [ -L "$src" ]; then echo "la sorgente e' un link"; return 0; fi
  if [ ! -d "$src" ]; then echo "sorgente assente o non cartella"; return 0; fi
  if [ -n "$(find "$src" -mindepth 1 ! -type f ! -type d | head -n 1)" ]; then echo "link o file speciali dentro la sorgente"; return 0; fi
  if [ -n "$(find "$src" -name '*[[:cntrl:]]*' | head -n 1)" ]; then echo "nomi con caratteri di controllo dentro la sorgente"; return 0; fi
  return 0
}

# Il link su $WORK porta alla sorgente attesa: stesso testo, oppure stessa cartella fisica. Se la sorgente non esiste
# piu' (la pulizia l'ha tolta dopo una copia verificata) vale il testo del link registrato al momento della copia ($3).
link_ok() {
  local dst="$1" src="$2" rec="${3:-}" p t
  [ -L "$dst" ] || return 1
  t=$(readlink "$dst")
  [ "$t" = "$src" ] && return 0
  p=$(phys "$src")
  if [ -n "$p" ]; then [ "$(phys "$dst")" = "$p" ]; return; fi
  [ -n "$rec" ] && [ -f "$rec" ] && [ "$t" = "$(cat "$rec")" ]
}

ref_needed() {  # 0 se per la voce il manifest sha256 del 06/11 e' obbligatorio: le quattro cartelle di passo6
  case "$1" in wearusfm_runs/results/passo6/*) return 0 ;; esac
  return 1
}

expect_of() {  # "file byte" attesi per la voce ("0 0" = non fissati); nella prova li legge da attesi.txt, se c'e'
  local rel="$1" s line
  if [ "$TEST" = 1 ]; then
    if [ -f "$RESTORE_TEST_ROOT/attesi.txt" ]; then
      line=$(awk -v r="$rel" '$1 == r { print $2, $3 }' "$RESTORE_TEST_ROOT/attesi.txt")
      if [ -n "$line" ]; then echo "$line"; return 0; fi
    fi
    echo "0 0"; return 0
  fi
  for s in "${ALL_SPECS[@]}"; do
    if [ "${s%%|*}" = "$rel" ]; then s="${s#*|}"; echo "${s%%|*} ${s#*|}"; return 0; fi
  done
  echo "0 0"
}

quota_line() { if [ "$TEST" = 1 ]; then echo "(prova: quota finta)"; else lfs quota -q -p "$PROJECT_ID" "$W" | tr '\n' ' '; echo; fi; }

# Legge l'uscita di `lfs quota -q -p` (percorso, kB usati, quota, limite, ...; il percorso lungo manda a capo la riga) e
# stampa quota - usati. Accetta solo numeri: quando un server non risponde lfs mette i valori inaffidabili fra parentesi
# quadre, e un "[123]" letto come 0 farebbe sembrare libera tutta la quota. Gli usati oltre la quota hanno un asterisco.
quota_free() {
  tr '\n' ' ' | awk '{ if ($2 !~ /^[0-9]+[*]?$/ || $3 !~ /^[0-9]+$/ || $3 + 0 <= 0) exit 1; printf "%.0f\n", $3 - $2 }'
}

free_kb() {  # kB liberi nella quota di progetto di $WORK (quota - usati); 1 se la quota non si legge con certezza
  if [ "$TEST" = 1 ]; then
    if [ -n "${RESTORE_TEST_QUOTA_LINE:-}" ]; then printf '%s\n' "$RESTORE_TEST_QUOTA_LINE" | quota_free; return; fi
    echo "${RESTORE_TEST_FREE_KB:-999999999999}"; return 0
  fi
  lfs quota -q -p "$PROJECT_ID" "$W" | quota_free
}

queue_lines() {  # righe "id|nome|stato" dei job attivi dell'utente; $1 = early|late; 1 se la coda non risponde
  if [ "$TEST" = 1 ]; then
    if [ "${RESTORE_TEST_RUNNING_FAIL:-0}" = 1 ]; then return 1; fi
    if [ "${1:-early}" = late ] && [ -n "${RESTORE_TEST_RUNNING_LATE:-}" ]; then printf '%s\n' "$RESTORE_TEST_RUNNING_LATE" | tr ';' '\n'
    else printf '%s\n' "${RESTORE_TEST_RUNNING:-}" | tr ';' '\n'; fi
    return 0
  fi
  squeue -a -h -u "${USER:-$(id -un)}" -o '%i|%j|%T'   # -a: anche le partizioni nascoste o non disponibili al gruppo
}

# Per awk: un job e' dichiarato estraneo se il suo nome COMINCIA con uno dei prefissi di RESTORE_SWAP_IGNORE_PREFIXES.
AWK_IGNORED='BEGIN { np = split(ENVIRON["RESTORE_SWAP_IGNORE_PREFIXES"], pre, ":") }
function ignored(name,   i) { for (i = 1; i <= np; i++) if (pre[i] != "" && index(name, pre[i]) == 1) return 1; return 0 }'

# Job che fermano lo scambio: ogni job attivo dell'utente (in esecuzione, in avvio o in coda: uno in coda puo' partire
# durante lo scambio), tranne questo, quelli che stanno solo chiudendo (COMPLETING) e quelli che l'operatore dichiara
# estranei con RESTORE_SWAP_IGNORE_PREFIXES. I job di questa campagna non si possono dichiarare estranei.
# Lo stato e' l'ULTIMO campo della riga: un nome di job che contiene la barra verticale aggiunge campi in mezzo, non in fondo.
blocking_jobs() {  # $1 = early|late; stampa "nome (stato)"; 1 se la coda non risponde
  local out
  out=$(queue_lines "$1") || return 1
  printf '%s\n' "$out" | awk -F'|' -v me="${SLURM_JOB_ID:-}" -v camp="$CAMPAIGN_JOBS" "$AWK_IGNORED"'
    NF >= 2 && $1 != me {
      st = (NF >= 3 && $NF != "") ? $NF : "RUNNING"
      if (st == "COMPLETING") next
      if ($2 ~ camp || !ignored($2)) print $2 " (" st ")"
    }'
}

campaign_running() {  # altri job di questa campagna in esecuzione o in avvio; 1 se la coda non risponde
  local out
  out=$(queue_lines early) || return 1
  printf '%s\n' "$out" | awk -F'|' -v me="${SLURM_JOB_ID:-}" -v camp="$CAMPAIGN_JOBS" '
    NF >= 2 && $1 != me && $2 ~ camp {
      st = (NF >= 3 && $NF != "") ? $NF : "RUNNING"
      if (st != "PENDING" && st != "COMPLETING") print $2 " (" st ")"
    }'
}

ignored_jobs() {  # job attivi che RESTORE_SWAP_IGNORE_PREFIXES esclude dal cancello (per la ricevuta)
  local out
  [ -n "${RESTORE_SWAP_IGNORE_PREFIXES:-}" ] || return 0
  out=$(queue_lines late) || return 0
  printf '%s\n' "$out" | awk -F'|' -v me="${SLURM_JOB_ID:-}" -v camp="$CAMPAIGN_JOBS" "$AWK_IGNORED"'
    NF >= 2 && $1 != me && $2 !~ camp && ignored($2) {
      st = (NF >= 3 && $NF != "") ? $NF : "RUNNING"
      if (st != "COMPLETING") print $2 " (" st ")"
    }'
}

gate() {  # $1 = early|late; 0 se lo scambio puo' procedere, 3 altrimenti
  local names
  names=$(blocking_jobs "$1") || { echo "=== la coda non risponde: scambio rifiutato, nessun percorso e' cambiato ==="; return 3; }
  if [ -n "$names" ]; then
    echo "=== altri job dell'utente attivi: scambio rifiutato, nessun percorso e' cambiato ==="
    printf '%s\n' "$names" | sed 's/^/   attivo: /'
    return 3
  fi
  return 0
}

# Stato di una voce (ST): A = da copiare; B = copiata e verificata, in attesa dello scambio; C = scambiata;
# X = situazione non prevista (ST_MSG dice quale): la voce viene rifiutata e nessuna operazione parte.
state_of() {
  local rel="$1" src="$S/$1" dst="$W/$1" stage="$W/$1$STAGE_SUFFIX" tag aside p pw pd
  tag=$(tag_of "$rel"); aside="$OUT/vecchi_link/$tag"; ST=X; ST_MSG=""
  pw=$(phys "$W"); pd=$(phys "$(dirname "$dst")")
  if [ -z "$pw" ] || [ -z "$pd" ]; then ST_MSG="la cartella che contiene la voce su WORK non si legge: $(dirname "$dst")"; return 0; fi
  case "$pd/" in
    "$pw"/*) ;;
    *) ST_MSG="la cartella che contiene la voce non sta fisicamente sotto WORK: $(dirname "$dst") e' $pd"; return 0 ;;
  esac
  if [ -L "$dst" ]; then
    if ! link_ok "$dst" "$src" "$OUT/$tag.copy.link"; then ST_MSG="il link su WORK non porta alla sorgente attesa: $dst -> $(readlink "$dst")"; return 0; fi
    # Dopo un ripristino manuale la vecchia ricevuta dello scambio resta: un nuovo scambio non potrebbe scrivere la sua
    # (nemmeno sopra un link rotto con quel nome: le ricevute si creano solo se il nome non esiste).
    if [ -e "$OUT/$tag.swap.receipt.txt" ] || [ -L "$OUT/$tag.swap.receipt.txt" ]; then ST_MSG="c'e' gia' la ricevuta di uno scambio ($OUT/$tag.swap.receipt.txt) ma il percorso e' di nuovo un link (ripristino manuale?): serve una decisione; per riprovare lo scambio quella ricevuta va prima spostata altrove da chi decide"; return 0; fi
    if [ -e "$stage" ] || [ -L "$stage" ]; then
      if [ -d "$stage" ] && [ ! -L "$stage" ] && [ "$(head -n 1 "$OUT/$tag.copy.receipt.txt" 2>/dev/null)" = "stato: COPIA_VERIFICATA" ]; then ST=B
      else ST_MSG="copia provvisoria presente senza ricevuta valida (tentativo non concluso): $stage"; fi
      return 0
    fi
    if ls "$OUT/$tag."* >/dev/null 2>&1; then ST_MSG="ricevute o manifest in $OUT ($tag.*) senza copia provvisoria"; return 0; fi
    p=$(src_problem "$src")
    if [ -n "$p" ]; then ST_MSG="$p: $src"; return 0; fi
    ST=A; return 0
  fi
  if [ -d "$dst" ]; then
    if [ -e "$stage" ] || [ -L "$stage" ]; then ST_MSG="cartella vera su WORK e copia provvisoria presenti insieme: $stage"; return 0; fi
    if [ "$(head -n 1 "$OUT/$tag.swap.receipt.txt" 2>/dev/null)" = "stato: SCAMBIATA" ]; then ST=C
    elif [ -L "$aside" ]; then ST_MSG="scambio avvenuto senza ricevuta: cartella vera in $dst, vecchio link in $aside; serve una decisione"
    else ST_MSG="cartella vera su WORK senza ricevuta di scambio (non messa li' da questo job): $dst; serve una decisione"; fi
    return 0
  fi
  if [ ! -e "$dst" ] && [ -L "$aside" ] && [ -d "$stage" ] && [ ! -L "$stage" ]; then
    ST_MSG="scambio interrotto fra le due rinomine: il link e' in $aside, la copia verificata in $stage; per tornare a prima: mv -- '$aside' '$dst'"
    return 0
  fi
  ST_MSG="il percorso su WORK non e' ne' il link atteso ne' una cartella: $dst"
}

preflight() {  # sola lettura: stampa lo stato di ogni voce scelta e riempie N_A N_B N_C N_X NEED_KB
  local s rel tag n b exp en eb note refdiff
  N_A=0; N_B=0; N_C=0; N_X=0; NEED_KB=0
  for s in "${SPECS[@]}"; do
    rel="${s%%|*}"; tag=$(tag_of "$rel"); n=0; b=0; en=0; eb=0; note=""; refdiff=0
    state_of "$rel"
    if [ "$ST" = A ]; then
      n=$(find "$S/$rel" -type f | wc -l | tr -d ' ')
      b=$(listing "$S/$rel" | awk '{s += $1} END {printf "%.0f", s + 0}')
      exp=$(expect_of "$rel"); en="${exp%% *}"; eb="${exp##* }"
      if [ -f "$REF/$tag.source.sha256" ]; then
        # Senza calcolare sha256: il manifest storico deve avere lo stesso elenco di file, nello stesso formato e ordine
        # (sha256, due spazi, percorso che comincia con ./). Cosi' un manifest incompatibile si vede gia' dal dry-run.
        if [ "$(cut -c67- "$REF/$tag.source.sha256")" = "$(cd "$S/$rel" && find . -type f -print0 | sort -z | tr '\0' '\n')" ]; then
          note="manifest storico presente ($(count_lines "$REF/$tag.source.sha256") righe, stesso elenco di file)"
        else refdiff=1; note="manifest storico presente ma con un altro elenco di file"; fi
      elif ref_needed "$rel"; then note="manifest storico ASSENTE"
      else note="manifest storico non previsto"; fi
      if [ "$n" -lt 1 ]; then ST=X; ST_MSG="sorgente senza file: $S/$rel"
      elif [ "$en" != 0 ] && [ "$n" != "$en" ]; then ST=X; ST_MSG="la sorgente ha $n file, attesi $en: $S/$rel"
      elif [ "$eb" != 0 ] && [ "$b" != "$eb" ]; then ST=X; ST_MSG="la sorgente ha $b byte, attesi $eb: $S/$rel"
      elif [ "$refdiff" = 1 ]; then
        ST=X; ST_MSG="il manifest storico non ha lo stesso elenco di file della sorgente (file spariti o aggiunti dal 06/11, oppure un altro formato): $REF/$tag.source.sha256"
      elif ref_needed "$rel" && [ ! -f "$REF/$tag.source.sha256" ] && [ "$REF_POLICY" = require ]; then
        ST=X; ST_MSG="manifest storico del 06/11 atteso e assente: $REF/$tag.source.sha256 (con RESTORE_REF_MANIFEST=ifpresent si copia senza quel confronto)"
      fi
    fi
    case "$ST" in
      A) N_A=$((N_A+1)); NEED_KB=$((NEED_KB + (b + 1023) / 1024))
         echo "voce $rel: DA COPIARE ($n file, $b byte; attesi $en file, $eb byte; 0 = non fissati; $note; link -> $(readlink "$W/$rel"))" ;;
      B) N_B=$((N_B+1)); echo "voce $rel: COPIATA e verificata, in attesa dello scambio ($W/$rel$STAGE_SUFFIX; link -> $(readlink "$W/$rel"))" ;;
      C) N_C=$((N_C+1))
         if listing "$W/$rel" 2>/dev/null | cmp -s - "$OUT/$tag.source.sizes"; then note="elenco dei file uguale al manifest della copia"
         else note="ATTENZIONE: l'elenco dei file non coincide piu' con il manifest della copia (scritture dopo lo scambio?)"; fi
         echo "voce $rel: SCAMBIATA (cartella vera su WORK, ricevuta presente; $note)" ;;
      *) N_X=$((N_X+1)); echo "voce $rel: RIFIUTATA: $ST_MSG" ;;
    esac
  done
}

# --------------------------------------------------------------------------------------------------------------- copia

copy_one() {
  local rel="$1" src="$S/$1" dst="$W/$1" stage="$W/$1$STAGE_SUFFIX" tag n b victim ref_note link_text sums f exp en eb kb p
  tag=$(tag_of "$rel")
  echo "=== COPIA $rel"
  link_text=$(readlink "$dst")
  listing "$src" > "$ATT/$tag.source.sizes" || { echo "FALLITO l'elenco della sorgente"; return 1; }
  folders "$src" > "$ATT/$tag.source.dirs" || { echo "FALLITO l'albero della sorgente"; return 1; }
  n=$(count_lines "$ATT/$tag.source.sizes"); b=$(sum_bytes "$ATT/$tag.source.sizes")
  echo "sorgente: $n file, $b byte"
  # Di nuovo il confronto con i file e i byte attesi: dai controlli iniziali possono essere passati minuti (le voci
  # precedenti), e intanto la pulizia puo' aver tolto file o un job puo' averne scritti attraverso il link.
  exp=$(expect_of "$rel"); en="${exp%% *}"; eb="${exp##* }"
  if { [ "$en" != 0 ] && [ "$n" != "$en" ]; } || { [ "$eb" != 0 ] && [ "$b" != "$eb" ]; }; then
    echo "LA SORGENTE ORA HA $n file e $b byte, attesi $en file e $eb byte (0 = non fissati): nessuna copia"; return 1
  fi
  # Tetto e soglia della quota di nuovo, sui byte letti ora: le voci senza byte fissati possono essere cresciute dopo i
  # controlli iniziali (stesso numero di file, file piu' grandi).
  kb=$(( (b + 1023) / 1024 ))
  if [ $((DONE_KB + kb)) -gt "$MAX_COPY_KB" ] || [ $((FREE_START_KB - DONE_KB - kb)) -lt "$MIN_FREE_KB" ]; then
    echo "LA SORGENTE E' CRESCIUTA dopo i controlli iniziali: con i $kb kB di questa voce (gia' copiati $DONE_KB kB) si supera il tetto di $MAX_COPY_KB kB o si scende sotto la soglia della quota ($FREE_START_KB kB liberi all'inizio, soglia $MIN_FREE_KB kB): nessuna copia"; return 1
  fi
  hashes "$src" > "$ATT/$tag.source.sha256" || { echo "FALLITO lo sha256 della sorgente"; return 1; }
  if [ "$(count_lines "$ATT/$tag.source.sha256")" != "$n" ]; then echo "SHA256 della sorgente INCOMPLETI"; return 1; fi
  if [ -f "$REF/$tag.source.sha256" ]; then
    cmp -s "$REF/$tag.source.sha256" "$ATT/$tag.source.sha256" \
      || { echo "LA SORGENTE NON COINCIDE con il manifest storico $REF/$tag.source.sha256 ($(count_lines "$REF/$tag.source.sha256") righe li', $n qui): nessuna copia; o la sorgente e' cambiata dal 06/11 o il manifest ha un altro formato"; return 1; }
    ref_note="identica al manifest storico $REF/$tag.source.sha256"
  elif ref_needed "$rel" && [ "$REF_POLICY" = require ]; then
    echo "manifest storico atteso e assente: $REF/$tag.source.sha256: nessuna copia"; return 1
  else
    ref_note="nessun manifest storico in $REF (confronto con il 06/11 NON fatto)"
  fi
  echo "sorgente: $ref_note"
  if [ -e "$stage" ] || [ -L "$stage" ]; then echo "RIFIUTATO: la copia provvisoria esiste gia': $stage"; return 1; fi
  if [ "$TEST" = 1 ] && [ "${RESTORE_TEST_CORRUPT:-}" = prestage ]; then  # solo nella cartella finta
    mkdir -- "$stage"; echo "PROVA: un altro processo ha creato $stage un istante prima della copia"
  fi
  cp -R -p -- "$src" "$stage" \
    || { echo "FALLITA la copia: copia parziale lasciata in $stage per l'ispezione; sorgente e link intatti"; return 1; }

  if [ "$TEST" = 1 ] && [ -n "${RESTORE_TEST_CORRUPT:-}" ]; then  # solo nella cartella finta
    victim="$(find "$stage" -type f | sort | head -n 1)"
    case "$RESTORE_TEST_CORRUPT" in
      size) printf 'x' >> "$victim"; echo "PROVA: copia alterata (size) in $victim" ;;
      content) printf 'X' | dd of="$victim" bs=1 count=1 conv=notrunc 2>/dev/null; echo "PROVA: copia alterata (content) in $victim" ;;
      missing) rm -f -- "$victim"; echo "PROVA: file tolto dalla copia: $victim" ;;
      srcchange) printf 'scritto durante la copia\n' > "$src/nuovo_durante.json"; echo "PROVA: un job ha scritto nella sorgente durante la copia" ;;
      srcrewrite) printf 'X' | dd of="$src/a.json" bs=1 count=1 conv=notrunc 2>/dev/null; echo "PROVA: un job ha riscritto un file della sorgente durante la copia, stessa dimensione" ;;
      stagelink) ln -s /dev/null "$stage/link_comparso"; echo "PROVA: nella copia c'e' un link (comparso nella sorgente mentre cp la leggeva)" ;;
      srcdir) mkdir -- "$src/cartella_comparsa"; echo "PROVA: una cartella vuota e' comparsa nella sorgente dopo che cp l'aveva letta" ;;
      srclink) ln -s /dev/null "$src/link_comparso"; echo "PROVA: un link e' comparso nella sorgente dopo che cp l'aveva letta" ;;
      prestage|srcshrink|srcgrow|swapfail|swapfailbusy|sigterm|swapkill|redst|postswap) : ;;  # agiscono altrove
      *) echo "RESTORE_TEST_CORRUPT non valido"; return 1 ;;
    esac
  fi

  # cp -R copia i link come link, e l'elenco dei file regolari non li vede: la copia deve contenere solo file e cartelle.
  if [ -n "$(find "$stage" -mindepth 1 ! -type f ! -type d | head -n 1)" ]; then
    echo "LA COPIA contiene link o file speciali (comparsi nella sorgente durante la copia): copia lasciata in $stage per l'ispezione"; return 1
  fi
  listing "$stage" > "$ATT/$tag.copy.sizes" || { echo "FALLITO l'elenco della copia"; return 1; }
  cmp -s "$ATT/$tag.source.sizes" "$ATT/$tag.copy.sizes" \
    || { echo "DIFFERENZE di elenco o di dimensioni: copia lasciata in $stage per l'ispezione"; return 1; }
  folders "$stage" > "$ATT/$tag.copy.dirs" || { echo "FALLITO l'albero della copia"; return 1; }
  cmp -s "$ATT/$tag.source.dirs" "$ATT/$tag.copy.dirs" \
    || { echo "DIFFERENZE nell'albero delle cartelle: copia lasciata in $stage per l'ispezione"; return 1; }
  hashes "$stage" > "$ATT/$tag.copy.sha256" || { echo "FALLITO lo sha256 della copia"; return 1; }
  cmp -s "$ATT/$tag.source.sha256" "$ATT/$tag.copy.sha256" \
    || { echo "DIFFERENZE di contenuto (sha256): copia lasciata in $stage per l'ispezione"; return 1; }
  listing "$src" > "$ATT/$tag.source.sizes.dopo" || { echo "FALLITO il secondo elenco della sorgente"; return 1; }
  cmp -s "$ATT/$tag.source.sizes" "$ATT/$tag.source.sizes.dopo" \
    || { echo "LA SORGENTE E' CAMBIATA durante la copia: copia lasciata in $stage per l'ispezione"; return 1; }
  folders "$src" > "$ATT/$tag.source.dirs.dopo" || { echo "FALLITO il secondo albero della sorgente"; return 1; }
  cmp -s "$ATT/$tag.source.dirs" "$ATT/$tag.source.dirs.dopo" \
    || { echo "LA SORGENTE E' CAMBIATA durante la copia (albero delle cartelle): copia lasciata in $stage per l'ispezione"; return 1; }
  p=$(src_problem "$src")
  if [ -n "$p" ]; then echo "LA SORGENTE E' CAMBIATA durante la copia ($p): copia lasciata in $stage per l'ispezione"; return 1; fi
  # Un file riscritto con la stessa dimensione dopo che cp lo ha letto sfugge all'elenco: la sorgente si rilegge per intero.
  hashes "$src" > "$ATT/$tag.source.sha256.dopo" || { echo "FALLITO il secondo sha256 della sorgente"; return 1; }
  cmp -s "$ATT/$tag.source.sha256" "$ATT/$tag.source.sha256.dopo" \
    || { echo "LA SORGENTE E' CAMBIATA durante la copia (contenuto di un file): copia lasciata in $stage per l'ispezione"; return 1; }

  # Solo ora i manifest prendono il nome definitivo: esistono in $OUT soltanto per copie verificate, e mai sovrascritti.
  for f in source.sizes copy.sizes source.dirs copy.dirs source.sha256 copy.sha256; do
    { write_new "$OUT/$tag.$f" < "$ATT/$tag.$f" && cmp -s "$ATT/$tag.$f" "$OUT/$tag.$f"; } \
      || { echo "FALLITA la scrittura del manifest $OUT/$tag.$f (esiste gia' o non si scrive): copia lasciata in $stage"; return 1; }
  done
  printf '%s\n' "$link_text" | write_new "$OUT/$tag.copy.link" || { echo "FALLITA la scrittura di $OUT/$tag.copy.link"; return 1; }
  sums=$(cd "$OUT" && $SHA_CMD -- "$tag.source.sizes" "$tag.copy.sizes" "$tag.source.dirs" "$tag.copy.dirs" "$tag.source.sha256" "$tag.copy.sha256") \
    || { echo "FALLITO lo sha256 dei manifest"; return 1; }
  {
    echo "stato: COPIA_VERIFICATA"
    echo "job: $RUNID su $(hostname), $(date '+%Y-%m-%d %H:%M:%S %Z'); commit atteso: ${EXPECTED_SHA:-}; sha256 dello script: $SELF_SHA"
    echo "sorgente: $src"
    echo "copia provvisoria: $stage"
    echo "percorso definitivo (oggi un link): $dst -> $link_text"
    echo "file: $n; byte: $b; sha256 identici fra sorgente e copia; nella copia solo file regolari e cartelle; sorgente riletta dopo la copia e trovata uguale; modi e date copiati con cp -p (non riverificati file per file); sorgente e link non toccati"
    echo "sorgente: $ref_note"
    echo "file di lavoro del tentativo: $ATT"
    printf '%s\n' "$sums"
  } | write_new "$OUT/$tag.copy.receipt.txt" || { echo "FALLITA la ricevuta (la copia e' verificata ma senza ricevuta non si scambia)"; return 1; }
  DONE_KB=$((DONE_KB + kb))
  echo "COPIA VERIFICATA: $n file, $b byte, sha256 identici; copia in $stage; ricevuta $OUT/$tag.copy.receipt.txt"
}

main_copy() {
  local s rel free after names ok=0 bad=0
  preflight
  if [ "$N_X" -gt 0 ]; then echo "=== $N_X voci rifiutate: nessuna copia eseguita ==="; return 1; fi
  if [ "$N_A" -eq 0 ]; then echo "=== niente da copiare (copiate=$N_B scambiate=$N_C) ==="; return 0; fi
  names=$(campaign_running) || { echo "=== la coda non risponde: copia rifiutata, nulla e' cambiato ==="; return 3; }
  if [ -n "$names" ]; then
    echo "=== un altro job di questa campagna e' in esecuzione: copia rifiutata, nulla e' cambiato ==="
    printf '%s\n' "$names" | sed 's/^/   attivo: /'
    return 3
  fi
  if [ "$NEED_KB" -gt "$MAX_COPY_KB" ]; then
    echo "=== da copiare $NEED_KB kB, piu' del tetto di $MAX_COPY_KB kB su cui e' stimato il limite di tempo: nessuna copia eseguita ==="; return 1
  fi
  free=$(free_kb) || { echo "FALLITA la lettura della quota (valori assenti o inaffidabili): nessuna copia eseguita"; return 1; }
  after=$((free - NEED_KB))
  echo "quota di progetto di WORK: $free kB liberi, servono $NEED_KB kB, dopo la copia $after kB (soglia $MIN_FREE_KB kB)"
  if [ "$after" -lt "$MIN_FREE_KB" ]; then echo "=== spazio insufficiente sopra la soglia: nessuna copia eseguita ==="; return 1; fi
  FREE_START_KB="$free"; DONE_KB=0   # per ricontrollare tetto e soglia voce per voce (copy_one)
  { mkdir -p -- "$OUT/tentativi" && mkdir -- "$ATT"; } || { echo "FALLITA la creazione di $ATT (esiste gia'?)"; return 1; }
  if [ "$TEST" = 1 ] && [ "${RESTORE_TEST_CORRUPT:-}" = srcshrink ]; then  # solo nella cartella finta
    rm -f -- "$S/${SPECS[0]%%|*}/a.json"; echo "PROVA: un file della prima sorgente e' sparito dopo i controlli iniziali"
  fi
  if [ "$TEST" = 1 ] && [ "${RESTORE_TEST_CORRUPT:-}" = srcgrow ]; then  # solo nella cartella finta
    head -c 2048 /dev/zero >> "$S/${SPECS[0]%%|*}/a.json"; echo "PROVA: un file della prima sorgente e' cresciuto dopo i controlli iniziali"
  fi
  for s in "${SPECS[@]}"; do
    rel="${s%%|*}"; state_of "$rel"
    [ "$ST" = A ] || continue
    if copy_one "$rel"; then ok=$((ok+1)); else bad=$((bad+1)); echo "=== mi fermo alla prima voce fallita: le voci successive non vengono copiate ==="; break; fi
  done
  echo "=== riepilogo (copy): copiate e verificate=$ok fallite=$bad su $N_A da copiare; $(date '+%H:%M:%S') ==="
  [ "$bad" -eq 0 ] && [ "$ok" -eq "$N_A" ]
}

# -------------------------------------------------------------------------------------------------------------- scambio

preverify_swap() {  # ricontrolla ricevuta e copia (sempre) e sorgente (salvo RESTORE_SWAP_SOURCE=ignore) contro i manifest
  local rel="$1" src="$S/$1" stage="$W/$1$STAGE_SUFFIX" tag f p rcpt
  tag=$(tag_of "$rel"); rcpt="$OUT/$tag.copy.receipt.txt"
  echo "=== CONTROLLO PRIMA DELLO SCAMBIO $rel"
  for f in source.sizes source.dirs source.sha256 copy.sizes copy.dirs copy.sha256; do
    [ -f "$OUT/$tag.$f" ] || { echo "manca il manifest $OUT/$tag.$f"; return 1; }
  done
  if [ "$(grep -c -E "^[0-9a-f]{64}  $tag[.](source|copy)[.](sizes|dirs|sha256)\$" "$rcpt")" != 6 ]; then
    echo "la ricevuta della copia non elenca i sei manifest: $rcpt"; return 1
  fi
  (cd "$OUT" && grep -E "^[0-9a-f]{64}  $tag[.]" "$tag.copy.receipt.txt" | $SHA_CMD -c - >/dev/null 2>&1) \
    || { echo "I MANIFEST in $OUT non coincidono con la ricevuta della copia ($tag.*): serve una decisione"; return 1; }
  { listing "$stage" > "$ATT/$tag.swap.copy.sizes" && cmp -s "$OUT/$tag.source.sizes" "$ATT/$tag.swap.copy.sizes"; } \
    || { echo "LA COPIA non coincide piu' con il manifest (elenco o dimensioni): $stage"; return 1; }
  { folders "$stage" > "$ATT/$tag.swap.copy.dirs" && cmp -s "$OUT/$tag.source.dirs" "$ATT/$tag.swap.copy.dirs"; } \
    || { echo "LA COPIA non coincide piu' con il manifest (albero delle cartelle): $stage"; return 1; }
  { hashes "$stage" > "$ATT/$tag.swap.copy.sha256" && cmp -s "$OUT/$tag.source.sha256" "$ATT/$tag.swap.copy.sha256"; } \
    || { echo "LA COPIA non coincide piu' con il manifest (sha256): $stage"; return 1; }
  if [ -n "$(find "$stage" -mindepth 1 ! -type f ! -type d | head -n 1)" ]; then echo "NELLA COPIA ci sono link o file speciali, comparsi dopo la verifica: $stage"; return 1; fi
  if [ "$SWAP_SOURCE" = ignore ]; then
    echo "ricevuta e copia identiche ai manifest; sorgente NON controllata (RESTORE_SWAP_SOURCE=ignore)"
    return 0
  fi
  p=$(src_problem "$src")
  if [ -n "$p" ]; then echo "SORGENTE non controllabile ($p): $src; se la pulizia l'ha cancellata dopo la copia serve RESTORE_SWAP_SOURCE=ignore"; return 1; fi
  { listing "$src" > "$ATT/$tag.swap.source.sizes" && cmp -s "$OUT/$tag.source.sizes" "$ATT/$tag.swap.source.sizes"; } \
    || { echo "LA SORGENTE su SCRATCH e' cambiata dopo la copia (elenco o dimensioni): serve una decisione"; return 1; }
  { folders "$src" > "$ATT/$tag.swap.source.dirs" && cmp -s "$OUT/$tag.source.dirs" "$ATT/$tag.swap.source.dirs"; } \
    || { echo "LA SORGENTE su SCRATCH e' cambiata dopo la copia (albero delle cartelle): serve una decisione"; return 1; }
  { hashes "$src" > "$ATT/$tag.swap.source.sha256" && cmp -s "$OUT/$tag.source.sha256" "$ATT/$tag.swap.source.sha256"; } \
    || { echo "LA SORGENTE su SCRATCH e' cambiata dopo la copia (sha256): serve una decisione"; return 1; }
  echo "ricevuta, copia e sorgente identiche ai manifest della copia"
}

swap_one() {
  local rel="$1" src="$S/$1" dst="$W/$1" stage="$W/$1$STAGE_SUFFIX" tag aside link_text forced=0 done_msg
  tag=$(tag_of "$rel"); aside="$OUT/vecchi_link/$tag"
  echo "=== SCAMBIO $rel"
  if [ -e "$aside" ] || [ -L "$aside" ]; then echo "RIFIUTATO: esiste gia' $aside"; return 1; fi
  if ! link_ok "$dst" "$src" "$OUT/$tag.copy.link"; then echo "RIFIUTATO: $dst non e' piu' il link atteso"; return 1; fi
  if [ ! -d "$stage" ] || [ -L "$stage" ]; then echo "RIFIUTATO: copia provvisoria assente: $stage"; return 1; fi
  link_text=$(readlink "$dst")
  # Fra le due rinomine il percorso su $WORK non esiste: un segnale (limite di tempo, scancel) non deve fermare il job li'.
  trap '' TERM INT HUP
  mv $MV_T -- "$dst" "$aside" || { trap - TERM INT HUP; echo "FALLITO lo spostamento del link: nulla e' cambiato"; return 1; }
  if [ "$TEST" = 1 ]; then  # solo nella cartella finta: quello che puo' succedere fra le due rinomine
    case "${RESTORE_TEST_CORRUPT:-}" in
      sigterm) kill -TERM $$ ;;
      swapkill) kill -KILL $$ ;;
      redst) mkdir -p -- "$dst" && : > "$dst/intruso" ;;
    esac
  fi
  if [ -e "$dst" ] || [ -L "$dst" ]; then
    trap - TERM INT HUP
    echo "ANOMALIA: $dst esiste di nuovo dopo lo spostamento del link (qualcuno lo ha ricreato): il link e' in $aside, la copia in $stage; nessun'altra rinomina"
    return 1
  fi
  if [ "$TEST" = 1 ]; then case "${RESTORE_TEST_CORRUPT:-}" in swapfail|swapfailbusy) forced=1 ;; esac; fi  # solo nella cartella finta
  if [ "$forced" = 1 ] || ! mv $MV_T -- "$stage" "$dst"; then
    echo "FALLITA la rinomina della copia: rimetto il link"
    if [ "$TEST" = 1 ] && [ "${RESTORE_TEST_CORRUPT:-}" = swapfailbusy ]; then : > "$dst"; fi  # solo nella cartella finta: qualcuno crea il percorso proprio ora
    if [ -e "$dst" ] || [ -L "$dst" ]; then echo "NON RIPRISTINATO: $dst esiste di nuovo (creato da altri) e non lo sovrascrivo: il link e' in $aside, la copia in $stage"
    elif mv $MV_T -- "$aside" "$dst"; then echo "link rimesso al suo posto: $dst -> $link_text; la copia resta in $stage"
    else echo "NON RIPRISTINATO: il link e' in $aside, la copia in $stage"; fi
    trap - TERM INT HUP
    return 1
  fi
  # Da qui le due rinomine sono fatte: i controlli che seguono non le disfano, e se uno fallisce il messaggio lo dice per
  # esteso. I segnali restano ignorati fino alla ricevuta, cosi' una voce scambiata ha sempre la sua ricevuta.
  done_msg="LE DUE RINOMINE SONO STATE ESEGUITE: $dst non e' piu' il link (vecchio link in $aside) e NON c'e' la ricevuta dello scambio; per tornare a prima: mv -- '$dst' '$stage' && mv -- '$aside' '$dst'"
  if [ "$TEST" = 1 ] && [ "${RESTORE_TEST_CORRUPT:-}" = postswap ]; then  # solo nella cartella finta
    : > "$dst/scritto_subito_dopo"; echo "PROVA: un job ha scritto in $dst subito dopo lo scambio"
  fi
  if [ -L "$dst" ] || [ ! -d "$dst" ] || [ -e "$stage" ] || [ ! -L "$aside" ] || [ -e "$dst/${stage##*/}" ]; then
    trap - TERM INT HUP; echo "STATO FINALE INATTESO per $rel. $done_msg"; return 1
  fi
  { listing "$dst" > "$ATT/$tag.swap.final.sizes" && cmp -s "$OUT/$tag.source.sizes" "$ATT/$tag.swap.final.sizes"; } \
    || { trap - TERM INT HUP; echo "ELENCO FINALE diverso dal manifest: $dst. $done_msg"; return 1; }
  {
    echo "stato: SCAMBIATA"
    echo "job: $RUNID su $(hostname), $(date '+%Y-%m-%d %H:%M:%S %Z'); commit atteso: ${EXPECTED_SHA:-}; sha256 dello script: $SELF_SHA"
    echo "percorso definitivo: $dst (cartella vera, stessi file e stesse dimensioni del manifest della copia)"
    echo "vecchio link conservato in: $aside -> $link_text"
    echo "sorgente su SCRATCH non toccata: $src (controllo della sorgente: $SWAP_SOURCE)"
    echo "job attivi dichiarati estranei (RESTORE_SWAP_IGNORE_PREFIXES='${RESTORE_SWAP_IGNORE_PREFIXES:-}'): ${IGNORED_NAMES:-nessuno}"
    echo "file di lavoro del tentativo: $ATT"
    echo "ripristino manuale: mv -- '$dst' '$stage' && mv -- '$aside' '$dst'"
  } | write_new "$OUT/$tag.swap.receipt.txt" || { trap - TERM INT HUP; echo "FALLITA la ricevuta dello scambio. $done_msg"; return 1; }
  trap - TERM INT HUP
  echo "SCAMBIATA: $dst e' una cartella vera; vecchio link in $aside; ricevuta $OUT/$tag.swap.receipt.txt"
}

main_swap() {
  local s rel ok=0 bad=0
  preflight
  if [ "$N_X" -gt 0 ]; then echo "=== $N_X voci rifiutate: nessuno scambio eseguito ==="; return 1; fi
  if [ "$N_A" -gt 0 ]; then echo "=== $N_A voci scelte non sono ancora copiate: nessuno scambio eseguito ==="; return 1; fi
  if [ "$N_B" -eq 0 ]; then echo "=== niente da scambiare (scambiate=$N_C) ==="; return 0; fi
  gate early || return 3
  { mkdir -p -- "$OUT/tentativi" && mkdir -- "$ATT"; } || { echo "FALLITA la creazione di $ATT (esiste gia'?)"; return 1; }
  for s in "${SPECS[@]}"; do
    rel="${s%%|*}"; state_of "$rel"
    [ "$ST" = B ] || continue
    preverify_swap "$rel" || { echo "=== controllo fallito: nessuno scambio eseguito ==="; return 1; }
  done
  gate late || return 3
  IGNORED_NAMES=$(ignored_jobs | tr '\n' ' ')
  echo "cancello dei job: nessun altro job attivo (dichiarati estranei: ${IGNORED_NAMES:-nessuno})"
  mkdir -p -- "$OUT/vecchi_link" || { echo "FALLITA la creazione di $OUT/vecchi_link"; return 1; }
  for s in "${SPECS[@]}"; do
    rel="${s%%|*}"; state_of "$rel"
    [ "$ST" = B ] || continue
    if swap_one "$rel"; then ok=$((ok+1)); else bad=$((bad+1)); echo "=== mi fermo alla prima voce fallita (per quella vale il messaggio qui sopra): le voci successive restano con il link ==="; break; fi
  done
  echo "=== riepilogo (swap): scambiate=$ok fallite=$bad su $N_B da scambiare; $(date '+%H:%M:%S') ==="
  [ "$bad" -eq 0 ] && [ "$ok" -eq "$N_B" ]
}

main_dryrun() {
  local free names
  preflight
  if free=$(free_kb); then
    echo "quota di progetto di WORK: $free kB liberi; la copia delle voci DA COPIARE ne chiede $NEED_KB; dopo resterebbero $((free - NEED_KB)) kB (soglia $MIN_FREE_KB kB)"
    if [ "$N_A" -gt 0 ] && [ "$((free - NEED_KB))" -lt "$MIN_FREE_KB" ]; then echo "ATTENZIONE: spazio insufficiente sopra la soglia: copy si fermerebbe"; fi
  else
    echo "quota di progetto di WORK: non letta con certezza (valori assenti o inaffidabili: copy si fermerebbe)"
  fi
  if [ "$N_A" -gt 0 ] && [ "$NEED_KB" -gt "$MAX_COPY_KB" ]; then
    echo "ATTENZIONE: da copiare $NEED_KB kB, piu' del tetto di $MAX_COPY_KB kB su cui e' stimato il limite di tempo: copy si fermerebbe"
  fi
  if names=$(blocking_jobs early); then
    if [ -n "$names" ]; then
      echo "job dell'utente attivi ora (swap si fermerebbe; gli estranei si dichiarano con RESTORE_SWAP_IGNORE_PREFIXES):"
      printf '%s\n' "$names" | sed 's/^/   /'
    else echo "nessun altro job dell'utente attivo ora"; fi
  else
    echo "coda non letta (copy e swap si fermerebbero)"
  fi
  echo "=== riepilogo (dry-run): da copiare=$N_A copiate=$N_B scambiate=$N_C rifiutate=$N_X; nessuna scrittura ==="
  [ "$N_X" -eq 0 ]
}

# ------------------------------------------------------------------------------------------------------------- autotest

st_ok() { ST_PASS=$((ST_PASS+1)); echo "  ok       $1"; }
st_ko() {
  ST_FAIL=$((ST_FAIL+1)); echo "  FALLITO  $1"
  if [ -n "${ST_LOG:-}" ] && [ -f "$ST_LOG" ]; then sed -n '1,80p' "$ST_LOG" | sed 's/^/      | /'; fi
}
st_rc() { if [ "$ST_RC" = "$1" ]; then st_ok "$2 (codice $ST_RC)"; else st_ko "$2: codice $ST_RC, atteso $1"; fi; }
st_check() { local d="$1"; shift; if "$@"; then st_ok "$d"; else st_ko "$d"; fi; }
is_link() { [ -L "$1" ]; }
not_link() { [ ! -L "$1" ]; }
not_real() { ! in_real_areas "$1"; }
real_alias() {  # un'area vera il cui percorso fisico NON comincia con /leonardo: un link che ci porta deve essere riconosciuto
  local d="$1/area_con_altro_prefisso" l="$1/link_verso_l_area" rc
  mkdir -p "$d/sotto" && ln -s "$d/sotto" "$l" || return 1
  ( REAL_PHYS=("$(phys "$d")"); in_real_areas "$l" ); rc=$?
  rm -f -- "$l"
  [ "$rc" = 0 ] && ! in_real_areas "$d/sotto"
}
is_realdir() { [ -d "$1" ] && [ ! -L "$1" ]; }
absent() { [ ! -e "$1" ] && [ ! -L "$1" ]; }
same() { cmp -s "$1" "$2"; }
same_mode() { [ "$(ls -ld "$1" | cut -c1-10)" = "$(ls -ld "$2" | cut -c1-10)" ]; }
logged() { grep -q -- "$1" "$ST_LOG"; }
not_logged() { ! grep -q -- "$1" "$ST_LOG"; }

st_tree() {  # albero finto con TUTTE le voci dell'elenco chiuso: sorgenti sotto scratch/, link sotto work/
  local root="$1" s rel i=0
  mkdir -p "$root/scratch" "$root/work" "$root/riferimenti" || return 1
  : > "$root/.cartella_di_prova" || return 1
  for s in "${ALL_SPECS[@]}"; do
    rel="${s%%|*}"; i=$((i+1))
    mkdir -p "$root/scratch/$rel/sub/vuota" "$root/work/$(dirname "$rel")" || return 1
    printf 'voce %s file a\n' "$i" > "$root/scratch/$rel/a.json" || return 1
    printf 'voce %s file b con uno spazio nel nome\n' "$i" > "$root/scratch/$rel/sub/b c.bin" || return 1
    cp -p /etc/hosts "$root/scratch/$rel/vecchio.txt" || return 1   # un file con una data di modifica vecchia
    chmod 750 "$root/scratch/$rel" || return 1                      # un modo diverso dal predefinito
    ln -s "$root/scratch/$rel" "$root/work/$rel" || return 1
    case "$rel" in
      wearusfm_runs/results/passo6/*)   # manifest "storico", scritto con una pipeline indipendente da hashes()
        (cd "$root/scratch/$rel" && find . -type f -print0 | sort -z | xargs -0 $SHA_CMD) > "$root/riferimenti/$(tag_of "$rel").source.sha256" || return 1 ;;
    esac
  done
}

st_run() {  # $1 = radice, $2 = modo, poi assegnazioni VAR=valore per env; log in ST_LOG, codice in ST_RC
  local root="$1" mode="$2"; shift 2
  ST_N=$((ST_N+1)); ST_LOG="$root/log.$ST_N.$mode"
  env -u RESTORE_ITEMS -u RESTORE_SWAP_IGNORE_PREFIXES -u RESTORE_SWAP_SOURCE -u RESTORE_REF_MANIFEST -u RESTORE_TEST_CORRUPT \
      -u RESTORE_TEST_RUNNING -u RESTORE_TEST_RUNNING_LATE -u RESTORE_TEST_RUNNING_FAIL -u RESTORE_TEST_FREE_KB -u SLURM_JOB_ID \
      -u RESTORE_TEST_QUOTA_LINE -u RESTORE_TEST_MAX_COPY_KB \
      RESTORE_TEST_ROOT="$root" RESTORE_TEST_RUNID="p$ST_N" RESTORE_MODE="$mode" EXPECTED_SCRIPT_SHA256="$ST_SELF_SHA" \
      ${1+"$@"} bash "$SELF" > "$ST_LOG" 2>&1
  ST_RC=$?
}

all_links() {  # ogni voce su work/ e' ancora un link
  local root="$1" s rel
  for s in "${ALL_SPECS[@]}"; do rel="${s%%|*}"; [ -L "$root/work/$rel" ] || return 1; done
}
no_stage() { local root="$1" s rel; for s in "${ALL_SPECS[@]}"; do rel="${s%%|*}"; absent "$root/work/$rel$STAGE_SUFFIX" || return 1; done; }
all_stage() { local root="$1" s rel; for s in "${ALL_SPECS[@]}"; do rel="${s%%|*}"; is_realdir "$root/work/$rel$STAGE_SUFFIX" || return 1; done; }
all_real() {  # ogni voce su work/ e' una cartella vera con i due file uguali alla sorgente, e la sorgente e' intatta
  local root="$1" s rel
  for s in "${ALL_SPECS[@]}"; do
    rel="${s%%|*}"
    is_realdir "$root/work/$rel" || return 1
    same "$root/scratch/$rel/a.json" "$root/work/$rel/a.json" || return 1
    same "$root/scratch/$rel/sub/b c.bin" "$root/work/$rel/sub/b c.bin" || return 1
    [ -d "$root/work/$rel/sub/vuota" ] || return 1
    absent "$root/work/$rel$STAGE_SUFFIX" || return 1
    is_link "$root/out/vecchi_link/$(tag_of "$rel")" || return 1
    is_realdir "$root/scratch/$rel" || return 1
  done
}

run_selftest() {
  local sb r R1 R5 R9 T1 T5 T9 kb1 rp
  if [ ! -f "$SELF" ] || [ ! -r "$SELF" ]; then echo "AUTOTEST impossibile: lo script non e' un file leggibile ($SELF)"; return 4; fi
  sb=$(mktemp -d "$(selftest_base)/restore_selftest.XXXXXX" 2>/dev/null) || sb=$(mktemp -d "/tmp/restore_selftest.XXXXXX") \
    || { echo "AUTOTEST: mktemp fallito (TMPDIR=${TMPDIR:-non impostata})"; return 4; }
  : > "$sb/.radice_autotest"
  ST_PASS=0; ST_FAIL=0; ST_N=0; ST_LOG=""; ST_SELF_SHA=$($SHA_CMD "$SELF" | cut -d' ' -f1)
  R1="${ALL_SPECS[0]%%|*}"; R5="${ALL_SPECS[4]%%|*}"; R9="${ALL_SPECS[8]%%|*}"
  T1=$(tag_of "$R1"); T5=$(tag_of "$R5"); T9=$(tag_of "$R9")
  echo "AUTOTEST in $sb ($(uname -s), bash $BASH_VERSION, $SHA_CMD, mv ${MV_T:-senza -T})"
  echo "AUTOTEST dello script con sha256 $ST_SELF_SHA"
  rp="${REAL_PHYS[@]+${REAL_PHYS[*]}}"; echo "AUTOTEST: percorsi fisici delle aree vere su questa macchina: ${rp:-nessuno (le aree non esistono qui)}"

  echo "- 1. percorso normale: dry-run, copy, cancelli dello scambio, swap, ripetizioni"
  r="$sb/s1"; st_tree "$r" || { echo "AUTOTEST: albero finto non creato"; return 4; }
  st_run "$r" dry-run; st_rc 0 "dry-run su albero nuovo"
  st_check "dry-run non scrive nulla" absent "$r/out"
  st_check "dry-run: i link restano" all_links "$r"
  st_check "dry-run: dice che il manifest storico c'e'" logged "manifest storico presente"
  st_check "dry-run: mostra il testo dei link" logged "link -> $r/scratch/$R1)"
  st_run "$r" copy; st_rc 0 "copy"
  st_check "copy: tutte le copie provvisorie esistono" all_stage "$r"
  st_check "copy: i link restano link" all_links "$r"
  st_check "copy: contenuto uguale (prima voce)" same "$r/scratch/$R1/a.json" "$r/work/$R1$STAGE_SUFFIX/a.json"
  st_check "copy: contenuto uguale (file con spazio, ultima voce)" same "$r/scratch/$R9/sub/b c.bin" "$r/work/$R9$STAGE_SUFFIX/sub/b c.bin"
  st_check "copy: cartella vuota conservata" test -d "$r/work/$R5$STAGE_SUFFIX/sub/vuota"
  st_check "copy: ricevuta scritta" test -f "$r/out/$T1.copy.receipt.txt"
  st_check "copy: testo del link registrato" test -f "$r/out/$T1.copy.link"
  st_check "copy: la ricevuta di una voce di passo6 nomina il manifest storico" grep -q "identica al manifest storico" "$r/out/$T9.copy.receipt.txt"
  st_check "copy: modo della cartella conservato" same_mode "$r/scratch/$R1" "$r/work/$R1$STAGE_SUFFIX"
  st_check "copy: data di modifica conservata (la copia non e' piu' nuova)" test ! "$r/work/$R1$STAGE_SUFFIX/vecchio.txt" -nt "$r/scratch/$R1/vecchio.txt"
  st_check "copy: data di modifica conservata (la copia non e' piu' vecchia)" test ! "$r/scratch/$R1/vecchio.txt" -nt "$r/work/$R1$STAGE_SUFFIX/vecchio.txt"
  st_check "copy: il file di prova ha davvero una data vecchia" test "$r/out/$T1.copy.receipt.txt" -nt "$r/scratch/$R1/vecchio.txt"
  st_run "$r" copy; st_rc 0 "copy ripetuto: niente da copiare"
  st_check "copy ripetuto lo dice" logged "niente da copiare"
  st_run "$r" dry-run; st_rc 0 "dry-run dopo la copia"
  st_run "$r" swap "RESTORE_TEST_RUNNING=111|JOB-FINTO"; st_rc 3 "swap con un job in esecuzione: rifiutato"
  st_check "rifiutato subito, prima dei controlli costosi" not_logged "CONTROLLO PRIMA DELLO SCAMBIO"
  st_check "swap rifiutato: i link restano" all_links "$r"
  st_check "swap rifiutato: le copie restano" all_stage "$r"
  st_run "$r" swap "RESTORE_TEST_RUNNING=222|IN-CODA|PENDING"; st_rc 3 "swap con un job in coda: rifiutato"
  st_run "$r" swap RESTORE_TEST_RUNNING_FAIL=1; st_rc 3 "swap con la coda che non risponde: rifiutato"
  st_check "coda muta: i link restano" all_links "$r"
  st_run "$r" swap "RESTORE_TEST_RUNNING_LATE=333|PARTITO-DOPO"; st_rc 3 "swap con un job comparso dopo i controlli: rifiutato"
  st_check "il secondo cancello arriva dopo i controlli" logged "CONTROLLO PRIMA DELLO SCAMBIO"
  st_check "secondo cancello: i link restano" all_links "$r"
  st_run "$r" swap "RESTORE_TEST_RUNNING=444|STORAGE-RESTORE-COPY-FINTO" 'RESTORE_SWAP_IGNORE_PREFIXES=STORAGE-RESTORE-'
  st_rc 3 "un job di questa campagna non si puo' dichiarare estraneo"
  st_check "campagna: i link restano" all_links "$r"
  st_run "$r" swap "RESTORE_TEST_RUNNING=111|JOB-FINTO;555|CHIUDE|COMPLETING" 'RESTORE_SWAP_IGNORE_PREFIXES=JOB-FINTO'
  st_rc 0 "swap con un job dichiarato estraneo e uno che sta solo chiudendo"
  st_check "swap: cartelle vere, contenuto uguale, vecchi link conservati, sorgenti intatte" all_real "$r"
  st_check "swap: ricevuta con il job dichiarato estraneo" grep -q "JOB-FINTO" "$r/out/$T1.swap.receipt.txt"
  st_run "$r" swap; st_rc 0 "swap ripetuto: niente da scambiare"
  st_check "dopo lo swap ripetuto nulla e' cambiato" all_real "$r"
  st_run "$r" copy; st_rc 0 "copy dopo lo scambio: niente da copiare"
  st_run "$r" dry-run; st_rc 0 "dry-run dopo lo scambio"
  st_check "dry-run dopo lo scambio: elenco uguale al manifest" logged "elenco dei file uguale al manifest"

  echo "- 2. copia alterata nel contenuto: scoperta, link intatti, ci si ferma alla prima voce"
  r="$sb/s2"; st_tree "$r"; st_run "$r" copy RESTORE_TEST_CORRUPT=content; st_rc 1 "copy con copia alterata (content)"
  st_check "content: scoperta dal confronto degli sha256" logged "DIFFERENZE di contenuto (sha256)"
  st_check "content: i link restano" all_links "$r"
  st_check "content: nessuna ricevuta per la voce alterata" absent "$r/out/$T1.copy.receipt.txt"
  st_check "content: nessun manifest definitivo per la voce alterata" absent "$r/out/$T1.source.sha256"
  st_check "content: le voci successive non sono state copiate" absent "$r/work/$R9$STAGE_SUFFIX"
  st_run "$r" copy; st_rc 1 "copy dopo un tentativo fallito: rifiutato (serve una decisione)"
  st_check "il rifiuto nomina il tentativo non concluso" logged "tentativo non concluso"
  st_run "$r" swap; st_rc 1 "swap dopo un tentativo fallito: rifiutato"
  st_check "dopo il rifiuto i link restano" all_links "$r"

  echo "- 3. copia alterata nella dimensione, con un file in meno, finita dentro una cartella creata da altri, o sorgente che cambia intanto"
  r="$sb/s3"; st_tree "$r"; st_run "$r" copy RESTORE_TEST_CORRUPT=size; st_rc 1 "copy con copia alterata (size)"
  st_check "size: scoperta dal confronto di elenco e dimensioni" logged "DIFFERENZE di elenco o di dimensioni"
  st_check "size: i link restano" all_links "$r"
  r="$sb/s3b"; st_tree "$r"; st_run "$r" copy RESTORE_TEST_CORRUPT=missing; st_rc 1 "copy con un file mancante nella copia"
  st_check "missing: scoperta dal confronto di elenco e dimensioni" logged "DIFFERENZE di elenco o di dimensioni"
  st_check "missing: i link restano" all_links "$r"
  r="$sb/s3c"; st_tree "$r"; st_run "$r" copy RESTORE_TEST_CORRUPT=prestage; st_rc 1 "copy finita dentro una cartella provvisoria creata da altri"
  st_check "copia annidata: scoperta, nessuna ricevuta" absent "$r/out/$T1.copy.receipt.txt"
  st_check "copia annidata: i link restano" all_links "$r"
  r="$sb/s3d"; st_tree "$r"; st_run "$r" copy RESTORE_TEST_CORRUPT=srcchange; st_rc 1 "copy con la sorgente che cambia durante la copia"
  st_check "sorgente cambiata durante la copia: scoperta dal secondo elenco della sorgente" logged "CAMBIATA durante la copia: copia lasciata"
  st_check "sorgente cambiata durante la copia: nessuna ricevuta" absent "$r/out/$T1.copy.receipt.txt"
  r="$sb/s3e"; st_tree "$r"; st_run "$r" copy RESTORE_TEST_CORRUPT=srcrewrite; st_rc 1 "copy con un file della sorgente riscritto durante la copia, stessa dimensione"
  st_check "file riscritto: scoperto rileggendo la sorgente" logged "CAMBIATA durante la copia (contenuto"
  st_check "file riscritto: nessuna ricevuta" absent "$r/out/$T1.copy.receipt.txt"
  st_check "file riscritto: i link restano" all_links "$r"
  r="$sb/s3f"; st_tree "$r"; st_run "$r" copy RESTORE_TEST_CORRUPT=stagelink; st_rc 1 "copy con un link finito dentro la copia"
  st_check "link nella copia: lo dice" logged "LA COPIA contiene link o file speciali"
  st_check "link nella copia: nessuna ricevuta" absent "$r/out/$T1.copy.receipt.txt"
  r="$sb/s3g"; st_tree "$r"; st_run "$r" copy RESTORE_TEST_CORRUPT=srcdir; st_rc 1 "copy con una cartella comparsa nella sorgente durante la copia"
  st_check "cartella comparsa: scoperta rileggendo l'albero della sorgente" logged "CAMBIATA durante la copia (albero"
  st_check "cartella comparsa: nessuna ricevuta" absent "$r/out/$T1.copy.receipt.txt"
  r="$sb/s3h"; st_tree "$r"; st_run "$r" copy RESTORE_TEST_CORRUPT=srclink; st_rc 1 "copy con un link comparso nella sorgente durante la copia"
  st_check "link comparso nella sorgente: lo dice" logged "CAMBIATA durante la copia (link o file speciali"
  st_check "link comparso nella sorgente: nessuna ricevuta" absent "$r/out/$T1.copy.receipt.txt"

  echo "- 4. sorgente cambiata dopo la copia: lo scambio si ferma prima di toccare qualunque voce"
  r="$sb/s4"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  printf 'scritto dopo la copia\n' > "$r/scratch/$R5/nuovo.json"
  st_run "$r" swap; st_rc 1 "swap con sorgente cambiata"
  st_check "sorgente cambiata: tutti i link restano" all_links "$r"
  st_check "sorgente cambiata: tutte le copie restano" all_stage "$r"
  st_check "il rifiuto lo dice" logged "cambiata dopo la copia"

  echo "- 5. copia provvisoria o manifest alterati dopo la verifica: lo scambio li scopre"
  r="$sb/s5"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  printf 'X' | dd of="$r/work/$R9$STAGE_SUFFIX/a.json" bs=1 count=1 conv=notrunc 2>/dev/null
  st_run "$r" swap; st_rc 1 "swap con copia alterata dopo la verifica"
  st_check "copia alterata: tutti i link restano" all_links "$r"
  r="$sb/s5b"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  printf './intruso\n' >> "$r/out/$T9.copy.dirs"
  st_run "$r" swap; st_rc 1 "swap con un manifest alterato dopo la copia"
  st_check "manifest alterato: scoperto dal confronto con la ricevuta" logged "non coincidono con la ricevuta"
  st_check "manifest alterato: tutti i link restano" all_links "$r"
  r="$sb/s5c"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  printf 'stato: COPIA_VERIFICATA\n' > "$r/out/$T5.copy.receipt.txt"
  st_run "$r" swap; st_rc 1 "swap con una ricevuta troncata"
  st_check "ricevuta troncata: tutti i link restano" all_links "$r"
  r="$sb/s5d"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  ln -s /dev/null "$r/work/$R9$STAGE_SUFFIX/link_dopo"
  st_run "$r" swap; st_rc 1 "swap con un link comparso nella copia dopo la verifica"
  st_check "link nella copia dopo la verifica: lo dice" logged "NELLA COPIA ci sono link o file speciali"
  st_check "link nella copia dopo la verifica: tutti i link restano" all_links "$r"
  r="$sb/s5e"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  mkdir -- "$r/scratch/$R9/cartella_dopo"
  st_run "$r" swap; st_rc 1 "swap con una cartella vuota comparsa nella sorgente dopo la copia"
  st_check "cartella comparsa dopo la copia: lo dice" logged "cambiata dopo la copia (albero delle cartelle)"
  st_check "cartella comparsa dopo la copia: tutti i link restano" all_links "$r"

  echo "- 6. sorgente cancellata dopo la copia verificata (pulizia), anche con un link relativo: swap rifiuta, poi riesce con RESTORE_SWAP_SOURCE=ignore"
  r="$sb/s6"; st_tree "$r"; rm -f -- "$r/work/$R5"; ln -s "../../../scratch/$R5" "$r/work/$R5"
  st_run "$r" copy; st_rc 0 "copy (una voce ha un link relativo)"
  cp "$r/scratch/$R1/a.json" "$r/atteso_a.json"; rm -rf -- "$r/scratch/$R1" "$r/scratch/$R5"
  st_run "$r" swap; st_rc 1 "swap con sorgente sparita: rifiutato"
  st_check "sorgente sparita: i link restano" all_links "$r"
  st_run "$r" swap RESTORE_SWAP_SOURCE=ignore; st_rc 0 "swap con RESTORE_SWAP_SOURCE=ignore"
  st_check "ignore: la prima voce e' una cartella vera" is_realdir "$r/work/$R1"
  st_check "ignore: contenuto giusto" same "$r/atteso_a.json" "$r/work/$R1/a.json"
  st_check "ignore: la voce con il link relativo e' scambiata" is_realdir "$r/work/$R5"
  st_check "ignore: anche l'ultima voce e' scambiata" is_realdir "$r/work/$R9"
  r="$sb/s6b"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  rm -rf -- "$r/scratch/$R1"; mkdir -p "$r/altrove"; rm -f -- "$r/work/$R1"; ln -s "$r/altrove" "$r/work/$R1"
  st_run "$r" swap RESTORE_SWAP_SOURCE=ignore; st_rc 1 "swap con sorgente sparita e link ripuntato altrove: rifiutato anche con ignore"
  st_check "link ripuntato: lo dice" logged "non porta alla sorgente attesa"
  st_check "link ripuntato: resta com'e'" test "$(readlink "$r/work/$R1")" = "$r/altrove"
  st_check "link ripuntato: niente in archivio" absent "$r/out/vecchi_link/$T1"
  st_check "link ripuntato: le altre voci restano link" is_link "$r/work/$R9"

  echo "- 7. scambio che fallisce o viene interrotto a meta'"
  r="$sb/s7"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  st_run "$r" swap RESTORE_TEST_CORRUPT=swapfail; st_rc 1 "swap con rinomina fallita"
  st_check "rinomina fallita: tutti i link sono al loro posto" all_links "$r"
  st_check "rinomina fallita: le copie restano" all_stage "$r"
  st_check "rinomina fallita: nessun link lasciato in archivio" absent "$r/out/vecchi_link/$T1"
  st_run "$r" swap; st_rc 0 "swap dopo il ripristino"
  st_check "dopo il ripristino lo scambio riesce" all_real "$r"
  r="$sb/s7b"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  st_run "$r" swap RESTORE_TEST_CORRUPT=sigterm; st_rc 0 "swap con SIGTERM fra le due rinomine: il segnale non lo ferma li'"
  st_check "SIGTERM: tutte le voci sono cartelle vere" all_real "$r"
  r="$sb/s7c"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  { st_run "$r" swap RESTORE_TEST_CORRUPT=swapkill; } 2>/dev/null; st_rc 137 "swap ucciso (SIGKILL) fra le due rinomine"
  st_run "$r" dry-run; st_rc 1 "dry-run dopo lo scambio interrotto"
  st_check "lo stato interrotto viene riconosciuto e dice come tornare a prima" logged "scambio interrotto fra le due rinomine"
  st_run "$r" swap; st_rc 1 "swap dopo lo scambio interrotto: rifiutato"
  mv -- "$r/out/vecchi_link/$T1" "$r/work/$R1"
  st_run "$r" swap; st_rc 0 "swap dopo aver rimesso il link a mano"
  st_check "dopo il ripristino a mano lo scambio riesce" all_real "$r"
  r="$sb/s7d"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  st_run "$r" swap RESTORE_TEST_CORRUPT=redst; st_rc 1 "swap con il percorso ricreato da altri fra le due rinomine"
  st_check "percorso ricreato: lo dice" logged "esiste di nuovo dopo lo spostamento del link"
  st_check "percorso ricreato: la copia verificata e' intatta" same "$r/scratch/$R1/a.json" "$r/work/$R1$STAGE_SUFFIX/a.json"
  st_check "percorso ricreato: il link e' in archivio" is_link "$r/out/vecchi_link/$T1"
  st_run "$r" dry-run; st_rc 1 "dry-run dopo il percorso ricreato"
  st_check "il rifiuto descrive la situazione" logged "presenti insieme"
  r="$sb/s7e"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  mkdir -p "$r/out/vecchi_link"; : > "$r/out/vecchi_link/$T1"
  st_run "$r" swap; st_rc 1 "swap con l'archivio dei vecchi link gia' occupato da quel nome: rifiutato"
  st_check "archivio occupato: lo dice" logged "RIFIUTATO: esiste gia'"
  st_check "archivio occupato: tutti i link restano" all_links "$r"
  st_check "archivio occupato: il file che c'era non e' stato sostituito" test -f "$r/out/vecchi_link/$T1"
  r="$sb/s7f"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  st_run "$r" swap RESTORE_TEST_CORRUPT=postswap; st_rc 1 "swap con una scrittura nella cartella subito dopo le due rinomine"
  st_check "dopo le due rinomine: il messaggio dice che sono avvenute e come tornare a prima" logged "LE DUE RINOMINE SONO STATE ESEGUITE"
  st_check "dopo le due rinomine: la prima voce e' una cartella vera" is_realdir "$r/work/$R1"
  st_check "dopo le due rinomine: nessuna ricevuta di scambio" absent "$r/out/$T1.swap.receipt.txt"
  st_check "dopo le due rinomine: le voci successive restano link" is_link "$r/work/$R9"
  st_run "$r" dry-run; st_rc 1 "dry-run dopo uno scambio senza ricevuta"
  st_check "lo scambio senza ricevuta viene riconosciuto" logged "scambio avvenuto senza ricevuta"
  r="$sb/s7g"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  st_run "$r" swap RESTORE_TEST_CORRUPT=swapfailbusy; st_rc 1 "swap con rinomina fallita e percorso ricreato da altri in quell'istante"
  st_check "percorso occupato: lo dice e non rimette il link" logged "NON RIPRISTINATO: "
  st_check "percorso occupato: quello che altri hanno creato non e' stato sostituito dal link" not_link "$r/work/$R1"
  st_check "percorso occupato: il link e' in archivio" is_link "$r/out/vecchi_link/$T1"
  st_check "percorso occupato: la copia verificata e' intatta" same "$r/scratch/$R1/a.json" "$r/work/$R1$STAGE_SUFFIX/a.json"
  r="$sb/s7h"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  st_run "$r" swap "RESTORE_ITEMS=${R1##*/}"; st_rc 0 "swap di una voce"
  mv -- "$r/work/$R1" "$r/work/$R1$STAGE_SUFFIX" && mv -- "$r/out/vecchi_link/$T1" "$r/work/$R1"   # il ripristino manuale scritto nella ricevuta
  st_run "$r" swap "RESTORE_ITEMS=${R1##*/}"; st_rc 1 "swap dopo un ripristino manuale, con la vecchia ricevuta dello scambio ancora li': rifiutato"
  st_check "ripristino manuale: lo dice" logged "c'e' gia' la ricevuta di uno scambio"
  st_check "ripristino manuale: la voce resta un link" is_link "$r/work/$R1"
  st_check "ripristino manuale: la copia resta dov'e'" is_realdir "$r/work/$R1$STAGE_SUFFIX"
  r="$sb/s7i"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  ln -s "$r/non_esiste" "$r/out/$T1.swap.receipt.txt"
  st_run "$r" swap "RESTORE_ITEMS=${R1##*/}"; st_rc 1 "swap con un link rotto al posto della ricevuta dello scambio: rifiutato"
  st_check "link rotto al posto della ricevuta: lo dice" logged "c'e' gia' la ricevuta di uno scambio"
  st_check "link rotto al posto della ricevuta: la voce resta un link" is_link "$r/work/$R1"

  echo "- 8. situazioni non previste su WORK: ogni voce coinvolta viene rifiutata e nulla parte"
  r="$sb/s8"; st_tree "$r"; rm -f -- "$r/work/$R5"; mkdir -p "$r/altrove"; ln -s "$r/altrove" "$r/work/$R5"
  st_run "$r" dry-run; st_rc 1 "dry-run con un link che porta altrove"
  st_run "$r" copy; st_rc 1 "copy con un link che porta altrove"
  st_check "link altrove: nessuna copia provvisoria creata" no_stage "$r"
  st_check "link altrove: nessun manifest scritto" absent "$r/out"
  r="$sb/s8b"; st_tree "$r"; rm -f -- "$r/work/$R5"; mkdir -p "$r/work/$R5"; printf 'gia qui\n' > "$r/work/$R5/x"; printf 'gia qui\n' > "$r/atteso_x"
  st_run "$r" copy; st_rc 1 "copy con una voce gia' cartella vera e senza ricevuta: rifiutato"
  st_check "voce gia' vera: lo dice" logged "senza ricevuta di scambio"
  st_check "voce gia' vera: non toccata" same "$r/atteso_x" "$r/work/$R5/x"
  st_check "voce gia' vera: nessun file aggiunto" test "$(find "$r/work/$R5" -type f | wc -l | tr -d ' ')" = 1
  st_check "voce gia' vera: nessuna copia provvisoria creata" no_stage "$r"
  st_run "$r" copy "RESTORE_ITEMS=${R1##*/}"; st_rc 0 "copy di un'altra voce, scelta con RESTORE_ITEMS"
  r="$sb/s8c"; st_tree "$r"; ln -s /dev/null "$r/scratch/$R9/link_dentro"
  st_run "$r" copy; st_rc 1 "copy con un link dentro una sorgente"
  st_check "link dentro la sorgente: nessuna copia provvisoria creata" no_stage "$r"
  r="$sb/s8d"; st_tree "$r"; mkdir -p "$r/fuori"; mv -- "$r/work/wearusfm_runs/results/passo6" "$r/fuori/passo6"
  ln -s "$r/fuori/passo6" "$r/work/wearusfm_runs/results/passo6"
  st_run "$r" copy; st_rc 1 "copy con una cartella genitrice che porta fuori da WORK"
  st_check "genitrice fuori da WORK: lo dice" logged "non sta fisicamente sotto WORK"
  st_check "genitrice fuori da WORK: nessuna copia creata la' fuori" absent "$r/fuori/passo6/${R9##*/}$STAGE_SUFFIX"
  st_check "genitrice fuori da WORK: nessuna copia provvisoria nemmeno per le altre voci" absent "$r/work/$R1$STAGE_SUFFIX"
  st_run "$r" dry-run SLURM_JOB_ID=12345; st_rc 2 "cartella di prova dentro un job SLURM: rifiutata"
  r="$sb/s8e"; st_tree "$r"; mkdir -p "$sb/fuori_s8e"; mv -- "$r/scratch/wearusfm_runs" "$sb/fuori_s8e/wearusfm_runs"
  ln -s "$sb/fuori_s8e/wearusfm_runs" "$r/scratch/wearusfm_runs"; cp "$sb/fuori_s8e/$R1/a.json" "$r/atteso_fuori.json"
  st_run "$r" copy RESTORE_TEST_CORRUPT=srcrewrite; st_rc 2 "cartella di prova con le sorgenti fuori, raggiunte da un link intermedio: rifiutata"
  st_check "sorgenti fuori dalla cartella di prova: lo dice" logged "porta fuori dalla cartella di prova"
  st_check "sorgenti fuori dalla cartella di prova: il file la' fuori non e' stato toccato" same "$r/atteso_fuori.json" "$sb/fuori_s8e/$R1/a.json"

  echo "- 9. attese, quota, sottoinsieme, uso non valido"
  r="$sb/s9"; st_tree "$r"; printf '%s 7 0\n' "$R1" > "$r/attesi.txt"
  st_run "$r" copy; st_rc 1 "copy con un numero di file diverso dall'atteso"
  st_check "attese: il rifiuto dice quanti file" logged "ha 3 file, attesi 7"
  st_check "attese: nessuna copia provvisoria creata" no_stage "$r"
  printf '%s 3 999\n' "$R1" > "$r/attesi.txt"
  st_run "$r" copy; st_rc 1 "copy con byte diversi dagli attesi"
  st_check "attese: il rifiuto nomina i byte" logged "byte, attesi 999"
  printf '%s 3 0\n' "$R1" > "$r/attesi.txt"
  st_run "$r" copy RESTORE_TEST_FREE_KB=10; st_rc 1 "copy con quota insufficiente"
  st_check "quota: fermata dal controllo iniziale, prima di qualunque voce" logged "spazio insufficiente sopra la soglia: nessuna copia eseguita"
  st_check "quota: nessuna copia provvisoria creata" no_stage "$r"
  st_run "$r" copy "RESTORE_ITEMS=${R5##*/}"; st_rc 0 "copy di una sola voce (RESTORE_ITEMS)"
  st_check "sottoinsieme: la voce scelta e' copiata" is_realdir "$r/work/$R5$STAGE_SUFFIX"
  st_check "sottoinsieme: le altre no" absent "$r/work/$R1$STAGE_SUFFIX"
  st_run "$r" swap "RESTORE_ITEMS=${R5##*/}"; st_rc 0 "swap di una sola voce"
  st_check "sottoinsieme: la voce scelta e' una cartella vera" is_realdir "$r/work/$R5"
  st_check "sottoinsieme: le altre restano link" is_link "$r/work/$R1"
  st_run "$r" swap; st_rc 1 "swap di tutte quando alcune non sono copiate: rifiutato"
  st_check "il rifiuto lo dice" logged "non sono ancora copiate"
  st_run "$r" copy; st_rc 0 "copy delle voci rimaste"
  st_run "$r" swap; st_rc 0 "swap delle voci rimaste"
  st_check "alla fine tutte le voci sono cartelle vere" all_real "$r"
  st_run "$r" dry-run RESTORE_ITEMS=non_esiste; st_rc 2 "voce fuori dall'elenco chiuso"
  st_run "$r" dry-run "RESTORE_ITEMS=${R5##*/},non_esiste"; st_rc 2 "voce fuori dall'elenco chiuso insieme a una valida"
  st_check "il rifiuto nomina la voce" logged "fuori dall'elenco chiuso: non_esiste"
  st_run "$r" dry-run "RESTORE_ITEMS=${R5##*/},${R5##*/}"; st_rc 2 "voce ripetuta"
  st_run "$r" dry-run "RESTORE_ITEMS=${R5##*/}:${R1##*/}"; st_rc 0 "due voci separate da due punti"
  st_check "i due punti separano le voci" logged "voci scelte: 2 su"
  st_run "$r" dry-run "RESTORE_ITEMS=${R5##*/}:${R5##*/}"; st_rc 2 "voce ripetuta, separata da due punti"
  st_run "$r" nonvalido; st_rc 2 "modo non valido"
  r="$sb/s9b"; st_tree "$r"
  st_run "$r" copy EXPECTED_SCRIPT_SHA256=; st_rc 2 "copy senza lo sha256 atteso dello script"
  st_check "il rifiuto chiede lo sha256 atteso" logged "richiede EXPECTED_SCRIPT_SHA256"
  st_check "senza sha256 atteso: nessuna copia provvisoria creata" no_stage "$r"
  st_run "$r" copy EXPECTED_SCRIPT_SHA256=0000000000000000000000000000000000000000000000000000000000000000
  st_rc 2 "copy con uno sha256 atteso diverso da quello del file"
  st_check "il rifiuto mostra i due sha256" logged "atteso 0000000000000000000000000000000000000000000000000000000000000000"
  st_check "sha256 diverso: nessuna copia provvisoria creata" no_stage "$r"
  st_run "$r" dry-run EXPECTED_SCRIPT_SHA256=; st_rc 0 "dry-run senza lo sha256 atteso (solo letture)"
  st_run "$r" copy; st_rc 0 "copy con lo sha256 giusto"
  st_run "$r" swap EXPECTED_SCRIPT_SHA256=; st_rc 2 "swap senza lo sha256 atteso dello script"
  st_check "swap senza sha256 atteso: i link restano" all_links "$r"

  echo "- 10. manifest storico del 06/11: assente ci si ferma, diverso ci si ferma, e un tentativo fermato non blocca il successivo"
  r="$sb/s10"; st_tree "$r"; mv -- "$r/riferimenti/$T9.source.sha256" "$r/manifest_messo_da_parte"
  st_run "$r" dry-run; st_rc 1 "dry-run con un manifest storico assente"
  st_check "il dry-run lo dice" logged "atteso e assente"
  st_run "$r" copy; st_rc 1 "copy con un manifest storico assente"
  st_check "manifest assente: nessuna copia provvisoria creata" no_stage "$r"
  st_check "manifest assente: nulla scritto" absent "$r/out"
  sed "1s/^[0-9a-f]*/$(printf '%064d' 0)/" "$r/manifest_messo_da_parte" > "$r/riferimenti/$T9.source.sha256"   # stesso elenco, uno sha256 diverso
  st_run "$r" copy; st_rc 1 "copy con un manifest storico diverso in uno sha256"
  st_check "manifest diverso: lo dice" logged "NON COINCIDE con il manifest storico"
  st_check "manifest diverso: nessuna copia provvisoria per quella voce" absent "$r/work/$R9$STAGE_SUFFIX"
  st_check "manifest diverso: le voci precedenti sono copiate" is_realdir "$r/work/$R1$STAGE_SUFFIX"
  rm -f -- "$r/riferimenti/$T9.source.sha256"; mv -- "$r/manifest_messo_da_parte" "$r/riferimenti/$T9.source.sha256"
  st_run "$r" copy; st_rc 0 "copy dopo aver rimesso il manifest giusto: il tentativo fermato non blocca"
  st_check "alla fine tutte le copie provvisorie esistono" all_stage "$r"
  r="$sb/s10b"; st_tree "$r"; rm -f -- "$r/riferimenti/$T9.source.sha256"
  st_run "$r" copy RESTORE_REF_MANIFEST=ifpresent; st_rc 0 "copy senza manifest storico, con RESTORE_REF_MANIFEST=ifpresent"
  st_check "la ricevuta dice che il confronto con il 06/11 non c'e' stato" grep -q "confronto con il 06/11 NON fatto" "$r/out/$T9.copy.receipt.txt"
  r="$sb/s10c"; st_tree "$r"
  printf '0000000000000000000000000000000000000000000000000000000000000000  ./a.json\n' > "$r/riferimenti/$T5.source.sha256"
  st_run "$r" copy "RESTORE_ITEMS=${R5##*/}"; st_rc 1 "copy con un manifest storico che elenca altri file, per una voce che non lo richiede"
  st_check "manifest diverso: nessuna copia provvisoria" absent "$r/work/$R5$STAGE_SUFFIX"
  st_check "manifest diverso: il rifiuto arriva dai controlli iniziali" logged "non ha lo stesso elenco di file"
  r="$sb/s10d"; st_tree "$r"; sed '1d' "$r/riferimenti/$T9.source.sha256" > "$r/manifest_corto"; mv -- "$r/manifest_corto" "$r/riferimenti/$T9.source.sha256"
  st_run "$r" dry-run; st_rc 1 "dry-run con un manifest storico a cui manca un file"
  st_check "il dry-run lo dice" logged "non ha lo stesso elenco di file"
  st_run "$r" copy; st_rc 1 "copy con un manifest storico a cui manca un file: rifiutata prima di copiare qualunque voce"
  st_check "manifest con un altro elenco: nessuna copia provvisoria creata" no_stage "$r"

  echo "- 11. cancello della copia: solo i job di questa campagna la fermano"
  r="$sb/s11"; st_tree "$r"
  st_run "$r" copy "RESTORE_TEST_RUNNING=111|STORAGE-RESTORE-SWAP-FINTO"; st_rc 3 "copy con un altro job della campagna in esecuzione: rifiutato"
  st_check "campagna: nessuna copia provvisoria creata" no_stage "$r"
  st_check "campagna: nulla scritto" absent "$r/out"
  st_run "$r" copy "RESTORE_TEST_RUNNING=111|STORAGE-RESTORE-X|PENDING|RUNNING"; st_rc 3 "copy con un job della campagna in esecuzione che ha |PENDING nel nome: lo stato e' l'ultimo campo, rifiutato"
  st_check "campagna, nome con la barra verticale: nessuna copia provvisoria creata" no_stage "$r"
  st_run "$r" copy RESTORE_TEST_RUNNING_FAIL=1; st_rc 3 "copy con la coda che non risponde: rifiutato"
  st_check "coda muta: nessuna copia provvisoria creata" no_stage "$r"
  st_run "$r" copy "RESTORE_TEST_RUNNING=111|JOB-FINTO;222|STORAGE-RESTORE-SWAP-FINTO|PENDING"; st_rc 0 "copy con job estranei alla campagna in esecuzione"
  st_check "la copia non aspetta gli altri job" all_stage "$r"

  echo "- 12. guardie: prefissi dei job estranei, quota inaffidabile, tetto dei byte, sorgente che cambia dopo i controlli iniziali, aree vere"
  r="$sb/s12"; st_tree "$r"; st_run "$r" copy; st_rc 0 "copy"
  st_run "$r" swap "RESTORE_TEST_RUNNING=111|JOB-ALTRO" 'RESTORE_SWAP_IGNORE_PREFIXES=JOB-FINTO:'; st_rc 2 "elenco con un prefisso vuoto (accetterebbe ogni job): rifiutato"
  st_check "prefisso vuoto: i link restano" all_links "$r"
  st_run "$r" swap "RESTORE_TEST_RUNNING=111|JOB-ALTRO" 'RESTORE_SWAP_IGNORE_PREFIXES=JOB'; st_rc 2 "prefisso piu' corto di 4 caratteri: rifiutato"
  st_check "il rifiuto dice che e' troppo corto" logged "piu' corto di 4 caratteri"
  st_run "$r" swap "RESTORE_TEST_RUNNING=111|JOB-ALTRO" 'RESTORE_SWAP_IGNORE_PREFIXES=^JOB-FINTO|'; st_rc 2 "prefisso scritto come un'espressione regolare: rifiutato"
  st_check "il rifiuto nomina i caratteri non ammessi" logged "caratteri non ammessi"
  st_check "dopo i rifiuti i link restano" all_links "$r"
  st_run "$r" swap "RESTORE_TEST_RUNNING=111|JOB-ALTRO" 'RESTORE_SWAP_IGNORE_PREFIXES=JOB-FINTO'; st_rc 3 "prefisso valido che non nomina il job attivo: il cancello rifiuta"
  st_run "$r" swap "RESTORE_TEST_RUNNING=111|ALTRO-JOB-FINTO" 'RESTORE_SWAP_IGNORE_PREFIXES=JOB-FINTO'; st_rc 3 "il prefisso vale solo all'inizio del nome: un job che lo contiene piu' avanti blocca"
  st_run "$r" swap "RESTORE_TEST_RUNNING=111|NOME|COMPLETING|RUNNING"; st_rc 3 "job in esecuzione con |COMPLETING nel nome: lo stato e' l'ultimo campo, il job blocca"
  st_check "cancello: i link restano" all_links "$r"
  st_run "$r" swap "RESTORE_TEST_RUNNING=111|JOB-FINTO-1;222|PROVA-2|PENDING" 'RESTORE_SWAP_IGNORE_PREFIXES=JOB-FINTO:PROVA-'; st_rc 0 "due prefissi, due job dichiarati estranei: lo scambio procede"
  st_check "due prefissi: tutte le voci sono cartelle vere" all_real "$r"
  st_check "due prefissi: la ricevuta nomina anche il secondo job" grep -q "PROVA-2 (PENDING)" "$r/out/$T1.swap.receipt.txt"
  r="$sb/s12b"; st_tree "$r"
  st_run "$r" copy 'RESTORE_TEST_QUOTA_LINE=/finto/work [1050000000] 1073741824 1073741824 - 10 0 0 -'; st_rc 1 "copy con gli usati della quota fra parentesi quadre (valore inaffidabile)"
  st_check "quota inaffidabile: lo dice" logged "FALLITA la lettura della quota"
  st_check "quota inaffidabile: nessuna copia provvisoria creata" no_stage "$r"
  st_run "$r" copy 'RESTORE_TEST_QUOTA_LINE=/finto/work 1050000000 [1073741824] 1073741824 - 10 0 0 -'; st_rc 1 "copy con la quota fra parentesi quadre"
  st_run "$r" dry-run "RESTORE_TEST_QUOTA_LINE=$(printf '/finto/work/con/un/percorso/lungo\n 100* 999999999999 999999999999 - 10 0 0 -')"; st_rc 0 "dry-run con la quota su due righe e l'asterisco degli usati oltre la quota"
  st_check "quota su due righe: letta" logged "999999999899 kB liberi"
  st_run "$r" copy RESTORE_TEST_MAX_COPY_KB=1; st_rc 1 "copy con piu' byte del tetto su cui e' stimato il tempo"
  st_check "tetto dei byte: lo dice" logged "piu' del tetto"
  st_check "tetto dei byte: nessuna copia provvisoria creata" no_stage "$r"
  st_run "$r" dry-run RESTORE_TEST_MAX_COPY_KB=1; st_rc 0 "dry-run con piu' byte del tetto"
  st_check "tetto dei byte: il dry-run avvisa" logged "ATTENZIONE: da copiare"
  printf '%s 3 0\n' "$R1" > "$r/attesi.txt"
  st_run "$r" copy RESTORE_TEST_CORRUPT=srcshrink; st_rc 1 "copy con un file della sorgente sparito dopo i controlli iniziali"
  st_check "file sparito: scoperto subito prima di copiare la voce" logged "LA SORGENTE ORA HA 2 file"
  st_check "file sparito: nessuna copia provvisoria creata" no_stage "$r"
  r="$sb/s12c"; st_tree "$r"
  kb1=$(( ($(listing "$r/scratch/$R1" | awk '{s += $1} END {printf "%.0f", s + 0}') + 1023) / 1024 ))   # kB di una voce finta: sono tutte uguali
  st_run "$r" copy RESTORE_TEST_CORRUPT=srcgrow "RESTORE_TEST_MAX_COPY_KB=$((9 * kb1))"; st_rc 1 "copy con un file cresciuto dopo i controlli iniziali, oltre il tetto"
  st_check "file cresciuto: scoperto ricontando voce per voce" logged "CRESCIUTA dopo i controlli iniziali"
  st_check "file cresciuto: la prima voce era stata copiata" is_realdir "$r/work/$R1$STAGE_SUFFIX"
  st_check "file cresciuto: l'ultima voce non e' stata copiata" absent "$r/work/$R9$STAGE_SUFFIX"
  st_check "un percorso scritto sotto /leonardo e' riconosciuto come area vera" in_real_areas /leonardo_work/qualcosa
  st_check "un link verso un'area vera con un altro prefisso fisico e' riconosciuto" real_alias "$sb"
  st_check "la cartella dell'autotest non e' un'area vera" not_real "$sb"
  st_check "TMPDIR nelle aree vere: l'autotest userebbe /tmp" test "$(TMPDIR=/leonardo_scratch/large/x selftest_base)" = /tmp
  st_check "TMPDIR che non esiste: l'autotest userebbe /tmp" test "$(TMPDIR="$sb/non_esiste" selftest_base)" = /tmp
  st_check "TMPDIR normale: l'autotest la usa" test "$(TMPDIR="$sb" selftest_base)" = "$sb"
  if [ -d /leonardo_work ]; then  # solo sul cluster: una cartella di prova che porta alle aree vere attraverso un link (sola lettura)
    r="$sb/s12v"; mkdir -p "$r/scratch"; : > "$r/.cartella_di_prova"; ln -s /leonardo_work "$r/work"
    st_run "$r" dry-run; st_rc 2 "cartella di prova con un link verso le aree vere: rifiutata"
    st_check "il rifiuto lo dice" logged "porta alle aree vere"
    rm -f -- "$r/work"
    st_check "TMPDIR dentro le aree vere (cartella che esiste): l'autotest userebbe /tmp" test "$(TMPDIR=/leonardo_work selftest_base)" = /tmp
  fi
  if [ -d "$REAL_S_ROOT" ]; then  # solo sul cluster: lo stesso per lo scratch vero (sola lettura)
    r="$sb/s12w"; mkdir -p "$r/work"; : > "$r/.cartella_di_prova"; ln -s "$REAL_S_ROOT" "$r/scratch"
    st_run "$r" dry-run; st_rc 2 "cartella di prova con un link verso lo scratch vero: rifiutata"
    rm -f -- "$r/scratch"
  fi

  echo "AUTOTEST: $ST_PASS controlli riusciti, $ST_FAIL falliti"
  if [ "$ST_FAIL" -ne 0 ]; then echo "AUTOTEST FALLITO: cartella lasciata per l'ispezione: $sb"; return 4; fi
  case "$sb" in */restore_selftest.*) if [ -f "$sb/.radice_autotest" ]; then rm -rf -- "$sb"; fi ;; esac
  return 0
}

# ------------------------------------------------------------------------------------------------------------ principale

TEST=0
if [ "$MODE" = selftest ]; then run_selftest; exit $?; fi

SPECS=()
if [ -n "${RESTORE_ITEMS:-}" ]; then
  _rest="${RESTORE_ITEMS//:/,},"   # i due punti valgono come la virgola (servono con `sbatch --export`)
  while [ -n "$_rest" ]; do
    _want="${_rest%%,*}"; _rest="${_rest#*,}"
    [ -n "$_want" ] || continue
    _hit=""
    for _s in "${ALL_SPECS[@]}"; do _rel="${_s%%|*}"; if [ "${_rel##*/}" = "$_want" ]; then _hit="$_s"; fi; done
    if [ -z "$_hit" ]; then echo "RESTORE_ITEMS: voce fuori dall'elenco chiuso: $_want"; exit 2; fi
    for _s in ${SPECS[@]+"${SPECS[@]}"}; do if [ "$_s" = "$_hit" ]; then echo "RESTORE_ITEMS: voce ripetuta: $_want"; exit 2; fi; done
    SPECS[${#SPECS[@]}]="$_hit"
  done
  if [ "${#SPECS[@]}" -lt 1 ]; then echo "RESTORE_ITEMS senza voci"; exit 2; fi
else
  SPECS=("${ALL_SPECS[@]}")
fi

if [ -n "${RESTORE_TEST_ROOT:-}" ]; then
  if [ -n "${SLURM_JOB_ID:-}" ]; then echo "RESTORE_TEST_ROOT non e' ammesso dentro un job SLURM: nessuna operazione"; exit 2; fi
  case "$RESTORE_TEST_ROOT" in /*) ;; *) echo "RESTORE_TEST_ROOT deve essere un percorso assoluto"; exit 2 ;; esac
  case "$RESTORE_TEST_ROOT" in *..*) echo "RESTORE_TEST_ROOT con '..'"; exit 2 ;; esac
  if [ ! -f "$RESTORE_TEST_ROOT/.cartella_di_prova" ]; then echo "RESTORE_TEST_ROOT senza il segnaposto .cartella_di_prova"; exit 2; fi
  # Nemmeno attraverso un link: la cartella di prova e le sue quattro parti non devono portare fisicamente alle aree vere.
  for _d in "$RESTORE_TEST_ROOT" "$RESTORE_TEST_ROOT/scratch" "$RESTORE_TEST_ROOT/work" "$RESTORE_TEST_ROOT/out" "$RESTORE_TEST_ROOT/riferimenti"; do
    if in_real_areas "$_d"; then echo "RESTORE_TEST_ROOT porta alle aree vere: $_d: nessuna operazione"; exit 2; fi
  done
  # Nemmeno i livelli intermedi: le sorgenti finte e le cartelle che contengono le voci devono stare fisicamente dentro la
  # cartella di prova, perche' le prove scrivono e cancellano nelle sorgenti finte.
  _tp=$(phys "$RESTORE_TEST_ROOT")
  if [ -z "$_tp" ]; then echo "RESTORE_TEST_ROOT non si legge: nessuna operazione"; exit 2; fi
  for _s in "${SPECS[@]}"; do
    _rel="${_s%%|*}"
    for _d in "$RESTORE_TEST_ROOT/scratch/$_rel" "$(dirname "$RESTORE_TEST_ROOT/scratch/$_rel")" "$(dirname "$RESTORE_TEST_ROOT/work/$_rel")"; do
      _p=$(phys "$_d")
      case "$_p/" in /|"$_tp"/*) ;; *) echo "RESTORE_TEST_ROOT: $_d porta fuori dalla cartella di prova ($_p): nessuna operazione"; exit 2 ;; esac
    done
  done
  S="$RESTORE_TEST_ROOT/scratch"; W="$RESTORE_TEST_ROOT/work"; OUT="$RESTORE_TEST_ROOT/out"; REF="$RESTORE_TEST_ROOT/riferimenti"; TEST=1
  MAX_COPY_KB="${RESTORE_TEST_MAX_COPY_KB:-$MAX_COPY_KB}"   # solo nella cartella finta: per provare il tetto dei byte
else
  S="$REAL_S_ROOT"
  W="$REAL_W_ROOT"
  OUT="$REAL_W_ROOT/wearusfm_runs/results/storage_restore_20261210"
  REF="$REAL_W_ROOT/wearusfm_runs/results/storage_move_20261106"
fi
ATT="$OUT/tentativi/$RUNID"

if [ -f "$SELF" ] && [ -r "$SELF" ]; then SELF_SHA=$($SHA_CMD "$SELF" | cut -d' ' -f1); else SELF_SHA="non disponibile (script letto da stdin)"; fi
IGNORED_NAMES=""

echo "modo: $MODE; voci scelte: ${#SPECS[@]} su ${#ALL_SPECS[@]}; da $S a $W; ricevute in $OUT"
echo "job: $RUNID su $(hostname), $(date '+%Y-%m-%d %H:%M:%S %Z'); commit atteso: ${EXPECTED_SHA:-}; sha256 dello script: $SELF_SHA"
_rp="${REAL_PHYS[@]+${REAL_PHYS[*]}}"; echo "percorsi fisici delle aree vere su questa macchina: ${_rp:-nessuno (le aree non esistono qui)}"

# Identita' del file: copy e swap girano solo se il file eseguito e' quello approvato.
if [ -n "${EXPECTED_SCRIPT_SHA256:-}" ] && [ "$SELF_SHA" != "$EXPECTED_SCRIPT_SHA256" ]; then
  echo "=== lo script eseguito ha sha256 $SELF_SHA, atteso $EXPECTED_SCRIPT_SHA256: nessuna operazione ==="; exit 2
fi
if [ "$MODE" != dry-run ] && [ -z "${EXPECTED_SCRIPT_SHA256:-}" ]; then
  echo "=== $MODE richiede EXPECTED_SCRIPT_SHA256 (sha256 del file approvato): nessuna operazione ==="; exit 2
fi

if [ "$TEST" = 0 ] && [ "$MODE" != dry-run ]; then
  # Qui lo script e' un file leggibile: lo sha256 calcolato sopra coincide con quello atteso.
  echo "--- autotest in cartella finta: stesso file, stesse funzioni, strumenti di questo nodo (TMPDIR=${TMPDIR:-non impostata})"
  if ! env -u RESTORE_ITEMS -u RESTORE_SWAP_IGNORE_PREFIXES -u RESTORE_SWAP_SOURCE -u RESTORE_REF_MANIFEST -u RESTORE_TEST_ROOT \
       RESTORE_MODE=selftest bash "$SELF"; then
    echo "=== AUTOTEST FALLITO: nessuna operazione sui dati veri ==="; exit 4
  fi
fi

echo "--- quota di progetto di WORK prima (kB usati, limite)"; quota_line
case "$MODE" in
  dry-run) main_dryrun; rc=$? ;;
  copy)    main_copy; rc=$? ;;
  swap)    main_swap; rc=$? ;;
esac
echo "--- quota di progetto di WORK dopo"; quota_line
exit "$rc"
