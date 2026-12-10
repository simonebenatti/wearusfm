#!/bin/bash
# STAMPA (non esegue) i comandi di invio del ritorno da $SCRATCH a $WORK, ricavando dal repo lo sha256 dello script e il
# commit che lo contiene. Da eseguire dalla radice del repo, con lo script committato, subito prima dell'invio.
#
# Uso:  bash results/infra/scratch_plan_20261210/stampa_comandi.sh
#
# Job dichiarati estranei allo scambio (solo se Simone li ha approvati): i PREFISSI dei loro nomi si passano QUI, al
# momento della stampa, e non si scrivono in nessun file del repo. Un elenco per gruppo, perche' i due gruppi hanno
# lettori diversi; piu' prefissi si separano con i due punti:
#   PREFISSI_ESTRANEI_G1='CONTRAST-LONG-' PREFISSI_ESTRANEI_G2='<p1>:<p2>' bash results/infra/scratch_plan_20261210/stampa_comandi.sh
# Un job e' estraneo solo se il suo nome COMINCIA con uno dei prefissi (non sono espressioni regolari). Ogni prefisso:
# almeno 4 caratteri fra lettere, cifre, _ . e - (niente virgole: in `sbatch --export` separano le variabili). Lo stesso
# controllo lo rifa' il job. Attenzione: i prefissi entrano nel comando di sbatch, quindi nel ledger comune (colonna
# `comando`), nel log del job e nella ricevuta dello scambio su $WORK.
set -eu
export LC_ALL=C
SCRIPT=scripts/slurm/restore_scratch_to_work.sbatch
ATTESO_PIANO=6bc66346b95256d4b6ee480a619f23b1d18fbb6989626ac2b0121bc4415d0ad3   # sha256 del file descritto e provato nel piano del 10/12
if [ -n "$(git status --porcelain -- "$SCRIPT")" ]; then echo "lo script ha modifiche non committate: nessun comando stampato"; exit 1; fi
SHA=$(shasum -a 256 "$SCRIPT" | cut -d' ' -f1)
if [ "$SHA" != "$ATTESO_PIANO" ]; then echo "lo script ($SHA) non e' quello del piano ($ATTESO_PIANO): serve una nuova rilettura, nessun comando stampato"; exit 1; fi
COMMIT=$(git log -1 --format=%H -- "$SCRIPT")
if [ -z "$COMMIT" ]; then echo "lo script non e' in nessun commit: nessun comando stampato"; exit 1; fi
if [ "$(git show "$COMMIT:$SCRIPT" | shasum -a 256 | cut -d' ' -f1)" != "$SHA" ]; then echo "il file nel commit $COMMIT e' diverso da quello sul disco"; exit 1; fi
for v in "${PREFISSI_ESTRANEI_G1:-}" "${PREFISSI_ESTRANEI_G2:-}"; do
  [ -n "$v" ] || continue
  rest="$v:"
  while [ -n "$rest" ]; do
    p="${rest%%:*}"; rest="${rest#*:}"
    case "$p" in
      ""|?|??|???) echo "prefissi non ammessi (un prefisso vuoto o piu' corto di 4 caratteri): nessun comando stampato"; exit 1 ;;
      *[!A-Za-z0-9_.-]*) echo "prefissi non ammessi (caratteri diversi da lettere, cifre, _ . -): nessun comando stampato"; exit 1 ;;
    esac
  done
done
echo "# script: $SCRIPT"
echo "# sha256: $SHA"
echo "# commit: $COMMIT"
comune="--agente claude --campagna infra_storage_20261210 --gpu-ore 0 --script-stdin $SCRIPT -- --partition=lrd_all_serial --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=4G --time=01:00:00 --no-requeue"
pin="EXPECTED_SCRIPT_SHA256=$SHA,EXPECTED_SHA=$COMMIT"
# Gruppi dello scambio (nomi separati da due punti: in `sbatch --export` la virgola separa le variabili).
G1="finetune15_20261105:step2c_1410:step1_downstream_0910:step1_random_20261014_r3:step2a_20261014"
G2="contrastive_targets_20261118:contrastive_common_diagnostics_20261118:contrastive_preflight_20261118_bf16:contrastive_preflight_20261118_mmap"
scambio() {  # $1 = gruppo (g1|g2), $2 = voci, $3 = prefissi dei job estranei (anche vuoto), $4 = tentativo
  local extra=""
  if [ -n "$3" ]; then extra="RESTORE_SWAP_IGNORE_PREFIXES=$3,"; fi
  echo "python3 scripts/submit_job.py --id STORAGE-RESTORE-SWAP-20261210-$1-a$4 $comune '--export=ALL,RESTORE_MODE=swap,RESTORE_ITEMS=$2,$extra$pin'"
}
echo
echo "# 0) sola lettura sul nodo di login (nessun job, nessuna scrittura): stato delle nove voci, quota, job attivi."
echo "#    L'uscita nomina TUTTI i job attivi dell'utente: si redirige in un file fuori dal repo e non si committa cosi' com'e'."
echo "ssh -o BatchMode=yes leonardo 'RESTORE_MODE=dry-run bash -s' < $SCRIPT"
echo
echo "# 0b) autotest sul nodo di login: scrive lo script in un file temporaneo sotto /tmp e prova tutto in una cartella finta"
echo "#     sotto /tmp. Il file dello script viene tolto sempre; la cartella finta viene tolta solo se l'autotest riesce"
echo "#     (se fallisce resta in /tmp per l'ispezione, con il percorso stampato). Sul cluster i controlli sono quattro in piu'"
echo "#     di quelli del Mac: provano cartelle di prova che portano alle aree vere attraverso un link (sola lettura)."
echo "ssh -o BatchMode=yes leonardo 'f=\$(mktemp /tmp/restore_script.XXXXXX) && cat > \"\$f\" && env -u TMPDIR RESTORE_MODE=selftest bash \"\$f\"; rc=\$?; rm -f -- \"\$f\"; exit \$rc' < $SCRIPT"
echo
echo "# 1) copia verificata delle nove voci (non cambia nessun percorso; non aspetta gli altri job)."
echo "#    Secondo tentativo (a2) SOLO dopo un codice 3 (coda muta o altro job di questa campagna): mai dopo un controllo"
echo "#    fallito (codice 1) o un autotest fallito (codice 4)."
for n in 1 2; do
  echo "python3 scripts/submit_job.py --id STORAGE-RESTORE-COPY-20261210-a$n $comune '--export=ALL,RESTORE_MODE=copy,$pin'"
done
echo
echo "# 2) scambio link -> cartella vera, dopo aver letto l'esito della copia. Gruppo 1: finetune15 e le quattro di passo6."
echo "#    Il cancello rifiuta (codice 3, nulla cambia) se l'utente ha QUALUNQUE altro job attivo, anche solo in coda,"
echo "#    salvo quelli il cui nome comincia con un prefisso approvato da Simone."
echo "#    Al piu' tre tentativi per gruppo (a1, a2, a3): un tentativo nuovo solo dopo un rifiuto del cancello (codice 3)."
if [ -n "${PREFISSI_ESTRANEI_G1:-}" ]; then echo "#    Gruppo 1 con job dichiarati estranei: i prefissi sono nel comando."; fi
for n in 1 2 3; do scambio g1 "$G1" "${PREFISSI_ESTRANEI_G1:-}" "$n"; done
echo
echo "# 3) gruppo 2: le quattro contrastive_*, nella finestra concordata con l'operatore della linea 3 (nessuna fase attiva o in coda)."
if [ -n "${PREFISSI_ESTRANEI_G2:-}" ]; then echo "#    Gruppo 2 con job dichiarati estranei: i prefissi sono nel comando."; fi
for n in 1 2 3; do scambio g2 "$G2" "${PREFISSI_ESTRANEI_G2:-}" "$n"; done
echo
echo "# 4) verifica finale in sola lettura: come il passo 0 (attese nove voci SCAMBIATA)."
