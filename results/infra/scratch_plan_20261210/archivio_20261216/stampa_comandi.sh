#!/bin/bash
# STAMPA (non esegue) i comandi della decisione 3 dello storage (proposta del 16/12/2026, PROPOSTA.md): A, archivio su $WORK;
# B, archivio degli array fermi su $FAST. Ricava dal repo sha256 e commit dei due script e li confronta con quelli della proposta.
# Da eseguire dalla radice del repo, con gli script committati, subito prima di ogni invio. I job partono SOLO dopo la firma di
# Simone e la voce di decisioni.md scritta e pubblicata prima. Ordine: A, esito letto, poi B. Se la finestra degli scambi si apre
# prima (coda di Simone vuota e accordo dell'operatore della linea 3; PROPOSTA.md, sezione 3), prima gli scambi e la verifica
# finale delle nove cartelle, poi l'invio che manca.
#
# Uso:  bash results/infra/scratch_plan_20261210/archivio_20261216/stampa_comandi.sh
set -eu
export LC_ALL=C
SCRIPT_A=scripts/slurm/archive_scratch_to_work.sbatch
ATTESO_A=b468209ffd604302252314ab204ce3e37f57088084459d9809e024fbe488e374   # soglia 60 GiB; provato dagli autotest e dalla prova a secco
SCRIPT_B=scripts/slurm/archive_stale_arrays_to_fast.sbatch
ATTESO_B=05379c60e389588c8f468b0a227729e02a8ee078c903b9c28a19bce822bdfdfd

identita() {  # $1 = script, $2 = sha256 atteso; stampa "sha256 commit" oppure esce
  local s="$1" atteso="$2" sha commit
  if [ -n "$(git status --porcelain -- "$s")" ]; then echo "$s ha modifiche non committate: nessun comando stampato" >&2; exit 1; fi
  sha=$(shasum -a 256 "$s" | cut -d' ' -f1)
  if [ "$sha" != "$atteso" ]; then echo "$s ($sha) non e' quello della proposta ($atteso): serve una nuova firma" >&2; exit 1; fi
  commit=$(git log -1 --format=%H -- "$s")
  if [ -z "$commit" ]; then echo "$s non e' in nessun commit: nessun comando stampato" >&2; exit 1; fi
  if [ "$(git show "$commit:$s" | shasum -a 256 | cut -d' ' -f1)" != "$sha" ]; then echo "$s nel commit $commit diverso dal disco" >&2; exit 1; fi
  echo "$sha $commit"
}
out_a=$(identita "$SCRIPT_A" "$ATTESO_A")   # con set -e un'identita' sbagliata ferma qui la stampa
out_b=$(identita "$SCRIPT_B" "$ATTESO_B")
SHA_A=${out_a% *}; COMMIT_A=${out_a#* }
SHA_B=${out_b% *}; COMMIT_B=${out_b#* }
for v in "$SHA_A" "$COMMIT_A" "$SHA_B" "$COMMIT_B"; do
  case "$v" in ''|*[!0-9a-f]*) echo "identita' non leggibile: nessun comando stampato" >&2; exit 1 ;; esac
done
echo "# A: $SCRIPT_A sha256 $SHA_A commit $COMMIT_A"
echo "# B: $SCRIPT_B sha256 $SHA_B commit $COMMIT_B"
echo
echo "# A0) sola lettura sul nodo di login (nessun job, nessuna scrittura, solo metadati): stato delle 39 voci e del file unico,"
echo "#     file e byte contro quelli fissati, candidati gemelli, quota e spazio dopo ogni voce, job dello storage in esecuzione."
echo "#     Atteso: '=== riepilogo (dry-run): da copiare=39 archiviate=0 rifiutate=0; file unico da copiare=1; nessuna scrittura ==='"
echo "ssh -o BatchMode=yes leonardo 'ARCHIVE_MODE=dry-run timeout 900 bash -s' < $SCRIPT_A"
echo
echo "# A1) archivio su WORK. Un tentativo nuovo (ID successivo) SOLO dopo un codice 3 (cancello: un altro job dello storage in"
echo "#     esecuzione, o coda muta), quando la causa e' finita, o dopo un codice 5 (soglia) con una prova a secco che mostra lo"
echo "#     spazio per la voce successiva. Mai dopo 1, 2, 4 o un'interruzione del sistema: si torna da Simone."
comune_a="--agente claude --campagna infra_storage_archive_20261216 --gpu-ore 0 --script-stdin $SCRIPT_A -- --partition=lrd_all_serial --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=4G --time=03:00:00 --no-requeue"
for n in 1 2 3; do
  echo "python3 scripts/submit_job.py --id STORAGE-ARCHIVE-20261216-a$n $comune_a '--export=ALL,ARCHIVE_MODE=copy,EXPECTED_SCRIPT_SHA256=$SHA_A,EXPECTED_SHA=$COMMIT_A'"
done
echo
echo "# A2) verifica in sola lettura dopo l'esito: il comando di A0 (attese 39 voci ARCHIVIATA e il file unico COPIATO)."
echo
echo "# B0) sola lettura sul nodo di login, dopo l'esito di A: elenco congelato (sha256, righe, byte), scelta (6576 file,"
echo "#     37094420418 byte), sorgenti e destinazioni, quota di FAST, job dello storage in esecuzione."
echo "#     Atteso: '=== riepilogo (dry-run): presenti=0 da_copiare=6576 problemi_sorgenti=0 problemi_destinazioni=0; nessuna scrittura ==='"
echo "ssh -o BatchMode=yes leonardo 'FAST_MODE=dry-run timeout 900 bash -s' < $SCRIPT_B"
echo
echo "# B1) archivio su FAST. Tentativi successivi con le stesse regole di A1 (codice 3 quando la causa e' finita; codice 5 solo"
echo "#     con una prova a secco che mostra lo spazio)."
comune_b="--agente claude --campagna infra_storage_archive_20261216 --gpu-ore 0 --script-stdin $SCRIPT_B -- --partition=lrd_all_serial --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=4G --time=02:00:00 --no-requeue"
for n in 1 2 3; do
  echo "python3 scripts/submit_job.py --id STORAGE-ARCHIVE-FAST-20261216-a$n $comune_b '--export=ALL,FAST_MODE=copy,EXPECTED_SCRIPT_SHA256=$SHA_B,EXPECTED_SHA=$COMMIT_B'"
done
echo
echo "# B2) verifica in sola lettura dopo l'esito: il comando di B0 (attesi presenti=6576 da_copiare=0, nessun problema)."
