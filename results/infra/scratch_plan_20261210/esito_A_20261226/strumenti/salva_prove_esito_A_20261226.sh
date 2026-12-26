#!/bin/bash
# Copia nel repo le prove dell'esito di A (STORAGE-ARCHIVE-20261216-a1 = job 426432) e dell'invio di B
# (STORAGE-ARCHIVE-FAST-20261216-a1), notte fra il 26 e il 27/12/2026, decisione 3 dello storage firmata il 17/12:
# righe dell'attesa dell'esito di A, letture in sola lettura delle 23:41 (sacct, coda, conteggi del log, ricevute, sha256
# registrati, quota di WORK), log del job, controllo indipendente sul Mac delle ricevute e dei manifest, confronto degli sha256
# della copia sul Mac, prova a secco di B delle 23:44, confronto della riga di B con quella stampata, comando, uscita del
# submitter e righe del ledger, sha256 degli script e degli strumenti.
# Pulizie: la radice dello scratch personale diventa $SCRATCH, la cartella di casa sul Mac diventa ~, gli avvisi di ssh sullo
# scambio di chiavi e le righe che cominciano con il prefisso di un altro account non si copiano. Ristampa a posteriori dei
# comandi, confrontata con la stampa delle 21:10. Le ricevute e i manifest NON si copiano (percorsi dei file di contorno): restano sul Mac,
# in ~/wearusfm_local/scratch_plan_20261210/riapertura_20261226/esito_A_426432/. Nessun certificato, nessun job di altri utenti.
# Il nome utente su Leonardo, per le pulizie e il controllo finale, si legge da un file locale fuori dal repo.
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
I=$L/riapertura_20261226
E=$I/esito_A_426432
J=/Users/simonebenatti/wearusfm_local/jobs
W=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet
R=$W/results/infra/scratch_plan_20261210/esito_A_20261226
U=$(cat /Users/simonebenatti/wearusfm_local/utente_leonardo.txt 2>/dev/null || true)
if [ -z "$U" ]; then echo "manca il file del nome utente: niente da fare"; exit 1; fi
mkdir -p "$R/strumenti"
SR="/leonardo_scratch/large/userexternal/$U"
PRE=$(printf 'CNHP%s' 'C')
pulisci() { sed -e "s#$SR#\$SCRATCH#g" -e "s#/Users/simonebenatti/#~/#g" | grep -v -e 'post-quantum' -e 'store now, decrypt later' -e 'openssh.com/pq' | grep -v "^$PRE" || true; }

# 1. attesa dell'esito di A
{ echo "# Righe dell'attesa dell'esito di A sul Mac (aspetta_esito_job.py 426432 ... --ogni 5 --scadenza 2026-12-27T09:00:00),"
  echo "# file ~/wearusfm_local/logs/attesa_storage_archive_A_a1_20261226.txt, intero."
  pulisci < /Users/simonebenatti/wearusfm_local/logs/attesa_storage_archive_A_a1_20261226.txt; } > "$R/attesa_esito_A_righe_20261226.txt"

# 2. letture delle 23:41 e log del job
{ echo "# letture_esito_A_20261226.sh (sola lettura) eseguita dal Mac alle 23:41 del 26/12/2026: bash sshl.sh 'bash -s' < letture_esito_A_20261226.sh."
  pulisci < "$I/letture_esito_A_20261226_2341.txt"; } > "$R/letture_esito_A_20261226_2341.txt"
{ echo "# Log del job 426432 (STORAGE-ARCHIVE-20261216-a1), \$WORK/wearusfm_runs/logs/archive_scratch_to_work_426432.out, copiato sul Mac"
  echo "# alle 23:42 del 26/12/2026 (sha256 dell'originale nel file sha256_copia_prove_A_20261226.txt). Pulizie: la radice dello scratch"
  echo "# personale scritta \$SCRATCH nelle righe 1, 3 e 7 del log (sorgente della copia e percorsi fisici delle aree vere); gli altri"
  echo "# filtri delle prove non hanno tolto righe ($(grep -c . "$E/archive_scratch_to_work_426432.out") righe con testo nell'originale, tutte qui sotto)."
  pulisci < "$E/archive_scratch_to_work_426432.out"; } > "$R/log_A_426432_20261226.txt"

# 3. controllo indipendente sul Mac e confronto degli sha256 della copia
pulisci < "$I/sintesi_manifest_A_20261226.txt" > "$R/sintesi_manifest_A_20261226.txt"
{ echo "# Confronto degli sha256 della copia sul Mac di ricevute, manifest e file del tentativo (cartella storage_archive_20261216 senza"
  echo "# ingressi_congelati) e del log: sha256 dell'elenco 'sha256  percorso' dei file in ordine C, calcolato su Leonardo (sha256sum)"
  echo "# e sul Mac (shasum -a 256), e sha256 del log sui due lati. E' la seconda esecuzione, delle 23:48, dopo l'invio di B; la prima,"
  echo "# alle 23:43, prima della prova a secco di B, ha dato gli stessi valori ma la sua uscita non e' stata salvata in un file."
  pulisci < "$I/sha256_copia_prove_A.txt"; } > "$R/sha256_copia_prove_A_20261226.txt"

# 4. prova a secco di B, riga di B, comando, submitter e ledger
{ echo "# Coda dell'utente e prova a secco di B sul nodo di login (sola lettura, solo metadati), 26/12/2026 alle 23:44:"
  echo "# bash sshl.sh 'squeue --me -h -o \"%i|%j|%T|%M|%l|%R\"; echo ---; FAST_MODE=dry-run timeout 900 bash -s' < scripts/slurm/archive_stale_arrays_to_fast.sbatch"
  pulisci < "$I/dryrun_B_2345.txt"
  echo "# file degli errori, senza gli avvisi di ssh (vuoto se non c'e' altro):"
  pulisci < "$I/dryrun_B_2345.err"; } > "$R/dryrun_login_B_20261226_2344_login07.txt"
{ echo "# Confronto della riga eseguita per B-a1 con la riga stampata alle 21:10 (comandi_stampati_20261226_2110.txt in riapertura_20261226):"
  echo "# tolta dalla riga eseguita la sola opzione --ssh, spazi ripetuti ridotti a uno sui due lati, poi diff."
  echo "righe 'python3 ' nel file del comando: $(grep -c '^python3 ' "$I/comando_invio_B_a1.txt")"
  if diff <(grep '^python3 ' "$I/comando_invio_B_a1.txt" | sed -e "s| --ssh 'bash /Users/simonebenatti/wearusfm_local/scratch_plan_20261210/sshl.sh'||" | tr -s ' ') <(tr -s ' ' < "$I/riga_B_a1_stampata.txt") > /dev/null; then
    echo "esito: uguali"; else echo "esito: DIVERSE"; fi; } > "$R/confronto_riga_B_a1_20261226.txt"
pulisci < "$I/comando_invio_B_a1.txt" > "$R/comando_invio_B_a1_20261226.txt"
{ echo "# Uscita del submitter comune per STORAGE-ARCHIVE-FAST-20261216-a1 (26/12/2026, 23:45:31), senza gli avvisi di ssh:"
  pulisci < "$I/invio_B_a1.txt"
  echo "# Righe del ledger comune (~/wearusfm_local/jobs/ledger.tsv) per questo ID:"
  grep -F 'STORAGE-ARCHIVE-FAST-20261216-a1' "$J/ledger.tsv" | pulisci; } > "$R/invio_B_a1_20261226.txt"
if [ -f "$I/stato_B_dopo_invio.txt" ]; then pulisci < "$I/stato_B_dopo_invio.txt" > "$R/stato_B_dopo_invio_20261226.txt"; fi
{ echo "# Ristampa a posteriori dei comandi (stampa_comandi.sh della proposta, che legge solo git e gli sha256 sul Mac), fatta dopo"
  echo "# l'esito di B: per B-a1 era stata usata la stampa delle 21:10, senza ristampare subito prima dell'invio. Confronti con cmp e diff:"
  if cmp -s "$I/riga_B_a1_posteriori.txt" "$I/riga_B_a1_stampata.txt"; then echo "riga di B-a1: uguale a quella delle 21:10"; else echo "riga di B-a1: DIVERSA"; fi
  if diff <(tail -n +2 "$I/comandi_stampati_20261227_posteriori.txt") "$I/comandi_stampati_2110.txt" > /dev/null; then
    echo "stampa intera: uguale a quella delle 21:10"; else echo "stampa intera: DIVERSA"; fi
  echo "# la ristampa, intera:"
  pulisci < "$I/comandi_stampati_20261227_posteriori.txt"; } > "$R/comandi_ristampati_a_posteriori_20261227.txt"

# 5. sha256 degli script e degli strumenti, con le copie gia' nel repo
cp -p "$I/letture_esito_A_20261226.sh" "$I/sintesi_esito_A_20261226.py" "$L/salva_prove_esito_A_20261226.sh" "$R/strumenti/"
if [ -f "$L/scrivi_rilettura_esito_A_20261226.py" ]; then cp -p "$L/scrivi_rilettura_esito_A_20261226.py" "$R/strumenti/"; fi
{ echo "# sha256 degli script firmati (A e B) e degli strumenti usati fra il 26 e il 27/12/2026, con le copie gia' nel repo"
  shasum -a 256 "$W/scripts/slurm/archive_scratch_to_work.sbatch" "$W/scripts/slurm/archive_stale_arrays_to_fast.sbatch" \
    "$L/sshl.sh" "$W/results/infra/scratch_plan_20261210/attesa_20261212/strumenti/sshl.sh" \
    "$L/aspetta_esito_job.py" "$W/results/infra/scratch_plan_20261210/attesa_20261212/strumenti/aspetta_esito_job.py" \
    "$I/letture_esito_A_20261226.sh" "$R/strumenti/letture_esito_A_20261226.sh" \
    "$I/sintesi_esito_A_20261226.py" "$R/strumenti/sintesi_esito_A_20261226.py" \
    "$L/salva_prove_esito_A_20261226.sh" "$R/strumenti/salva_prove_esito_A_20261226.sh" \
    "$W/results/infra/scratch_plan_20261210/archivio_20261216/stampa_comandi.sh" \
    | sed -e "s#$L/#~/wearusfm_local/scratch_plan_20261210/#" -e "s#$W/##"
  if [ -f "$L/scrivi_rilettura_esito_A_20261226.py" ]; then
    shasum -a 256 "$L/scrivi_rilettura_esito_A_20261226.py" "$R/strumenti/scrivi_rilettura_esito_A_20261226.py" \
      | sed -e "s#$L/#~/wearusfm_local/scratch_plan_20261210/#" -e "s#$W/##"
  fi; } > "$R/sha256_script_e_strumenti_20261226.txt"

# 6. controlli di riservatezza (modelli costruiti senza le stringhe letterali; per gli indirizzi si cerca la chiocciola fra
#    due caratteri di un indirizzo)
AT=$(printf '\100')
DATI=$(grep -n -i -e 'CNHP[C]' -e "[[:alnum:]._%+-]${AT}[[:alnum:].-]" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' -e 'staff' -e '/Users/' -e 'userexternal' "$R"/*.txt "$R"/*.json "$R"/*.md 2>/dev/null || true)
if [ -n "$DATI" ]; then printf '%s\n' "$DATI" | cut -c1-240; else echo "controllo dei dati: nessuna occorrenza"; fi
STRUMENTI=$(grep -n -i -e 'CNHP[C]' -e "[[:alnum:]._%+-]${AT}[[:alnum:].-]" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' "$R"/strumenti/* || true)
if [ -n "$STRUMENTI" ]; then printf '%s\n' "$STRUMENTI" | cut -c1-240; else echo "controllo degli strumenti: nessuna occorrenza"; fi
cat "$R/confronto_riga_B_a1_20261226.txt"
ls -l "$R" "$R/strumenti"
