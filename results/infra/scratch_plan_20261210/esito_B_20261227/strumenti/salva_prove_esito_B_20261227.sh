#!/bin/bash
# Copia nel repo le prove dell'esito di B (STORAGE-ARCHIVE-FAST-20261216-a1 = job 429667), delle prove a secco finali di A e B e
# dei consumi dei due job, notte del 27/12/2026, decisione 3 dello storage firmata il 17/12 (passi 7 e 8 della catena):
# righe dell'attesa dell'esito di B, letture in sola lettura delle 00:06 (sacct, coda, conteggi e righe del log, ricevuta, righe e
# sha256 del manifest delle copie, quote di FAST e WORK), log del job, controllo indipendente sul Mac della ricevuta, dell'elenco
# scelto e del manifest, confronto degli sha256 della copia sul Mac, prove a secco finali di A e di B delle 00:08, sacct dei
# consumi di A e B, prove dei due controlli sul Mac su copie alterate, sha256 degli strumenti.
# Pulizie: la radice dello scratch personale diventa $SCRATCH, la cartella di casa sul Mac diventa ~, il nome utente di Leonardo
# (colonna del proprietario di ls -la) diventa (utente), gli avvisi di ssh sullo scambio di chiavi e le righe che cominciano con
# il prefisso di un altro account non si copiano. La ricevuta di B si copia (percorsi di cartella e dell'elenco congelato,
# nessun percorso di array); l'elenco scelto, il manifest delle copie
# e l'elenco congelato NON si copiano (percorsi dei singoli array, nomi di sessioni): restano sul Mac, in
# ~/wearusfm_local/scratch_plan_20261210/riapertura_20261226/esito_B_429667/, e su Leonardo. Nessun certificato, nessun job di
# altri utenti. Il nome utente su Leonardo, per le pulizie e il controllo finale, si legge da un file locale fuori dal repo.
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
I=$L/riapertura_20261226
E=$I/esito_B_429667
W=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet
R=$W/results/infra/scratch_plan_20261210/esito_B_20261227
U=$(cat /Users/simonebenatti/wearusfm_local/utente_leonardo.txt 2>/dev/null || true)
if [ -z "$U" ]; then echo "manca il file del nome utente: niente da fare"; exit 1; fi
mkdir -p "$R/strumenti"
SR="/leonardo_scratch/large/userexternal/$U"
PRE=$(printf 'CNHP%s' 'C')
# il nome utente di Leonardo compare anche, come parola, nella colonna del proprietario di `ls -la`: si scrive (utente)
pulisci() { sed -e "s#$SR#\$SCRATCH#g" -e "s#/Users/simonebenatti/#~/#g" -e "s/[[:<:]]$U[[:>:]]/(utente)/g" | grep -v -e 'post-quantum' -e 'store now, decrypt later' -e 'openssh.com/pq' | grep -v "^$PRE" || true; }

# 1. attesa dell'esito di B
{ echo "# Righe dell'attesa dell'esito di B sul Mac (aspetta_esito_job.py 429667 ... --ogni 5 --scadenza 2026-12-27T09:00:00),"
  echo "# file ~/wearusfm_local/logs/attesa_storage_archive_B_a1_20261226.txt, intero."
  pulisci < /Users/simonebenatti/wearusfm_local/logs/attesa_storage_archive_B_a1_20261226.txt; } > "$R/attesa_esito_B_righe_20261227.txt"

# 2. letture delle 00:06, log del job e ricevuta
{ echo "# letture_esito_B_20261227.sh (sola lettura) eseguita dal Mac alle 00:06 del 27/12/2026: bash sshl.sh 'bash -s' < letture_esito_B_20261227.sh."
  pulisci < "$I/letture_esito_B_20261227_0006.txt"; } > "$R/letture_esito_B_20261227_0006.txt"
{ echo "# Log del job 429667 (STORAGE-ARCHIVE-FAST-20261216-a1), \$WORK/wearusfm_runs/logs/archive_stale_arrays_to_fast_429667.out, copiato"
  echo "# sul Mac alle 00:06 del 27/12/2026 (sha256 dell'originale nel file sha256_copia_prove_B_20261227.txt), intero."
  pulisci < "$E/archive_stale_arrays_to_fast_429667.out"; } > "$R/log_B_429667_20261227.txt"
{ echo "# Ricevuta di B, \$WORK/wearusfm_runs/results/storage_archive_fast_20261216/run_429667/ricevuta.txt, copiata sul Mac alle 00:06"
  echo "# del 27/12/2026, intera. Accanto, su Leonardo e sul Mac, l'elenco scelto e il manifest delle copie (non nel repo)."
  pulisci < "$E/storage_archive_fast_20261216/run_429667/ricevuta.txt"; } > "$R/ricevuta_B_429667_20261227.txt"

# 3. controllo indipendente sul Mac e confronto degli sha256 della copia
pulisci < "$I/sintesi_manifest_B_20261227.txt" > "$R/sintesi_manifest_B_20261227.txt"
{ echo "# Confronto degli sha256 della copia sul Mac della cartella delle ricevute di B (storage_archive_fast_20261216: ricevuta,"
  echo "# elenco scelto, manifest delle copie) e del log: sha256 dell'elenco 'sha256  percorso' dei file in ordine C, calcolato su"
  echo "# Leonardo (sha256sum) e sul Mac (shasum -a 256), e sha256 del log sui due lati. L'elenco congelato copiato sul Mac ha lo"
  echo "# sha256 della ricevuta: $(shasum -a 256 "$E/elenco_congelato.tsv" | cut -c1-64)."
  pulisci < "$I/sha256_copia_prove_B.txt"; } > "$R/sha256_copia_prove_B_20261227.txt"

# 4. prove a secco finali e consumi
{ echo "# Prova a secco finale di A sul nodo di login (sola lettura, solo metadati), 27/12/2026: bash sshl.sh 'ARCHIVE_MODE=dry-run timeout 900"
  echo "# bash -s' < scripts/slurm/archive_scratch_to_work.sbatch; righe di inizio e fine scritte dal Mac."
  pulisci < "$I/dryrun_finale_A_20261227.txt"
  echo "# file degli errori, senza gli avvisi di ssh (vuoto se non c'e' altro):"
  pulisci < "$I/dryrun_finale_A_20261227.err"; } > "$R/dryrun_finale_A_20261227_0008_login07.txt"
{ echo "# Prova a secco finale di B sul nodo di login (sola lettura, solo metadati), 27/12/2026: bash sshl.sh 'FAST_MODE=dry-run timeout 900"
  echo "# bash -s' < scripts/slurm/archive_stale_arrays_to_fast.sbatch; righe di inizio e fine scritte dal Mac."
  pulisci < "$I/dryrun_finale_B_20261227.txt"
  echo "# file degli errori, senza gli avvisi di ssh (vuoto se non c'e' altro):"
  pulisci < "$I/dryrun_finale_B_20261227.err"; } > "$R/dryrun_finale_B_20261227_0008_login07.txt"
{ echo "# sacct dei job 426432 (A) e 429667 (B), sola lettura; CPUTimeRAW in secondi-core (durata per CPU allocate)."
  pulisci < "$I/sacct_consumi_A_B_20261227.txt"; } > "$R/sacct_consumi_A_B_20261227.txt"

# 5. prove dei due controlli sul Mac su copie alterate (prove_copie_alterate_20261227.sh)
pulisci < "$I/prove_copie_alterate_20261227.txt" > "$R/prove_copie_alterate_20261227.txt"

# 6. strumenti e sha256
cp -p "$I/letture_esito_B_20261227.sh" "$I/sintesi_esito_B_20261227.py" "$I/prove_copie_alterate_20261227.sh" "$L/salva_prove_esito_B_20261227.sh" "$R/strumenti/"
{ echo "# sha256 degli strumenti usati il 27/12/2026, con le copie nel repo"
  shasum -a 256 "$I/letture_esito_B_20261227.sh" "$R/strumenti/letture_esito_B_20261227.sh" \
    "$I/sintesi_esito_B_20261227.py" "$R/strumenti/sintesi_esito_B_20261227.py" \
    "$I/prove_copie_alterate_20261227.sh" "$R/strumenti/prove_copie_alterate_20261227.sh" \
    "$L/salva_prove_esito_B_20261227.sh" "$R/strumenti/salva_prove_esito_B_20261227.sh" \
    | sed -e "s#$L/#~/wearusfm_local/scratch_plan_20261210/#" -e "s#$W/##"; } > "$R/sha256_strumenti_20261227.txt"

# 7. controlli di riservatezza (modelli costruiti senza le stringhe letterali; per gli indirizzi si cerca la chiocciola fra
#    due caratteri di un indirizzo)
AT=$(printf '\100')
DATI=$(grep -n -i -e 'CNHP[C]' -e "[[:alnum:]._%+-]${AT}[[:alnum:].-]" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' -e 'staff' -e '/Users/' -e 'userexternal' "$R"/*.txt "$R"/*.json "$R"/*.md 2>/dev/null || true)
if [ -n "$DATI" ]; then printf '%s\n' "$DATI" | cut -c1-240; else echo "controllo dei dati: nessuna occorrenza"; fi
STRUMENTI=$(grep -n -i -e 'CNHP[C]' -e "[[:alnum:]._%+-]${AT}[[:alnum:].-]" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' "$R"/strumenti/* || true)
if [ -n "$STRUMENTI" ]; then printf '%s\n' "$STRUMENTI" | cut -c1-240; else echo "controllo degli strumenti: nessuna occorrenza"; fi
ls -l "$R" "$R/strumenti"
