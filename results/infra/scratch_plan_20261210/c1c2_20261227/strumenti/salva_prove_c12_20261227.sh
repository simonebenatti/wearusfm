#!/bin/bash
# Copia nel repo le prove di C1/C2 (firmata da Simone il 27/12/2026 alle 16:30:26), cartella
# results/infra/scratch_plan_20261210/c1c2_20261227/: letture dello stato in sola lettura, prova a secco dei comandi, prove del
# controllo del passo 3 su copie alterate, e (quando ci sono) i file dei job: invio, attesa, log ripuliti, controllo dell'elenco,
# letture dopo la copia. Si riesegue a ogni passo: ricopia tutto quello che trova.
# Pulizie: la radice dello scratch personale diventa $SCRATCH, la cartella temporanea della sessione sul Mac diventa
# (cartella temporanea), la cartella di casa sul Mac diventa ~, il nome utente di Leonardo
# diventa (utente), gli avvisi di ssh sullo scambio di chiavi e le righe che cominciano con il prefisso di un altro account non si
# copiano. Dai log dei job di elenco si tolgono le righe per soggetto (cominciano con due spazi: nomi dei soggetti): restano sul
# Mac e su Leonardo. Gli elenchi congelati, i percorsi mancanti e le ricevute delle copie (percorsi dei singoli array, nomi di
# sessioni) NON si copiano. Il nome utente su Leonardo si legge da un file locale fuori dal repo.
# Il .json della rilettura, gia' ripulito da scrivi_rilettura_c12_20261227.py, si copia con cp -p e si controlla che resti JSON valido.
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
D=$L/c1c2_20261227
W=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet
R=$W/results/infra/scratch_plan_20261210/c1c2_20261227
U=$(cat /Users/simonebenatti/wearusfm_local/utente_leonardo.txt 2>/dev/null || true)
if [ -z "$U" ]; then echo "manca il file del nome utente: niente da fare"; exit 1; fi
mkdir -p "$R/strumenti"
SR="/leonardo_scratch/large/userexternal/$U"
PRE=$(printf 'CNHP%s' 'C')
pulisci() { sed -e "s#$SR#\$SCRATCH#g" -e "s#/private/tmp/claude-501/[^ ']*#(cartella temporanea)#g" -e "s#/Users/simonebenatti/#~/#g" -e "s/[[:<:]]$U[[:>:]]/(utente)/g" | grep -v -e 'post-quantum' -e 'store now, decrypt later' -e 'openssh.com/pq' | grep -v "^$PRE" || true; }

for f in "$D"/rilettura_c12_*.json; do
  if [ -e "$f" ]; then
    cp -p "$f" "$R/"
    python3 -I -c 'import json, sys; json.load(open(sys.argv[1], encoding="utf-8"))' "$R/$(basename "$f")" || { echo "JSON non valido: $(basename "$f")"; exit 1; }
  fi
done

# 1. letture dello stato (sola lettura), con il loro file degli errori senza gli avvisi di ssh
for f in "$D"/letture_stato_[0-9][0-9][0-9][0-9].txt; do
  [ -e "$f" ] || continue
  b=$(basename "$f" .txt); t=${b#letture_stato_}
  { echo "# letture_stato_c1c2_20261227.sh (sola lettura) eseguita dal Mac il 27/12/2026 alle ${t:0:2}:${t:2:2}: bash sshl.sh 'bash -s' < letture_stato_c1c2_20261227.sh."
    pulisci < "$f"
    echo "# file degli errori, senza gli avvisi di ssh (vuoto se non c'e' altro):"
    if [ -e "$D/$b.err" ]; then pulisci < "$D/$b.err"; fi; } > "$R/letture_stato_20261227_$t.txt"
done

# 2. prova a secco dei comandi e prove del controllo del passo 3
pulisci < "$D/prova_a_secco_comandi_20261227.txt" > "$R/prova_a_secco_comandi_20261227.txt"
pulisci < "$D/prove_controllo_elenco_c12_20261227.txt" > "$R/prove_controllo_elenco_c12_20261227.txt"
if [ -e "$D/prove_controllo_ricevuta_c12_20261227.txt" ]; then pulisci < "$D/prove_controllo_ricevuta_c12_20261227.txt" > "$R/prove_controllo_ricevuta_c12_20261227.txt"; fi

# 3. file dei job, se ci sono (comandi eseguiti, uscite del submitter, attese, log senza le righe per soggetto, controlli)
for f in "$D"/comando_invio_*.txt "$D"/comandi_stampati_*.txt "$D"/invio_*.txt "$D"/attesa_*.txt "$D"/controllo_elenco_*.txt "$D"/controllo_ricevuta_*.txt "$D"/letture_dopo_*.txt "$D"/rilettura_metadati_*.txt "$D"/sacct_*.txt "$D"/messaggi_*.txt "$D"/date_accesso_c12_*.txt "$D"/conteggio_array_c12_*.txt; do
  [ -e "$f" ] || continue
  pulisci < "$f" > "$R/$(basename "$f")"
done
for f in "$D"/log_*.out; do
  [ -e "$f" ] || continue
  { echo "# Log del job $(basename "$f" .out | sed 's/^log_//'), copiato sul Mac; tolte le righe per soggetto (cominciano con due spazi)."
    pulisci < "$f" | grep -v '^  ' || true; } > "$R/$(basename "$f" .out).txt"
done

# 4. strumenti e sha256
cp -p "$D/letture_stato_c1c2_20261227.sh" "$D/stampa_comandi_c12.sh" "$D/ssh_finto_c12.sh" "$D/controllo_elenco_c12.py" \
  "$D/prove_controllo_elenco_c12.sh" "$D/salva_prove_c12_20261227.sh" "$R/strumenti/"
for f in "$D"/letture_dopo_c12.sh "$D"/passo3_c12.sh "$D"/controllo_ricevuta_c12.py "$D"/prove_controllo_ricevuta_c12.sh "$D"/esito_copia_c12.sh "$D"/rileggi_metadati_c12.sh "$D"/date_accesso_c12.py "$D"/scrivi_rilettura_c12_20261227.py "$D"/estrai_messaggi_c12.py "$D"/conta_array_c12.sh; do if [ -e "$f" ]; then cp -p "$f" "$R/strumenti/"; fi; done
{ echo "# sha256 dello script firmato (copia estratta da 64b17d0c sul Mac), dei due elenchi previsti, dello strumento della lettura dei metadati,"
  echo "# del manifest e delle due letture usate da date_accesso_c12.py (sul Mac), e degli strumenti di C1/C2 con le copie nel repo"
  shasum -a 256 "$L/c1c2_20261226/preserve_stale_processed_64b17d0c.sbatch" \
    "$L/c1c2_20261226/previsione/elenco_previsto_emg2pose_2026-11-28.tsv" \
    "$L/c1c2_20261226/previsione/elenco_previsto_emg2pose_pose_2026-11-28.tsv" \
    "$W/results/infra/scratch_plan_20261210/decisione3_20261216/strumenti/letture_decisione3_20261216_e.sh" \
    /Users/simonebenatti/wearusfm_local/manifests_derived_20261015/derived_final/manifest_v1_1_nested_1.json.gz \
    "$L/riapertura_20261226/letture_e_20261226.txt" "$D/letture_e_20261227.txt"
  for f in "$R"/strumenti/*; do shasum -a 256 "$D/$(basename "$f")" "$f"; done; } \
  | sed -e "s#$L/#~/wearusfm_local/scratch_plan_20261210/#" -e "s#$W/##" -e "s#/Users/simonebenatti/#~/#" > "$R/sha256_strumenti_c12_20261227.txt"

# 5. controlli di riservatezza (modelli costruiti senza le stringhe letterali; per gli indirizzi si cerca la chiocciola fra
#    due caratteri di un indirizzo)
AT=$(printf '\100')
DATI=$(grep -n -i -e 'CNHP[C]' -e "[[:alnum:]._%+-]${AT}[[:alnum:].-]" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' -e 'staff' -e '/Users/' -e 'userexternal' "$R"/*.txt "$R"/*.md "$R"/*.json 2>/dev/null || true)
if [ -n "$DATI" ]; then printf '%s\n' "$DATI" | cut -c1-240; else echo "controllo dei dati: nessuna occorrenza"; fi
STRUMENTI=$(grep -n -i -e 'CNHP[C]' -e "[[:alnum:]._%+-]${AT}[[:alnum:].-]" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' "$R"/strumenti/* || true)
if [ -n "$STRUMENTI" ]; then printf '%s\n' "$STRUMENTI" | cut -c1-240; else echo "controllo degli strumenti: nessuna occorrenza"; fi
ls -l "$R" "$R/strumenti"
