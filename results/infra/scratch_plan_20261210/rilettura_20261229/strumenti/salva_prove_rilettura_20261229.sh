#!/bin/bash
# Copia nel repo le prove della rilettura dei metadati del 29/12/2026 (piano di salvaguardia, sezione 4; proposta C1/C2 firmata il
# 27/12), cartella results/infra/scratch_plan_20261210/rilettura_20261229/. Si riesegue quando serve: ricopia quello che trova.
# Pulizie: la radice dello scratch personale diventa $SCRATCH, la cartella temporanea della sessione sul Mac diventa
# (cartella temporanea), la cartella di casa sul Mac diventa ~, il nome utente di Leonardo diventa (utente), gli avvisi di ssh
# sullo scambio di chiavi e le righe che cominciano con il prefisso di un altro account non si copiano.
# La lettura _e (byte, data e percorso di ogni file: nomi di soggetti e sessioni) NON si copia: resta sul Mac.
# Il nome utente su Leonardo si legge da un file locale fuori dal repo.
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
D=$L/rilettura_20261229
W=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet
R=$W/results/infra/scratch_plan_20261210/rilettura_20261229
U=$(cat /Users/simonebenatti/wearusfm_local/utente_leonardo.txt 2>/dev/null || true)
if [ -z "$U" ]; then echo "manca il file del nome utente: niente da fare"; exit 1; fi
mkdir -p "$R/strumenti"
SR="/leonardo_scratch/large/userexternal/$U"
PRE=$(printf 'CNHP%s' 'C')
pulisci() { sed -e "s#$SR#\$SCRATCH#g" -e "s#/private/tmp/claude-501/[^ ']*#(cartella temporanea)#g" -e "s#/Users/simonebenatti/#~/#g" -e "s/[[:<:]]$U[[:>:]]/(utente)/g" | grep -v -e 'post-quantum' -e 'store now, decrypt later' -e 'openssh.com/pq' | grep -v "^$PRE" || true; }

# 1. letture in sola lettura su Leonardo: ogni uscita con il suo file degli errori senza gli avvisi di ssh
copia_lettura() {  # <file locale senza estensione> <nome nel repo> <riga di intestazione>
  if [ -e "$D/$1.txt" ]; then
    { echo "$3"
      pulisci < "$D/$1.txt"
      echo "# file degli errori, senza gli avvisi di ssh (vuoto se non c'e' altro):"
      if [ -e "$D/$1.err" ]; then pulisci < "$D/$1.err"; fi; } > "$R/$2"
  fi
}
copia_lettura letture_stato_20261229_a letture_stato_20261229_1304.txt \
  "# letture_stato_20261229.sh (sola lettura) eseguita dal Mac il 29/12/2026 alle 13:04: bash sshl.sh 'bash -s' < letture_stato_20261229.sh."
copia_lettura letture_processed_atime_20261229 letture_processed_atime_20261229.txt \
  "# ../decisione3_20261216/strumenti/letture_processed_atime_20261216.sh (sola lettura, solo metadati) eseguita dal Mac il 29/12/2026."
copia_lettura letture_raw_atime_20261229 letture_raw_atime_20261229.txt \
  "# ../archivio_20261216/strumenti/letture_raw_atime_20261216.sh (sola lettura, solo metadati) eseguita dal Mac il 29/12/2026."
copia_lettura letture_raw_hyser_20261229 letture_raw_hyser_20261229.txt \
  "# letture_raw_hyser_20261229.sh (sola lettura, solo metadati) eseguita dal Mac il 29/12/2026: bash sshl.sh 'bash -s' < letture_raw_hyser_20261229.sh."

# 2. conteggi sul Mac (nessun nome di soggetto o sessione), validita' del certificato, prova dello strumento
for n in rilettura_metadati_20261229.txt conteggio_array_20261229.txt confronto_due_letture_20261227_20261229.txt \
  cambi_data_accesso_20261227_20261229.txt prova_strumento_2612_2712.txt prova_strumento_confronto.txt \
  certificato_validita_20261229.txt testate_lettura_e_20261229.txt confronto_altri_dataset_20261229.txt \
  controllo_nove_voci_20261229.txt prova_strumento_alterazioni.txt confronto_e_find_20261229.txt orari_sessione_20261229.txt \
  commit_voce_1255_20261229.txt confronto_grezzi_precedenti_20261229.txt prove_confronto_grezzi_20261229.txt \
  prove_controlli_20261229.txt prove_confronto_altri_dataset_20261229.txt date_altri_dataset_1612_2912_20261229.txt \
  prove_date_altri_dataset_20261229.txt ricerca_decisioni_aperte_20261229.txt; do
  if [ -e "$D/$n" ]; then pulisci < "$D/$n" > "$R/$n"; fi
done
# il messaggio dell'altra sessione, citato nel resoconto (testo intero, con la sua intestazione)
if [ -e "$D/fonti/messaggio_temponet_test_20261229.txt" ]; then
  pulisci < "$D/fonti/messaggio_temponet_test_20261229.txt" > "$R/messaggio_altra_sessione_20261229.txt"
fi
for f in "$D"/rilettura_testi_20261229*.json; do
  if [ -e "$f" ]; then
    cp -p "$f" "$R/"
    python3 -I -c 'import json, sys; json.load(open(sys.argv[1], encoding="utf-8"))' "$R/$(basename "$f")" || { echo "JSON non valido: $(basename "$f")"; exit 1; }
  fi
done

# 3. strumenti e sha256
for f in "$D"/letture_stato_20261229.sh "$D"/rilettura_20261229.py "$D"/salva_prove_rilettura_20261229.sh "$D"/confronta_altri_dataset_20261229.py \
  "$D"/controllo_nove_voci_20261229.py "$D"/prova_strumento_20261229.py "$D"/confronta_e_find_20261229.py \
  "$D"/orari_sessione_20261229.py "$D"/scrivi_rilettura_testi_20261229.py "$D"/letture_raw_hyser_20261229.sh \
  "$D"/confronta_grezzi_precedenti_20261229.py "$D"/inserisci_voci_registro_20261229.py \
  "$D"/date_altri_dataset_20261229.py "$D"/ricerca_decisioni_aperte_20261229.py; do
  if [ -e "$f" ]; then cp -p "$f" "$R/strumenti/"; fi
done
{ echo "# sha256 degli strumenti gia' nel repo usati oggi, del manifest e delle letture _e confrontate (sul Mac), e degli strumenti nuovi"
  echo "# con le loro copie nel repo"
  shasum -a 256 "$W/results/infra/scratch_plan_20261210/decisione3_20261216/strumenti/letture_decisione3_20261216_e.sh" \
    "$W/results/infra/scratch_plan_20261210/decisione3_20261216/strumenti/letture_processed_atime_20261216.sh" \
    "$W/results/infra/scratch_plan_20261210/archivio_20261216/strumenti/letture_raw_atime_20261216.sh" \
    "$W/results/infra/scratch_plan_20261210/archivio_20261216/strumenti/confronta_due_letture.py" \
    "$W/results/infra/scratch_plan_20261210/c1c2_20261226/strumenti/cambi_data_accesso.py" \
    "$W/results/infra/scratch_plan_20261210/c1c2_20261227/strumenti/conta_array_c12.sh" \
    "$W/results/infra/scratch_plan_20261210/attesa_20261212/strumenti/sshl.sh" "$L/sshl.sh" \
    /Users/simonebenatti/wearusfm_local/manifests_derived_20261015/derived_final/manifest_v1_1_nested_1.json.gz \
    "$L/c1c2_20261226/previsione/elenco_previsto_emg2pose_2026-11-28.tsv" \
    "$L/c1c2_20261226/previsione/elenco_previsto_emg2pose_pose_2026-11-28.tsv" \
    "$L/riapertura_20261226/letture_e_20261226.txt" "$L/c1c2_20261227/letture_e_20261227.txt" "$D/letture_e_20261229.txt"
  for f in "$R"/strumenti/*; do shasum -a 256 "$D/$(basename "$f")" "$f"; done; } \
  | sed -e "s#$L/#~/wearusfm_local/scratch_plan_20261210/#" -e "s#$W/##" -e "s#/Users/simonebenatti/#~/#" > "$R/sha256_strumenti_20261229.txt"

# 4. controlli di riservatezza (modelli costruiti senza le stringhe letterali; per gli indirizzi si cerca la chiocciola fra
#    due caratteri di un indirizzo)
AT=$(printf '\100')
DATI=$(grep -n -i -e 'CNHP[C]' -e "[[:alnum:]._%+-]${AT}[[:alnum:].-]" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' -e 'staff' -e '/Users/' -e 'userexternal' "$R"/*.txt "$R"/*.md "$R"/*.json 2>/dev/null || true)
if [ -n "$DATI" ]; then printf '%s\n' "$DATI" | cut -c1-240; else echo "controllo dei dati: nessuna occorrenza"; fi
STRUMENTI=$(grep -n -i -e 'CNHP[C]' -e "[[:alnum:]._%+-]${AT}[[:alnum:].-]" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' "$R"/strumenti/* || true)
if [ -n "$STRUMENTI" ]; then printf '%s\n' "$STRUMENTI" | cut -c1-240; else echo "controllo degli strumenti: nessuna occorrenza"; fi
ls -l "$R" "$R/strumenti"
