#!/bin/bash
# Copia nel repo le prove della proposta C1/C2 del 26/12/2026 (solo conteggi): analisi della lettura _e delle 21:54:56 contro
# quella del 16/12 alle 18:12, previsione degli elenchi congelati (righe, byte, sha256), cambi della data di accesso, letture
# della destinazione su $WORK, e gli strumenti. Le letture per file e gli elenchi previsti restano sul Mac (nomi di soggetti e
# sessioni). Controllo finale di riservatezza con modelli costruiti senza le stringhe letterali.
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
C=$L/c1c2_20261226
W=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet
R=$W/results/infra/scratch_plan_20261210/c1c2_20261226
U=$(cat /Users/simonebenatti/wearusfm_local/utente_leonardo.txt 2>/dev/null || true)
if [ -z "$U" ]; then echo "manca il file del nome utente: niente da fare"; exit 1; fi
mkdir -p "$R/strumenti"
{ echo "# analisi_c1c2_20261226.py (26/12/2026): array di emg2pose ed emg2pose_pose per split del manifest manifest_v1_1_nested_1, dalla"
  echo "# lettura _e del 26/12 alle 21:54:56 (login07) e, per confronto, da quella del 16/12 alle 18:12. Solo conteggi."
  cat "$L/riapertura_20261226/analisi_c1c2_20261226.txt"; } > "$R/analisi_c1c2_20261226.txt"
cp "$C/previsione_elenchi_c1c2_20261226.txt" "$C/cambi_data_accesso_20261226.txt" "$C/file_prima_soglia_20261226.txt" "$R/"
{ echo "# Letture in sola lettura della destinazione su \$WORK e prova del formato della soglia con find (26/12/2026, 22:00)"
  cat "$C/letture_work_data_20261226.txt"; } > "$R/letture_work_data_20261226.txt"
{ echo "# sha256 dello script proposto (estratto dal commit 64b17d0c con git show) e degli strumenti di questa cartella"
  shasum -a 256 "$C/preserve_stale_processed_64b17d0c.sbatch" "$L/riapertura_20261226/analisi_c1c2_20261226.py" \
    "$C/previsione_elenchi_c1c2.py" "$C/cambi_data_accesso.py" "$C/file_prima_soglia.py" "$C/salva_prove_c1c2_20261226.sh" \
    "$C/scrivi_rilettura_c1c2_20261226.py" "$W/results/infra/scratch_plan_20261210/decisione3_20261216/strumenti/letture_decisione3_20261216_e.sh" \
    | sed -e "s#$L/#~/wearusfm_local/scratch_plan_20261210/#" -e "s#$W/##"; } > "$R/sha256_strumenti_c1c2_20261226.txt"
cp -p "$L/riapertura_20261226/analisi_c1c2_20261226.py" "$C/previsione_elenchi_c1c2.py" "$C/cambi_data_accesso.py" \
  "$C/file_prima_soglia.py" "$C/salva_prove_c1c2_20261226.sh" "$C/scrivi_rilettura_c1c2_20261226.py" "$R/strumenti/"
AT=$(printf '\100')
DATI=$(grep -n -i -e 'CNHP[C]' -e "[[:alnum:]._%+-]${AT}[[:alnum:].-]" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' -e 'staff' -e '/Users/' -e 'userexternal' "$R"/*.txt "$R"/*.md "$R"/*.json 2>/dev/null || true)
if [ -n "$DATI" ]; then printf '%s\n' "$DATI" | cut -c1-240; else echo "controllo dei dati: nessuna occorrenza"; fi
STRUMENTI=$(grep -n -i -e 'CNHP[C]' -e "[[:alnum:]._%+-]${AT}[[:alnum:].-]" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' "$R"/strumenti/* || true)
if [ -n "$STRUMENTI" ]; then printf '%s\n' "$STRUMENTI" | cut -c1-240; else echo "controllo degli strumenti: nessuna occorrenza"; fi
ls -l "$R" "$R/strumenti"
