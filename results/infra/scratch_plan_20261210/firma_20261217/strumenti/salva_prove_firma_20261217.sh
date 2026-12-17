#!/bin/bash
# Copia nel repo le prove della firma della decisione 3 (17/12/2026): stato dell'accesso, porte, avvisi CINECA, tentativo di
# lettura fallito e righe dell'attesa della coda dal 16/12 alle 19:16. Nessun certificato, nessun job di altri utenti.
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
G=/Users/simonebenatti/wearusfm_local/logs
R=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet/results/infra/scratch_plan_20261210/firma_20261217
mkdir -p "$R/strumenti"
cp "$L/stato_accesso_20261217_1345.txt" "$R/stato_accesso_20261217_1340.txt"
cp "$L/prova_porte_20261217_a.txt" "$R/prova_porte_20261217_1344.txt"
cp "$L/avvisi_cineca_20261217.txt" "$R/avvisi_cineca_20261217.txt"
{ echo "# Tentativo di lettura in sola lettura dal Mac (sshl.sh, letture_firma_20261217.sh), 17/12/2026: file creato alle 13:36:27,"
  echo "# errore scritto alle 13:38:27 (date dei file sul Mac). Uscita di ssh: 255. Uscita standard vuota (0 byte). Errore:"
  cat "$L/letture_firma_20261217_1340.err"; } > "$R/tentativo_lettura_20261217_1336.txt"
{ echo "# Righe dell'attesa della coda vuota (aspetta_coda_vuota.py, in sola lettura) dal 16/12 alle 19:16:31. Il file scrive solo i"
  echo "# cambiamenti: una lettura riuscita uguale alla precedente non compare; dopo un errore la lettura riuscita successiva si scrive"
  echo "# comunque. Un errore di rete con lo stesso messaggio del precedente non si riscrive."
  awk '$1 > "2026-12-16" || ($1 == "2026-12-16" && $2 >= "19:16:31")' "$G/attesa_coda_vuota_20261214b.txt"; } > "$R/attesa_coda_vuota_righe_20261216_20261217.txt"
cp -p "$L/letture_firma_20261217.sh" "$L/prova_porte_20261217.sh" "$L/salva_prove_firma_20261217.sh" \
      "$L/aspetta_riapertura_20261217.py" "$L/prova_aspetta_riapertura_20261217.py" "$R/strumenti/"
{ echo "# prova_aspetta_riapertura_20261217.py su file finti (nessuna connessione), 17/12/2026 verso le 13:48:"
  cat "$L/prova_aspetta_riapertura_20261217.txt"; } > "$R/prova_aspetta_riapertura_20261217.txt"
{ echo "# Prima riga del controllo della riapertura (aspetta_riapertura_20261217.py), avviato in background il 17/12/2026:"
  head -n 1 "$G/attesa_riapertura_login_20261217.txt"; } > "$R/attesa_riapertura_avvio_20261217.txt"
grep -c . "$R/attesa_coda_vuota_righe_20261216_20261217.txt"
grep -n -i -e 'cert' -e 'CNHPC' -e '@' "$R"/*.txt || true
ls -l "$R" "$R/strumenti"
