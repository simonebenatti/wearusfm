#!/bin/bash
# Copia filtrata nel repo delle letture finali del 16/12 (coda, job, quote, saldo): tolta la riga dell'altro account di saldo
# (un altro progetto, fuori perimetro). Ricopia anche le due tabelle di esposizione ricalcolate con la data di fine del progetto.
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
R=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet/results/infra/scratch_plan_20261210
{ echo "# Lettura in sola lettura dal Mac (sshl.sh, letture_finali_20261216.sh), filtrata: coda e job dell'utente (solo progetto WearUsFM), quote di progetto di \$WORK e \$FAST in kB, riga dell'account IscrB_WearUsFM di saldo -b (tolta la riga di un altro account)."
  grep -v -e '^Shell cwd' -e '^CNHPC_' "$1"; } > "$R/stato_20261216/coda_quote_saldo_20261216_1848.txt"
{ echo "# esposizione_per_data.py (16/12/2026): GiB esposti entro ogni data se la pulizia guarda l'ultimo accesso (+40 giorni). Fonti: lettura di emg2pose delle 18:12 e elenco_file_runs_e_copie.tsv (lettura delle 17:19). 07/01/2027 = fine del progetto (saldo -b)."
  cat "$L/esposizione_per_data_20261216_sera.txt"; } > "$R/archivio_20261216/esposizione_per_data_20261216.txt"
{ echo "# split_array_fermi.py (16/12/2026): array fermi al 12/11 per split del manifest (letture _c e _d delle 12:40-12:53) e array di emg2pose letti dopo il 12/11 esposti entro ogni data (lettura delle 18:12). 07/01/2027 = fine del progetto (saldo -b)."
  cat "$L/split_array_fermi_20261216_sera.txt"; } > "$R/archivio_20261216/split_array_fermi_20261216.txt"
cp -p "$L/split_array_fermi.py" "$L/esposizione_per_data.py" "$L/letture_finali_20261216.sh" "$L/split_per_dataset.py" \
      "$L/salva_letture_finali_20261216.sh" "$R/archivio_20261216/strumenti/"
python3 "$L/split_per_dataset.py" /Users/simonebenatti/wearusfm_local/manifests_derived_20261015/derived_final/manifest_v1_1_nested_1.json.gz \
  > "$L/split_per_dataset_20261216.txt"
{ echo "# split_per_dataset.py (16/12/2026): sessioni del manifest manifest_v1_1_nested per dataset e split (solo conteggi)."
  cat "$L/split_per_dataset_20261216.txt"; } > "$R/archivio_20261216/split_per_dataset_20261216.txt"
grep -c . "$R/stato_20261216/coda_quote_saldo_20261216_1848.txt"
grep -n -e CNHPC -e 'saldo' "$R/stato_20261216/coda_quote_saldo_20261216_1848.txt"
