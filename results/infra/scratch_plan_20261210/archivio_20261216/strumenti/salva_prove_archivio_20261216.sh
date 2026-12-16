#!/bin/bash
# Copia nel repo le prove della decisione 3 (16/12/2026): solo conteggi, autotest, prove a secco, quote e coda filtrate.
# Niente nomi di soggetti o sessioni (le letture per file restano sul Mac). Uso: bash salva_prove_archivio_20261216.sh
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
R=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet/results/infra/scratch_plan_20261210
A="$R/archivio_20261216"
S="$R/stato_20261216"
mkdir -p "$A/strumenti" "$S"

hdr() {  # $1 = file nel repo, $2 = intestazione, $3 = sorgente sul Mac
  { printf '%s\n' "$2"; grep -v '^Shell cwd' "$3"; } > "$1"
}

hdr "$S/coda_e_quota_20261216_1802.txt" \
  "# Lettura in sola lettura dal Mac (sshl.sh, letture_coda_sera.sh), filtrata: solo i job della coda di Simone (nessuno di altri progetti era in coda) e la quota di progetto di \$WORK." \
  "$L/letture_coda_sera_1803.txt"
hdr "$S/quote_20261216_1805.txt" \
  "# Lettura in sola lettura dal Mac (sshl.sh, letture_quote_sera.sh): quote di progetto di \$WORK (20147512) e di \$FAST (22147512), in kB." \
  "$L/letture_quote_sera_1.txt"
hdr "$A/autotest_mac_A_20261216.txt" \
  "# Autotest di scripts/slurm/archive_scratch_to_work.sbatch sul Mac (bash 3.2), 16/12/2026: ARCHIVE_MODE=selftest." \
  "$L/archivio_v3/autotest_mac_1.txt"
hdr "$A/autotest_mac_B_20261216.txt" \
  "# Autotest di scripts/slurm/archive_stale_arrays_to_fast.sbatch sul Mac (bash 3.2), 16/12/2026 alle 18:35: FAST_MODE=selftest." \
  "$L/archivio_fast/autotest_mac_3.txt"
hdr "$A/dryrun_login_A_20261216.txt" \
  "# Prova a secco di A sul nodo di login (sola lettura, solo metadati), 16/12/2026 alle 18:25: ARCHIVE_MODE=dry-run timeout 900 bash -s < scripts/slurm/archive_scratch_to_work.sbatch (sha256 6211dbed...). Uscita 0, errori vuoti." \
  "$L/archivio_v3/dryrun_login_1.txt"
hdr "$A/dryrun_login_B_20261216.txt" \
  "# Prova a secco di B sul nodo di login (sola lettura, solo metadati), 16/12/2026 alle 18:33: FAST_MODE=dry-run timeout 900 bash -s < scripts/slurm/archive_stale_arrays_to_fast.sbatch. Uscita 0, errori vuoti. Lo script e' poi cambiato solo nel controllo finale dopo la rinomina (sha256 05379c60...)." \
  "$L/archivio_fast/dryrun_login_1.txt"
hdr "$A/esposizione_per_data_20261216.txt" \
  "# esposizione_per_data.py (16/12/2026): GiB esposti entro ogni data se la pulizia guarda l'ultimo accesso (+40 giorni). Fonti: lettura di emg2pose delle 18:12 e elenco_file_runs_e_copie.tsv (lettura delle 17:19)." \
  "$L/esposizione_per_data_20261216_sera.txt"
hdr "$A/split_array_fermi_20261216.txt" \
  "# split_array_fermi.py (16/12/2026): array fermi al 12/11 per split del manifest (letture _c e _d delle 12:40-12:53) e array di emg2pose letti dopo il 12/11 esposti entro ogni data (lettura delle 18:12)." \
  "$L/split_array_fermi_20261216_sera.txt"
hdr "$A/riconciliazione_emg2pose_20261216.txt" \
  "# riconcilia_emg2pose_sessioni.py (16/12/2026, lettura delle 18:12): sessioni di emg2pose per split, file letti fra il 13 e il 30/11 e sessioni a rischio per data. Solo conteggi." \
  "$L/riconciliazione_emg2pose_20261216_sera.txt"
hdr "$A/censimento_processed_20261216.txt" \
  "# Censimento di data/processed su SCRATCH (sola lettura, solo metadati), 16/12/2026 alle 17:19: per dataset e nome di file (cifre -> N) file, byte e date. Fonte dei conteggi del contorno." \
  "$L/letture_definitiva_20261216_c.txt"

python3 "$L/conta_array_fermi.py" "$L/letture_decisione3_20261216_c.txt" "$L/letture_decisione3_20261216_d.txt" > "$L/conta_array_fermi_20261216.txt"
hdr "$A/conta_array_fermi_20261216.txt" \
  "# conta_array_fermi.py (16/12/2026): file fermi al 12/11 nelle letture _c e _d, divisi fra array e contorno." \
  "$L/conta_array_fermi_20261216.txt"
python3 "$L/confronta_due_letture.py" "$L/letture_decisione3_20261216_e.txt" "$L/letture_accessi_emg2pose_sera.txt" > "$L/confronto_letture_emg2pose_20261216.txt"
hdr "$A/confronto_letture_emg2pose_20261216.txt" \
  "# confronta_due_letture.py (16/12/2026): letture di emg2pose ed emg2pose_pose delle 13:04 e delle 18:12 a confronto. Solo conteggi." \
  "$L/confronto_letture_emg2pose_20261216.txt"

for f in esposizione_per_data.py split_array_fermi.py conta_array_fermi.py confronta_due_letture.py riconcilia_emg2pose_sessioni.py \
         letture_archivio_20261216_a.sh letture_definitiva_20261216_b.sh letture_definitiva_20261216_c.sh letture_coda_sera.sh \
         letture_quote_sera.sh salva_prove_archivio_20261216.sh; do
  cp -p "$L/$f" "$A/strumenti/$f"
done
ls -la "$A" "$A/strumenti" "$S"
