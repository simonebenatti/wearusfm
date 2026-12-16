#!/bin/bash
# Salva nel repo il controllo degli array EMG di test di emg2pose (solo conteggi) e lo strumento che lo produce.
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
A=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet/results/infra/scratch_plan_20261210/archivio_20261216
python3 "$L/controllo_test_emg.py" /Users/simonebenatti/wearusfm_local/manifests_derived_20261015/derived_final/manifest_v1_1_nested_1.json.gz \
  "$L/letture_accessi_emg2pose_sera.txt" > "$L/controllo_test_emg_20261216.txt"
cp -p "$L/controllo_test_emg.py" "$L/salva_controllo_test_emg.sh" "$A/strumenti/"
{ echo "# controllo_test_emg.py (16/12/2026, lettura delle 18:12): array EMG di test di emg2pose per data di ultimo accesso, e confronto con i 21,26 GiB del parere di GPT. Solo conteggi."
  cat "$L/controllo_test_emg_20261216.txt"; } > "$A/controllo_test_emg_20261216.txt"
cat "$A/controllo_test_emg_20261216.txt"
grep -n "posa letto 13-30/11: 88" "$L/riconciliazione_emg2pose_20261216_sera.txt"
