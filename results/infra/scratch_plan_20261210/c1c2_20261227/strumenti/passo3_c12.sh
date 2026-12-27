#!/bin/bash
# Passo 3 di C1/C2 (firmata da Simone il 27/12/2026 alle 16:30:26), dopo un job di elenco finito: tutto in sola lettura.
#   1. letture_dopo_c12.sh sul nodo di login (sacct, log senza le righe per soggetto, destinazione, elenco, quota);
#   2. copia sul Mac dell'elenco congelato e del log del job (restano sul Mac: nomi di soggetti e sessioni);
#   3. sha256 dell'elenco e del log sui due lati;
#   4. controllo_elenco_c12.py contro l'elenco previsto, con lo sha256 stampato dal job nel log («ELENCO sha256 ...»).
# Uso: bash passo3_c12.sh <job> <emg2pose|emg2pose_pose> <ID logico>
# Codice d'uscita: quello del controllo (0 uguale, 4 sottoinsieme, 1 fermo); 2 se una lettura o una copia non riesce.
set -u
JOB=$1; CART=$2; ID=$3
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
D=$L/c1c2_20261227
S="bash $L/sshl.sh"
W=/leonardo_work/IscrB_WearUsFM
DEST=$W/data/processed_exposed_from_scratch_20261226/$CART
LOGR=$W/wearusfm_runs/logs/${ID}_${JOB}.out
T=$(date +%H%M)
N=$(echo "$ID" | sed -e 's/^STORAGE-C12-//' -e 's/-20261226-a1$//' | tr 'A-Z' 'a-z' | tr '-' '_')
$S "JOB=$JOB CART=$CART bash -s" < "$D/letture_dopo_c12.sh" > "$D/letture_dopo_${N}_$T.txt" 2> "$D/letture_dopo_${N}_$T.err" || { echo "letture: errore"; exit 2; }
$S "cat $DEST/elenco_congelato.tsv" > "$D/elenco_job_$CART.tsv" 2> "$D/copia_elenco_$CART.err" || { echo "copia dell'elenco: errore"; exit 2; }
$S "cat $LOGR" > "$D/log_${ID}_${JOB}.out" 2> "$D/copia_log_$CART.err" || { echo "copia del log: errore"; exit 2; }
REM=$($S "sha256sum < $DEST/elenco_congelato.tsv | cut -d' ' -f1; sha256sum < $LOGR | cut -d' ' -f1" 2>/dev/null)
EL_R=$(echo "$REM" | sed -n 1p); LG_R=$(echo "$REM" | sed -n 2p)
EL_M=$(shasum -a 256 "$D/elenco_job_$CART.tsv" | cut -c1-64); LG_M=$(shasum -a 256 "$D/log_${ID}_${JOB}.out" | cut -c1-64)
STAMPATO=$(grep '^ELENCO sha256 ' "$D/log_${ID}_${JOB}.out" | awk '{print $3}')
{ echo "# Passo 3 di C1/C2 per $CART (job $JOB, $ID), sul Mac: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "sha256 dell'elenco congelato: Leonardo $EL_R, Mac $EL_M $([ "$EL_R" = "$EL_M" ] && echo uguali || echo DIVERSI)"
  echo "sha256 del log: Leonardo $LG_R, Mac $LG_M $([ "$LG_R" = "$LG_M" ] && echo uguali || echo DIVERSI)"
  echo "sha256 stampato dal job nel log: ${STAMPATO:-assente}"
  python3 -I "$D/controllo_elenco_c12.py" "$D/elenco_job_$CART.tsv" \
    "$L/c1c2_20261226/previsione/elenco_previsto_${CART}_2026-11-28.tsv" "$D/mancanti_$CART.txt" ${STAMPATO:-nessuno}
  echo "codice d'uscita del controllo: $?"; } > "$D/controllo_elenco_$CART.txt"
cat "$D/controllo_elenco_$CART.txt"
rc=$(sed -n "s/^codice d'uscita del controllo: //p" "$D/controllo_elenco_$CART.txt")
if [ "$EL_R" != "$EL_M" ] || [ "$LG_R" != "$LG_M" ] || [ -z "$STAMPATO" ]; then echo "FERMO: copie o sha256 non tornano"; exit 1; fi
exit "$rc"
