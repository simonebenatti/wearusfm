#!/bin/bash
# Esito di un job di copia di C1/C2 (firmata da Simone il 27/12/2026 alle 16:30:26; PROPOSTA_C1C2.md, sezione 4, passo 5), in
# sola lettura:
#   1. letture_dopo_c12.sh sul nodo di login (sacct, log, destinazione, elenco, ricevuta, quota);
#   2. copia sul Mac della ricevuta sha256_copie.txt e del log del job (la ricevuta resta sul Mac: percorsi dei singoli array);
#   3. sha256 della ricevuta e del log sui due lati;
#   4. controllo_ricevuta_c12.py: ricevuta contro l'elenco congelato copiato sul Mac al passo 3 e contro il log.
# Uso: bash esito_copia_c12.sh <job> <emg2pose|emg2pose_pose> <ID logico> <sha256 dell'elenco passato alla copia>
# Codice d'uscita: quello del controllo (0 tutto torna, 1 problemi); 2 se una lettura o una copia non riesce.
set -u
JOB=$1; CART=$2; ID=$3; ATTESO=$4
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
D=$L/c1c2_20261227
S="bash $L/sshl.sh"
W=/leonardo_work/IscrB_WearUsFM
DEST=$W/data/processed_exposed_from_scratch_20261226/$CART
LOGR=$W/wearusfm_runs/logs/${ID}_${JOB}.out
T=$(date +%H%M)
N=$(echo "$ID" | sed -e 's/^STORAGE-C12-//' -e 's/-20261226-a1$//' | tr 'A-Z' 'a-z' | tr '-' '_')
$S "JOB=$JOB CART=$CART bash -s" < "$D/letture_dopo_c12.sh" > "$D/letture_dopo_${N}_$T.txt" 2> "$D/letture_dopo_${N}_$T.err" || { echo "letture: errore"; exit 2; }
$S "cat $DEST/sha256_copie.txt" > "$D/ricevuta_$CART.txt" 2> "$D/copia_ricevuta_$CART.err" || { echo "copia della ricevuta: errore"; exit 2; }
$S "cat $LOGR" > "$D/log_${ID}_${JOB}.out" 2> "$D/copia_log_copia_$CART.err" || { echo "copia del log: errore"; exit 2; }
REM=$($S "sha256sum < $DEST/sha256_copie.txt | cut -d' ' -f1; sha256sum < $LOGR | cut -d' ' -f1" 2>/dev/null)
RI_R=$(echo "$REM" | sed -n 1p); LG_R=$(echo "$REM" | sed -n 2p)
RI_M=$(shasum -a 256 "$D/ricevuta_$CART.txt" | cut -c1-64); LG_M=$(shasum -a 256 "$D/log_${ID}_${JOB}.out" | cut -c1-64)
{ echo "# Esito della copia di C1/C2 per $CART (job $JOB, $ID), sul Mac: $(date '+%Y-%m-%d %H:%M:%S')"
  echo "sha256 della ricevuta: Leonardo $RI_R, Mac $RI_M $([ "$RI_R" = "$RI_M" ] && echo uguali || echo DIVERSI)"
  echo "sha256 del log: Leonardo $LG_R, Mac $LG_M $([ "$LG_R" = "$LG_M" ] && echo uguali || echo DIVERSI)"
  python3 -I "$D/controllo_ricevuta_c12.py" "$D/elenco_job_$CART.tsv" "$D/ricevuta_$CART.txt" "$D/log_${ID}_${JOB}.out" "$ATTESO"
  echo "codice d'uscita del controllo: $?"; } > "$D/controllo_ricevuta_$CART.txt"
cat "$D/controllo_ricevuta_$CART.txt"
rc=$(sed -n "s/^codice d'uscita del controllo: //p" "$D/controllo_ricevuta_$CART.txt")
if [ "$RI_R" != "$RI_M" ] || [ "$LG_R" != "$LG_M" ]; then echo "FERMO: le copie sul Mac non tornano"; exit 1; fi
exit "$rc"
