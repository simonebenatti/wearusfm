#!/bin/bash
# Lettura di SOLA LETTURA (16/12/2026, sera): i sei dataset del manifest che stanno su $WORK/data/processed sono cartelle vere
# (non link verso $SCRATCH)? Per ciascuno: tipo, destinazione se e' un link, numero di voci al primo livello e di file in tutto.
# Solo metadati: nessun file viene aperto. Nessun nome di sessione nell'uscita (solo conteggi).
# Uso dal Mac:  bash sshl.sh 'bash -s' < letture_work_dataset_20261216.sh > uscita.txt
set -u
P=/leonardo_work/IscrB_WearUsFM/data/processed
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"
echo "## dataset|tipo|destinazione del link|voci al primo livello|file regolari|link dentro|file regolari dopo i link"
for d in camargo2021 capgmyo csl_hdemg grabmyo ninapro_db5 putemg; do
  p="$P/$d"
  t=$(stat -c '%F' "$p" 2>/dev/null || echo assente)
  l=""; [ -L "$p" ] && l=$(readlink "$p")
  n1=$(timeout 60 find "$p" -mindepth 1 -maxdepth 1 2>/dev/null | wc -l)
  nf=$(timeout 120 find "$p" -type f 2>/dev/null | wc -l)
  nl=$(timeout 120 find "$p" -type l 2>/dev/null | wc -l)
  nfl=$(timeout 120 find -L "$p" -type f 2>/dev/null | wc -l)
  echo "$d|$t|$l|$n1|$nf|$nl|$nfl"
done
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
