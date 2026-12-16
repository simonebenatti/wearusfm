#!/bin/bash
# Censimento in SOLA LETTURA dei file del corpus processato su SCRATCH, per tipo di file (16/12/2026 sera).
# Solo metadati (find -printf): per dataset e per nome di file con le cifre sostituite da N, numero, byte, accesso piu'
# vecchio e piu' recente. Nessun file aperto, nessuna scrittura. Serve a censire i sidecar (file diversi dagli array).
# Uso dal Mac:  bash sshl.sh 'bash -s' < letture_definitiva_20261216_c.sh > uscita.txt 2> uscita.err
export LC_ALL=C
S=/leonardo_scratch/large/userexternal/sbenatti
echo "# Censimento su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"
echo "# campi: dataset, nome con cifre -> N, file, byte, accesso piu' vecchio, accesso piu' recente, modifica piu' vecchia"
for d in "$S/data/processed"/*; do
  [ -d "$d" ] || continue
  ds="${d##*/}"
  t0=$(date +%s)
  timeout 900 find "$d" -type f -printf '%f\t%s\t%AY-%Am-%Ad\t%TY-%Tm-%Td\n' 2>/dev/null | awk -F'\t' -v ds="$ds" '
    { n = $1; gsub(/[0-9]+/, "N", n); c[n]++; b[n] += $2
      if (!(n in amin) || $3 < amin[n]) amin[n] = $3
      if (!(n in amax) || $3 > amax[n]) amax[n] = $3
      if (!(n in mmin) || $4 < mmin[n]) mmin[n] = $4 }
    END { for (k in c) printf "%s\t%s\t%d\t%.0f\t%s\t%s\t%s\n", ds, k, c[k], b[k], amin[k], amax[k], mmin[k] }' | sort
  echo "-- $ds: $(( $(date +%s) - t0 )) s"
done
echo "# fine censimento, $(date '+%Y-%m-%d %H:%M:%S %Z')"
