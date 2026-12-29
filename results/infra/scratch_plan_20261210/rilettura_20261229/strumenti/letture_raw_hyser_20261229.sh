#!/bin/bash
# Lettura di SOLA LETTURA (29/12/2026): la sola voce hyser di data/raw su SCRATCH, che con il tempo massimo di 120 secondi di
# letture_raw_atime_20261216.sh resta parziale. Stesso comando (find -printf, solo metadati: nessun file viene aperto, quindi
# nessuna data di accesso cambia), con tempo massimo 600 secondi. Stampa file e byte per data di ultimo accesso (A) e di modifica
# (M), il totale e, per estensione, il numero di file. Nessun nome di file.
# Uso dal Mac:  bash sshl.sh 'bash -s' < letture_raw_hyser_20261229.sh > uscita.txt
set -u
S="/leonardo_scratch/large/userexternal/$USER"
d="$S/data/raw/hyser"
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"
echo "-- hyser (data/raw)"
if [ ! -d "$d" ]; then echo "   cartella assente"; echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"; exit 0; fi
t0=$(date +%s)
timeout 600 find "$d" -type f -printf '%AY-%Am-%Ad %TY-%Tm-%Td %s %f\n' 2>/dev/null \
  | awk '{a[$1]++; ab[$1] += $3; m[$2]++; mb[$2] += $3; n++; b += $3; e = $4; sub(/^.*\./, "", e); if (e == $4) e = "(senza estensione)"; x[e]++; xb[e] += $3}
         END {for (k in a) printf "   A %s file=%d byte=%.0f GiB=%.2f\n", k, a[k], ab[k], ab[k] / 1073741824;
              for (k in m) printf "   M %s file=%d byte=%.0f GiB=%.2f\n", k, m[k], mb[k], mb[k] / 1073741824;
              for (k in x) printf "   E %s file=%d byte=%.0f\n", k, x[k], xb[k];
              printf "   T totale file=%d byte=%.0f GiB=%.2f\n", n, b, b / 1073741824}' | sort
t1=$(date +%s)
el=$((t1 - t0))
if [ "$el" -ge 599 ]; then echo "   ATTENZIONE: tempo massimo raggiunto ($el s), conteggio PARZIALE"; else echo "   letta in $el s"; fi
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
