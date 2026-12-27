#!/bin/bash
# Prove di controllo_elenco_c12.py (controllo del passo 3 di C1/C2) su copie alterate dell'elenco previsto di emg2pose, in una
# cartella temporanea che si toglie alla fine. Nessun accesso a Leonardo; l'elenco previsto sul Mac non si tocca.
# Scrive solo le righe del controllo e i codici d'uscita (0 uguale, 4 sottoinsieme, 1 fermo): nessun percorso.
# Uso: bash prove_controllo_elenco_c12.sh > prove_controllo_elenco_c12_<data>.txt
set -u
D=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210/c1c2_20261227
C=$D/controllo_elenco_c12.py
E=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210/c1c2_20261226/previsione/elenco_previsto_emg2pose_2026-11-28.tsv
SHA=aaf606810df949df12439e9fcc14787556f8ec37cf882d329417b3a87dcaa9a0
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
echo "# prove_controllo_elenco_c12.sh, eseguito sul Mac: $(date '+%Y-%m-%d %H:%M:%S')"
echo "# sha256 del controllo provato: $(shasum -a 256 "$C" | cut -c1-64)"
prova() { # nome descrizione file [sha256 stampato dal job]
  echo "## $1: $2"
  python3 -I "$C" "$3" "$E" "$T/mancanti.txt" ${4:-} | grep -v '^# controllo_elenco'
  rc=${PIPESTATUS[0]}
  echo "codice d'uscita: $rc"
}
cp "$E" "$T/p0.tsv"
prova P0 "copia intatta, con lo sha256 previsto come sha256 stampato dal job" "$T/p0.tsv" "$SHA"
sed '5d' "$E" > "$T/p1.tsv"
prova P1 "una riga prevista tolta (un job ha riletto un array scelto)" "$T/p1.tsv"
{ cat "$E"; printf '123\tzzz/extra.npy\n'; } > "$T/p2.tsv"
prova P2 "una riga in piu', fuori dall'elenco previsto (per esempio un file non riletto da A o da B)" "$T/p2.tsv"
awk -F '\t' 'NR == 7 {$1 = $1 + 1} {print $1 "\t" $2}' "$E" > "$T/p3.tsv"
prova P3 "byte cambiati in una riga" "$T/p3.tsv"
{ sed -n '1,10p' "$E"; sed -n '10p' "$E"; sed -n '11,$p' "$E"; } > "$T/p4.tsv"
prova P4 "una riga ripetuta" "$T/p4.tsv"
{ sed -n '2p' "$E"; sed -n '1p' "$E"; sed -n '3,$p' "$E"; } > "$T/p5.tsv"
prova P5 "due righe scambiate (ordine diverso da LC_ALL=C sul percorso)" "$T/p5.tsv"
cp "$E" "$T/p6.tsv"
prova P6 "copia intatta, ma sha256 stampato dal job diverso" "$T/p6.tsv" 0000000000000000000000000000000000000000000000000000000000000000
{ sed -n '1,3p' "$E"; printf 'abc\tzzz/riga.npy\n'; sed -n '4,$p' "$E"; } > "$T/p7.tsv"
prova P7 "una riga malformata (byte non numerici)" "$T/p7.tsv"
