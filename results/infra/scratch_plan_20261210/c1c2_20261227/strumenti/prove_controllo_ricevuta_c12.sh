#!/bin/bash
# Prove di controllo_ricevuta_c12.py (controllo dell'esito di una copia di C1/C2) su una ricevuta e un log finti, costruiti
# dall'elenco previsto di emg2pose in una cartella temporanea che si toglie alla fine: per ogni file un sha256 finto (lo sha256
# del suo percorso), e un log con le righe che lo script scrive alla fine di una copia riuscita. Poi le stesse prove con un
# difetto alla volta. Nessun accesso a Leonardo; l'elenco previsto sul Mac non si tocca. Scrive solo righe del controllo e codici
# d'uscita (0 tutto torna, 1 problemi): nessun percorso.
# Uso: bash prove_controllo_ricevuta_c12.sh > prove_controllo_ricevuta_c12_<data>.txt
set -u
D=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210/c1c2_20261227
C=$D/controllo_ricevuta_c12.py
E=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210/c1c2_20261226/previsione/elenco_previsto_emg2pose_2026-11-28.tsv
SHA=aaf606810df949df12439e9fcc14787556f8ec37cf882d329417b3a87dcaa9a0
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
echo "# prove_controllo_ricevuta_c12.sh, eseguito sul Mac: $(date '+%Y-%m-%d %H:%M:%S')"
echo "# sha256 del controllo provato: $(shasum -a 256 "$C" | cut -c1-64)"
python3 -I - "$E" "$T/ricevuta.txt" <<'EOF'
import hashlib, sys
righe = open(sys.argv[1], "rb").read().split(b"\n")
with open(sys.argv[2], "wb") as f:
    for r in righe:
        if r:
            p = r.split(b"\t", 1)[1]
            f.write(hashlib.sha256(p).hexdigest().encode() + b"  " + p + b"\n")
EOF
N=$(wc -l < "$E" | tr -d ' ')
log() { # ricevuta -> log finto di una copia riuscita, con lo sha256 di quella ricevuta
  printf 'PRESERVE-STALE modo=copy radice=(radice) destinazione=(destinazione) soglia=2026-11-28 00:00:00 2026-12-27 17:00:00\n'
  printf 'COPIATI %s GIA_PRESENTI 0 PROBLEMI 0 SU %s\n' "$N" "$N"
  printf 'RICEVUTA (destinazione)/sha256_copie.txt righe %s sha256 %s\n' "$(wc -l < "$1" | tr -d ' ')" "$(shasum -a 256 "$1" | cut -c1-64)"
  printf 'ESITO: COPIA VERIFICATA; WORK liberi kB 72000000\nFINE 2026-12-27 17:20:00\n'
}
prova() { # nome descrizione ricevuta log [sha256 atteso]
  echo "## $1: $2"
  python3 -I "$C" "$E" "$3" "$4" ${5:-} | grep -v '^# controllo_ricevuta'
  rc=${PIPESTATUS[0]}
  echo "codice d'uscita: $rc"
}
log "$T/ricevuta.txt" > "$T/log0.txt"
prova R0 "ricevuta e log finti di una copia riuscita, con lo sha256 atteso dell'elenco" "$T/ricevuta.txt" "$T/log0.txt" "$SHA"
sed '9d' "$T/ricevuta.txt" > "$T/r1.txt"; log "$T/r1.txt" > "$T/log1.txt"
prova R1 "una riga tolta dalla ricevuta (log coerente con la ricevuta)" "$T/r1.txt" "$T/log1.txt"
{ sed -n '2p' "$T/ricevuta.txt"; sed -n '1p' "$T/ricevuta.txt"; sed -n '3,$p' "$T/ricevuta.txt"; } > "$T/r2.txt"; log "$T/r2.txt" > "$T/log2.txt"
prova R2 "due righe della ricevuta scambiate" "$T/r2.txt" "$T/log2.txt"
sed '4s/^./G/' "$T/ricevuta.txt" > "$T/r3.txt"; log "$T/r3.txt" > "$T/log3.txt"
prova R3 "uno sha256 della ricevuta non esadecimale" "$T/r3.txt" "$T/log3.txt"
sed "s/^COPIATI .*/COPIATI $((N - 1)) GIA_PRESENTI 0 PROBLEMI 1 SU $N/" "$T/log0.txt" > "$T/log4.txt"
prova R4 "log con PROBLEMI 1" "$T/ricevuta.txt" "$T/log4.txt"
sed '/^ESITO:/d' "$T/log0.txt" > "$T/log5.txt"
prova R5 "log senza la riga ESITO" "$T/ricevuta.txt" "$T/log5.txt"
sed 's/ sha256 [0-9a-f]*$/ sha256 0000000000000000000000000000000000000000000000000000000000000000/' "$T/log0.txt" > "$T/log6.txt"
prova R6 "sha256 della ricevuta nel log diverso da quello della ricevuta" "$T/ricevuta.txt" "$T/log6.txt"
{ sed -n '1p' "$T/log0.txt"; echo "DIVERSO zzz/x.npy"; sed -n '2,$p' "$T/log0.txt"; } > "$T/log7.txt"
prova R7 "una riga DIVERSO nel log" "$T/ricevuta.txt" "$T/log7.txt"
prova R8 "sha256 atteso dell'elenco diverso" "$T/ricevuta.txt" "$T/log0.txt" 0000000000000000000000000000000000000000000000000000000000000000
