#!/usr/bin/env python3
"""Prova di mutazione dell'autotest di scripts/slurm/restore_scratch_to_work.sbatch.

Per ogni mutazione: copia lo script in una cartella temporanea, sostituisce UNA stringa esatta (che deve comparire una
sola volta), esegue RESTORE_MODE=selftest e controlla che l'autotest FALLISCA (codice 4 e almeno un «FALLITO»).
Un autotest che passa con lo script rotto non prova nulla. Non tocca il repo: lavora solo sulle copie.
Uso:  python3 prova_mutazioni.py <percorso dello script> [processi in parallelo, predefinito 6]
"""
import hashlib
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

MUTAZIONI = [
    # --- copia e verifiche della copia
    ("M1 copia senza conservare modi e date",
     'cp -R -p -- "$src" "$stage" \\', 'cp -R -- "$src" "$stage" \\'),
    ("M2 confronto sha256 della copia disattivato",
     'cmp -s "$ATT/$tag.source.sha256" "$ATT/$tag.copy.sha256" \\', 'true \\'),
    ("M3 confronto di elenco e dimensioni della copia disattivato",
     'cmp -s "$ATT/$tag.source.sizes" "$ATT/$tag.copy.sizes" \\', 'true \\'),
    ("M22 sorgente cambiata durante la copia non controllata",
     'cmp -s "$ATT/$tag.source.sizes" "$ATT/$tag.source.sizes.dopo" \\', 'true \\'),
    ("M18 la copia finisce al posto del link (scambio dentro copy)",
     '  echo "COPIA VERIFICATA: $n file, $b byte, sha256 identici; copia in $stage; ricevuta $OUT/$tag.copy.receipt.txt"',
     '  rm -f -- "$dst"; mv -- "$stage" "$dst"\n  echo "COPIA VERIFICATA: $n file, $b byte, sha256 identici; copia in $stage; ricevuta $OUT/$tag.copy.receipt.txt"'),
    # --- attese, quota, sorgente, manifest storico
    ("M7 numero di file atteso non controllato",
     'elif [ "$en" != 0 ] && [ "$n" != "$en" ]; then', 'elif false; then'),
    ("M8 byte attesi non controllati",
     'elif [ "$eb" != 0 ] && [ "$b" != "$eb" ]; then', 'elif false; then'),
    ("M12 quota non controllata",
     'if [ "$after" -lt "$MIN_FREE_KB" ]; then echo "=== spazio insufficiente', 'if false; then echo "=== spazio insufficiente'),
    ("M13 link dentro la sorgente accettato",
     'if [ -n "$(find "$src" -mindepth 1 ! -type f ! -type d | head -n 1)" ]; then echo "link o file speciali dentro la sorgente"; return 0; fi',
     ':'),
    ("M14 manifest storico non confrontato",
     'cmp -s "$REF/$tag.source.sha256" "$ATT/$tag.source.sha256" \\', 'true \\'),
    ("M23 manifest storico assente accettato per passo6",
     'elif ref_needed "$rel" && [ ! -f "$REF/$tag.source.sha256" ] && [ "$REF_POLICY" = require ]; then', 'elif false; then'),
    # --- stati delle voci
    ("M10 link che porta altrove accettato",
     '  [ "$t" = "$src" ] && return 0\n  p=$(phys "$src")', '  return 0\n  p=$(phys "$src")'),
    ("M24 testo del link registrato alla copia non accettato (sorgente cancellata, link relativo)",
     '  [ -n "$rec" ] && [ -f "$rec" ] && [ "$t" = "$(cat "$rec")" ]', '  return 1'),
    ("M11 tentativo non concluso trattato come copia verificata",
     'if [ -d "$stage" ] && [ ! -L "$stage" ] && [ "$(head -n 1 "$OUT/$tag.copy.receipt.txt" 2>/dev/null)" = "stato: COPIA_VERIFICATA" ]; then ST=B',
     'if [ -d "$stage" ] && [ ! -L "$stage" ]; then ST=B'),
    ("M25 cartella vera su WORK senza ricevuta trattata come gia' scambiata",
     '''else ST_MSG="cartella vera su WORK senza ricevuta di scambio (non messa li' da questo job): $dst; serve una decisione"; fi''',
     'else ST=C; fi'),
    ("M26 cartella genitrice fuori da WORK accettata",
     '''    *) ST_MSG="la cartella che contiene la voce non sta fisicamente sotto WORK: $(dirname "$dst") e' $pd"; return 0 ;;''',
     '    *) ;;'),
    ("M27 scambio interrotto fra le due rinomine non riconosciuto",
     '  if [ ! -e "$dst" ] && [ -L "$aside" ] && [ -d "$stage" ] && [ ! -L "$stage" ]; then', '  if false; then'),
    # --- cancelli dei job
    ("M4 cancello dei job dello scambio disattivato",
     '''  if [ -n "$names" ]; then\n    echo "=== altri job dell'utente attivi''', '''  if false; then\n    echo "=== altri job dell'utente attivi'''),
    ("M5 coda muta trattata come coda libera (scambio)",
     '''names=$(blocking_jobs "$1") || { echo "=== la coda non risponde: scambio rifiutato, nessun percorso e' cambiato ==="; return 3; }''',
     'names=$(blocking_jobs "$1") || names=""'),
    ("M28 primo cancello (prima dei controlli costosi) tolto",
     '  gate early || return 3', '  :'),
    ("M29 secondo cancello (subito prima dello scambio) tolto",
     '  gate late || return 3', '  :'),
    ("M30 i job in coda non fermano lo scambio",
     '      if (st == "COMPLETING") next', '      if (st == "COMPLETING" || st == "PENDING") next'),
    ("M31 un job di questa campagna si puo' dichiarare estraneo",
     'if ($2 ~ camp || !ignored($2)) print $2 " (" st ")"', 'if (!ignored($2)) print $2 " (" st ")"'),
    ("M32 cancello della copia (job della campagna) disattivato",
     '  if [ -n "$names" ]; then\n    echo "=== un altro job di questa campagna', '  if false; then\n    echo "=== un altro job di questa campagna'),
    ("M33 coda muta trattata come coda libera (copia)",
     '''names=$(campaign_running) || { echo "=== la coda non risponde: copia rifiutata, nulla e' cambiato ==="; return 3; }''',
     'names=$(campaign_running) || names=""'),
    # --- controlli prima dello scambio e scambio
    ("M6 sorgente mai controllata prima dello scambio",
     '  if [ "$SWAP_SOURCE" = ignore ]; then\n    echo "ricevuta e copia identiche ai manifest; sorgente NON controllata',
     '  if true; then\n    echo "ricevuta e copia identiche ai manifest; sorgente NON controllata'),
    ("M15 copia riverificata solo nelle dimensioni prima dello scambio",
     '{ hashes "$stage" > "$ATT/$tag.swap.copy.sha256" && cmp -s "$OUT/$tag.source.sha256" "$ATT/$tag.swap.copy.sha256"; } \\',
     'true \\'),
    ("M34 manifest non confrontati con la ricevuta della copia",
     '(cd "$OUT" && grep -E "^[0-9a-f]{64}  $tag[.]" "$tag.copy.receipt.txt" | $SHA_CMD -c - >/dev/null 2>&1) \\', 'true \\'),
    ("M16 voci non copiate ammesse allo scambio",
     'if [ "$N_A" -gt 0 ]; then echo "=== $N_A voci scelte non sono ancora copiate: nessuno scambio eseguito ==="; return 1; fi', ':'),
    ("M9 link non ripristinato dopo una rinomina fallita",
     'elif mv $MV_T -- "$aside" "$dst"; then echo "link rimesso', 'elif false; then echo "link rimesso'),
    ("M35 segnali non ignorati fra le due rinomine",
     "  trap '' TERM INT HUP", "  :"),
    ("M36 percorso ricreato fra le due rinomine non controllato",
     '  if [ -e "$dst" ] || [ -L "$dst" ]; then\n    trap - TERM INT HUP', '  if false; then\n    trap - TERM INT HUP'),
    # --- uso e identita' dello script
    ("M17 voce fuori elenco accettata",
     'if [ -z "$_hit" ]; then echo "RESTORE_ITEMS: voce fuori dall\'elenco chiuso: $_want"; exit 2; fi', 'if [ -z "$_hit" ]; then continue; fi'),
    ("M21 i due punti non separano le voci di RESTORE_ITEMS",
     '_rest="${RESTORE_ITEMS//:/,},"', '_rest="${RESTORE_ITEMS},"'),
    ("M19 sha256 atteso dello script non richiesto",
     'if [ "$MODE" != dry-run ] && [ -z "${EXPECTED_SCRIPT_SHA256:-}" ]; then', 'if false; then'),
    ("M20 sha256 atteso dello script non confrontato",
     'if [ -n "${EXPECTED_SCRIPT_SHA256:-}" ] && [ "$SELF_SHA" != "$EXPECTED_SCRIPT_SHA256" ]; then', 'if false; then'),
    ("M37 cartella di prova accettata dentro un job SLURM",
     '''if [ -n "${SLURM_JOB_ID:-}" ]; then echo "RESTORE_TEST_ROOT non e' ammesso dentro un job SLURM: nessuna operazione"; exit 2; fi''', ':'),
    # --- controlli aggiunti dopo la seconda rilettura del 10/12
    ("M38 link ripuntato altrove accettato quando la sorgente non c'e' piu'",
     '  [ -n "$rec" ] && [ -f "$rec" ] && [ "$t" = "$(cat "$rec")" ]', '  [ -n "$rec" ] && [ -f "$rec" ]'),
    ("M39 file e byte attesi non ricontrollati subito prima di copiare la voce",
     '  if { [ "$en" != 0 ] && [ "$n" != "$en" ]; } || { [ "$eb" != 0 ] && [ "$b" != "$eb" ]; }; then', '  if false; then'),
    ("M40 sorgente non riletta (sha256) dopo la copia",
     'cmp -s "$ATT/$tag.source.sha256" "$ATT/$tag.source.sha256.dopo" \\', 'true \\'),
    ("M41 valori della quota fra parentesi quadre accettati",
     'if ($2 !~ /^[0-9]+[*]?$/ || $3 !~ /^[0-9]+$/ || $3 + 0 <= 0) exit 1;', 'if ($3 + 0 <= 0) exit 1;'),
    ("M42 tetto dei byte da copiare non controllato",
     '  if [ "$NEED_KB" -gt "$MAX_COPY_KB" ]; then\n    echo "=== da copiare', '  if false; then\n    echo "=== da copiare'),
    ("M43 prefisso dei job estranei vuoto o piu' corto di 4 caratteri ammesso",
     '      ""|?|??|???) echo "RESTORE_SWAP_IGNORE_PREFIXES: prefisso vuoto', '      "__mai__") echo "RESTORE_SWAP_IGNORE_PREFIXES: prefisso vuoto'),
    ("M44 caratteri da espressione regolare ammessi nei prefissi dei job estranei",
     '      *[!A-Za-z0-9_.-]*) echo "RESTORE_SWAP_IGNORE_PREFIXES: caratteri non ammessi',
     '      "__mai__") echo "RESTORE_SWAP_IGNORE_PREFIXES: caratteri non ammessi'),
    ("M45 link rimesso sopra un percorso ricreato da altri",
     '    if [ -e "$dst" ] || [ -L "$dst" ]; then echo "NON RIPRISTINATO: $dst esiste di nuovo',
     '    if false; then echo "NON RIPRISTINATO: $dst esiste di nuovo'),
    ("M46 manifest storico con un altro elenco di file accettato dai controlli iniziali",
     '      elif [ "$refdiff" = 1 ]; then', '      elif false; then'),
    ("M47 elenco finale dopo lo scambio non controllato",
     '{ listing "$dst" > "$ATT/$tag.swap.final.sizes" && cmp -s "$OUT/$tag.source.sizes" "$ATT/$tag.swap.final.sizes"; } \\', 'true \\'),
    ("M48 archivio dei vecchi link gia' occupato non controllato",
     '''  if [ -e "$aside" ] || [ -L "$aside" ]; then echo "RIFIUTATO: esiste gia' $aside"; return 1; fi''', '  :'),
    ("M49 percorso scritto sotto le aree vere non riconosciuto",
     '  case "$1" in /leonardo*) return 0 ;; esac', '  :'),
    # --- controlli aggiunti dopo la terza rilettura del 10/12
    ("M50 link o file speciali dentro la copia non controllati",
     '  if [ -n "$(find "$stage" -mindepth 1 ! -type f ! -type d | head -n 1)" ]; then\n    echo "LA COPIA contiene link o file speciali',
     '  if false; then\n    echo "LA COPIA contiene link o file speciali'),
    ("M51 albero delle cartelle della sorgente non riletto dopo la copia",
     'cmp -s "$ATT/$tag.source.dirs" "$ATT/$tag.source.dirs.dopo" \\', 'true \\'),
    ("M52 link e file speciali della sorgente non ricontrollati dopo la copia",
     '''  if [ -n "$p" ]; then echo "LA SORGENTE E' CAMBIATA durante la copia ($p)''',
     '''  if false; then echo "LA SORGENTE E' CAMBIATA durante la copia ($p)'''),
    ("M53 link o file speciali dentro la copia non controllati prima dello scambio",
     'if [ -n "$(find "$stage" -mindepth 1 ! -type f ! -type d | head -n 1)" ]; then echo "NELLA COPIA ci sono link',
     'if false; then echo "NELLA COPIA ci sono link'),
    ("M54 cartella di prova con un livello intermedio che porta fuori accettata",
     '''      case "$_p/" in /|"$_tp"/*) ;; *) echo "RESTORE_TEST_ROOT: $_d porta fuori''',
     '''      case "$_p/" in *) ;; x) echo "RESTORE_TEST_ROOT: $_d porta fuori'''),
    ("M55 tetto e soglia della quota non ricontrollati voce per voce",
     '  if [ $((DONE_KB + kb)) -gt "$MAX_COPY_KB" ] || [ $((FREE_START_KB - DONE_KB - kb)) -lt "$MIN_FREE_KB" ]; then',
     '  if false; then'),
    ("M56 prefisso dei job estranei cercato in qualunque punto del nome",
     'index(name, pre[i]) == 1', 'index(name, pre[i]) >= 1'),
    ("M57 solo il primo prefisso dei job estranei viene considerato",
     'for (i = 1; i <= np; i++)', 'for (i = 1; i <= 1; i++)'),
    ("M58 scambio ammesso con una vecchia ricevuta di scambio gia' presente",
     '''    if [ -e "$OUT/$tag.swap.receipt.txt" ] || [ -L "$OUT/$tag.swap.receipt.txt" ]; then ST_MSG="c'e' gia' la ricevuta''',
     '''    if false; then ST_MSG="c'e' gia' la ricevuta'''),
    ("M59 area vera con un altro prefisso fisico non riconosciuta",
     '  for r in ${REAL_PHYS[@]+"${REAL_PHYS[@]}"}; do case "$p/" in "$r"/*) return 0 ;; esac; done', '  :'),
    # --- controlli aggiunti dopo il controllo finale del 10/12 (quarta revisione)
    ("M60 cancello dello scambio: stato letto dal terzo campo invece che dall'ultimo",
     '      st = (NF >= 3 && $NF != "") ? $NF : "RUNNING"\n      if (st == "COMPLETING") next',
     '      st = (NF >= 3 && $3 != "") ? $3 : "RUNNING"\n      if (st == "COMPLETING") next'),
    ("M61 cancello della copia: stato letto dal terzo campo invece che dall'ultimo",
     '      st = (NF >= 3 && $NF != "") ? $NF : "RUNNING"\n      if (st != "PENDING" && st != "COMPLETING") print',
     '      st = (NF >= 3 && $3 != "") ? $3 : "RUNNING"\n      if (st != "PENDING" && st != "COMPLETING") print'),
    ("M62 link rotto al posto della ricevuta dello scambio non visto",
     ''' ] || [ -L "$OUT/$tag.swap.receipt.txt" ]; then ST_MSG="c'e' gia' la ricevuta''',
     ''' ]; then ST_MSG="c'e' gia' la ricevuta'''),
    ("M63 albero delle cartelle della sorgente non ricontrollato prima dello scambio",
     'cmp -s "$OUT/$tag.source.dirs" "$ATT/$tag.swap.source.dirs"; } \\', 'true; } \\'),
]


def prova(tmp: str, indice: int, nome: str, vecchio: str, nuovo: str, testo: str):
    n = testo.count(vecchio)
    if n != 1:
        return nome, "non applicata", [f"la stringa da sostituire compare {n} volte (attesa 1)"], None
    mutato = os.path.join(tmp, f"mutato_{indice}.sbatch")
    with open(mutato, "w", encoding="utf-8") as fh:
        fh.write(testo.replace(vecchio, nuovo))
    r = subprocess.run(["bash", mutato], env={**os.environ, "RESTORE_MODE": "selftest"}, capture_output=True, text=True)
    falliti = [riga.strip() for riga in r.stdout.splitlines() if riga.strip().startswith("FALLITO")]
    scoperta = r.returncode == 4 and len(falliti) >= 1
    # l'autotest lascia la sua cartella quando fallisce: la tolgo (sta sotto la cartella temporanea di sistema)
    for riga in r.stdout.splitlines():
        if "cartella lasciata per l'ispezione:" in riga:
            d = riga.split("ispezione:", 1)[1].strip()
            if "/restore_selftest." in d and os.path.isfile(os.path.join(d, ".radice_autotest")):
                subprocess.run(["rm", "-rf", "--", d], check=False)
    return nome, "scoperta" if scoperta else "NON SCOPERTA", falliti, r.returncode


def main() -> int:
    src = sys.argv[1]
    processi = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    testo = open(src, encoding="utf-8").read()
    print(f"script: {src}")
    print(f"sha256 dello script integro: {hashlib.sha256(testo.encode('utf-8')).hexdigest()}")
    base = subprocess.run(["bash", src], env={**os.environ, "RESTORE_MODE": "selftest"}, capture_output=True, text=True)
    print(f"script integro: codice {base.returncode}; {base.stdout.strip().splitlines()[-1]}")
    if base.returncode != 0:
        print("lo script integro non passa l'autotest: prova interrotta")
        return 2
    with tempfile.TemporaryDirectory(prefix="mutazioni_restore.") as tmp:
        with ThreadPoolExecutor(max_workers=processi) as pool:
            esiti = list(pool.map(lambda a: prova(tmp, a[0], *a[1], testo), enumerate(MUTAZIONI)))
    for nome, esito, falliti, codice in esiti:
        print(f"{nome}: codice {codice}, controlli falliti {len(falliti)} -> {esito}")
        for riga in falliti[:3]:
            print(f"      {riga}")
    scoperte = sum(1 for _, e, _, _ in esiti if e == "scoperta")
    print(f"mutazioni scoperte: {scoperte} su {len(esiti)}")
    return 0 if scoperte == len(esiti) else 1


if __name__ == "__main__":
    sys.exit(main())
