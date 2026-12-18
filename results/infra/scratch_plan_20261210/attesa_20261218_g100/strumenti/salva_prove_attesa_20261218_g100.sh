#!/bin/bash
# Copia nel repo le prove del 18/12/2026 alle 19:32-19:34: l'attesa della coda e' uscita con 7 alle 19:32:41 per un avviso
# CINECA nuovo su G100 (pubblicato alle 18:28:01 UTC) e, rilanciata alle 19:33:58, di nuovo con 7 per una modifica dello stesso
# avviso alle 18:33:20 UTC; rilanciata alle 19:34:14. Copia: i due elenchi degli avvisi letti alle 19:32:52 e alle 19:34:05,
# senza le pagine del personale (nomi di persone); controllo dell'avviso nelle due versioni (titolo, date, collegamento,
# conteggi e parole cambiate; il testo non si copia); righe dell'attesa dopo le 19:17:41 fino al primo giro dell'ultimo
# rilancio; sha256 dello script dell'attesa e della copia nel repo; questo script e quello della rilettura. Nessun certificato,
# nessun job di altri utenti. Il nome utente su Leonardo, per il controllo finale, si legge da un file locale fuori dal repo.
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
V2=$L/avvisi_20261218_sera2
V3=$L/avvisi_20261218_sera3
G=/Users/simonebenatti/wearusfm_local/logs
W=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet
R=$W/results/infra/scratch_plan_20261210/attesa_20261218_g100
mkdir -p "$R/strumenti"
for coppia in "$V2/cineca_ultimi_post.json:$R/avvisi_cineca_ultimi_20261218_1932.json" "$V3/cineca_ultimi_post.json:$R/avvisi_cineca_ultimi_20261218_1934.json"; do
  python3 -I - "${coppia%%:*}" "${coppia##*:}" <<'EOF'
import json, sys
voci = json.load(open(sys.argv[1], encoding="utf-8"))
pulite = [v if "/staff/" not in v.get("link", "") else {"voce_omessa": "pagina del personale CINECA, non un avviso (nome di una persona)"}
          for v in voci]
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(pulite, f, ensure_ascii=False, indent=1)
    f.write("\n")
print("avvisi:", len(voci), "voci,", sum("voce_omessa" in v for v in pulite), "omesse")
EOF
done
python3 -I - "$V2/g100_update.json" "$V3/g100_update.json" "$R/avviso_g100_controllo_20261218.txt" <<'EOF'
import difflib, html, json, re, sys
def testo(p):
    voci = json.load(open(p, encoding="utf-8"))
    assert len(voci) == 1, len(voci)
    v = voci[0]
    return v, re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", v["content"]["rendered"]))).strip()
(v1, t1), (v2, t2) = testo(sys.argv[1]), testo(sys.argv[2])
def conta(t, modello):
    return len(re.findall(modello, t, re.I))
tolte, aggiunte = [], []
for op in difflib.SequenceMatcher(a=t1.split(), b=t2.split(), autojunk=False).get_opcodes():
    if op[0] != "equal":
        tolte += t1.split()[op[1]:op[2]]
        aggiunte += t2.split()[op[3]:op[4]]
righe = [
    "# Controllo dell'avviso CINECA su G100 che ha fatto uscire l'attesa con 7 alle 19:32:41 (versione letta alle 19:32:52) e",
    "# alle 19:33:58 (versione modificata, letta alle 19:34:05), 18/12/2026, dall'elenco pubblico degli avvisi del sito CINECA HPC.",
    "# Solo titolo, date, collegamento, conteggi e parole cambiate fra le due versioni: il testo non e' copiato.",
    f"titolo: {html.unescape(v2['title']['rendered'])}",
    f"collegamento: {v2['link']}",
    f"pubblicato (UTC): {v1['date_gmt']} (prima versione) / {v2['date_gmt']} (seconda)",
    f"modificato (UTC): {v1['modified_gmt']} (prima versione) / {v2['modified_gmt']} (seconda)",
    f"parole del testo: {len(t1.split())} (prima versione) / {len(t2.split())} (seconda)",
    f"parole tolte dalla prima versione: {tolte}",
    f"parole aggiunte nella seconda versione: {aggiunte}",
    f"seconda versione, occorrenze di 'Leonardo': {t2.count('Leonardo')}",
    f"seconda versione, occorrenze di 'G100' o 'Galileo100': {conta(t2, 'G100|Galileo100')}",
    f"seconda versione, occorrenze di 'login' (maiuscole comprese): {conta(t2, 'login')}",
    f"seconda versione, occorrenze di 'mid-January' (maiuscole comprese): {conta(t2, 'mid-January')}",
    f"seconda versione, occorrenze di 'data mover' (maiuscole comprese): {conta(t2, 'data mover')}",
]
with open(sys.argv[3], "w", encoding="utf-8") as f:
    f.write("\n".join(righe) + "\n")
print("\n".join(righe[3:]))
EOF
{ echo "# Righe dell'attesa della coda dopo le 19:17:41 del 18/12/2026 (fine del file attesa_20261218_sera/attesa_coda_vuota_righe_20261218_sera.txt)"
  echo "# fino al primo giro dell'attesa rilanciata alle 19:34:14 (stesso script, stesso file di uscita). Il file scrive solo i"
  echo "# cambiamenti: un giro uguale al precedente non lascia righe."
  awk '$1 == "2026-12-18" && $2 > "19:17:41" && $2 <= "19:34:15"' "$G/attesa_coda_vuota_20261214b.txt"; } \
  > "$R/attesa_coda_vuota_righe_20261218_g100.txt"
{ echo "# sha256 dello script dell'attesa (in uso dalle 17:57:23 del 17/12, rilanciato il 18/12 alle 11:29:45, 19:17:40, 19:33:58 e 19:34:14) e della copia nel repo"
  shasum -a 256 "$L/aspetta_coda_vuota_20261217.py" "$W/results/infra/scratch_plan_20261210/firma_20261217/strumenti/aspetta_coda_vuota_20261217.py" \
    | sed -e "s#$L/#~/wearusfm_local/scratch_plan_20261210/#" -e "s#$W/##"; } > "$R/sha256_attesa_20261218_g100.txt"
cp -p "$L/salva_prove_attesa_20261218_g100.sh" "$R/strumenti/"
if [ -f "$L/scrivi_rilettura_attesa_20261218_g100.py" ]; then cp -p "$L/scrivi_rilettura_attesa_20261218_g100.py" "$R/strumenti/"; fi
grep -c . "$R/attesa_coda_vuota_righe_20261218_g100.txt"
cat "$R/sha256_attesa_20261218_g100.txt"
U=$(cat /Users/simonebenatti/wearusfm_local/utente_leonardo.txt 2>/dev/null || true)
if [ -z "$U" ]; then echo "manca il file del nome utente: controllo incompleto"; exit 1; fi
# I modelli si costruiscono senza le stringhe letterali (chiocciola in ottale, una lettera fra parentesi quadre), cosi' il
# controllo degli strumenti non trova i modelli di questo stesso script.
AT=$(printf '\100')
DATI=$(grep -n -i -e 'CNHP[C]' -e "$AT" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' -e 'staff' -e '/Users/' "$R"/*.txt "$R"/*.json "$R"/*.md 2>/dev/null || true)
if [ -n "$DATI" ]; then printf '%s\n' "$DATI" | cut -c1-240; else echo "controllo dei dati: nessuna occorrenza"; fi
STRUMENTI=$(grep -n -i -e 'CNHP[C]' -e "$AT" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' "$R"/strumenti/* || true)
if [ -n "$STRUMENTI" ]; then printf '%s\n' "$STRUMENTI" | cut -c1-240; else echo "controllo degli strumenti: nessuna occorrenza"; fi
ls -l "$R" "$R/strumenti"
