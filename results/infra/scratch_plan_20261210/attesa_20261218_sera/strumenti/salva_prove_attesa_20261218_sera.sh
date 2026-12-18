#!/bin/bash
# Copia nel repo le prove del 18/12/2026 sera: l'attesa della coda e' uscita con 7 alle 19:15:22 per l'aggiornamento CINECA
# sulla sospensione dei login (pubblicato alle 18:10:26 UTC) ed e' stata rilanciata alle 19:17:40 con le date degli avvisi
# aggiornate. Copia: elenco degli avvisi letto alle 19:15:48 senza le pagine del personale (nomi di persone), controllo
# dell'avviso nuovo (titolo, date, collegamento e conteggi; il testo non si copia), righe dell'attesa dopo le 11:29:46 fino al
# primo giro dell'attesa rilanciata, sha256 dello script dell'attesa e della copia nel repo, questo script e quello che stampa
# l'avviso. Nessun certificato, nessun job di altri utenti. Il nome utente su Leonardo, per il controllo finale, si legge da un
# file locale fuori dal repo (~/wearusfm_local/utente_leonardo.txt) e non compare qui.
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
V=$L/avvisi_20261218_sera
G=/Users/simonebenatti/wearusfm_local/logs
W=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet
R=$W/results/infra/scratch_plan_20261210/attesa_20261218_sera
mkdir -p "$R/strumenti"
python3 -I - "$V/cineca_ultimi_post_20261218_1916.json" "$R/avvisi_cineca_ultimi_20261218_1915.json" <<'EOF'
import json, sys
voci = json.load(open(sys.argv[1], encoding="utf-8"))
pulite = [v if "/staff/" not in v.get("link", "") else {"voce_omessa": "pagina del personale CINECA, non un avviso (nome di una persona)"}
          for v in voci]
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(pulite, f, ensure_ascii=False, indent=1)
    f.write("\n")
print("avvisi:", len(voci), "voci,", sum("voce_omessa" in v for v in pulite), "omesse")
EOF
python3 -I - "$V/update_login_20261218_1916.json" "$R/avviso_aggiornamento_controllo_20261218.txt" <<'EOF'
import html, json, re, sys
voci = json.load(open(sys.argv[1], encoding="utf-8"))
assert len(voci) == 1, len(voci)
v = voci[0]
t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", v["content"]["rendered"]))).strip()
def conta(modello):
    return len(re.findall(modello, t, re.I))
righe = [
    "# Controllo dell'avviso CINECA che ha fatto uscire l'attesa con 7 alle 19:15:22 del 18/12/2026 (letto alle 19:15:48",
    "# dall'elenco pubblico degli avvisi del sito CINECA HPC). Solo titolo, date, collegamento e conteggi: il testo non e' copiato.",
    f"titolo: {html.unescape(v['title']['rendered'])}",
    f"pubblicato (UTC): {v['date_gmt']}",
    f"modificato (UTC): {v['modified_gmt']}",
    f"collegamento: {v['link']}",
    f"parole del testo: {len(t.split())}",
    f"occorrenze di 'Leonardo': {t.count('Leonardo')}",
    f"occorrenze di 'login' (maiuscole comprese): {conta('login')}",
    f"occorrenze di 'suspen' (maiuscole comprese): {conta('suspen')}",
    f"occorrenze di 'reopen' (maiuscole comprese): {conta('reopen')}",
    f"occorrenze di 'restor' (maiuscole comprese): {conta('restor')}",
    f"occorrenze di 'weekend' (maiuscole comprese): {conta('weekend')}",
    f"occorrenze di 'patch' (maiuscole comprese): {conta('patch')}",
    f"date nel testo diverse da quella dell'avviso (giorno mese anno, o giorno/mese): "
    f"{[d for d in re.findall(r'[0-9]{1,2} [A-Z][a-z]+ [0-9]{4}|[0-9]{1,2}/[0-9]{1,2}', t) if d != '18 December 2026']}",
]
with open(sys.argv[2], "w", encoding="utf-8") as f:
    f.write("\n".join(righe) + "\n")
print("\n".join(righe[2:]))
EOF
{ echo "# Righe dell'attesa della coda dopo le 11:29:46 del 18/12/2026 (fine del file attesa_20261218/attesa_coda_vuota_righe_20261218.txt)"
  echo "# fino al primo giro dell'attesa rilanciata alle 19:17:40 con le date degli avvisi aggiornate (stesso script, stesso file"
  echo "# di uscita). Il file scrive solo i cambiamenti: un giro uguale al precedente non lascia righe."
  awk '$1 == "2026-12-18" && $2 > "11:29:46" && $2 <= "19:17:41"' "$G/attesa_coda_vuota_20261214b.txt"; } \
  > "$R/attesa_coda_vuota_righe_20261218_sera.txt"
{ echo "# sha256 dello script dell'attesa (in uso dalle 17:57:23 del 17/12, rilanciato alle 11:29:45 e alle 19:17:40 del 18/12) e della copia nel repo"
  shasum -a 256 "$L/aspetta_coda_vuota_20261217.py" "$W/results/infra/scratch_plan_20261210/firma_20261217/strumenti/aspetta_coda_vuota_20261217.py" \
    | sed -e "s#$L/#~/wearusfm_local/scratch_plan_20261210/#" -e "s#$W/##"; } > "$R/sha256_attesa_20261218_sera.txt"
cp -p "$L/salva_prove_attesa_20261218_sera.sh" "$L/leggi_avviso_20261218_sera.py" "$R/strumenti/"
if [ -f "$L/scrivi_rilettura_attesa_20261218_sera.py" ]; then cp -p "$L/scrivi_rilettura_attesa_20261218_sera.py" "$R/strumenti/"; fi
grep -c . "$R/attesa_coda_vuota_righe_20261218_sera.txt"
cat "$R/sha256_attesa_20261218_sera.txt"
U=$(cat /Users/simonebenatti/wearusfm_local/utente_leonardo.txt 2>/dev/null || true)
if [ -z "$U" ]; then echo "manca il file del nome utente: controllo incompleto"; exit 1; fi
# I modelli si costruiscono senza i caratteri letterali (chiocciola in ottale, una lettera fra parentesi quadre), cosi' il
# controllo degli strumenti non trova i modelli di questo stesso script.
AT=$(printf '\100')
DATI=$(grep -n -i -e 'CNHP[C]' -e "$AT" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' -e 'staff' -e '/Users/' "$R"/*.txt "$R"/*.json "$R"/*.md 2>/dev/null || true)
if [ -n "$DATI" ]; then printf '%s\n' "$DATI" | cut -c1-240; else echo "controllo dei dati: nessuna occorrenza"; fi
STRUMENTI=$(grep -n -i -e 'CNHP[C]' -e "$AT" -e "$U" -e 'SHA25[6]:[A-Za-z0-9]' "$R"/strumenti/* || true)
if [ -n "$STRUMENTI" ]; then printf '%s\n' "$STRUMENTI" | cut -c1-240; else echo "controllo degli strumenti: nessuna occorrenza"; fi
ls -l "$R" "$R/strumenti"
