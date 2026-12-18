#!/bin/bash
# Copia nel repo le prove del 18/12/2026 alle 19:49: l'attesa della coda e' uscita con 7 alle 19:49:15 per una seconda modifica
# dell'avviso CINECA su G100 (18:40:57 UTC) ed e' stata rilanciata alle 19:49:47. Copia: elenco degli avvisi letto alle 19:49:25
# senza le pagine del personale (nomi di persone); controllo della modifica (date, testo visibile uguale o no, collegamenti
# aggiunti o tolti; il testo non si copia); righe dell'attesa dopo le 19:34:15 fino al primo giro del rilancio; sha256 dello
# script dell'attesa e della copia nel repo; questo script e quello della rilettura. Nessun certificato, nessun job di altri
# utenti. Il nome utente su Leonardo, per il controllo finale, si legge da un file locale fuori dal repo.
set -eu
L=/Users/simonebenatti/wearusfm_local/scratch_plan_20261210
V3=$L/avvisi_20261218_sera3
V4=$L/avvisi_20261218_sera4
G=/Users/simonebenatti/wearusfm_local/logs
W=/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet
R=$W/results/infra/scratch_plan_20261210/attesa_20261218_g100_modifica
mkdir -p "$R/strumenti"
python3 -I - "$V4/cineca_ultimi_post.json" "$R/avvisi_cineca_ultimi_20261218_1949.json" <<'EOF'
import json, sys
voci = json.load(open(sys.argv[1], encoding="utf-8"))
pulite = [v if "/staff/" not in v.get("link", "") else {"voce_omessa": "pagina del personale CINECA, non un avviso (nome di una persona)"}
          for v in voci]
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(pulite, f, ensure_ascii=False, indent=1)
    f.write("\n")
print("avvisi:", len(voci), "voci,", sum("voce_omessa" in v for v in pulite), "omesse")
EOF
python3 -I - "$V3/g100_update.json" "$V4/g100_update.json" "$R/avviso_g100_modifica_controllo_20261218.txt" <<'EOF'
import html, json, re, sys
def leggi(p):
    voci = json.load(open(p, encoding="utf-8"))
    assert len(voci) == 1, len(voci)
    v = voci[0]
    h = v["content"]["rendered"]
    t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h))).strip()
    return v, h, t
(v1, h1, t1), (v2, h2, t2) = leggi(sys.argv[1]), leggi(sys.argv[2])
link1 = set(re.findall(r'href="([^"]+)"', h1))
link2 = set(re.findall(r'href="([^"]+)"', h2))
righe = [
    "# Controllo della seconda modifica dell'avviso CINECA su G100 (18/12/2026): versione letta alle 19:34:05 e versione letta",
    "# alle 19:49:25 dall'elenco pubblico degli avvisi del sito CINECA HPC. Solo date, conteggi e collegamenti: il testo non e' copiato.",
    f"titolo: {html.unescape(v2['title']['rendered'])} (uguale nelle due versioni: {v1['title']['rendered'] == v2['title']['rendered']})",
    f"collegamento: {v2['link']}",
    f"pubblicato (UTC): {v1['date_gmt']} / {v2['date_gmt']}",
    f"modificato (UTC): {v1['modified_gmt']} (versione delle 19:34:05) / {v2['modified_gmt']} (versione delle 19:49:25)",
    f"testo visibile uguale nelle due versioni: {t1 == t2} (parole {len(t1.split())} / {len(t2.split())})",
    f"lunghezza del contenuto HTML: {len(h1)} / {len(h2)} caratteri",
    f"collegamenti tolti: {sorted(link1 - link2)}",
    f"collegamenti aggiunti: {sorted(link2 - link1)}",
    f"HTML della seconda versione senza i collegamenti aggiunti uguale alla prima: "
    f"{re.sub(r'</?a[^>]*>', '', h2) == re.sub(r'</?a[^>]*>', '', h1)}",
]
with open(sys.argv[3], "w", encoding="utf-8") as f:
    f.write("\n".join(righe) + "\n")
print("\n".join(righe[2:]))
EOF
{ echo "# Righe dell'attesa della coda dopo le 19:34:15 del 18/12/2026 (fine del file attesa_20261218_g100/attesa_coda_vuota_righe_20261218_g100.txt)"
  echo "# fino al primo giro dell'attesa rilanciata alle 19:49:47 (stesso script, stesso file di uscita). Il file scrive solo i"
  echo "# cambiamenti: un giro uguale al precedente non lascia righe."
  awk '$1 == "2026-12-18" && $2 > "19:34:15" && $2 <= "19:49:48"' "$G/attesa_coda_vuota_20261214b.txt"; } \
  > "$R/attesa_coda_vuota_righe_20261218_g100_modifica.txt"
{ echo "# sha256 dello script dell'attesa (in uso dalle 17:57:23 del 17/12, rilanciato il 18/12 alle 11:29:45, 19:17:40, 19:33:58, 19:34:14 e 19:49:47) e della copia nel repo"
  shasum -a 256 "$L/aspetta_coda_vuota_20261217.py" "$W/results/infra/scratch_plan_20261210/firma_20261217/strumenti/aspetta_coda_vuota_20261217.py" \
    | sed -e "s#$L/#~/wearusfm_local/scratch_plan_20261210/#" -e "s#$W/##"; } > "$R/sha256_attesa_20261218_g100_modifica.txt"
cp -p "$L/salva_prove_attesa_20261218_g100b.sh" "$R/strumenti/"
if [ -f "$L/scrivi_rilettura_attesa_20261218_g100b.py" ]; then cp -p "$L/scrivi_rilettura_attesa_20261218_g100b.py" "$R/strumenti/"; fi
grep -c . "$R/attesa_coda_vuota_righe_20261218_g100_modifica.txt"
cat "$R/sha256_attesa_20261218_g100_modifica.txt"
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
