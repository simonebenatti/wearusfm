#!/usr/bin/env python3
"""Estrae dal registro della sessione di Claude (file .jsonl, dato come argomento) i messaggi fra sessioni del 27/12/2026 dopo le
16:00 CET: quelli inviati da Claude all'operatore della linea 3 e alla chat che rivede il recupero C0, interi, in due file per
il repo, e quelli ricevuti da altre sessioni, interi, in un file che resta sul Mac. Ora CET di invio o di arrivo.
Uso: python3 -I estrai_messaggi_c12.py <registro .jsonl> <cartella di uscita>
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

J, D = sys.argv[1], Path(sys.argv[2])
CET = timezone(timedelta(hours=1))
DA = "2026-12-27T15:00"
LINEA3 = "local_a3a79795"
REVISORE = "95515.sock"


def ora(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(CET).strftime("%H:%M:%S")


def testi(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from testi(v)
    elif isinstance(x, list):
        for v in x:
            yield from testi(v)


ricevuti, visti = [], set()
inviati = {"linea3": [], "revisore": []}
for riga in open(J, encoding="utf-8"):
    try:
        o = json.loads(riga)
    except json.JSONDecodeError:
        continue
    ts = o.get("timestamp") or ""
    if ts < DA:
        continue
    if o.get("type") == "assistant":
        for x in o.get("message", {}).get("content", []):
            if isinstance(x, dict) and x.get("type") == "tool_use" and x.get("name") == "SendMessage":
                to = x["input"].get("to", "")
                k = "linea3" if to.startswith(LINEA3) else ("revisore" if to.endswith(REVISORE) else None)
                if k:
                    inviati[k].append((ora(ts), x["input"]["message"]))
    elif o.get("type") in ("user", "attachment"):
        for p in testi(o.get("message") if o.get("type") == "user" else o.get("attachment")):
            k = p.find('<cross-session-message from="')
            if k < 0:
                continue
            n = p.find('from-name="', k)
            if n < 0:
                continue
            nome = p[n + 11:p.find('"', n + 11)]
            if "\n" in nome or not nome:
                continue
            i = p.find(">", n)
            j = p.find("</cross-session-message>", i)
            corpo = p[i + 1:j].strip()
            if corpo[:120] in visti:
                continue
            visti.add(corpo[:120])
            ricevuti.append((ora(ts), nome, corpo))

with open(D / "ricevuti_da_sessioni_20261227.txt", "w", encoding="utf-8") as f:
    print("# Messaggi ricevuti da Claude (chat «2- new TCN head») da altre sessioni il 27/12/2026, interi, dal registro della sessione;"
          " ora CET di arrivo.", file=f)
    print("# Solo sul Mac: non si copia nel repo.", file=f)
    for t, nome, corpo in ricevuti:
        print(f"## arrivato alle {t} dalla chat «{nome}»", file=f)
        print(corpo, file=f)
INTEST = {
    "linea3": ("messaggi_alla_linea3_20261227.txt", "all'operatore della linea 3 (chat «0- leggi le tabelline»)",
               "Rispondono ai messaggi della linea 3 delle 17:06:29 e dopo; il quarto corregge il terzo e il primo, il quinto completa il quarto."),
    "revisore": ("messaggi_al_revisore_c0_20261227.txt", "alla chat «3- log quadro e conrtrastive», revisore del recupero C0 di GPT",
                 "Rispondono al messaggio delle 17:18:42, che chiedeva tre fatti sullo storage."),
}
for k, (nomef, a, nota) in INTEST.items():
    with open(D / nomef, "w", encoding="utf-8") as f:
        print(f"# Messaggi di Claude (chat «2- new TCN head») {a}, 27/12/2026, dal registro", file=f)
        print(f"# della sessione di Claude: ora di invio (CET) e testo, interi. {nota}", file=f)
        for t, m in inviati[k]:
            print(f"## inviato alle {t}", file=f)
            print(m, file=f)
print("ricevuti:", [(t, n) for t, n, _ in ricevuti])
print("inviati:", {k: [t for t, _ in v] for k, v in inviati.items()})
