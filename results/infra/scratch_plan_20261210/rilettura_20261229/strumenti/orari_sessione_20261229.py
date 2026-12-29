#!/usr/bin/env python3
"""Dal registro della sessione di Claude (file .jsonl sul Mac, non nel repo) ricava SOLO orari e conteggi che servono alla
correzione del 29/12/2026 sul certificato: i giorni con righe dal 27/12, e fra l'ultima riga del 27/12 e la prima lettura
dell'agente ssh del 29/12 quanti comandi Bash ci sono e quanti eseguono ssh, ssh-add, ssh-keygen, scp, rsync o sshl.sh.
Di quella prima lettura stampa anche l'ora scritta dal comando stesso (date) e la sola riga dell'intervallo di validita'.
Stampa anche l'ultima validita' letta il 27/12 (la sola riga dell'intervallo, dal risultato di un comando di quel giorno).
Non stampa il testo di nessun comando ne' di nessun messaggio. Orari in ora italiana (UTC+1).
Uso: python3 -I orari_sessione_20261229.py <registro .jsonl>
"""
import collections
import datetime
import json
import re
import sys


def cet(ts):
    return datetime.datetime.fromisoformat(ts.replace("Z", "+00:00")) + datetime.timedelta(hours=1)


per, primo, ultimo = collections.Counter(), {}, {}
comandi = eseguono = solo_testo = 0
prima_lettura = None
id_lettura = None
ora_stampata = validita = None
ultima_27 = None
messaggio = None
for riga in open(sys.argv[1], encoding="utf-8", errors="replace"):
    if '"timestamp":"2026-12-2' not in riga:
        continue
    try:
        o = json.loads(riga)
    except Exception:
        continue
    ts = o.get("timestamp", "")
    if ts < "2026-12-26T23:00:00":
        continue
    t = cet(ts)
    g = t.strftime("%Y-%m-%d")
    per[g] += 1
    primo[g] = min(primo.get(g, t), t)
    ultimo[g] = max(ultimo.get(g, t), t)
    msg = o.get("message", {})
    cont = msg.get("content") if isinstance(msg, dict) else None
    if isinstance(cont, str):
        if "<cross-session-message" in cont and g == "2026-12-29" and messaggio is None and t.strftime("%H:%M") >= "12:57":
            messaggio = t
        continue
    for c in cont or []:
        if not isinstance(c, dict):
            continue
        if c.get("type") == "text" and "<cross-session-message" in c.get("text", "") and g == "2026-12-29" and messaggio is None and t.strftime("%H:%M") >= "12:57":
            messaggio = t
        if c.get("type") == "tool_result" and g == "2026-12-27":
            ris27 = c.get("content")
            if isinstance(ris27, list):
                ris27 = "\n".join(x.get("text", "") for x in ris27 if isinstance(x, dict))
            for m27 in re.finditer(r"Valid: from (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}) to (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})", str(ris27)):
                ultima_27 = (t, m27.group(1), m27.group(2))
        if c.get("type") == "tool_result" and id_lettura is not None and c.get("tool_use_id") == id_lettura:
            ris = c.get("content")
            if isinstance(ris, list):
                ris = "\n".join(x.get("text", "") for x in ris if isinstance(x, dict))
            m1 = re.search(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) CET", str(ris), re.M)
            m2 = re.search(r"Valid: from (\S+) to (\S+)", str(ris))
            ora_stampata = m1.group(1) if m1 else None
            validita = (m2.group(1), m2.group(2)) if m2 else None
        if o.get("type") == "assistant" and c.get("type") == "tool_use" and c.get("name") == "Bash":
            cmd = c.get("input", {}).get("command", "")
            esegue = bool(re.search(r"(^|[;&|(]\s*|\$\()\s*(ssh|ssh-add|ssh-keygen|scp|rsync)\s", cmd, re.M)) or bool(re.search(r"\bbash\s+\S*sshl\.sh", cmd))
            if "2026-12-27 18:41:25" <= t.strftime("%Y-%m-%d %H:%M:%S") and prima_lettura is None:
                if "ssh-add -L" in cmd and "ssh-keygen -L" in cmd and re.search(r"(^|[;&|]\s*)ssh-add\s", cmd, re.M):
                    prima_lettura = t
                    id_lettura = c.get("id")
                    continue
                comandi += 1
                if esegue:
                    eseguono += 1
                elif re.search(r"\bssh\b", cmd):
                    solo_testo += 1
print("# orari_sessione_20261229.py: solo orari e conteggi dal registro della sessione di Claude (ora italiana)")
giorni = sorted(per)
g = datetime.date.fromisoformat(giorni[0])
fine = datetime.date.fromisoformat(giorni[-1])
while g <= fine:
    k = g.isoformat()
    if k not in per:
        print(f"{k}: nessuna riga")
    elif k == giorni[-1]:
        print(f"{k}: prima riga alle {primo[k]:%H:%M:%S} (sessione in corso: numero di righe e ultima ora cambiano a ogni esecuzione)")
    else:
        print(f"{k}: righe {per[k]}, dalle {primo[k]:%H:%M:%S} alle {ultimo[k]:%H:%M:%S}")
    g += datetime.timedelta(days=1)
print(f"ultima validita' del certificato letta il 27/12: risultato delle {ultima_27[0]:%H:%M:%S}, dal {ultima_27[1]} al {ultima_27[2]}" if ultima_27
      else "ultima validita' letta il 27/12: non trovata")
print(f"prima lettura dell'agente ssh dopo il 27/12 (comando con ssh-add -L e ssh-keygen -L): {prima_lettura:%Y-%m-%d %H:%M:%S}" if prima_lettura else "prima lettura dell'agente: non trovata")
print(f"ora stampata da quel comando (date): {ora_stampata}; validita' letta: dal {validita[0]} al {validita[1]}" if ora_stampata and validita
      else "ora stampata e validita' di quella lettura: non trovate")
print(f"comandi Bash fra le 18:41:25 del 27/12 e quella lettura: {comandi}; che eseguono ssh, ssh-add, ssh-keygen, scp, rsync o sshl.sh: {eseguono}; "
      f"che contengono la parola ssh solo dentro un testo: {solo_testo}")
print(f"primo messaggio da un'altra sessione dopo le 12:57 del 29/12: {messaggio:%H:%M:%S}" if messaggio else "messaggio da un'altra sessione: non trovato")
