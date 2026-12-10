#!/usr/bin/env python3
"""Controlla, senza Leonardo, che i manifest sha256 del 06/11 abbiano il formato e l'ordine che lo script di ritorno si aspetta.

Il job 63695632 del 06/11 ha stampato nel suo esito il contenuto dei manifest che ha scritto in
`$WORK/wearusfm_runs/results/storage_move_20261106/`. Quell'esito e' nel repo, sul ramo
`origin/worktree-claude-training-engine`: `results/infra/storage_move_20261106/outcome_october_20261106.log`.
Lo script `scripts/slurm/restore_scratch_to_work.sbatch` confronta byte per byte (`cmp`) lo sha256 della sorgente,
calcolato con `find . -type f -print0 | sort -z | xargs -0 sha256sum` in `LC_ALL=C`, con il file
`<tag>.source.sha256` di quella cartella. Qui si controlla, per le quattro cartelle di `passo6`:
  1. che ogni riga abbia la forma «64 cifre esadecimali, due spazi, percorso che comincia con ./»;
  2. che le righe siano nell'ordine dei byte dei percorsi (quello di `sort -z` in `LC_ALL=C`);
  3. che righe e byte dichiarati nell'intestazione del blocco coincidano con il contenuto;
  4. che il numero di file sia quello fissato nello script (ALL_SPECS) e che la somma dei byte del blocco
     `.source.sizes` sia quella fissata nello script.
Limite: prova il formato com'era stampato il 06/11, non che i file su $WORK esistano ancora o siano uguali (lo dice il
dry-run alla riapertura).

Uso, dalla radice del repo:
  git show origin/worktree-claude-training-engine:results/infra/storage_move_20261106/outcome_october_20261106.log \
    | python3 results/infra/scratch_plan_20261210/controlla_manifest_0611.py scripts/slurm/restore_scratch_to_work.sbatch
"""
import re
import sys

ATTESE = {}
for riga in open(sys.argv[1], encoding="utf-8"):
    m = re.match(r'\s*"wearusfm_runs/results/passo6/([^|"]+)\|(\d+)\|(\d+)"', riga)
    if m:
        ATTESE[m.group(1)] = (int(m.group(2)), int(m.group(3)))

blocchi, nome, dentro = {}, None, False
for riga in sys.stdin.read().split("\n"):
    if riga.startswith("@@"):
        dentro = riga.strip() == "@@MANIFESTS"
        nome = None
        continue
    if not dentro:
        continue
    m = re.match(r"## (\S+) \((\d+) bytes, (\d+) lines\)$", riga)
    if m:
        nome = m.group(1)
        blocchi[nome] = {"byte": int(m.group(2)), "righe": int(m.group(3)), "testo": []}
    elif nome is not None:
        blocchi[nome]["testo"].append(riga)

falliti = 0


def esito(ok: bool, testo: str) -> None:
    global falliti
    falliti += not ok
    print(f"{'ok      ' if ok else 'FALLITO '} {testo}")


print(f"cartelle di passo6 fissate nello script: {len(ATTESE)}")
for voce, (n_att, b_att) in sorted(ATTESE.items()):
    tag = f"wearusfm_runs_results_passo6_{voce}"
    sha = blocchi.get(f"{tag}.source.sha256")
    siz = blocchi.get(f"{tag}.source.sizes")
    esito(sha is not None and siz is not None, f"{voce}: blocchi .source.sha256 e .source.sizes presenti nell'esito del 06/11")
    if sha is None or siz is None:
        continue
    righe = sha["testo"][: sha["righe"]]
    esito(len(righe) == sha["righe"] and all(righe), f"{voce}: {sha['righe']} righe dichiarate, {len([r for r in righe if r])} lette")
    esito(sum(len(r.encode('utf-8')) + 1 for r in righe) == sha["byte"], f"{voce}: i byte delle righe ({sum(len(r.encode('utf-8')) + 1 for r in righe)}) sono quelli dichiarati ({sha['byte']})")
    esito(all(re.fullmatch(r"[0-9a-f]{64}  \./.+", r) for r in righe), f"{voce}: ogni riga e' «sha256, due spazi, ./percorso»")
    percorsi = [r[66:].encode("utf-8") for r in righe]
    esito(percorsi == sorted(percorsi), f"{voce}: righe nell'ordine dei byte dei percorsi (sort -z in LC_ALL=C)")
    esito(len(set(percorsi)) == len(percorsi), f"{voce}: nessun percorso ripetuto")
    esito(len(righe) == n_att, f"{voce}: {len(righe)} file, attesi {n_att} (ALL_SPECS)")
    dim = siz["testo"][: siz["righe"]]
    esito(all(re.fullmatch(r"\d+ \./.+", r) for r in dim), f"{voce}: ogni riga di .source.sizes e' «byte ./percorso»")
    somma = sum(int(r.split(" ", 1)[0]) for r in dim if re.match(r"\d+ ", r))
    esito(somma == b_att, f"{voce}: somma dei byte {somma}, attesa {b_att} (ALL_SPECS)")
    esito([r.split(" ", 1)[1].encode("utf-8") for r in dim if " " in r] == percorsi, f"{voce}: .source.sizes elenca gli stessi percorsi nello stesso ordine")
print(f"controlli falliti: {falliti}")
sys.exit(1 if falliti or len(ATTESE) != 4 else 0)
