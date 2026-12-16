#!/usr/bin/env python3
"""Dossier per la decisione 3: per ogni cartella di `runs/`, le righe dei documenti del repo che la nominano.

Uso: dossier_runs_20261216.py <cartella di uscita>
Legge solo file locali del worktree (nessun comando git, nessuna rete) e scrive un file di testo per cartella di `runs/`,
con numero di riga e una riga di contesto prima e dopo, al massimo 60 passaggi per documento.
"""
import pathlib
import re
import sys

REPO = pathlib.Path("/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet")
DOCUMENTI = [
    "docs/decisioni.md",
    "docs/claude_GPT_shared",
    "results/infra/scratch_plan_20261210/elenco_scratch.md",
]
RAPPORTI = sorted((REPO / "results/infra/scratch_plan_20261210/rapporti_agenti").glob("*.md"))
NOMI = ["scaling_300m_20261104", "w1cal", "scaling_49046_20261118", "w1gd_1410", "pilot_obiettivi", "w1arm",
        "tokenizer_20261103", "pilot_posa", "pilot_obiettivi_collaudo", "w1arm_collaudo", "w1cat_1510",
        "consolidation_20261104", "step1_ab_0810", "logsquare_20261105", "pilot_posa_collaudo", "w1pf_1510",
        "sanity_0410", "rvq_diag_channel_0410", "step1_smoke_0710", "w1_psd_0710", "w1_collaudo_0710", "infra1_ddp_1210"]
# nomi che sono prefisso di altri: si cercano come parola intera seguita da un carattere che non allunga il nome
MASSIMO = 60


def schema(nome):
    return re.compile(r"(?<![A-Za-z0-9_])" + re.escape(nome) + r"(?![A-Za-z0-9_])")


def main():
    uscita = pathlib.Path(sys.argv[1])
    uscita.mkdir(parents=True, exist_ok=True)
    testi = {}
    for d in DOCUMENTI:
        testi[d] = (REPO / d).read_text(encoding="utf-8", errors="replace").split("\n")
    for r in RAPPORTI:
        testi[str(r.relative_to(REPO))] = r.read_text(encoding="utf-8", errors="replace").split("\n")
    for nome in NOMI:
        s = schema(nome)
        pezzi = [f"# Passaggi che nominano `{nome}` (percorsi relativi a {REPO})\n"]
        totale = 0
        for doc, righe in testi.items():
            trovati = [i for i, riga in enumerate(righe) if s.search(riga)]
            if not trovati:
                continue
            pezzi.append(f"\n## {doc}: {len(trovati)} righe" + (f" (mostrate le prime {MASSIMO})" if len(trovati) > MASSIMO else ""))
            for i in trovati[:MASSIMO]:
                totale += 1
                for j in (i - 1, i, i + 1):
                    if 0 <= j < len(righe):
                        pezzi.append(f"{j + 1}{':' if j == i else '-'} {righe[j][:600]}")
                pezzi.append("--")
        (uscita / f"{nome}.txt").write_text("\n".join(pezzi) + "\n", encoding="utf-8")
        print(f"{nome}: {totale} passaggi")


if __name__ == "__main__":
    main()
