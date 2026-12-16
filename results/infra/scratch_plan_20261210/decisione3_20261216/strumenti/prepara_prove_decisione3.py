#!/usr/bin/env python3
"""Porta nella cartella delle prove del repo le letture del 16/12 per la decisione 3, filtrate.

Uso: prepara_prove_decisione3.py
Copia solo file locali. Dalla lettura della radice dello SCRATCH toglie i nomi dei file (possono non riguardare il progetto).
L'elenco dei nomi dei file di data/processed (lettura c) NON viene copiato: nel repo va solo il confronto a conteggi.
Alla fine cerca nelle prove parole che non devono finire in un commit e righe piu' lunghe di 132 caratteri nei file .md.
"""
import json
import pathlib
import re
import shutil
import sys

L = pathlib.Path("/Users/simonebenatti/wearusfm_local/scratch_plan_20261210")
R = pathlib.Path("/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-temponet/results/infra/scratch_plan_20261210/decisione3_20261216")
JOURNAL = pathlib.Path("/Users/simonebenatti/.claude/projects/-Users-simonebenatti-dev-wearusfm/d9aa6af4-72b7-4d2a-8229-4444e8ca2c8f/"
                       "subagents/workflows/wf_aa45a2f2-584/journal.jsonl")
JOURNAL_RILETTURA = pathlib.Path("/Users/simonebenatti/.claude/projects/-Users-simonebenatti-dev-wearusfm/"
                                 "d9aa6af4-72b7-4d2a-8229-4444e8ca2c8f/subagents/workflows/wf_296b7ec5-994/journal.jsonl")
VIETATE = re.compile(r"mona_|evalf_|evalb_|\bt1_|\bt2_|@[A-Za-z0-9.-]+\.[a-z]{2,}|ssh-ed25519|ssh-rsa|BEGIN [A-Z ]*KEY|cert-authority|"
                     r"[Ss]erial:|password|datamover_keyscan", re.I)


def copia(sorgente, nome):
    shutil.copyfile(L / sorgente, R / nome)
    print(f"copiato {sorgente} -> {nome}")


def main():
    (R / "strumenti").mkdir(parents=True, exist_ok=True)
    copia("letture_decisione3_20261216_1.txt", "letture_runs_20261216.txt")
    copia("letture_processed_atime_20261216.txt", "letture_processed_atime_20261216.txt")
    copia("confronto_esposti_manifest_20261216_finale.txt", "confronto_esposti_manifest_20261216.txt")
    copia("tabella_decisione3_20261216.txt", "tabella_decisione3_20261216.txt")
    copia("stati_finali_ottobre_20261216.txt", "stati_finali_ottobre_20261216.txt")
    copia("peso_split_manifest_20261216.txt", "peso_split_manifest_20261216.txt")
    copia("accessi_per_split_emg2pose_20261216.txt", "accessi_per_split_emg2pose_20261216.txt")
    # esiti della rilettura della scheda (tre lettori in sola lettura)
    riletture = []
    for riga in JOURNAL_RILETTURA.read_text(encoding="utf-8").split("\n"):
        try:
            r = json.loads(riga)
        except Exception:
            continue
        if r.get("type") != "result":
            continue
        v = r.get("result") or r.get("value") or r.get("output")
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except Exception:
                continue
        if isinstance(v, dict) and "rilievi" in v:
            riletture.append(v)
    (R / "rilettura_scheda_20261216.json").write_text(
        json.dumps({"nota": "Esiti di tre lettori in sola lettura (16/12/2026) sulla prima stesura della scheda e delle due voci di "
                            "registro, contro le fonti. I rilievi sono stati applicati nella stesura pubblicata (LEGGIMI.md, sezione "
                            "11); numeri di riga e frasi citate si riferiscono alla prima stesura.",
                    "esiti": riletture}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"scritto rilettura_scheda_20261216.json con {len(riletture)} lettori, "
          f"{sum(len(e['rilievi']) for e in riletture)} rilievi, "
          f"{sum(int(e.get('affermazioni_controllate') or 0) for e in riletture)} affermazioni controllate")
    b = L / "letture_decisione3_20261216_b.txt"
    if b.exists():
        copia(b.name, "letture_work_runs_20261216.txt")
    # lettura della radice dello SCRATCH: senza la colonna dei nomi
    righe = []
    for riga in (L / "letture_radice_scratch_20261216.txt").read_text(encoding="utf-8").split("\n"):
        f = riga.split("\t")
        if len(f) == 5 and re.match(r"^\d{4}-\d{2}-\d{2}$", f[0]):
            riga = "\t".join(f[:4]) + "\t(nome omesso)"
        righe.append(riga)
    (R / "letture_pulizia_20261216.txt").write_text("\n".join(righe), encoding="utf-8")
    print("scritto letture_pulizia_20261216.txt senza i nomi dei file")
    # esiti dei tre lettori
    esiti = []
    for riga in JOURNAL.read_text(encoding="utf-8").split("\n"):
        try:
            r = json.loads(riga)
        except Exception:
            continue
        if r.get("type") != "result":
            continue
        v = r.get("result") or r.get("value") or r.get("output")
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except Exception:
                continue
        if isinstance(v, dict) and "cartelle" in v:
            esiti.append(v)
    (R / "classi_cartelle_lettori_20261216.json").write_text(
        json.dumps({"nota": "Esiti di tre lettori in sola lettura (16/12/2026) sui documenti del repo: che cosa dicono di ogni cartella "
                            "di runs/. Sono letture di agenti, non decisioni; per sei cartelle di collaudo la prova e' stata trovata "
                            "dopo, cercando i nomi brevi in docs/decisioni.md (vedi LEGGIMI.md, sezione 4).",
                    "esiti": esiti}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"scritto classi_cartelle_lettori_20261216.json con {len(esiti)} gruppi, {sum(len(e['cartelle']) for e in esiti)} cartelle")
    for s in ("letture_decisione3_20261216.sh", "letture_decisione3_20261216_b.sh", "letture_decisione3_20261216_c.sh",
              "letture_decisione3_20261216_d.sh", "letture_decisione3_20261216_e.sh", "letture_processed_atime_20261216.sh",
              "letture_radice_scratch_20261216.sh", "tabella_decisione3.py", "stati_finali_ottobre.py", "peso_split_manifest.py",
              "accessi_per_split.py", "confronta_esposti_manifest.py", "dossier_runs_20261216.py", "leggi_rilettura.py",
              "prepara_prove_decisione3.py"):
        shutil.copyfile(L / s, R / "strumenti" / s)
    print("copiati gli strumenti")
    # controlli
    problemi = 0
    for p in sorted(R.rglob("*")):
        if not p.is_file():
            continue
        testo = p.read_text(encoding="utf-8", errors="replace")
        for i, riga in enumerate(testo.split("\n"), 1):
            if p.name != "prepara_prove_decisione3.py" and VIETATE.search(riga):
                problemi += 1
                print(f"VIETATA {p.relative_to(R)}:{i}: {riga[:160]}")
            if p.suffix == ".md" and len(riga) > 132 and not riga.startswith("|"):
                problemi += 1
                print(f"LUNGA {p.relative_to(R)}:{i}: {len(riga)} caratteri")
        print(f"   {p.relative_to(R)}: {len(testo.encode('utf-8'))} byte")
    print("problemi:", problemi)
    return 1 if problemi else 0


if __name__ == "__main__":
    sys.exit(main())
