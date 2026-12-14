#!/usr/bin/env python3
"""Prepara (NON esegue) il comando di invio del secondo tentativo di copia, STORAGE-RESTORE-COPY-20261210-a2.

Uso, dalla radice del worktree:  python3 prepara_invio_a2_20261214.py
- esegue lo stampatore firmato (`results/infra/scratch_plan_20261210/stampa_comandi.sh`) e prende la riga di `-a2`;
- controlla che sia uguale alla riga di `-a1` con il solo ID cambiato, e che la riga di `-a1` stampata oggi sia quella
  usata l'11/12 (file `comando_invio_a1_20261211.txt`, tolta l'opzione --ssh);
- controlla che nel ledger comune non ci sia gia' una riga per `-a2`;
- scrive `comando_invio_a2_20261214.txt` (accanto a questo file) con il comando da eseguire: quello stampato piu' la sola
  opzione --ssh del submitter (wrapper sshl.sh).
Esce con 1 se un controllo non torna. Nessun contatto con Leonardo.
"""
import subprocess
import sys
from pathlib import Path

QUI = Path(__file__).resolve().parent
STAMPATORE = "results/infra/scratch_plan_20261210/stampa_comandi.sh"
LEDGER = Path("/Users/simonebenatti/wearusfm_local/jobs/ledger.tsv")
A1, A2 = "STORAGE-RESTORE-COPY-20261210-a1", "STORAGE-RESTORE-COPY-20261210-a2"
SSH = f"--ssh 'bash {QUI}/sshl.sh' "
INIZIO = "python3 scripts/submit_job.py "

assert Path("docs/claude_GPT_shared").is_file(), "va eseguito dalla radice del worktree"
r = subprocess.run(["bash", STAMPATORE], capture_output=True, text=True)
if r.returncode != 0:
    print("lo stampatore firmato ha rifiutato:", r.stdout.strip(), r.stderr.strip())
    sys.exit(1)
righe = r.stdout.split("\n")
ok = True


def esito(cond, testo):
    global ok
    print(("ok      " if cond else "FALLITO ") + testo)
    ok = ok and bool(cond)


r1 = [x for x in righe if x.startswith(f"{INIZIO}--id {A1} ")]
r2 = [x for x in righe if x.startswith(f"{INIZIO}--id {A2} ")]
esito(len(r1) == 1 and len(r2) == 1, f"lo stampatore firmato stampa una riga per -a1 e una per -a2 ({len(r1)}, {len(r2)})")
if not ok:
    sys.exit(1)
esito(r2[0].replace(A2, A1) == r1[0] and r2[0].count(A2) == 1, "la riga di -a2 e' quella di -a1 con il solo ID cambiato")
usato = [x for x in (QUI / "comando_invio_a1_20261211.txt").read_text(encoding="utf-8").split("\n") if x.startswith(INIZIO)]
esito(len(usato) == 1 and usato[0].count(SSH) == 1 and usato[0].replace(SSH, "") == r1[0],
      "la riga di -a1 stampata oggi e' il comando usato l'11/12, tolta l'opzione --ssh")
for pezzo in ("--partition=lrd_all_serial --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=4G --time=01:00:00 --no-requeue",
              "--agente claude --campagna infra_storage_20261210 --gpu-ore 0 --script-stdin scripts/slurm/restore_scratch_to_work.sbatch -- ",
              "RESTORE_MODE=copy,EXPECTED_SCRIPT_SHA256=6bc66346b95256d4b6ee480a619f23b1d18fbb6989626ac2b0121bc4415d0ad3,"
              "EXPECTED_SHA=05934fb5c5cb8295c9cf8e0633d0dca160a99fd5'"):
    esito(r2[0].count(pezzo) == 1, f"nel comando di -a2: {pezzo[:70]}...")
esito(r2[0].endswith("EXPECTED_SHA=05934fb5c5cb8295c9cf8e0633d0dca160a99fd5'"), "il comando finisce con il pin del commit")
ledger = LEDGER.read_text(encoding="utf-8").split("\n")
gia = [x for x in ledger if f"\t{A2}\t" in x]
esito(not gia, f"nel ledger comune nessuna riga per -a2 ({len(gia)})")
campagna = [x for x in ledger if "\tinfra_storage_20261210\t" in x]
esito(len(campagna) == 2 and all(f"\t{A1}\t" in x for x in campagna), f"righe della campagna nel ledger: {len(campagna)} (attese le 2 di -a1)")
if not ok:
    print("PREPARAZIONE FALLITA: nessun comando scritto")
    sys.exit(1)
comando = r2[0].replace(INIZIO, INIZIO + SSH, 1)
esito(comando.count(SSH) == 1 and comando.replace(SSH, "") == r2[0], "comando finale = riga stampata piu' la sola opzione --ssh")
(QUI / "comando_invio_a2_20261214.txt").write_text(
    "# Comando che Claude esegue dal Mac, dalla radice del worktree, per il secondo tentativo di copia autorizzato da Simone il 14/12.\n"
    f"# E' il comando stampato da stampa_comandi.sh per {A2}, con una sola aggiunta: l'opzione --ssh del submitter,\n"
    "# che cambia il modo di raggiungere il nodo di login (il file sshl.sh nella stessa cartella di questo file) e non il comando sbatch.\n"
    + comando + "\n", encoding="utf-8")
print("PREPARAZIONE RIUSCITA" if ok else "PREPARAZIONE FALLITA")
print(comando)
sys.exit(0 if ok else 1)
