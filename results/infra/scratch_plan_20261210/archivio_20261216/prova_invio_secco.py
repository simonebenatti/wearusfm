#!/usr/bin/env python3
"""Prova a secco degli invii della decisione 3 (A e B). Non contatta Leonardo e non tocca il registro comune dei job.

Che cosa fa:
1. chiama `stampa_comandi.sh` e prende i sei comandi di invio che stampa (A e B, tentativi 1-3), cosi' come sono;
2. li esegue due volte, una con bash e una con zsh (e' quello che succede incollandoli), cambiando solo una cosa: dopo
   `python3 scripts/submit_job.py` aggiunge `--registro <cartella temporanea>` e `--ssh <ssh finto>`. Il submitter e' quello
   vero. L'ssh finto non contatta nessuno: registra il comando remoto e lo script ricevuto su stdin e risponde come
   `sbatch --parsable` con un numero finto;
3. spezza ogni comando remoto come farebbe la shell del nodo di login e divide `--export` sulle virgole come fa sbatch;
   controlla ID logico, nome del job e commento, partizione e risorse, variabili, sha256 dello script ricevuto e commit;
4. controlla che il registro comune (`~/wearusfm_local/jobs`) non abbia righe o cartelle nuove di questa campagna.

Uso, dalla radice del repo, con i due script committati:
  python3 results/infra/scratch_plan_20261210/archivio_20261216/prova_invio_secco.py <cartella nuova, percorso assoluto, fuori dal repo>
"""
import hashlib
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

STAMPATORE = "results/infra/scratch_plan_20261210/archivio_20261216/stampa_comandi.sh"
COMUNE = Path.home() / "wearusfm_local" / "jobs"
ATTESI = {
    "A": {"script": "scripts/slurm/archive_scratch_to_work.sbatch", "modo": "ARCHIVE_MODE=copy", "tempo": "--time=03:00:00",
          "id": "STORAGE-ARCHIVE-20261216-a"},
    "B": {"script": "scripts/slurm/archive_stale_arrays_to_fast.sbatch", "modo": "FAST_MODE=copy", "tempo": "--time=02:00:00",
          "id": "STORAGE-ARCHIVE-FAST-20261216-a"},
}
RISORSE = ["--partition=lrd_all_serial", "--nodes=1", "--ntasks=1", "--cpus-per-task=2", "--mem=4G", "--no-requeue"]
SSH_FINTO = """#!/bin/bash
# ssh finto: registra il comando remoto (ultimo argomento) e lo stdin, risponde come sbatch --parsable
d="$(dirname "$0")/chiamate"
mkdir -p "$d"
n=$(ls "$d" | grep -c '\\.comando$' || true)
n=$((n + 1))
printf '%s' "${@: -1}" > "$d/$n.comando"
cat > "$d/$n.stdin"
echo "99990$n"
"""

ok = 0
falliti = []


def check(nome, cond):
    global ok
    if cond:
        ok += 1
        print(f"  ok       {nome}")
    else:
        falliti.append(nome)
        print(f"  FALLITO  {nome}")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fotografia_comune():
    nomi = sorted(os.listdir(COMUNE)) if COMUNE.is_dir() else []
    led = COMUNE / "ledger.tsv"
    return nomi, (sha(led) if led.exists() else None)


def main():
    if len(sys.argv) != 2 or not os.path.isabs(sys.argv[1]):
        print(__doc__)
        return 2
    wd = Path(sys.argv[1])
    if wd.exists():
        print(f"{wd} esiste gia': serve una cartella nuova")
        return 2
    wd.mkdir(parents=True)
    prima = fotografia_comune()
    out = subprocess.run(["bash", STAMPATORE], capture_output=True, text=True)
    print(f"stampatore: uscita {out.returncode}")
    check("stampatore: uscita 0", out.returncode == 0)
    righe = [r for r in out.stdout.splitlines() if r.startswith("python3 scripts/submit_job.py ")]
    check("stampatore: sei comandi di invio", len(righe) == 6)
    intest = {m.group(1): (m.group(2), m.group(3)) for m in re.finditer(r"^# ([AB]): \S+ sha256 ([0-9a-f]{64}) commit ([0-9a-f]{40})$",
                                                                        out.stdout, re.M)}
    check("stampatore: sha256 e commit di A e B nell'intestazione", set(intest) == {"A", "B"})
    for k, a in ATTESI.items():
        check(f"{k}: sha256 stampato = sha256 del file", intest.get(k, ("", ""))[0] == sha(a["script"]))
    for shell in ("bash", "zsh"):
        print(f"- invii con {shell}")
        base = wd / shell
        (base / "registro").mkdir(parents=True)
        finto = base / "ssh_finto.sh"
        finto.write_text(SSH_FINTO)
        finto.chmod(0o755)
        for i, r in enumerate(righe, 1):
            cmd = r.replace("python3 scripts/submit_job.py ",
                            f"python3 scripts/submit_job.py --registro {shlex.quote(str(base / 'registro'))} "
                            f"--ssh {shlex.quote(str(finto))} ", 1)
            p = subprocess.run([shell, "-c", cmd], capture_output=True, text=True)
            check(f"{shell} comando {i}: submit uscita 0 e 'sottomesso'", p.returncode == 0 and "sottomesso" in p.stdout)
            if p.returncode != 0:
                print("           | " + (p.stdout + p.stderr).strip().replace("\n", "\n           | ")[:800])
        chiamate = sorted((base / "chiamate").glob("*.comando"), key=lambda q: int(q.stem))
        check(f"{shell}: sei chiamate all'ssh finto", len(chiamate) == 6)
        for c in chiamate:
            n = int(c.stem)
            k = "A" if n <= 3 else "B"
            a = ATTESI[k]
            t = a["id"] + str(n if n <= 3 else n - 3)
            parti = shlex.split(c.read_text())
            check(f"{shell} {t}: sbatch --parsable con nome e commento = ID logico",
                  parti[:4] == ["sbatch", "--parsable", f"--job-name={t}", f"--comment=wearusfm:{t}"])
            check(f"{shell} {t}: partizione, nodi, task, CPU, memoria, nessun requeue", all(x in parti for x in RISORSE))
            check(f"{shell} {t}: limite di tempo {a['tempo']}", a["tempo"] in parti)
            check(f"{shell} {t}: nessuna dipendenza", not any(x.startswith("--dependency") for x in parti))
            exp = [x for x in parti if x.startswith("--export=")]
            check(f"{shell} {t}: un solo --export", len(exp) == 1)
            v = exp[0][len("--export="):].split(",") if exp else []
            atteso = ["ALL", a["modo"], f"EXPECTED_SCRIPT_SHA256={intest.get(k, ('', ''))[0]}", f"EXPECTED_SHA={intest.get(k, ('', ''))[1]}"]
            check(f"{shell} {t}: --export = {','.join(x.split('=')[0] for x in atteso)} con i valori stampati", v == atteso)
            stdin = (base / "chiamate" / f"{n}.stdin").read_bytes()
            check(f"{shell} {t}: script ricevuto su stdin = file del repo (sha256)", hashlib.sha256(stdin).hexdigest() == sha(a["script"]))
        led = base / "registro" / "ledger.tsv"
        check(f"{shell}: ledger della prova con sei righe 'sottomesso'",
              led.exists() and sum(1 for x in led.read_text().splitlines() if "\tsottomesso" in x or "sottomesso" in x.split("\t")) >= 6)
    dopo = fotografia_comune()
    check("registro comune invariato (cartelle e ledger)", prima == dopo)
    check("registro comune senza cartelle STORAGE-ARCHIVE-*", not any(x.startswith("STORAGE-ARCHIVE-") for x in dopo[0]))
    print(f"PROVA A SECCO DEGLI INVII: {ok} controlli riusciti, {len(falliti)} falliti")
    return 0 if not falliti else 1


if __name__ == "__main__":
    sys.exit(main())
