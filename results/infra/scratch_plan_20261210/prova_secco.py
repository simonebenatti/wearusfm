#!/usr/bin/env python3
"""Prova a secco dell'invio del ritorno da $SCRATCH a $WORK. Non contatta Leonardo e non tocca il ledger comune.

Che cosa fa:
1. chiama `stampa_comandi.sh` e prende i comandi di invio che stampa, cosi' come sono;
2. li esegue in una shell (una volta con bash, una con zsh: e' quello che succede incollandoli) cambiando solo una cosa:
   dopo `python3 scripts/submit_job.py` aggiunge `--registro <cartella temporanea>` e `--ssh <ssh finto>`. Il submitter e'
   quello vero. L'ssh finto non contatta nessuno: registra il comando remoto e lo script ricevuto su stdin e risponde
   come `sbatch --parsable` con un numero finto;
3. spezza ogni comando remoto come farebbe la shell del nodo di login, divide `--export` sulle virgole come fa sbatch e
   controlla ID, risorse, variabili, sha256 dello script e commit;
4. controlla che lo stampatore rifiuti gli elenchi di prefissi dei job estranei non ammessi (virgola, prefisso vuoto,
   prefisso troppo corto, caratteri da espressione regolare, spazio);
5. comandi 0 e 0b (quelli che non passano dal submitter): ne controlla la sintassi con bash e con zsh ed esegue QUI il
   comando che andrebbe al nodo di login. Lo 0 (dry-run con lo script su stdin) gira tale e quale: su questa macchina le
   aree di Leonardo non esistono, quindi rifiuta le nove voci. Lo 0b (autotest) gira con due sole sostituzioni: il file
   temporaneo e la cartella dell'autotest vanno nella cartella della prova invece che in /tmp;
6. modo `copy` SENZA cartella di prova, sempre su questa macchina dove le aree di Leonardo non esistono: prova il tratto
   che l'autotest non puo' provare (identita' del file, autotest eseguito dal job prima dei dati veri, codice 4 se
   l'autotest fallisce, rifiuto dello script letto da stdin). Se /leonardo_work o /leonardo_scratch esistono, questa
   parte NON gira;
7. catena intera: con le variabili dei comandi stampati esegue lo script RICEVUTO dal finto sbatch su un albero finto
   (copia, scambio del gruppo 1, scambio del gruppo 2, lettura finale) e controlla che cosa e' diventato cartella vera,
   con una coda finta che contiene una fase della linea 3 in attesa e job dichiarati estranei; in fondo, la lettura della
   quota nel formato vero di `lfs quota -q -p` (uscita del 06/11);
8. controlla che nel ledger comune non compaiano righe o voci nuove di questa campagna.

Uso, dalla radice del repo, con lo script committato e ATTESO_PIANO fissato in stampa_comandi.sh:
  python3 results/infra/scratch_plan_20261210/prova_secco.py <cartella nuova, percorso assoluto, fuori dal repo>
"""
import hashlib
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

SCRIPT = "scripts/slurm/restore_scratch_to_work.sbatch"
STAMPATORE = "results/infra/scratch_plan_20261210/stampa_comandi.sh"
PREFISSO = "python3 scripts/submit_job.py "
PREFISSO_SSH = "ssh -o BatchMode=yes leonardo "
PREFISSI_G1 = "CONTRAST-LONG-"
PREFISSI_G2 = "finto_:prova12_"
RISORSE = ["--partition=lrd_all_serial", "--nodes=1", "--ntasks=1", "--cpus-per-task=2", "--mem=4G", "--time=01:00:00", "--no-requeue"]
ID_ATTESI = (["STORAGE-RESTORE-COPY-20261210-a1", "STORAGE-RESTORE-COPY-20261210-a2"]
             + [f"STORAGE-RESTORE-SWAP-20261210-g1-a{n}" for n in (1, 2, 3)]
             + [f"STORAGE-RESTORE-SWAP-20261210-g2-a{n}" for n in (1, 2, 3)])
AUTOTEST_OK = re.compile(r"^AUTOTEST: (\d+) controlli riusciti, 0 falliti$", re.M)
SSH_FINTO = """#!/bin/sh
# ssh FINTO: non contatta nessuno. Registra quanti argomenti riceve, il comando remoto (argomento 1) e lo script ricevuto
# su stdin, poi risponde come `sbatch --parsable` con un numero finto.
d="$(dirname "$0")"
n=$(ls "$d" | grep -c '^comando_remoto_')
printf '%s\\n' "$#" > "$d/argomenti_$n.txt"
printf '%s\\n' "$1" > "$d/comando_remoto_$n.txt"
cat > "$d/script_ricevuto_$n.sbatch"
echo $((99999900 + n))
"""

riusciti = falliti = 0


def controllo(descrizione: str, esito: bool, dettaglio: str = "") -> bool:
    global riusciti, falliti
    if esito:
        riusciti += 1
        print(f"  ok       {descrizione}")
    else:
        falliti += 1
        print(f"  FALLITO  {descrizione}" + (f"\n      | {dettaglio}" if dettaglio else ""))
    return esito


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ambiente_pulito() -> dict:
    return {k: v for k, v in os.environ.items() if not k.startswith(("RESTORE_", "REGEX_ESTRANEI", "PREFISSI_ESTRANEI", "EXPECTED_", "SLURM_"))}


def variabili_export(token: str) -> dict:
    """Divide il valore di --export come fa sbatch: sulle virgole; il primo pezzo e' ALL, gli altri NOME=valore."""
    pezzi = token[len("--export="):].split(",")
    if pezzi[0] != "ALL":
        raise ValueError("--export non comincia con ALL")
    out = {}
    for p in pezzi[1:]:
        nome, uguale, valore = p.partition("=")
        if not uguale or not re.fullmatch(r"[A-Z_][A-Z0-9_]*", nome) or nome in out:
            raise ValueError(f"pezzo di --export non valido o ripetuto: {p}")
        out[nome] = valore
    return out


def scenario(repo: Path, radice: Path, nome: str, shell: str, ambiente: dict, sha: str, commit: str, voci: list):
    """Stampa i comandi, li esegue con il submitter vero e l'ssh finto, controlla i comandi remoti. Restituisce l'uscita
    dello stampatore e, per ogni comando, (ID, variabili di --export, percorso dello script ricevuto)."""
    print(f"- scenario «{nome}»: comandi eseguiti con {shell}; prefissi dei job estranei: "
          f"{ambiente.get('PREFISSI_ESTRANEI_G1', 'nessuno')} (gruppo 1), {ambiente.get('PREFISSI_ESTRANEI_G2', 'nessuno')} (gruppo 2)")
    d = radice / nome
    d.mkdir()
    ssh = d / "ssh_finto.sh"
    ssh.write_text(SSH_FINTO)
    ssh.chmod(0o755)
    pulito = ambiente_pulito()
    r = subprocess.run(["bash", STAMPATORE], cwd=repo, env={**pulito, **ambiente}, capture_output=True, text=True)
    if not controllo(f"{nome}: lo stampatore finisce con 0", r.returncode == 0, (r.stdout + r.stderr).strip()[-300:]):
        return "", []
    controllo(f"{nome}: lo stampatore dichiara sha256 e commit dello script",
              f"# sha256: {sha}" in r.stdout and f"# commit: {commit}" in r.stdout)
    righe = [x for x in r.stdout.splitlines() if x.startswith(PREFISSO)]
    if not controllo(f"{nome}: otto comandi di invio stampati", len(righe) == 8, f"trovati {len(righe)}"):
        return r.stdout, []
    g1 = "finetune15_20261105:step2c_1410:step1_downstream_0910:step1_random_20261014_r3:step2a_20261014"
    g2 = ("contrastive_targets_20261118:contrastive_common_diagnostics_20261118:contrastive_preflight_20261118_bf16:"
          "contrastive_preflight_20261118_mmap")
    controllo(f"{nome}: i due gruppi coprono le nove voci dell'elenco chiuso dello script, senza ripetizioni",
              sorted((g1 + ":" + g2).split(":")) == sorted(v.rsplit("/", 1)[1] for v in voci))
    esiti = []
    for i, riga in enumerate(righe):
        print(f"    comando stampato: {riga}")
        cmd = (f"python3 scripts/submit_job.py --registro {shlex.quote(str(d / 'registro'))} --ssh {shlex.quote(str(ssh))} "
               + riga[len(PREFISSO):])
        p = subprocess.run([shell, "-c", cmd], cwd=repo, env=pulito, capture_output=True, text=True)
        ident = ID_ATTESI[i]
        if not controllo(f"{nome} #{i}: il submitter accetta il comando ({ident}: sottomesso, job {99999900 + i})",
                         p.returncode == 0 and p.stdout.strip() == f"{ident}: sottomesso, job {99999900 + i}",
                         (p.stdout + p.stderr).strip()[-300:]):
            continue
        controllo(f"{nome} #{i}: l'ssh riceve un solo argomento (il comando remoto)", (d / f"argomenti_{i}.txt").read_text().strip() == "1")
        remoto = (d / f"comando_remoto_{i}.txt").read_text().rstrip("\n")
        print(f"    comando remoto:   {remoto}")
        arg = shlex.split(remoto)
        controllo(f"{nome} #{i}: sbatch, nome del job e commento sono quelli dell'ID logico",
                  arg[:4] == ["sbatch", "--parsable", f"--job-name={ident}", f"--comment=wearusfm:{ident}"])
        controllo(f"{nome} #{i}: risorse (seriale, 2 CPU, 4 GB, 1 ora, senza requeue)", arg[4:11] == RISORSE and len(arg) == 12)
        try:
            var = variabili_export(arg[11])
        except (ValueError, IndexError) as e:
            controllo(f"{nome} #{i}: --export si divide in variabili", False, str(e))
            continue
        modo = "copy" if "-COPY-" in ident else "swap"
        attese = {"RESTORE_MODE": modo, "EXPECTED_SCRIPT_SHA256": sha, "EXPECTED_SHA": commit}
        if modo == "swap":
            gruppo = "G1" if "-g1-" in ident else "G2"
            attese["RESTORE_ITEMS"] = g1 if gruppo == "G1" else g2
            if f"PREFISSI_ESTRANEI_{gruppo}" in ambiente:
                attese["RESTORE_SWAP_IGNORE_PREFIXES"] = ambiente[f"PREFISSI_ESTRANEI_{gruppo}"]
        controllo(f"{nome} #{i}: variabili di --export esattamente quelle attese ({', '.join(sorted(attese))})", var == attese, str(var))
        ricevuto = d / f"script_ricevuto_{i}.sbatch"
        controllo(f"{nome} #{i}: lo script arriva a sbatch identico al file del repo", ricevuto.read_bytes() == (repo / SCRIPT).read_bytes())
        stato = (d / "registro" / ident / "state.json").read_text()
        controllo(f"{nome} #{i}: il submitter registra lo sha256 dello script e il commit",
                  f'"script_stdin_sha256": "{sha}"' in stato and f'"codice_sha": "{commit}"' in stato)
        esiti.append((ident, var, ricevuto))
    ledger = (d / "registro" / "ledger.tsv").read_text().splitlines()
    controllo(f"{nome}: il registro temporaneo ha otto job sottomessi", sum(1 for x in ledger if "\tsottomesso\t" in x) == 8)
    return r.stdout, esiti


def rifiuti_dello_stampatore(repo: Path) -> None:
    print("- lo stampatore rifiuta gli elenchi di prefissi dei job estranei non ammessi")
    for pref, perche in (("CONTRAST-LONG-,TCN-", "una virgola"), ("CONTRAST-LONG-:", "un prefisso vuoto, che accetterebbe ogni job"),
                         ("TCN", "un prefisso di tre caratteri"), ("^CONTRAST-LONG-", "un carattere da espressione regolare"),
                         ("CONTRAST LONG-", "uno spazio")):
        for gruppo in ("G1", "G2"):
            r = subprocess.run(["bash", STAMPATORE], cwd=repo, capture_output=True, text=True,
                               env={**ambiente_pulito(), f"PREFISSI_ESTRANEI_{gruppo}": pref})
            controllo(f"prefissi «{pref}» per il gruppo {gruppo[1]} ({perche}): rifiutati, nessun comando stampato",
                      r.returncode == 1 and "prefissi non ammessi" in r.stdout and PREFISSO not in r.stdout and PREFISSO_SSH not in r.stdout,
                      r.stdout[-200:])


def comandi_ssh(repo: Path, radice: Path, uscita: str) -> None:
    print("- comandi 0 e 0b: sintassi, ed esecuzione qui del comando che andrebbe al nodo di login")
    righe = [x for x in uscita.splitlines() if x.startswith(PREFISSO_SSH)]
    if not controllo("due comandi ssh stampati (0: dry-run, 0b: autotest)", len(righe) == 2, f"trovati {len(righe)}"):
        return
    remoti = []
    for nome, riga in zip(("0", "0b"), righe):
        print(f"    comando stampato: {riga}")
        for sh in ("bash", "zsh"):
            p = subprocess.run([sh, "-n", "-c", riga], capture_output=True, text=True)
            controllo(f"comando {nome}: sintassi accettata da {sh}", p.returncode == 0, p.stderr.strip()[-200:])
        arg = shlex.split(riga)
        ok = len(arg) == 7 and arg[:4] == ["ssh", "-o", "BatchMode=yes", "leonardo"] and arg[5:] == ["<", SCRIPT]
        controllo(f"comando {nome}: ssh senza richieste interattive, un solo comando remoto, lo script del repo su stdin", ok, str(arg))
        remoti.append(arg[4] if ok else None)
    pulito = ambiente_pulito()
    if remoti[0] is not None:
        controllo("comando 0: il comando remoto e' il dry-run con lo script letto da stdin", remoti[0] == "RESTORE_MODE=dry-run bash -s", remoti[0])
        if Path("/leonardo_work").exists() or Path("/leonardo_scratch").exists():
            controllo("comando 0: eseguito qui", False, "su questa macchina esistono le aree di Leonardo: non lo eseguo")
        else:
            with open(repo / SCRIPT, "rb") as fh:
                p = subprocess.run(["bash", "-c", remoti[0]], stdin=fh, cwd=radice, env=pulito, capture_output=True, text=True)
            controllo("comando 0 eseguito qui: codice 1, nove voci rifiutate (le aree di Leonardo qui non esistono), nessuna scrittura",
                      p.returncode == 1 and "rifiutate=9; nessuna scrittura" in p.stdout, p.stdout[-400:])
            controllo("comando 0: lo script letto da stdin non ha uno sha256 e il dry-run lo dice",
                      "sha256 dello script: non disponibile (script letto da stdin)" in p.stdout)
            controllo("comando 0: il dry-run non esegue l'autotest", "AUTOTEST" not in p.stdout)
    if remoti[1] is not None:
        tmpd = radice / "tmp_0b"
        tmpd.mkdir()
        vecchio_file, vecchio_env = "/tmp/restore_script.XXXXXX", "env -u TMPDIR "
        if controllo("comando 0b: file temporaneo sotto /tmp e TMPDIR tolta, una volta ciascuno",
                     remoti[1].count(vecchio_file) == 1 and remoti[1].count(vecchio_env) == 1, remoti[1]):
            locale = (remoti[1].replace(vecchio_file, shlex.quote(str(tmpd / "restore_script.XXXXXX")))
                      .replace(vecchio_env, f"env TMPDIR={shlex.quote(str(tmpd))} "))
            with open(repo / SCRIPT, "rb") as fh:
                p = subprocess.run(["bash", "-c", locale], stdin=fh, cwd=radice, env=pulito, capture_output=True, text=True)
            m = AUTOTEST_OK.search(p.stdout)
            controllo(f"comando 0b eseguito qui (file temporaneo e autotest nella cartella della prova): codice 0, {m.group(1) if m else '?'} controlli riusciti, 0 falliti",
                      p.returncode == 0 and m is not None, p.stdout[-400:])
            controllo("comando 0b: il file temporaneo dello script e' stato tolto", not list(tmpd.glob("restore_script.*")))
            controllo("comando 0b: la cartella dell'autotest riuscito e' stata tolta", not list(tmpd.glob("restore_selftest.*")))


def percorso_vero_qui(radice: Path, sha: str, commit: str, ricevuto: Path) -> None:
    print("- modo copy SENZA cartella di prova, su questa macchina dove le aree di Leonardo non esistono")
    if not controllo("su questa macchina /leonardo_work e /leonardo_scratch non esistono (altrimenti questa parte non gira)",
                     not Path("/leonardo_work").exists() and not Path("/leonardo_scratch").exists()):
        return
    tmpd = radice / "tmp_copy"
    tmpd.mkdir()
    env = {**ambiente_pulito(), "RESTORE_MODE": "copy", "EXPECTED_SCRIPT_SHA256": sha, "EXPECTED_SHA": commit, "TMPDIR": str(tmpd)}
    p = subprocess.run(["bash", str(ricevuto)], cwd=radice, env=env, capture_output=True, text=True)
    m = AUTOTEST_OK.search(p.stdout)
    rifiuto = p.stdout.find("9 voci rifiutate: nessuna copia eseguita")
    controllo("copy con lo sha256 giusto: il job esegue l'autotest e solo dopo guarda i dati veri (qui assenti: nove voci rifiutate, codice 1)",
              p.returncode == 1 and m is not None and rifiuto > m.start(), p.stdout[-400:])
    with open(ricevuto, "rb") as fh:
        p = subprocess.run(["bash", "-s"], stdin=fh, cwd=radice, env=env, capture_output=True, text=True)
    controllo("copy con lo script letto da stdin: rifiutato (codice 2), nessun autotest, nessuna operazione",
              p.returncode == 2 and "nessuna operazione" in p.stdout and "AUTOTEST" not in p.stdout, p.stdout[-300:])
    p = subprocess.run(["bash", str(ricevuto)], cwd=radice, env={**env, "EXPECTED_SCRIPT_SHA256": "0" * 64}, capture_output=True, text=True)
    controllo("copy con uno sha256 atteso diverso: rifiutato (codice 2) prima dell'autotest",
              p.returncode == 2 and "AUTOTEST" not in p.stdout, p.stdout[-300:])
    testo = ricevuto.read_text()
    vecchio = 'cmp -s "$ATT/$tag.source.sha256" "$ATT/$tag.copy.sha256" \\'
    if controllo("lo script contiene una sola volta il confronto degli sha256 della copia (serve a costruire uno script rotto)", testo.count(vecchio) == 1):
        rotto = radice / "script_rotto.sbatch"
        rotto.write_text(testo.replace(vecchio, "true \\"))
        p = subprocess.run(["bash", str(rotto)], cwd=radice, env={**env, "EXPECTED_SCRIPT_SHA256": sha256_file(rotto)}, capture_output=True, text=True)
        controllo("copy con uno script rotto (confronto degli sha256 tolto) e il suo sha256: l'autotest fallisce e il job esce con 4 senza guardare i dati veri",
                  p.returncode == 4 and "AUTOTEST FALLITO: nessuna operazione sui dati veri" in p.stdout and "voci rifiutate" not in p.stdout,
                  p.stdout[-400:])
    controllo("dopo queste prove le aree di Leonardo continuano a non esistere su questa macchina",
              not Path("/leonardo_work").exists() and not Path("/leonardo_scratch").exists())


def impronte(base: Path) -> dict:
    return {p.relative_to(base).as_posix(): sha256_file(p) for p in sorted(base.rglob("*")) if p.is_file() and not p.is_symlink()}


def albero_finto(root: Path, voci: list) -> None:
    """Sorgenti sotto scratch/, link assoluti sotto work/, manifest "storici" per le voci di passo6 (scritti qui in Python,
    non con le funzioni dello script: stesso formato di `sha256sum`, righe in ordine di byte)."""
    for sub in ("scratch", "work", "riferimenti"):
        (root / sub).mkdir(parents=True)
    (root / ".cartella_di_prova").write_text("")
    for i, rel in enumerate(voci):
        s = root / "scratch" / rel
        (s / "sub").mkdir(parents=True)
        (s / "a.json").write_text(f"voce {i} file a\n")
        (s / "sub" / "b.bin").write_text(f"voce {i} file b\n")
        (root / "work" / rel).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(s, root / "work" / rel)
        if "/passo6/" in rel:
            nomi = sorted("./" + p.relative_to(s).as_posix() for p in s.rglob("*") if p.is_file())
            testo = "".join(f"{sha256_file(s / n[2:])}  {n}\n" for n in nomi)
            (root / "riferimenti" / (rel.replace("/", "_").replace(" ", "_") + ".source.sha256")).write_text(testo)


def catena(radice: Path, voci: list, senza: list, con: list) -> None:
    print("- catena intera: lo script ricevuto dal finto sbatch gira su un albero finto con le variabili dei comandi stampati")
    root = radice / "catena"
    albero_finto(root, voci)
    sorgenti_prima = impronte(root / "scratch")
    per_id_senza = {i: (v, s) for i, v, s in senza}
    per_id_con = {i: (v, s) for i, v, s in con}
    g1 = [v for v in voci if v.rsplit("/", 1)[1] in per_id_con["STORAGE-RESTORE-SWAP-20261210-g1-a1"][0]["RESTORE_ITEMS"].split(":")]
    g2 = [v for v in voci if v not in g1]
    base = ambiente_pulito()
    passo = [0]

    def esegui(var_script, coda=None):
        var, script = var_script
        passo[0] += 1
        env = {**base, **var, "RESTORE_TEST_ROOT": str(root), "RESTORE_TEST_RUNID": f"secco{passo[0]}"}
        if coda is not None:
            env["RESTORE_TEST_RUNNING"] = coda
        return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)

    def veri(lista):
        return all((root / "work" / v).is_dir() and not (root / "work" / v).is_symlink() for v in lista)

    def link(lista):
        return all((root / "work" / v).is_symlink() for v in lista)

    fase3 = "111|CONTRAST-LONG-finta|PENDING"
    r = esegui(per_id_con["STORAGE-RESTORE-COPY-20261210-a1"], fase3)
    controllo("copia: codice 0 anche con una fase della linea 3 in attesa (la copia non aspetta gli altri job)", r.returncode == 0, r.stdout[-400:])
    controllo("copia: nove «COPIA VERIFICATA», le nove voci restano link",
              sum(1 for x in r.stdout.splitlines() if x.startswith("COPIA VERIFICATA:")) == 9 and link(voci))
    ricevuta_copia = (root / "out" / (g1[0].replace("/", "_") + ".copy.receipt.txt")).read_text()
    controllo("la ricevuta della copia dice che la sorgente e' stata riletta dopo la copia e trovata uguale",
              "sorgente riletta dopo la copia e trovata uguale" in ricevuta_copia)
    r = esegui(per_id_senza["STORAGE-RESTORE-SWAP-20261210-g1-a1"], fase3)
    controllo("gruppo 1 senza prefissi, fase della linea 3 in attesa: rifiutato (codice 3), nulla cambia", r.returncode == 3 and link(voci), r.stdout[-400:])
    r = esegui(per_id_con["STORAGE-RESTORE-SWAP-20261210-g1-a1"], fase3)
    controllo(f"gruppo 1 con il prefisso {PREFISSI_G1}: scambiato (codice 0)", r.returncode == 0, r.stdout[-400:])
    controllo("dopo il gruppo 1: le sue cinque voci sono cartelle vere, le quattro del gruppo 2 restano link", veri(g1) and link(g2))
    r = esegui(per_id_con["STORAGE-RESTORE-SWAP-20261210-g2-a1"], fase3)
    controllo("gruppo 2 con una fase della linea 3 in attesa: rifiutato (codice 3), le quattro restano link", r.returncode == 3 and link(g2), r.stdout[-400:])
    r = esegui(per_id_con["STORAGE-RESTORE-SWAP-20261210-g2-a2"], "222|finto_abc|RUNNING;333|prova12_x|PENDING")
    controllo(f"gruppo 2 con soli job dichiarati estranei (prefissi {PREFISSI_G2}): scambiato (codice 0)", r.returncode == 0, r.stdout[-400:])
    controllo("alla fine le nove voci sono cartelle vere e i nove vecchi link sono conservati",
              veri(voci) and len(list((root / "out" / "vecchi_link").iterdir())) == 9)
    ricevuta = (root / "out" / (g2[0].replace("/", "_") + ".swap.receipt.txt")).read_text()
    controllo("la ricevuta dello scambio nomina i job dichiarati estranei", "finto_abc (RUNNING)" in ricevuta and "prova12_x (PENDING)" in ricevuta)
    controllo("le sorgenti finte sono intatte: stessi file e stesso contenuto (sha256) di quando sono state create",
              impronte(root / "scratch") == sorgenti_prima and len(sorgenti_prima) == 18)
    controllo("le cartelle vere su work hanno gli stessi file e lo stesso contenuto delle sorgenti",
              impronte(root / "work") == sorgenti_prima)
    r = esegui(({"RESTORE_MODE": "dry-run"}, per_id_con["STORAGE-RESTORE-COPY-20261210-a1"][1]))
    controllo("lettura finale (dry-run): codice 0 e nove voci «SCAMBIATA»",
              r.returncode == 0 and sum(1 for x in r.stdout.splitlines() if ": SCAMBIATA (" in x) == 9, r.stdout[-400:])
    quota_vera = "/leonardo_work/IscrB_WearUsFM\n                1048865868  1073741824       0       - 1512721       0       0       -"
    r = esegui(({"RESTORE_MODE": "dry-run", "RESTORE_TEST_QUOTA_LINE": quota_vera}, per_id_con["STORAGE-RESTORE-COPY-20261210-a1"][1]))
    controllo("quota nel formato vero di `lfs quota -q -p` (uscita del 06/11, percorso e numeri su due righe): 24875956 kB liberi",
              "quota di progetto di WORK: 24875956 kB liberi" in r.stdout, r.stdout[-400:])


def campagna_nel_registro(ledger: Path):
    """Righe del ledger e cartelle del registro comune che nominano questa campagna (STORAGE-RESTORE-*)."""
    righe = [x for x in ledger.read_text(errors="replace").splitlines() if "STORAGE-RESTORE-" in x] if ledger.is_file() else []
    voci = sorted(p.name for p in ledger.parent.iterdir() if p.name.startswith("STORAGE-RESTORE")) if ledger.parent.is_dir() else []
    return righe, voci


def main() -> int:
    repo = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    radice = Path(sys.argv[1])
    if not radice.is_absolute() or radice.exists() or str(radice.resolve()).startswith(str(repo.resolve()) + os.sep):
        print("serve una cartella nuova, con percorso assoluto, fuori dal repo")
        return 2
    radice.mkdir(parents=True)
    os.chdir(repo)
    sha = sha256_file(repo / SCRIPT)
    commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", SCRIPT], cwd=repo, text=True).strip()
    testo = (repo / SCRIPT).read_text()
    voci = re.findall(r'^  "(wearusfm_runs/[^|"]+)\|\d+\|\d+"$', testo, flags=re.M)
    print(f"PROVA A SECCO in {radice}")
    print(f"script: {SCRIPT}; sha256 {sha}; commit che lo contiene {commit}; voci dell'elenco chiuso: {len(voci)}")
    ledger_vero = Path.home() / "wearusfm_local" / "jobs" / "ledger.tsv"
    prima = sha256_file(ledger_vero) if ledger_vero.is_file() else "assente"
    righe_prima, voci_prima = campagna_nel_registro(ledger_vero)
    controllo("l'elenco chiuso dello script ha nove voci", len(voci) == 9)
    uscita, senza = scenario(repo, radice, "senza_prefissi", "bash", {}, sha, commit, voci)
    _, con = scenario(repo, radice, "con_prefissi", "zsh", {"PREFISSI_ESTRANEI_G1": PREFISSI_G1, "PREFISSI_ESTRANEI_G2": PREFISSI_G2}, sha, commit, voci)
    rifiuti_dello_stampatore(repo)
    comandi_ssh(repo, radice, uscita)
    if len(senza) == 8 and len(con) == 8:
        percorso_vero_qui(radice, sha, commit, senza[0][2])
        catena(radice, voci, senza, con)
    else:
        controllo("catena intera eseguita", False, "gli scenari non hanno prodotto otto comandi validi ciascuno")
    dopo = sha256_file(ledger_vero) if ledger_vero.is_file() else "assente"
    righe_dopo, voci_dopo = campagna_nel_registro(ledger_vero)
    controllo(f"il ledger comune ({ledger_vero}) non ha righe nuove di questa campagna (STORAGE-RESTORE-*: {len(righe_prima)} prima, {len(righe_dopo)} dopo)",
              righe_prima == righe_dopo)
    controllo(f"il registro comune non ha voci nuove di questa campagna ({len(voci_prima)} prima, {len(voci_dopo)} dopo)",
              voci_prima == voci_dopo, " ".join(voci_dopo))
    if prima == dopo:
        print(f"  nota     ledger comune identico prima e dopo la prova (sha256 {dopo})")
    else:
        print("  nota     il ledger comune e' cambiato durante la prova: un'altra sessione ci ha scritto (la prova non lo apre in scrittura)")
    print(f"PROVA A SECCO: {riusciti} controlli riusciti, {falliti} falliti")
    return 0 if falliti == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
