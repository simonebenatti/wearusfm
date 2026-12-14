#!/usr/bin/env python3
"""Prova di `controlla_esito_copia.py` su esiti FINTI costruiti sul Mac (nessun contatto con Leonardo).

Gli esiti finti seguono i formati dello script `restore_scratch_to_work.sbatch` per tutte le righe che il controllo legge
(righe del log nell'ordine in cui lo script le stampa, righe «voce … DA COPIARE» come nel dry-run vero, ricevute con le loro
voci e le somme sha256 dei sei elenchi, suffisso vero della copia provvisoria); prima della riga «AUTOTEST: N controlli
riusciti, 0 falliti» c'e' un po' di rumore dell'autotest (righe con «fallita», «rifiutata»), abbreviato.
Due casi buoni (attesi: 0 falliti), casi alterati (attesi: codice 1 e almeno un FALLITO con la parola indicata), l'esito
VERO del 12/12 con il job ancora in coda (atteso: codice 1), uno script locale modificato e un uso sbagliato (codice 2).
Dal 14/12 anche tre casi sulla partizione attesa (variabile PARTIZIONE_ATTESA: alternativa su boost_usr_prod, non firmata).
Uso, DALLA RADICE DEL WORKTREE (legge lo script e il dry-run con percorsi relativi):  python3 <questa cartella>/prova_controlla_esito.py
"""
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

QUI = Path(__file__).resolve().parent
SBATCH = "scripts/slurm/restore_scratch_to_work.sbatch"
DRY = "results/infra/scratch_plan_20261210/riapertura_20261211/passo1_dryrun_login_20261211.txt"
VERO_IN_CODA = "results/infra/scratch_plan_20261210/attesa_20261212/esito_copia_66835079_20261212_0706.txt"
STORICO = QUI / "outcome_october_20261106.log"
if not STORICO.is_file():  # nel repo l'esito del 06/11 sta fra gli strumenti pubblicati il 12/12 (cartella attesa_20261212)
    STORICO = QUI.parent.parent / "attesa_20261212" / "strumenti" / "outcome_october_20261106.log"
if not STORICO.is_file():
    print(f"non trovo l'esito del 06/11 (outcome_october_20261106.log) ne' accanto a questa prova ne' in {STORICO.parent}")
    sys.exit(2)
W ="/leonardo_work/IscrB_WearUsFM"
S = "/leonardo_scratch/large/userexternal/sbenatti"
OUT = f"{W}/wearusfm_runs/results/storage_restore_20261210"
REF = f"{W}/wearusfm_runs/results/storage_move_20261106"
SUFFISSO = ".__copia_work_20261210"
SHA = "6bc66346b95256d4b6ee480a619f23b1d18fbb6989626ac2b0121bc4415d0ad3"
COMMIT = "05934fb5c5cb8295c9cf8e0633d0dca160a99fd5"
AUDIT = "eb7cbdf49ffdd00148647e82c5f51768edbd17b5ef515d960a1f6edec35754d3"
JOB, LID = "66835079", "STORAGE-RESTORE-COPY-20261210-a1"
ESTENSIONI = ("source.sizes", "copy.sizes", "source.dirs", "copy.dirs", "source.sha256", "copy.sha256")  # ordine dello script
QUOTA_KB, USATI_PRIMA = 1073741824, 946093752

for p in (SBATCH, DRY, VERO_IN_CODA):
    if not Path(p).is_file():
        print(f"va lanciata dalla radice del worktree: non trovo {p}")
        sys.exit(2)
# il suffisso vero sta nello script: se cambia, questa prova deve accorgersene
assert f'STAGE_SUFFIX="{SUFFISSO}"' in Path(SBATCH).read_text(encoding="utf-8")

voci = []
for r in open(DRY, encoding="utf-8"):
    m = re.match(r"voce (\S+): DA COPIARE \((\d+) file, (\d+) byte; ", r)
    if m:
        voci.append((m.group(1), int(m.group(2)), int(m.group(3))))
assert len(voci) == 9, len(voci)
SERVONO = sum((b + 1023) // 1024 for _, _, b in voci)

storico, dentro = {}, False
righe = STORICO.read_text(encoding="utf-8").split("\n")
i = 0
while i < len(righe):
    if righe[i].startswith("@@"):
        dentro = righe[i].strip() == "@@MANIFESTS"
    m = re.match(r"## (\S+) \((\d+) bytes, (\d+) lines\)$", righe[i]) if dentro else None
    if m:
        storico[m.group(1)] = righe[i + 1 : i + 1 + int(m.group(3))]
        i += int(m.group(3))
    i += 1


def blocco(nome, corpo, in_piu=0):
    return [f"## {nome} ({sum(len(x.encode()) + 1 for x in corpo) + in_piu} bytes, {len(corpo)} lines)", *corpo]


def sha_di(corpo):
    return hashlib.sha256("".join(x + "\n" for x in corpo).encode()).hexdigest()


def costruisci(mut=None):
    man, ricevute, vv = {}, {}, []
    liberi = QUOTA_KB - USATI_PRIMA
    job_log = "66835080" if mut == "log_altro_job" else JOB
    auto = {"autotest_falliti": ["AUTOTEST: 292 controlli riusciti, 3 falliti"], "autotest_assente": []}.get(mut, ["AUTOTEST: 295 controlli riusciti, 0 falliti"])
    log = [f"modo: copy; voci scelte: 9 su 9; da {S} a {W}; ricevute in {OUT}",
           f"job: {job_log} su login08.leonardo.local, 2026-12-12 10:00:00 CET; commit atteso: {COMMIT}; sha256 dello script: {SHA}",
           f"percorsi fisici delle aree vere su questa macchina: /leonardo_work /leonardo_scratch {W} {S}",
           "--- autotest in cartella finta: stesso file, stesse funzioni, strumenti di questo nodo (TMPDIR=/tmp)",
           "AUTOTEST in /tmp/restore_selftest.AbCdEf (Linux, bash 4.4.20(1)-release, sha256sum, mv -T)",
           f"AUTOTEST dello script con sha256 {SHA}",
           f"AUTOTEST: percorsi fisici delle aree vere su questa macchina: /leonardo_work /leonardo_scratch {W} {S}",
           "- 1. percorso normale: dry-run, copy, cancelli dello scambio, swap, ripetizioni",
           "  ok       copy (codice 0)",
           "  ok       copia alterata (size): copy fallita (codice 1)",
           "  ok       cartella di prova con un link verso le aree vere: rifiutata (codice 2)",
           *auto,
           "--- quota di progetto di WORK prima (kB usati, limite)",
           f"{W}                 {USATI_PRIMA}  {QUOTA_KB}       0       - 1010578       0       0       - "]
    for rel, n, b in voci:   # come nel dry-run vero: byte fissati e manifest storico solo per le quattro di passo6
        if "/passo6/" in rel:
            log.append(f"voce {rel}: DA COPIARE ({n} file, {b} byte; attesi {n} file, {b} byte; 0 = non fissati; manifest storico presente ({n} righe, stesso elenco di file); link -> {S}/{rel})")
        else:
            log.append(f"voce {rel}: DA COPIARE ({n} file, {b} byte; attesi {n} file, 0 byte; 0 = non fissati; manifest storico non previsto; link -> {S}/{rel})")
    if mut == "voci_rifiutate":
        log.append("=== 1 voci rifiutate: nessuna copia eseguita ===")
    servono = SERVONO + (5 if mut == "quota_log" else 0)
    log.append(f"quota di progetto di WORK: {liberi} kB liberi, servono {servono} kB, dopo la copia {liberi - servono} kB (soglia 41943040 kB)")
    ordine = list(voci)
    if mut == "ordine":
        ordine[1], ordine[2] = ordine[2], ordine[1]
    for rel, n, b in ordine:
        tag = rel.replace("/", "_")
        if "/passo6/" in rel:
            sha, siz, dirs = list(storico[f"{tag}.source.sha256"]), list(storico[f"{tag}.source.sizes"]), list(storico[f"{tag}.source.dirs"])
        else:
            nomi = [f"./d{k % 7}/f{k:04d}.bin" for k in range(n)]
            dims = [1000 + k for k in range(n)]
            if tag.endswith("contrastive_targets_20261118"):
                nomi[0], dims[0] = "./audit.json", 20275571
            dims[-1] += b - sum(dims)
            sha = [f"{AUDIT if p == './audit.json' else hashlib.sha256(p.encode()).hexdigest()}  {p}" for p in nomi]
            siz = [f"{d} {p}" for d, p in zip(dims, nomi)]
            dirs = [".", *(f"./d{k}" for k in range(7))]
        csha = list(sha)
        if mut == "hash_passo6" and rel.endswith("step2c_1410"):
            sha[5] = "0" * 64 + sha[5][64:]
            csha = list(sha)
        if mut == "audit" and tag.endswith("contrastive_targets_20261118"):
            sha[0] = "f" * 64 + sha[0][64:]
            csha = list(sha)
        if mut == "copia_diversa" and rel.endswith("finetune15_20261105"):
            csha[3] = "1" * 64 + csha[3][64:]
        corpi = {"source.sha256": sha, "copy.sha256": csha, "source.sizes": siz, "copy.sizes": list(siz), "source.dirs": dirs, "copy.dirs": list(dirs)}
        if mut == "dimensioni_diverse" and rel.endswith("finetune15_20261105"):
            corpi["copy.sizes"][2] = "1 " + corpi["copy.sizes"][2].split(" ", 1)[1]
        if mut == "albero_diverso" and rel.endswith("finetune15_20261105"):
            corpi["copy.dirs"] = [*dirs, "./in_piu"]
        somme = [f"{sha_di(corpi[e])}  {tag}.{e}" for e in ESTENSIONI]   # calcolate dallo script PRIMA di scrivere la ricevuta
        if mut == "ricevuta_somme" and rel.endswith("step1_downstream_0910"):   # elenchi cambiati dopo la ricevuta, tutti e due uguali
            corpi["source.dirs"] = [*dirs, "./comparsa_dopo"]
            corpi["copy.dirs"] = [*dirs, "./comparsa_dopo"]
        for e in ESTENSIONI:
            man[f"{tag}.{e}"] = corpi[e]
        if mut == "blocco_mancante" and rel.endswith("step2a_20261014"):
            del man[f"{tag}.copy.dirs"]
        stage = f"{W}/{rel}{SUFFISSO}"
        nota = f"identica al manifest storico {REF}/{tag}.source.sha256" if "/passo6/" in rel else f"nessun manifest storico in {REF} (confronto con il 06/11 NON fatto)"
        nota_ric = f"nessun manifest storico in {REF} (confronto con il 06/11 NON fatto)" if (mut == "ricevuta_senza_storico" and rel.endswith("step2c_1410")) else nota
        job_ric = "66835080" if (mut == "ricevuta_altro_job" and rel.endswith("step2c_1410")) else JOB
        b_log = b + (1 if (mut == "byte_diversi" and rel.endswith("contrastive_preflight_20261118_mmap")) else 0)
        ric = ["stato: COPIA_VERIFICATA",
               f"job: {job_ric} su login08.leonardo.local, 2026-12-12 10:05:00 CET; commit atteso: {COMMIT}; sha256 dello script: {SHA}",
               f"sorgente: {S}/{rel}",
               f"copia provvisoria: {stage}",
               f"percorso definitivo (oggi un link): {W}/{rel} -> {S}/{rel}",
               f"file: {n}; byte: {b}; sha256 identici fra sorgente e copia; nella copia solo file regolari e cartelle; sorgente riletta dopo la copia e trovata uguale; modi e date copiati con cp -p (non riverificati file per file); sorgente e link non toccati",
               f"sorgente: {nota_ric}",
               f"file di lavoro del tentativo: {OUT}/tentativi/{JOB}",
               *somme]
        if mut == "ricevuta_stato" and rel.endswith("step2a_20261014"):
            ric[0] = "stato: IN_CORSO"
        if not (mut == "ricevuta_mancante" and rel.endswith("contrastive_common_diagnostics_20261118")):
            ricevute[f"{tag}.copy.receipt.txt"] = ric
        log += [f"=== COPIA {rel}", f"sorgente: {n} file, {b} byte", f"sorgente: {nota}"]
        if mut == "riga_fallimento" and rel.endswith("finetune15_20261105"):
            log.append(f"LA SORGENTE E' CAMBIATA durante la copia: copia lasciata in {stage} per l'ispezione")
        if mut == "cr_nel_log" and rel.endswith("finetune15_20261105"):
            log.append("riga con un ritorno a capo\rin mezzo, come ne scrive qualche strumento")
        if not (mut == "manca_verificata" and rel.endswith("step2a_20261014")):
            log.append(f"COPIA VERIFICATA: {n} file, {b_log} byte, sha256 identici; copia in {stage}; ricevuta {OUT}/{tag}.copy.receipt.txt")
        tipo = "cartella" if (mut == "voce_cartella" and rel.endswith("step1_downstream_0910")) else "link"
        vv += [f"VOCE|{rel}|{tipo}|{S + '/' + rel if tipo == 'link' else ''}", f"ACCANTO|{rel}|{tipo}|{W}/{rel}"]
        if not (mut == "senza_provvisoria" and rel.endswith("step1_random_20261014_r3")):
            vv.append(f"ACCANTO|{rel}|cartella|{stage}")
        if mut == "due_provvisorie" and rel.endswith("step1_random_20261014_r3"):
            vv.append(f"ACCANTO|{rel}|cartella|{stage}.vecchia")
    if mut == "blocco_in_piu":
        man["wearusfm_runs_results_altra_cartella.source.sha256"] = [f"{'a' * 64}  ./x.bin"]
    fallite = 1 if mut == "riepilogo" else 0
    usati_dopo = USATI_PRIMA + SERVONO + (60000000 if mut == "quota" else 0)
    log += [f"=== riepilogo (copy): copiate e verificate={9 - fallite} fallite={fallite} su 9 da copiare; 10:14:00 ===",
            "--- quota di progetto di WORK dopo",
            f"{W}                 {usati_dopo}  {QUOTA_KB}       0       - 1011489       0       0       - "]
    stato = {"sacct": "FAILED|1:0", "stato_running": "RUNNING|0:0", "stato_timeout": "TIMEOUT|0:0"}.get(mut, "COMPLETED|0:0")
    nome = "STORAGE-RESTORE-COPY-20261210-a2" if mut == "job_altro" else LID
    durata = "01:10:00" if mut == "durata" else "00:14:00"
    part = "boost_usr_prod" if mut == "partizione" else "lrd_all_serial"
    t = ["@@QUANDO", "2026-12-12 10:30:00 CET", "login01", "@@SACCT",
         "JobID|JobName|State|ExitCode|Submit|Start|End|Elapsed|AllocCPUS|ReqMem|NodeList|Partition",
         f"{JOB}|{nome}|{stato}|2026-12-11T20:06:43|2026-12-12T10:00:00|2026-12-12T10:14:00|{durata}|2|4G|login08|{part}",
         "@@SACCT_PASSI", "JobID|State|ExitCode|Elapsed|TotalCPU|MaxRSS", f"{JOB}.batch|COMPLETED|0:0|00:14:00|00:20:00|100000K",
         "@@CODA", "job attivi dell'utente: 0", "@@LOG", *blocco(f"restore_scratch_to_work_{job_log}.out", log),
         "@@OUT", "total 0", "@@RECEIPTS"]
    for nome_r in sorted(ricevute):
        t += blocco(nome_r, ricevute[nome_r])
    t.append("@@MANIFESTS")
    for est in ("source.sha256", "copy.sha256", "source.sizes", "copy.sizes", "source.dirs", "copy.dirs"):   # ordine del lettore
        for nome_m in sorted(k for k in man if k.endswith("." + est)):
            t += blocco(nome_m, man[nome_m], in_piu=1 if (mut == "byte_blocco" and nome_m.endswith("finetune15_20261105.copy.sizes")) else 0)
    # come sul cluster vero: il percorso su una riga, i numeri sulla riga dopo
    usati_txt = f"[{usati_dopo}]" if mut == "quota_illeggibile" else f"{usati_dopo}"
    t += ["@@VOCI", *vv, "@@QUOTA", W, f"                {usati_txt}  {QUOTA_KB}       0       - 1011489       0       0       -"]
    if mut != "troncato":
        t.append("@@END")
    return "\n".join(t) + "\n"


casi = [(None, None), ("cr_nel_log", None),
        ("sacct", "sacct: stato"), ("job_altro", "sacct: job"), ("hash_passo6", "elenco sha256 del 06/11"), ("audit", "audit.json nella copia"),
        ("manca_verificata", "righe «COPIA VERIFICATA»"), ("copia_diversa", "identici a quelli della copia: False"),
        ("voce_cartella", "ancora il link"), ("senza_provvisoria", "copia provvisoria accanto: []"), ("quota", "quota di progetto dopo la copia"),
        ("troncato", "esito completo"), ("riepilogo", "riepilogo (copy)"), ("ricevuta_stato", "ricevuta di"), ("ricevuta_somme", "ricevuta di"),
        ("ricevuta_mancante", "ricevute:"), ("riga_fallimento", "righe di fallimento"), ("quota_log", "log: quota prima della copia"),
        ("ordine", "nell'ordine fissato"), ("byte_diversi", "(dry-run:"),
        # aggiunti dopo la seconda rilettura del 12/12
        ("autotest_falliti", "log: autotest sul nodo"), ("autotest_assente", "log: autotest sul nodo"),
        ("stato_running", "sacct: stato RUNNING"), ("stato_timeout", "sacct: stato TIMEOUT"), ("partizione", "sacct: partizione"),
        ("durata", "sacct: durata"), ("ricevuta_altro_job", "job, commit e sha256 dello script"),
        ("ricevuta_senza_storico", "confronto con l'elenco del 06/11"), ("dimensioni_diverse", "dimensioni di sorgente e copia identiche: False"),
        ("albero_diverso", "albero delle cartelle identico"), ("blocco_in_piu", "blocchi, attesi"), ("blocco_mancante", "blocchi, attesi"),
        ("due_provvisorie", ".vecchia"), ("quota_illeggibile", "quota non leggibile"), ("byte_blocco", "blocchi integri"),
        ("voci_rifiutate", "righe di fallimento"), ("log_altro_job", "log: e' quello del job")]
male = 0


def lancia(argomenti, partizione=None):
    """Senza `partizione` la variabile PARTIZIONE_ATTESA viene tolta dall'ambiente: vale il valore predefinito (seriale)."""
    env = {k: v for k, v in os.environ.items() if k != "PARTIZIONE_ATTESA"}
    if partizione is not None:
        env["PARTIZIONE_ATTESA"] = partizione
    return subprocess.run([sys.executable, str(QUI / "controlla_esito_copia.py"), *argomenti], capture_output=True, text=True, env=env)


def riferisci(nome, r, ok):
    global male
    ultima = r.stdout.strip().split("\n")[-1] if r.stdout.strip() else r.stderr.strip()[-300:]
    fall = [x for x in r.stdout.split("\n") if x.startswith("FALLITO")]
    male += not ok
    print(f"{'ok      ' if ok else 'FALLITO '} caso {nome}: codice {r.returncode}; {ultima}; righe FALLITO: {len(fall)}")
    if not ok:
        print(r.stdout[-2500:], r.stderr[-800:])


with tempfile.TemporaryDirectory() as tmp:
    for mut, parola in casi:
        f = Path(tmp) / f"esito_{mut}.txt"
        with open(f, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(costruisci(mut))
        r = lancia([str(f), LID, JOB, SBATCH, DRY, str(STORICO)])
        fall = [x for x in r.stdout.split("\n") if x.startswith("FALLITO")]
        if parola is None:
            ok = r.returncode == 0 and not fall
        else:
            ok = r.returncode == 1 and any(parola in x for x in fall)
        riferisci(mut or "buono", r, ok)
    buono = Path(tmp) / "esito_None.txt"

    # l'esito VERO letto il 12/12 alle 07:06, con il job ancora in coda: deve fallire in modo chiaro, senza eccezioni
    r = lancia([VERO_IN_CODA, LID, JOB, SBATCH, DRY, str(STORICO)])
    fall = [x for x in r.stdout.split("\n") if x.startswith("FALLITO")]
    riferisci("vero_in_coda", r, r.returncode == 1 and any("sacct: stato PENDING" in x for x in fall) and "Traceback" not in r.stderr)

    # uno script locale diverso da quello firmato (una riga di commento in piu'): il controllo si ferma agli ingressi
    altro = Path(tmp) / "restore_modificato.sbatch"
    altro.write_text(Path(SBATCH).read_text(encoding="utf-8") + "# una riga in piu'\n", encoding="utf-8")
    r = lancia([str(buono), LID, JOB, str(altro), DRY, str(STORICO)])
    fall = [x for x in r.stdout.split("\n") if x.startswith("FALLITO")]
    riferisci("script_locale_modificato", r, r.returncode == 1 and any("script locale" in x for x in fall))

    # uso sbagliato: argomenti mancanti, file che non c'e'
    r = lancia([str(buono), LID, JOB])
    riferisci("argomenti_mancanti", r, r.returncode == 2 and r.stdout.startswith("uso:") and "Traceback" not in r.stderr)
    r = lancia([str(Path(tmp) / "non_esiste.txt"), LID, JOB, SBATCH, DRY, str(STORICO)])
    riferisci("file_assente", r, r.returncode == 2 and "non trovo" in r.stdout and "Traceback" not in r.stderr)

    # aggiunti il 14/12: partizione attesa dell'alternativa (boost_usr_prod), scelta solo con PARTIZIONE_ATTESA nell'ambiente
    su_boost = Path(tmp) / "esito_partizione.txt"   # l'esito buono, con la sola partizione diversa (boost_usr_prod)
    r = lancia([str(su_boost), LID, JOB, SBATCH, DRY, str(STORICO)], partizione="boost_usr_prod")
    fall = [x for x in r.stdout.split("\n") if x.startswith("FALLITO")]
    riferisci("boost_atteso_e_job_su_boost", r, r.returncode == 0 and not fall and "(attesa boost_usr_prod)" in r.stdout)
    r = lancia([str(buono), LID, JOB, SBATCH, DRY, str(STORICO)], partizione="boost_usr_prod")
    fall = [x for x in r.stdout.split("\n") if x.startswith("FALLITO")]
    riferisci("boost_atteso_ma_job_sulla_seriale", r, r.returncode == 1 and len(fall) == 1 and "sacct: partizione lrd_all_serial (attesa boost_usr_prod)" in fall[0])
    r = lancia([str(buono), LID, JOB, SBATCH, DRY, str(STORICO)], partizione="dcgp_usr_prod")
    riferisci("partizione_attesa_non_ammessa", r, r.returncode == 2 and "PARTIZIONE_ATTESA" in r.stdout and "Traceback" not in r.stderr)

totale = len(casi) + 7
print(f"prova del controllo: {totale - male} casi come attesi, {male} no")
sys.exit(1 if male else 0)
