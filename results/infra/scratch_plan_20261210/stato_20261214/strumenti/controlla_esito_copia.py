#!/usr/bin/env python3
"""Controlli sul Mac dell'esito del job di copia (passo 3 della sequenza firmata l'11/12/2026), senza Leonardo.

Legge l'uscita di `esito_copia_remoto.sh` e controlla quello che la voce di `docs/decisioni.md` fissa per il passo 3:
codice 0, nove «COPIA VERIFICATA», elenchi sha256 delle quattro cartelle di `passo6` uguali a quelli del 06/11, sha256 di
`audit.json` uguale a quello fissato dalla linea 3. In piu': coerenza fra log, ricevute, elenchi e stato delle nove voci.

Uso, dalla radice del worktree:
  python3 controlla_esito_copia.py <esito.txt> <id logico> <job id> scripts/slurm/restore_scratch_to_work.sbatch \
      <uscita del dry-run del passo 1> <esito del 06/11 (outcome_october_20261106.log)>
Esce con 0 se tutti i controlli riescono, 1 altrimenti, 2 se mancano argomenti o file. Non scrive file e non contatta nessuno.

Dove e' PIU' SEVERO del testo firmato (un fallimento qui non dice da solo che la copia e' sbagliata: va guardato):
- per le cinque voci senza byte fissati nello script (le quattro `contrastive_*` e `finetune15_20261105`) pretende gli stessi
  byte del dry-run del passo 1 passato come argomento (per `-a1` quello dell'11/12, per `-a2` quello del 14/12 alle 17:22);
  se una cartella e' cambiata fra il dry-run e la copia lo script copia e verifica lo stesso;
- pretende la partizione `lrd_all_serial` e una durata entro l'ora (risorse del punto 4). Solo con
  `PARTIZIONE_ATTESA=boost_usr_prod` nell'ambiente pretende invece `boost_usr_prod`: e' la partizione di un'alternativa
  preparata sul Mac il 14/12, MAI proposta a Simone e non firmata: NON e' coperta dalla firma dell'11/12 e si userebbe
  solo dopo una nuova firma; ogni altro valore della variabile fa uscire con 2;
- confronta gli elenchi del 06/11 riga per riga: se differisse solo il formato, vale la riga dello script «sorgente:
  identica al manifest storico» (controllata nelle ricevute) e il confronto si rifa' a mano.
`audit.json` sta nella radice di `contrastive_targets_20261118` (linea 3, commit 08f92811:
results/infra/contrastive_targets_20261118/audit_handoff_20261120/submission_plan.json, «audit_output»).
"""
import hashlib
import os
import re
import sys
from fractions import Fraction

SCRIPT_SHA = "6bc66346b95256d4b6ee480a619f23b1d18fbb6989626ac2b0121bc4415d0ad3"
COMMIT = "05934fb5c5cb8295c9cf8e0633d0dca160a99fd5"
# Fissato dalla linea 3: results/infra/contrastive_targets_20261118/audit_execution_20261120/audit_accounting.json (commit 08f92811).
AUDIT_SHA = "eb7cbdf49ffdd00148647e82c5f51768edbd17b5ef515d960a1f6edec35754d3"
AUDIT_TAG = "wearusfm_runs_results_contrastive_targets_20261118"
SCRATCH = "/leonardo_scratch/large/userexternal/sbenatti"
SOGLIA_KB = 41943040  # 40 GiB liberi dopo la copia
SEZIONI = ("@@QUANDO", "@@SACCT", "@@SACCT_PASSI", "@@CODA", "@@LOG", "@@OUT", "@@RECEIPTS", "@@MANIFESTS", "@@VOCI", "@@QUOTA", "@@END")
ESTENSIONI = ("source.sha256", "copy.sha256", "source.sizes", "copy.sizes", "source.dirs", "copy.dirs")
INTESTAZIONE = re.compile(r"## (\S+) \((\d+) bytes, (\d+) lines\)$")

if len(sys.argv) != 7:
    print("uso: controlla_esito_copia.py <esito.txt> <id logico> <job id> <script sbatch> <dry-run del passo 1> <esito del 06/11>")
    sys.exit(2)
esito_path, logical_id, job_id, sbatch_path, dryrun_path, storico_path = sys.argv[1:7]
mancanti = [p for p in (esito_path, sbatch_path, dryrun_path, storico_path) if not os.path.isfile(p)]
if mancanti or not re.fullmatch(r"[0-9]+", job_id):
    print(f"uso non valido: file che non trovo {mancanti}; job id {job_id!r} (deve essere numerico)")
    sys.exit(2)
PARTIZIONI_AMMESSE = ("lrd_all_serial", "boost_usr_prod")  # la seconda solo per l'alternativa del 14/12, dopo una nuova firma
partizione_attesa = os.environ.get("PARTIZIONE_ATTESA", "lrd_all_serial")
if partizione_attesa not in PARTIZIONI_AMMESSE:
    print(f"uso non valido: PARTIZIONE_ATTESA={partizione_attesa!r} (ammesse: {', '.join(PARTIZIONI_AMMESSE)})")
    sys.exit(2)
riusciti = falliti = 0


def esito(ok, testo):
    global riusciti, falliti
    if ok:
        riusciti += 1
    else:
        falliti += 1
    print(f"{'ok      ' if ok else 'FALLITO '} {testo}")


def leggi(path):
    with open(path, encoding="utf-8", errors="surrogateescape", newline="\n") as f:
        return f.read().split("\n")


def blocchi_di(righe):
    """Blocchi «## nome (N bytes, M lines)» seguiti da esattamente M righe; restituisce nome -> (righe, byte dichiarati)."""
    out, i, problemi = {}, 0, []
    while i < len(righe):
        m = INTESTAZIONE.match(righe[i])
        if not m:
            if righe[i].strip():
                problemi.append(righe[i][:120])
            i += 1
            continue
        nome, nbyte, nrighe = m.group(1), int(m.group(2)), int(m.group(3))
        corpo = righe[i + 1 : i + 1 + nrighe]
        if nome in out:
            problemi.append(f"blocco ripetuto: {nome}")
        if len(corpo) != nrighe:
            problemi.append(f"blocco troncato: {nome}")
        if sum(len(r.encode("utf-8", errors="surrogateescape")) + 1 for r in corpo) != nbyte:
            problemi.append(f"byte diversi da quelli dichiarati: {nome}")
        out[nome] = corpo
        i += 1 + nrighe
    return out, problemi


# ------------------------------------------------------------------------------------------------ ingressi fissati prima
with open(sbatch_path, "rb") as f:
    sha_locale = hashlib.sha256(f.read()).hexdigest()
esito(sha_locale == SCRIPT_SHA, f"ingressi: lo script locale ha lo sha256 firmato ({sha_locale[:16]}…)")
SPECS = []  # (percorso relativo, file attesi)
FISSATI = {}  # byte fissati nello script per voce; 0 = non fissati
for riga in leggi(sbatch_path):
    m = re.match(r'\s*"(wearusfm_runs/[^|"]+)\|(\d+)\|(\d+)"\s*$', riga)
    if m:
        SPECS.append((m.group(1), int(m.group(2))))
        FISSATI[m.group(1)] = int(m.group(3))
BYTE = {}  # byte per voce letti dal dry-run del passo 1
for riga in leggi(dryrun_path):
    m = re.match(r"voce (\S+): DA COPIARE \((\d+) file, (\d+) byte; ", riga)
    if m:
        BYTE[m.group(1)] = (int(m.group(2)), int(m.group(3)))
esito(len(SPECS) == 9 and len(BYTE) == 9 and all(rel in BYTE and BYTE[rel][0] == n for rel, n in SPECS),
      f"ingressi: {len(SPECS)} voci fissate nello script, {len(BYTE)} nel dry-run del passo 1, stessi nomi e stessi numeri di file")
esito(all(FISSATI[rel] in (0, BYTE[rel][1]) for rel, _ in SPECS if rel in BYTE),
      f"ingressi: dove lo script fissa i byte ({sum(1 for v in FISSATI.values() if v)} voci su {len(FISSATI)}) il dry-run da' gli stessi")


def severo(rel):  # nota per i controlli piu' severi del testo firmato
    return "" if FISSATI.get(rel) else " [byte non fissati nello script: confronto con il dry-run, piu' severo del testo firmato]"
if falliti:
    print("ingressi non validi: mi fermo")
    sys.exit(1)
TAG = {rel: rel.replace("/", "_").replace(" ", "_") for rel, _ in SPECS}

storico, dentro, nome = {}, False, None
righe_storico = leggi(storico_path)
i = 0
while i < len(righe_storico):
    r = righe_storico[i]
    if r.startswith("@@"):
        dentro = r.strip() == "@@MANIFESTS"
        i += 1
        continue
    m = INTESTAZIONE.match(r) if dentro else None
    if m:
        storico[m.group(1)] = righe_storico[i + 1 : i + 1 + int(m.group(3))]
        i += 1 + int(m.group(3))
        continue
    i += 1

# ------------------------------------------------------------------------------------------------ sezioni dell'esito
sez, corrente = {}, None
for r in leggi(esito_path):
    if r in SEZIONI:
        corrente = r
        esito(corrente not in sez, f"sezione {corrente} presente una sola volta") if corrente in sez else None
        sez[corrente] = []
    elif corrente is not None:
        sez[corrente].append(r)
esito(all(s in sez for s in SEZIONI), f"esito completo: {sum(s in sez for s in SEZIONI)} sezioni su {len(SEZIONI)} (compresa @@END)")
if falliti:
    print("esito incompleto: mi fermo")
    sys.exit(1)
print("lettura: " + " | ".join(x for x in sez["@@QUANDO"] if x))

# ------------------------------------------------------------------------------------------------ sacct
tab = [r.split("|") for r in sez["@@SACCT"] if r.strip()]
esito(len(tab) == 2 and tab[0][:4] == ["JobID", "JobName", "State", "ExitCode"], f"sacct: intestazione e una riga ({len(tab) - 1} righe di dati)")
core_ore = None
if len(tab) == 2:
    d = dict(zip(tab[0], tab[1]))
    esito(d.get("JobID") == job_id and d.get("JobName") == logical_id, f"sacct: job {d.get('JobID')} con nome {d.get('JobName')}")
    esito(d.get("State") == "COMPLETED" and d.get("ExitCode") == "0:0", f"sacct: stato {d.get('State')}, codice {d.get('ExitCode')} (attesi COMPLETED e 0:0)")
    esito(d.get("Partition") == partizione_attesa, f"sacct: partizione {d.get('Partition')} (attesa {partizione_attesa})")
    m = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d\d):(\d\d)", d.get("Elapsed", ""))
    if m and d.get("AllocCPUS", "").isdigit():
        sec = int(m.group(1) or 0) * 86400 + int(m.group(2)) * 3600 + int(m.group(3)) * 60 + int(m.group(4))
        core_ore = Fraction(int(d["AllocCPUS"]) * sec, 3600)
        esito(sec <= 3600 and core_ore <= 2, f"sacct: durata {d['Elapsed']} su {d['AllocCPUS']} CPU = {float(core_ore):.3f} core-ore (tetto 2 per job); "
              f"inizio {d.get('Start')}, fine {d.get('End')}, nodo {d.get('NodeList')}")
    else:
        esito(False, f"sacct: durata o CPU non leggibili ({d.get('Elapsed')!r}, {d.get('AllocCPUS')!r})")
for r in sez["@@SACCT_PASSI"]:
    if r.strip():
        print("  sacct passi: " + r)

# ------------------------------------------------------------------------------------------------ log del job
logb, prob = blocchi_di(sez["@@LOG"])
esito(len(logb) == 1 and not prob, f"log: un blocco, senza righe fuori posto ({'; '.join(prob[:3]) or 'nessuna'})")
log = next(iter(logb.values())) if logb else []
nome_log = next(iter(logb), "assente")
esito(nome_log == f"restore_scratch_to_work_{job_id}.out" and any(r.startswith(f"job: {job_id} su ") for r in log),
      f"log: e' quello del job {job_id} (file {nome_log}; riga «job: {job_id} su …» presente: {any(r.startswith(f'job: {job_id} su ') for r in log)})")
esito(any(SCRIPT_SHA in r for r in log), "log: riporta lo sha256 dello script firmato")
esito(any(COMMIT in r for r in log), "log: riporta il commit atteso")
esito(any(r.startswith("modo: copy; voci scelte: 9 su 9;") for r in log), "log: «modo: copy; voci scelte: 9 su 9»")
auto = [(k, re.match(r"AUTOTEST: (\d+) controlli riusciti, (\d+) falliti", r)) for k, r in enumerate(log)]
auto = [(k, m) for k, m in auto if m]
esito(len(auto) == 1 and int(auto[0][1].group(2)) == 0 and int(auto[0][1].group(1)) > 0,
      "log: autotest sul nodo, " + (f"{auto[0][1].group(1)} controlli riusciti, {auto[0][1].group(2)} falliti" if auto else "riga non trovata"))
dopo = log[auto[-1][0] + 1 :] if auto else log
titoli = [r[len("=== COPIA ") :] for r in dopo if r.startswith("=== COPIA ")]
esito(titoli == [rel for rel, _ in SPECS], f"log: {len(titoli)} voci copiate, nell'ordine fissato nello script")
verificate = {}
for r in dopo:
    m = re.match(r"COPIA VERIFICATA: (\d+) file, (\d+) byte, sha256 identici; copia in (\S+); ricevuta \S+/([^/\s]+)\.copy\.receipt\.txt$", r)
    if m:
        verificate[m.group(4)] = (int(m.group(1)), int(m.group(2)), m.group(3))
n_righe = sum(r.startswith("COPIA VERIFICATA:") for r in dopo)
esito(n_righe == 9 and len(verificate) == 9, f"log: {n_righe} righe «COPIA VERIFICATA» (attese 9), {len(verificate)} voci distinte")
for rel, n in SPECS:
    v = verificate.get(TAG[rel])
    esito(v is not None and (v[0], v[1]) == BYTE[rel], f"log: {rel}: " + (f"{v[0]} file, {v[1]} byte" if v else "riga assente") + f" (dry-run: {BYTE[rel][0]} file, {BYTE[rel][1]} byte)" + severo(rel))
riep = [r for r in dopo if r.startswith("=== riepilogo (copy):")]
esito(len(riep) == 1 and riep[0].startswith("=== riepilogo (copy): copiate e verificate=9 fallite=0 su 9 da copiare;"), f"log: {riep[0] if riep else 'riepilogo assente'}")
BRUTTE = (r"(FALLIT|LA SORGENTE |LA COPIA contiene|DIFFERENZE |RIFIUTAT|SHA256 .*INCOMPLETI|manifest storico atteso e assente|"
          r"=== mi fermo|=== \d+ voci rifiutate|=== niente da copiare|=== un altro job|=== la coda non risponde|=== da copiare|"
          r"=== spazio insufficiente|=== AUTOTEST FALLITO|=== lo script eseguito|slurmstepd|/var/spool|.*(Killed|Terminated|CANCELLED))")
brutte = [r for r in dopo if re.match(BRUTTE, r)]
esito(not brutte, f"log: {len(brutte)} righe di fallimento dopo l'autotest" + ("".join("\n           " + b[:200] for b in brutte[:5])))
SERVONO_KB = sum((b + 1023) // 1024 for _, b in BYTE.values())
qr = [re.match(r"quota di progetto di WORK: (\d+) kB liberi, servono (\d+) kB, dopo la copia (-?\d+) kB \(soglia (\d+) kB\)$", r) for r in dopo]
qr = [m for m in qr if m]
esito(len(qr) == 1 and int(qr[0].group(2)) == SERVONO_KB and int(qr[0].group(4)) == SOGLIA_KB and int(qr[0].group(3)) >= SOGLIA_KB
      and int(qr[0].group(1)) - int(qr[0].group(2)) == int(qr[0].group(3)),
      "log: quota prima della copia: " + (f"{qr[0].group(1)} kB liberi, servono {qr[0].group(2)} (dal dry-run {SERVONO_KB}), dopo {qr[0].group(3)}, soglia {qr[0].group(4)}" if qr else "riga non trovata"))
for r in dopo:
    if re.search(r"fallit|rifiut|errore|error|denied|No such|cannot", r, re.I) and r not in brutte and not r.startswith("=== riepilogo"):
        print("  da leggere nel log: " + r[:220])

# ------------------------------------------------------------------------------------------------ elenchi e ricevute
man, prob = blocchi_di(sez["@@MANIFESTS"])
esito(not prob, f"elenchi: blocchi integri ({'; '.join(prob[:3]) or 'nessun problema'})")
attesi = {f"{TAG[rel]}.{e}" for rel, _ in SPECS for e in ESTENSIONI}
esito(set(man) == attesi, f"elenchi: {len(man)} blocchi, attesi {len(attesi)} (mancanti {sorted(attesi - set(man))[:3]}, in piu' {sorted(set(man) - attesi)[:3]})")
for rel, n in SPECS:
    t = TAG[rel]
    s, c = man.get(f"{t}.source.sha256", []), man.get(f"{t}.copy.sha256", [])
    ss, cs = man.get(f"{t}.source.sizes", []), man.get(f"{t}.copy.sizes", [])
    ok_forma = len(s) == n and all(re.fullmatch(r"[0-9a-f]{64}  \./.+", r) for r in s)
    percorsi = [r[66:] for r in s]
    ok_dim = len(ss) == n and all(re.fullmatch(r"\d+ \./.+", r) for r in ss)
    somma = sum(int(r.split(" ", 1)[0]) for r in ss) if ok_dim else -1
    esito(ok_forma and s == c and len(set(percorsi)) == n, f"{rel}: {len(s)} sha256 della sorgente (attesi {n}), identici a quelli della copia: {s == c}")
    esito(ok_dim and ss == cs and somma == BYTE[rel][1] and [r.split(" ", 1)[1] for r in ss] == percorsi,
          f"{rel}: dimensioni di sorgente e copia identiche: {ss == cs}; somma {somma} byte (dry-run {BYTE[rel][1]}); stessi percorsi degli sha256" + severo(rel))
    esito(man.get(f"{t}.source.dirs") is not None and man.get(f"{t}.source.dirs") == man.get(f"{t}.copy.dirs"), f"{rel}: albero delle cartelle identico fra sorgente e copia")

print("--- elenchi sha256 di passo6 contro quelli del 06/11")
passo6 = [rel for rel, _ in SPECS if "/passo6/" in rel]
esito(len(passo6) == 4, f"passo6: {len(passo6)} cartelle")
for rel in passo6:
    t = TAG[rel]
    vecchio = storico.get(f"{t}.source.sha256")
    nuovo_s, nuovo_c = man.get(f"{t}.source.sha256"), man.get(f"{t}.copy.sha256")
    esito(vecchio is not None and len(vecchio) > 0 and nuovo_s == vecchio and nuovo_c == vecchio,
          f"{rel}: elenco sha256 del 06/11 ({len(vecchio) if vecchio else 0} righe) uguale a sorgente ({nuovo_s == vecchio}) e copia ({nuovo_c == vecchio}) di oggi")

print("--- audit.json della linea 3")
righe_audit = [r for r in man.get(f"{AUDIT_TAG}.copy.sha256", []) if r[66:] == "./audit.json"]
esito(len(righe_audit) == 1 and righe_audit[0][:64] == AUDIT_SHA, f"audit.json nella copia: sha256 {righe_audit[0][:64] if righe_audit else 'assente'} (fissato dalla linea 3: {AUDIT_SHA})")
dim_audit = [r for r in man.get(f"{AUDIT_TAG}.copy.sizes", []) if r.split(" ", 1)[-1] == "./audit.json"]
print(f"  audit.json nella copia: {dim_audit[0].split(' ', 1)[0] if dim_audit else '?'} byte (il 20/11 la linea 3 elencava 20275571)")

ric, prob = blocchi_di(sez["@@RECEIPTS"])
esito(not prob and set(ric) == {f"{TAG[rel]}.copy.receipt.txt" for rel, _ in SPECS}, f"ricevute: {len(ric)} (attese 9 ricevute di copia e nessuna di scambio): {sorted(ric)[:2]}…")


def sha_blocco(righe):
    return None if righe is None else hashlib.sha256("".join(r + "\n" for r in righe).encode("utf-8", errors="surrogateescape")).hexdigest()


for rel, n in SPECS:
    t = TAG[rel]
    rr = ric.get(f"{t}.copy.receipt.txt", [])
    v = verificate.get(t)
    somme = {m.group(2): m.group(1) for m in (re.fullmatch(r"([0-9a-f]{64})  (\S+)", r) for r in rr) if m}
    punti = {
        "prima riga «stato: COPIA_VERIFICATA»": bool(rr) and rr[0] == "stato: COPIA_VERIFICATA",
        "job, commit e sha256 dello script": any(r.startswith(f"job: {job_id} su ") and f"commit atteso: {COMMIT};" in r and r.endswith(f"sha256 dello script: {SCRIPT_SHA}") for r in rr),
        "sorgente su SCRATCH": f"sorgente: {SCRATCH}/{rel}" in rr,
        "copia provvisoria uguale a quella del log": v is not None and f"copia provvisoria: {v[2]}" in rr,
        "file e byte del dry-run": any(r.startswith(f"file: {BYTE[rel][0]}; byte: {BYTE[rel][1]}; sha256 identici fra sorgente e copia;") for r in rr),
        "sha256 dei sei elenchi uguale ai blocchi letti": len(somme) == 6 and all(somme.get(f"{t}.{e}") == sha_blocco(man.get(f"{t}.{e}")) for e in ESTENSIONI),
    }
    if "/passo6/" in rel:
        punti["confronto con l'elenco del 06/11"] = any(r.startswith("sorgente: identica al manifest storico ") for r in rr)
    no = [k for k, ok in punti.items() if not ok]
    esito(not no, f"ricevuta di {rel}: {len(punti) - len(no)} punti su {len(punti)}" + (f"; NON riusciti: {no}" if no else ""))

# ------------------------------------------------------------------------------------------------ stato delle voci, quota, coda
voci = {r.split("|")[1]: r.split("|") for r in sez["@@VOCI"] if r.startswith("VOCE|")}
accanto = {}
for r in sez["@@VOCI"]:
    if r.startswith("ACCANTO|"):
        p = r.split("|")
        accanto.setdefault(p[1], []).append((p[2], p[3]))
for rel, _ in SPECS:
    v = voci.get(rel)
    provv = [p for k, p in accanto.get(rel, []) if k == "cartella"]
    esito(v is not None and v[2] == "link" and v[3] == f"{SCRATCH}/{rel}" and len(provv) == 1 and provv[0] == verificate.get(TAG[rel], (0, 0, None))[2],
          f"{rel}: su WORK ancora il link verso SCRATCH ({v[2] if v else 'assente'}); copia provvisoria accanto: {provv}")
# `lfs quota` va a capo dopo un percorso lungo: si leggono i due numeri che seguono il percorso, anche sulla riga dopo.
q = " ".join(sez["@@QUOTA"]).split()
k = q.index("/leonardo_work/IscrB_WearUsFM") if "/leonardo_work/IscrB_WearUsFM" in q else -1
if k >= 0 and len(q) > k + 2 and q[k + 1].rstrip("*").isdigit() and q[k + 2].isdigit():
    usati_kb, limite_kb = int(q[k + 1].rstrip("*")), int(q[k + 2])
    liberi = limite_kb - usati_kb
    esito(liberi >= SOGLIA_KB, f"quota di progetto dopo la copia: {usati_kb} kB usati su {limite_kb}; liberi {liberi} kB = {liberi / 1048576:.2f} GiB (soglia 40 GiB)")
else:
    esito(False, f"quota non leggibile: {sez['@@QUOTA'][:3]}")
for r in sez["@@CODA"]:
    if r.strip():
        print("  coda: " + r)
if core_ore is not None:
    print(f"consuntivo: {float(core_ore):.3f} core-ore, 0 GPU-ore")
print(f"controlli: {riusciti} riusciti, {falliti} falliti")
sys.exit(1 if falliti else 0)
