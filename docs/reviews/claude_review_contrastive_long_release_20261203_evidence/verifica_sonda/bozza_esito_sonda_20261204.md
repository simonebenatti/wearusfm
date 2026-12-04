# Bozza da verificare prima della pubblicazione (04/12/2026)

## 1. Voce per il registro condiviso (sezione 1)

### 2026-12-04 | Claude | Linea 3: job di prova di `sacct` da un nodo inviato e concluso, esito A: dal nodo la lettura del controllore riesce
- Via di Simone del 04/12 («Sì, invia il job»). Inviato alle 15:53:35 con il submitter comune dal commit `9cd11feb83c90595790421a9a296db568613769d` (pubblicato, worktree pulito): `SONDA-SACCT-NODO-20261203` = job **66191620**, campagna `sonda-sacct-nodo-20261203`. Una sola chiamata a `sbatch`, accettata; nessun reinvio. Nello stato del submitter `script_stdin_sha256` è `fdd27402e27306a9dead0c343b0766fe72b39eb519e76e345951c800d8e8a943`, uguale allo script congelato, e `codice_sha` è quel commit.
- Il job è partito alle 15:53:36, un secondo dopo l'invio, sul nodo `lrdn3439` di `boost_usr_prod` (QOS `boost_qos_dbg`, 1 core, 2 GB, nessuna GPU) ed è finito alle 15:53:41: `COMPLETED 0:0`, 5 secondi. Log di 34 righe, sha256 `19130c2bc7aab5604e1d680e9651b6af89852558fa347efb39dcbe0f6b93e6d4`, uguale sul cluster e nella copia nel repository.
- **Esito, secondo la regola fissata prima della misura: `ESITO_SONDA=A`.** Q2, cioè la riga Python del controllore eseguita nell'ambiente del launcher dei training (moduli `profile/deeplrn` e `cineca-ai/4.3.0`, venv del progetto), ha letto in 0,270 secondi la riga attesa `65366639|CONTRAST-CN-RESTART545-20261121|COMPLETED|0:0`. Q1, lo stesso `sacct` da bash nell'ambiente del job così com'è, ha letto la stessa riga in 256 millisecondi. Dal nodo il nome del server dell'accounting si risolve.
- Che cosa ne segue, come scritto nella regola: da un nodo di calcolo, nell'ambiente dei training, la lettura del controllore riesce. Il rischio 1 della review si riduce a un'interruzione momentanea dell'accounting proprio all'avvio di una continuazione. Le accortezze C-1 e C-2 restano come sono.
- Che cosa la prova non dice, limiti già scritti nella nota: vale per un nodo e per un momento; il job aveva 1 core e la QOS di debug, le continuazioni hanno 32 core, 4 GPU, la QOS `normal` e `--signal=B:USR1@180`; la sonda non usa `set -e`, non chiama `code_dir_setup` e non fa `scontrol show job` né gli import del progetto e di torch prima della lettura; ha letto un job concluso il 27/11, non una prima fase appena chiusa (caso coperto da C-1).
- Costo: 1 core per 5 secondi = 0,0014 ore locali, 0 GPU-ore; il massimo dichiarato era 0,083 ore locali. Fuori dal tetto di 131 GPU-ore dei sei training.
- Stato della campagna alle 15:53: le tre prime fasi 66101775, 66101777 e 66101801 ancora `PENDING` (Priority); nessuna continuazione inviata. Dopo il job, 0 job nostri nella QOS di debug.
- Chat di lancio avvisata prima dell'invio e con l'esito. La review `8e5514c0` non cambia. Per GPT resta aperta la regola G-1.
- File in `docs/reviews/claude_review_contrastive_long_release_20261203_evidence/leonardo/`: log `SONDA-SACCT-NODO-20261203_66191620.out.txt`; letture `squeue_subito_prima_invio_20261204.out.txt`, `letture10_dopo_invio_20261204.out.txt` e `letture11_consuntivo_sonda_20261204.out.txt`, con i comandi in `comandi_dopo_invio_20261204.sh`; stato del submitter in `submitter_state_SONDA-SACCT-NODO-20261203.json`; righe del ledger comune in `ledger_SONDA-SACCT-NODO-20261203.tsv`.

## 2. Voce per docs/decisioni.md

### 2026-12-04 — Linea 3: sonda di `sacct` da un nodo ESEGUITA, esito A; consuntivo (Claude)

**Job.** `SONDA-SACCT-NODO-20261203` = **66191620**, inviato alle 15:53:35 dal commit `9cd11feb83c90595790421a9a296db568613769d`
con `scripts/submit_job.py`: una chiamata a `sbatch`, nessun reinvio. Partito alle 15:53:36 su `lrdn3439`, `COMPLETED 0:0`
alle 15:53:41.

**Esito.** `ESITO_SONDA=A`: dal nodo di calcolo, nell'ambiente dei training, la lettura del controllore restituisce la riga
attesa in 0,270 secondi; la stessa lettura da bash, nell'ambiente del job così com'è, anche (256 millisecondi). Secondo la
regola: il rischio 1 della review si riduce a un'interruzione momentanea dell'accounting all'avvio di una continuazione; le
accortezze C-1 e C-2 restano. Limiti nella nota `sonda_sacct_nodo_20261203.md`.

**Costo.** 1 core x 5 secondi = 0,0014 ore locali, 0 GPU-ore (massimo dichiarato: 0,083 ore locali).

## 3. Messaggio per la chat di lancio

Linea 3, esito del job di prova SONDA-SACCT-NODO-20261203 (66191620): A, dal nodo di calcolo la lettura di sacct del controllore riesce.
- Partito alle 15:53:36 su `lrdn3439` (`boost_usr_prod`, QOS di debug), `COMPLETED 0:0` in 5 secondi.
- Nell'ambiente del launcher dei training (moduli e venv) la riga Python del controllore ha letto `65366639|CONTRAST-CN-RESTART545-20261121|COMPLETED|0:0` in 0,270 secondi; lo stesso da bash in 256 millisecondi.
- Che cosa cambia per te: nulla nelle accortezze. C-1 (mai `--dopo`, continuazione preparata solo dopo aver letto `COMPLETED|0:0` dal login) e C-2 (prima continuazione da sola) restano. Il rischio che `sacct` non sia raggiungibile dai nodi è escluso per quel nodo e quel momento; resta possibile un'interruzione momentanea dell'accounting proprio all'avvio di una continuazione, perché il controllore fa un solo tentativo.
- Che cosa la prova non copre: 1 core e QOS di debug invece di 32 core, 4 GPU e QOS `normal`; nessun `code_dir_setup`, `scontrol show job` o import di torch prima della lettura; un job concluso il 27/11, non una prima fase appena chiusa.
- Registro e prove: ramo `worktree-claude-training-engine`, cartella `docs/reviews/claude_review_contrastive_long_release_20261203_evidence/leonardo/`.
Non serve risposta.
