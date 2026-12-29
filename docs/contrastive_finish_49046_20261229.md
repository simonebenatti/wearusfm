# Linea 3 · C0, InfoNCE e Rank-N-Contrast fino a 49.046

**29/12/2026 · REVIEW_REQUIRED.** Candidato eseguibile dopo review indipendente, vincolo pubblicato e controlli operativi. Il coordinamento GPT è l'unico operatore. Il via di Simone copre le cinque continuazioni. La chat scientifica prepara questo pacchetto. Nessun altro operatore invia job. [Decisione](decisioni.md) · [spazio, scadenze e coda](contrastive_finish_storage_20261229.md) · [preventivo](../results/infra/contrastive_targets_20261118/finish_49046_20261229/estimate.json).

## Cosa cambia e cosa resta fermo

L'estensione del [16/12](contrastive_49046_handoff_20261216.md) richiedeva che il primo passo di C0 a 19.619 provenisse dallo stesso deploy delle altre prosecuzioni. Quel tentativo, 110748, ha fallito. Anche il suo archivio pre-decay sarebbe il genitore sbagliato. Mai usare 110748, il suo checkpoint a 33.000 o un nuovo C0 prima di 39.237. Le ricette CN e CR erano già utilizzabili. Occorre sostituire i riferimenti operativi, provare la nuova catena, ripetere i controlli d'ingresso e verificare i limiti dopo le attese sui dati del 17/12.

La sola base C0 è il recupero 474339, completato il 29/12 in 20.512 s, da 67014911. Deploy `a18fe524e3d2d3c41497c6055db9ae61dbd884b5`, review `e0b93111ddb23f11191ba0d61e37b3a937cdebf9`, [prove di Claude](https://github.com/simonebenatti/wearusfm/commit/b2ffbd70cbac7bf6f851f88ed0868de8f4838dfe), [riscontro indipendente](https://github.com/simonebenatti/wearusfm/commit/8548c7c812950c29bbf3f588567c23494cfa873a). Ricevuta `8cf9618ff3eb364c9ce070ba65eda66814d91b7adb73e29ff038888eaef56ea6`, checkpoint corrente e pre-decay `90d1237b8ddfbfd51eece3f3f281436eaf1f3bd2d94d6a9920741b1550127805`. Le [impronte dei genitori](../results/infra/contrastive_targets_20261118/finish_49046_20261229/parents/) includono la prova a 19.619. Il riscontro sul prefisso di 110748 non dimostra l'identità di due checkpoint né individua la causa a monte del rallentamento.

Il [controllo del coordinamento](../results/infra/contrastive_targets_20261118/finish_49046_20261229/preflight_coordinamento.json), SHA-256 `b17eef52fe9f596b4f4c84fc9f29d8e39cc511bed6f041e6db730e62336c264e`, è una fotografia delle 11 circa fuori dall'inventario scientifico. Risultano 159 file verificati su sette archivi WORK, sette ricevute, accounting positivo, nove collegamenti e sette ingressi. Restano 63,89465 GiB su WORK, 40,3075 netti senza ancora scontare i byte già imputati a DELTA 513183, allora in attesa. Mantenere 40 GiB netti. Confermare la sospensione degli scambi per la tranche, oppure la loro chiusura e il ricontrollo delle nove cartelle. Non basta la presenza di DELTA. Rileggere [tutti i vincoli](contrastive_finish_storage_20261229.md) prima del checkout e di ciascun invio.

Identiche ricette T100-G 30M RMS100/fast125, obiettivi e pesi, seme, input, profilo numerico, EMA, ordine del loader, frequenze di salvataggio e diagnostiche, schedule WSD originario da 49.046 con confine 39.237. Nessuna riscelta in base ai punteggi. Quattro rank su un nodo, sei worker per rank e `neutral_backward_v1`. Impronta dei sorgenti di training `3227df877ac9028b27822985e0bc2d713ec4c0656377d07bf35cdfbcfff55151`. L'identità storica della famiglia resta in `campaign`, quella operativa in `finish_campaign`. Il controller cambia l'ammissione dei genitori, il controllo dei dati e il monitoraggio per dose. Restano il confronto dei gruppi DDP, le prove di neutralità, la verifica dell'intero prefisso e la continuità dello stato. Esclusi ripartenze, rilanci, valutazioni e confronti a valle.

## Piano e costo incrementale

| Cella | Genitore | Aggiornamenti | Stima sui tempi reali, GPU-ore | Walltime | GPU-ore richieste | Ore locali richieste |
|---|---|---:|---:|---:|---:|---:|
| checkout | deploy verificato | 0 | 0 | 00:04 | 0 | 0,2667 |
| C0-49046 | 474339 | 9.809 | 11,395 | 05:30 | 22 | 176 |
| CN-39237 | 21714 | 19.619 | 24,508 | 10:50 | 43,3333 | 346,6667 |
| CR-39237 | 21716 | 19.619 | 25,527 | 10:35 | 42,3333 | 338,6667 |
| CN-49046 | CN-39237 | 9.809 | 12,254 | 05:30 | 22 | 176 |
| CR-49046 | CR-39237 | 9.809 | 12,763 | 05:20 | 21,3333 | 170,6667 |
| Totale | | 68.665 | 86,447 | | **151** | **1.208,2667** |

[Calcolo riproducibile](../results/infra/contrastive_targets_20261118/finish_49046_20261229/estimate.py). Secondi per aggiornamento calcolati sull'intero tempo allocato effettivo del segmento più recente, inclusi i suoi costi fissi. C0 20.512/19.619, CN 16.435/14.618 e CR 17.118/14.618. Proiezione 86,446865 GPU-ore e 691,574923 ore locali. Con i benchmark 99,052799 e 792,422392. Aggiungere per prudenza cinque preparazioni da 266 s come quella osservata costa al più altri 1,478 GPU-ore in questo scenario, entro i limiti. Con risorse simultanee e senza coda la catena più lunga è CR, circa 9 h 34 prima di scansioni e controlli fra le fasi. Se tornano i 2,325 s per passo di 110748 servirebbero 177,38 GPU-ore e sforerebbero tutte le celle. Il margine non garantisce il completamento.

Il massimo richiesto coincide con le cinque quote residue del piano da 194,67 GPU-ore, con un checkout separato da 4 CPU e 2 GiB. Su ciascuna GPU si impegnano 8 ore locali per ora, 32 CPU e 240 GiB per nodo. Con 6 min di margine contabile per job si arriva a 153 GPU-ore e 1.224,666667 ore locali. Tentativo fallito, recupero e loro checkout hanno consumato 59,651111 e 477,281111. Sommando le nuove richieste si arriva a 210,651111 e 1.685,547778. Sommando invece tutte le richieste, incluse le precedenti, 271,333333 e 2.171,466667. Il tetto separato di recupero era 76,67 GPU-ore. Non riciclare margine, tempo inutilizzato o celle scadute. Il consuntivo a 19.618 resta separato.

## Review e pubblicazione

Claude controlla il diff dal candidato di recupero `4ef65e40bed8e9edf4e8c453d82892a9fae5e28a` al nuovo commit. Verificare soprattutto le tre impronte dei genitori a 19.618 e il recupero a 39.237, la portabilità della prova di 19.619, il filtro a 39.238, l'identità del trainer, l'orario, l'indipendenza degli ID, il tetto, lo spazio e il blocco delle vecchie vie d'invio. I blocchi storici valgono solo come provenienza. Rieseguire dal candidato pulito con il Python del progetto.

```bash
git rev-parse HEAD
bash -n scripts/slurm/finish_49046.sbatch
PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo0 ~/.venvs/wearusfm-tok/bin/python -B -m pytest -q -p no:cacheprovider tests/cpu/test_contrastive_c0_*.py tests/cpu/test_contrastive_extension_*.py tests/cpu/test_contrastive_finish_*.py --tb=short
python3 -B scripts/release/finish_submit.py matrix
python3 -B scripts/release/finish_review.py describe
```

Solo con verdetto favorevole riportare l'output integrale di `describe` una sola volta in `docs/reviews/claude_review_contrastive_finish_49046_20261229.md` sul ramo `worktree-claude-training-engine` oppure `claude/scaling-49046-ops-20261123`, pubblicare e comunicare lo SHA completo. Nessun invio da parte del revisore. Solo il coordinamento, da un proprio worktree pulito sul candidato esatto, può poi eseguire il vincolo. Usare un ramo dedicato. Verificare prima che i riferimenti siano liberi, mai forzare un aggiornamento.

```bash
git fetch origin worktree-claude-training-engine claude/scaling-49046-ops-20261123
test "$(git rev-parse HEAD)" = "$CANDIDATE"
python3 -B scripts/release/finish_review.py bind-review "$REVIEW_SHA"
PIN=results/infra/contrastive_targets_20261118/finish_49046_20261229/release_binding.json
git add "$PIN"
git commit -m "Linea 3, vincolo della review per le cinque continuazioni" -- "$PIN"
DEPLOY=$(git rev-parse HEAD)
python3 -B scripts/release/finish_review.py check
git push origin HEAD:refs/heads/codex/contrastive-finish-release-20261229
git ls-remote origin refs/heads/codex/contrastive-finish-release-20261229
git push leonardo HEAD:refs/heads/deploy/contrastive-finish-20261229
git ls-remote leonardo refs/heads/deploy/contrastive-finish-20261229
```

Verificare che entrambe le punte corrispondano a `DEPLOY`, figlio con un unico file nuovo. Qualunque errore interrompe la procedura.

## Sequenza riservata al coordinamento

1. Confermare la finestra storage e tutti i controlli del [piano operativo](contrastive_finish_storage_20261229.md). Sui due remoti e nel ledger controllare anche gli ID storici, le code, le directory di destinazione e i log. ID `CONTRAST-FIN-<cella>-20261229`, nessuna prenotazione precedente. La campagna `contrastive-finish-20261229` ha un checkout nuovo. Scadenza checkout 03/01 alle 23:30, pre-decay 04/01 alle 23:30, decay 05/01 alle 23:30 CET, prima della fine conto del 07/01/2027.
2. Avviare il solo checkout e attenderne `COMPLETED 0:0`, messaggio di pronto, SHA completo, albero pulito e in sola lettura. Validare separatamente tutte le celle ammesse. Preparare prima C0-49046 e poi CN-39237 e CR-39237 nello stesso giro se quota, I/O e coda lo permettono. Il primo aggiornamento C0 al 19.619 è già certificato.
3. Per CN-49046 e CR-49046, ciascun genitore dello stesso braccio deve avere `COMPLETED 0:0`, `PASSED`, e archivio verificato. C0-49046 deve avere il primo aggiornamento `FIRST_UPDATE_VERIFIED` a 39.238 e risultare `RUNNING 0:0` oppure completato con successo e ricevuta valida. Controllo sul login e sul nodo, quattro profili, quattro ricevute, layout, prefisso e ID. Se incompleto attendere senza inviare. Nessuna dipendenza dal punteggio o dalla fine dell'altro contrastivo. Nessuna cella residua è accodabile con il solo `afterok`, poiché è obbligatorio validare i file reali prima dell'invio.

**Su Leonardo per ogni GPU** dopo il checkout. In una shell pulita impostare `DEPLOY` e `CELL`. Salvare soltanto il JSON di stdout dell'ultimo comando in un file esterno al checkout, riportato sul Mac come `LOGIN_JSON`. Tenere separati stderr e moduli.

```bash
set -eo pipefail
export CODE_DIR="$WORK/wearusfm_campaigns/contrastive-finish-20261229" EXPECTED_SHA="$DEPLOY"
module purge >&2
module load profile/deeplrn >&2
module load cineca-ai/4.3.0 >&2
source "$WORK/venv_wearusfm/bin/activate"
source "$CODE_DIR/scripts/slurm/lib_code_dir.sh"
code_dir_setup >&2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DIST_INIT_BARRIER=1
python3 -B scripts/release/finish_review.py check >&2
python3 -B scripts/release/finish_49046.py run "$CELL" --validate-only
```

Verificare manualmente braccio, entrambi gli SHA, `recipe_valid=true`, `release_valid=true`, `execution_started=false`, numero e impronte del genitore, dose e prova del primo decay ove richiesta. La validazione rilegge l'archivio e non avvia il trainer. Altri due comandi, nello stesso ambiente, verificano il primo passo di C0 e gli archivi a fine fase.

```bash
python3 -B scripts/release/finish_49046.py first-update C0-49046
python3 -B scripts/release/finish_49046.py verify-archive "$CELL"
```

**Sul Mac, per ogni invio incluso checkout**, leggere la lista dei prerequisiti dal ledger. Per il checkout usare `CELL=checkout`. Per gli altri usare la cella ammessa e appena validata.

```bash
python3 -B scripts/release/finish_submit.py requires "$CELL" --sha "$DEPLOY"
```

Usare il valore esatto di `sacct_ids` come `IDS` su Leonardo. Raccogliere soltanto le righe seguenti nel file `SACCT_FILE` sul Mac, al di fuori del checkout e da meno di 300 s.

```bash
sacct -n -X -P -j "$IDS" -o JobIDRaw,JobName,State,ExitCode
```

Preparare sul Mac una sola cella per volta.

```bash
if [ "$CELL" = checkout ]; then
  python3 -B scripts/release/finish_submit.py command checkout --sha "$DEPLOY" --accounting "$SACCT_FILE"
else
  python3 -B scripts/release/finish_submit.py command "$CELL" --sha "$DEPLOY" --accounting "$SACCT_FILE" --validation "$LOGIN_JSON"
fi
```

`command` chiama `python3 /Users/simonebenatti/dev/wearusfm/scripts/mac_launcher_command.py WORKTREE SHA -- python3 scripts/submit_job.py ...` e prepara soltanto. Verificare ID, pin, `--agente gpt`, limiti, scadenze e `TORCH_DIST_INIT_BARRIER=1` per le GPU. Passare al comando di esecuzione solo i campi restituiti `cmd` e `workdir`. Un tentativo per ID. Tenere separati preparazione, invio e raccolta. Registrare ricevuta e partenza, riscontrando ledger, squeue e sacct. Con rifiuto, timeout o stato ambiguo, riconciliare prima ID e commento, mai un secondo invio.

## Sul nodo e alla chiusura

Il nodo verifica risorse, ricevute, stato e impronte dei genitori reali, poi rilegge le intestazioni di 53.120 array e i metadati di 18.972 sessioni (17.074 con posa). Le aperture possono aggiornare l'ultimo accesso. L'impronta confrontata con il recupero copre percorsi, metadati e intestazioni, senza attestare tutti i byte di ogni segnale. La preparazione, compresa la copia su SCRATCH e la prova a secco, si sottrae al walltime con 300 s riservati alla chiusura. Se restano meno secondi della stima prudenziale per gli aggiornamenti, fermarsi prima del training. Il recupero ripristina modello, teacher, ottimizzatore, stato del flusso, RNG per rank e stato contrastivo, inclusa la coda. Verificare il passo al confine, i gruppi di riduzione e le ricevute prima e dopo il backward neutro.

Output in `$SCRATCH/wearusfm_runs/contrastive-finish-20261229/{runs,control}/<cella>`, log `$SCRATCH/wearusfm_runs/%x_%j.{out,err}`. Se manca la cartella di controllo leggere anche stderr e contabilità. Verificare la preparazione se manca `input_check.json` dopo 45 minuti. Il monitor segnala silenzio per 180 s, errori di lettura e proiezioni oltre il limite da 500 aggiornamenti. I segnali sono consultivi. Con silenzio persistente o due proiezioni oltre il tempo a distanza di 5 minuti, informare il coordinamento, sospendere ulteriori invii potenzialmente coinvolti e sottoporre a Simone l'eventuale arresto. Nessuna cancellazione automatica.

Richiedere accounting positivo, ricevuta `PASSED` identica fra SCRATCH e WORK, archivio in `$WORK/wearusfm_runs/archive/contrastive-finish-20261229/<braccio>/<passo>`. Verificare copie e stato del checkpoint corrente e di `checkpoint_predecay.pt` o `checkpoint_postdecay.pt`, config, metriche, summary, rilascio, osservazioni e impronte. Conservare separatamente anche i sei file diagnostici del trainer, `progress.jsonl`, log, contabilità, prove e ricevute. Registrare costi richiesti, effettivi e margine. Un archivio incompleto o una difformità bloccano quel braccio secondo G-1. Possibili guasti comuni bloccano ulteriori invii fino a diagnosi. Non riaprire un ID, né far partire valutazioni con questa consegna.
