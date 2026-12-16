# Linea 3 · Valutazione dei tre teacher a 19.618 passi

**16/12/2026 · REVIEW_REQUIRED.** Candidato sul ramo `codex/contrastive-target-windows-20261118`. Claude «0- leggi le tabelline» gestisce review, deploy, invii, verifica e raccolta. GPT prepara la valutazione e interpreta i risultati. Il [piano eseguibile](../results/infra/contrastive_targets_20261118/evaluation_19618_20261216/plan.json) riporta sorgenti e riferimenti con SHA-256, 31 allocazioni, dipendenze, tempi e preventivo. SHA-256 del piano `4d7dd9ab91763f6669694d70617ecfeff08ef805b62b460eea980287a8df0cf9`. Il comando di preparazione richiede la review di questo candidato e i tre genitori autentici. Nessun job di questa valutazione è stato inviato da GPT.

**Prima lettura.** Appena sono pronte le tre ridge, pubblicare `analysis/pose-report/report.md` e `report.json`. Si confrontano la dinamica e l’errore degli angoli nei 15 utenti di validazione. Non assegnare preferenze e non cambiare pesi, ricette, selezioni o training sulla base di questa lettura. L’esito congiunto arriva dopo le sonde, in `analysis/joint/report.md` e `report.json`.

## Perimetro e prove d'ingresso

| Elemento | Riferimento immutabile e controllo |
|---|---|
| Protocollo | [Confronto, sezioni 6–7](https://github.com/simonebenatti/wearusfm/blob/0efdc29c9f1806fe3df4381321a5415b85e30cfb/docs/contrastive_comparison_protocol_20261116.md), [emendamento RMS100/fast125](https://github.com/simonebenatti/wearusfm/blob/fbfde797b48644744c36547533acf0e8a7793535/docs/contrastive_targets_amendment_20261118.md), [piano della coorte](https://github.com/simonebenatti/wearusfm/blob/fbfde797b48644744c36547533acf0e8a7793535/results/infra/contrastive_targets_20261118/plan.json), [comparatore v2](https://github.com/simonebenatti/wearusfm/blob/c680e95debad465262d431b18c352581b851696d/scripts/contrastive_compare.py). Le impronte di questi file sono controllate in ciascuna cella. |
| Ammissibilità | [G-1 a 214a11bd](https://github.com/simonebenatti/wearusfm/blob/214a11bd38e04bd1c9a56e28d00471fe78f93859/docs/contrastive_long_release_20261203.md), [firma del 04/12](https://github.com/simonebenatti/wearusfm/commit/683c3789bfd2e78db77fd81e565806d79ef8419d), [riscontro di anteriorità](https://github.com/simonebenatti/wearusfm/commit/a4fc1f730df6ccca4926970be92040f521c20dea). Solo tre bracci validi. Se uno manca, applicare G-1 prima di qualunque estrazione. Rinuncia, rifacimento o variante a due richiedono un passaggio separato. |
| Origine | [Training 08f92811](https://github.com/simonebenatti/wearusfm/commit/08f9281177517a81c6564e59b2cdb7667507ebe6) e [registro bbe7618f](https://github.com/simonebenatti/wearusfm/commit/bbe7618fada35a31188db9c38ca145b18de49315). C0 senza termine contrastivo, CN InfoNCE, CR Rank-N-Contrast. Stesso 30M T100-G, EMA congelata, seme e ricette registrati. |
| Indipendenza | Unica dose valutata 19.618. Gli archivi a 5.000 provano la provenienza. La valutazione è indipendente dai checkpoint e dagli esiti a 39.237 e 49.046, senza dipendenze SLURM da quei job. Sono esclusi pretraining e fine-tuning. |

| Braccio | Fase a 5.000, solo provenienza | Genitore da valutare | Evidenza nel ramo scientifico al confezionamento |
|---|---:|---:|---|
| C0 | 66101775 | 67014911 | Entrambe le ricevute, finale PASSED e COMPLETED 0:0 |
| CN | 66101777 | 21714 | Prima fase, acquisire la ricevuta finale da WORK |
| CR | 66101801 | 21716 | Prima fase, acquisire la ricevuta finale da WORK |

Le quattro impronte già note sono nel [vincolo di review](../scripts/release/eval19618_binding.py). Le due mancanti si fissano sul Mac alla review a partire dai byte originali. I casi sintetici dei test restano confinati alle cartelle temporanee. La cella CPU `g1` confronta tutte le sei righe di accounting e rilegge gli archivi su WORK. Per ogni fase controlla job, `COMPLETED 0:0`, identità della release, `PASSED` senza errori, impronte di tutti i file, configurazione, dose, profilo numerico e O-A. Verifica anche O-B a 5.000, la catena checkpoint/riepilogo, O-C a 19.618 e i tre checkpoint con la funzione del training. Le release storiche riportano `phase` uguale a `initial` o `resume`. Il passo è nelle ricevute e nei dati salvati. Verificare anche la corrispondenza delle copie di fase SCRATCH/WORK in raccolta. Un fallimento interrompe l’ammissione dell’intera matrice. I risultati parziali restano materiale per la diagnosi.

## Che cosa misura la prova

1. **Estrazione.** [Estrattore](../scripts/release/eval19618_extract.py) sul teacher EMA, caricamento stretto del modello completo, controllo degli hash prima e dopo il caricamento, rimozione dei soli quattro tensori del proiettore, verifica dei pesi rimasti e congelamento. Si preservano GELU, supporto 100 ms, passo 25 ms e guadagno del checkpoint. Si usano la modalità di inferenza storica della posa in FP32 e quella di classificazione in bf16 con decoder. Il training rimane immutato. Le cache della posa mantengono il tempo. Le sonde leggono `x_pool` a 768 dimensioni. Identità e ordine di righe, sessioni, bersagli, maschere, soggetti e fold devono corrispondere al riferimento pertinente.
2. **Posa prioritaria.** [Lettore](../scripts/release/eval19618_pose.py) istantaneo sulla media dei 64 latenti per patch, 384 dimensioni. Stesse 200 registrazioni di 40 utenti train, due fold con utenti disgiunti, stessa procedura di selezione di α e refit sul train, 15 utenti separati per la validazione. Stesso supporto a 160 patch per finestra e 20 giunti. `E_dyn` divide la somma degli errori quadratici centrati per la somma delle variazioni dei bersagli nelle finestre dinamiche. Più basso è meglio. Riportare anche correlazione centrata, varianza predetta/reale, MAE in radianti e separazione livello/dinamica. I dettagli dei gruppi statico e complessivo sono nel JSON. Il report rilegge coefficienti, predizioni e dati di validazione, verifica le statistiche e genera il bootstrap indipendentemente dalle sonde.
3. **Classificazione.** [Sonde](../scripts/release/eval19618_class.py) con standardizzazione e regressione logistica bilanciata su quattro fold per dataset. Griglia C da 0,001 a 100 per potenze di dieci, sei candidati e refit sul solo train, a parità si preferisce C minore. L-BFGS, seme 0, tolleranza 1e-4, massimo 12.000 iterazioni. Cinque dataset × quattro fold × sette fit × tre bracci = **420 fit**, aggregati da 15 job. Controllare gli avvisi, le iterazioni e le predizioni fuori campione. Il processo dei fit separato mantiene il contesto storico a otto thread (Python 3.11.6, NumPy 1.26.4, SciPy 1.12.0, scikit-learn 1.4.1.post1, OpenBLAS SkylakeX). La verifica del contesto include le librerie numeriche. La balanced accuracy usa i conteggi aggregati per classe.
4. **Lettura congiunta.** Il comparatore originale verifica supporto, corrispondenza dei checkpoint tra compiti, predizioni e audit. Confronti appaiati CN−C0, CR−C0, CN−CR e verso inverso del diretto con gli stessi ricampionamenti. Primarie `E_dyn`, P1 (DB2/DB3/DB6 pesati 8/13, 3/13, 2/13), EPN612. UCI e P2 (metà EPN612, metà UCI) descrittivi. Il vantaggio della posa vale 100 × (1 − errore primo / errore secondo) in ogni replica. Per la classificazione vale la differenza in punti percentuali. La posa congiunta deve riprodurre le stime, le repliche identificate dall’impronta e gli intervalli del rapporto autonomo.

Si mantengono 100.000 ricampionamenti appaiati per utente o per soggetto entro dataset, seme 20261116, IC 95% descrittivi e IC simultanei nominali 99,4444% su nove contrasti. La soglia utile è 2% di riduzione di `E_dyn` o 0,5 punti nella classificazione, con limite inferiore positivo. Per la non inferiorità servono limiti inferiori sopra −2% e −1 punto rispettivamente. Equivalenza, profili e confine a tre errori standard Monte Carlo seguono il comparatore congelato. Se la selezione ridge resta al bordo o la convergenza di un fit è irrisolta si sospende il giudizio congiunto. Un job riuscito da solo non attesta un beneficio. Niente graduatoria da una media dei compiti.

**C0−T100-G storico** è un confronto descrittivo a parità di lettore e supporto. Per la posa usa le statistiche per utente. Per la classificazione usa le impronte delle righe, delle etichette, dei soggetti e dei fold e i conteggi per soggetto e classe archiviati, senza richiedere i vecchi NPZ. Le finestre dei target log-RMS e spettro rapido sono cambiate da 25/50 a 100/125 ms insieme all’infrastruttura. La differenza non identifica una singola causa. Un seme per braccio, dati di sviluppo già osservati, supervisione di posa e soggetti P1 già nel pretraining limitano la generalizzazione. Gli intervalli descrivono l’incertezza fra utenti a checkpoint fissi.

## Preventivo autonomo

Le **194,67 GPU-ore richieste per proseguire il training** restano interamente separate. Questa matrice è una proposta con un proprio tetto. Registrare il riferimento al via per la valutazione prima del deploy. Il via sul solo training riguarda quel perimetro. Il via alla valutazione copre la catena entro il tetto, senza ulteriori consensi per le singole celle.

| Fase | Job | GPU-ore stimate | GPU-ore richieste | Ore locali stimate | Ore locali richieste | Margine GPU / locali |
|---|---:|---:|---:|---:|---:|---:|
| Posa, inclusi checkout e G-1 | 9 | 1,6375 | 3,00 | 14,2756 | 43,9333 | 0,30 / 5,60 |
| Classificazione e rapporto congiunto | 22 | 2,3783 | 5,25 | 64,0333 | 139,00 | 0,60 / 17,00 |
| **Totale** | **31** | **4,0158** | **8,25** | **78,3089** | **182,9333** | **0,90 / 22,60** |

Le ore locali comprendono i core allocati nei job GPU. Le richieste corrispondono ai walltime, con riserva contabile ulteriore di 360 s per job. Inviluppo **9,15 GPU-ore e 205,5333 ore locali**. Nessun recupero, nuovo training, altra dose o attività storage compresi.

| Cella | Risorse per job | Stima, secondi | Massimo, minuti |
|---|---|---:|---:|
| checkout | 4 CPU, 2 GiB | 21 | 4 |
| g1 | 2 CPU, 30 GiB | 120 | 20 |
| pose × 3 | 1 GPU, 8 CPU, 100 GiB | 1.965 | 60 |
| ridge × 3 | 8 CPU, 30 GiB | 155 | 45 |
| pose-report | 2 CPU, 30 GiB | 94 | 30 |
| p1 × 3 | 1 GPU, 8 CPU, 100 GiB | 1.015 | 45 |
| p2 × 3 | 1 GPU, 8 CPU, 100 GiB | 1.839 | 60 |
| fit db2-01, db2-23, db3, db6, p2 per braccio | 8 CPU, 30 GiB | 1.643 / 1.701 / 599 / 1.095 / 1.688 | 60 / 60 / 30 / 30 / 60 |
| joint | 2 CPU, 30 GiB | 300 | 30 |

- **Tempi GPU.** [Consuntivo T100-G](../results/infra/tokenizer_evaluation_20261103/completed_19618/extraction_resources.json) 63491945/47/48, 1.729/895/1.688 s. [T100-LQ](../results/infra/logsquare_evaluation_20261107) 63772648/49/50, 1.845/832/1.719 s. Stima per estrazione pari al maggiore più 120 s. Ogni estrazione misura prima sulle stesse entrate di training del [benchmark storico](../results/infra/logsquare_inference_20261105/completed/receipt.json), due riscaldamenti e sei misure sincronizzate. Il benchmark confronta i tempi con T100-L, mentre il confronto scientifico usa T100-G. Servono tutti i gruppi, senza sostituzioni. Dato ρ massimo dei rapporti delle medie per gruppo, si prosegue se `ceil(tempo dall’ingresso nell’estrattore) + ceil(1,25 × max(1, ρ) × storico più lento) + 180` rientra nei secondi assegnati. Misura inclusa nella stessa allocazione.
- **Tempi CPU.** Riferimento LQ di 19 + 15 + 61 s per validazione, benchmark e ridge, 34 s per il rapporto, più 60 s per job consolidato. La ridge verifica sui dati train il tempo già speso più la stima conservativa di `required_ridge_seconds` prima del fit. [Fit T100-G](../results/infra/tokenizer_evaluation_20261103/probe_cpu_19618/resources_fit_aggregate.json) più 60 s. Per ogni gruppo di fold richiedere anche 1,5 volte il massimo storico più 120 s entro il tetto. L-BFGS può iterare diversamente. Checkout, G-1 e joint sono stime operative, con G-1 e joint ancora da misurare su questa matrice.
- **Tempo a parete dal checkout**, una sola cella CPU per volta. Con 1/2/3 GPU indipendenti e senza coda il rapporto posa richiede circa 1 h 45 / 1 h 12 / 44 min e il congiunto 7 h 39 / 7 h 06 / 6 h 33. A tre GPU, se ogni job attende 30 min dopo i prerequisiti con attese sovrapponibili, diventano 3 h 14 e 9 h 56. Con 6 h di attesa diventano 30 h 44 e 48 h 26. Massimi dei soli tempi richiesti a tre GPU 4 h 09 e 16 h 39. Serializzando tutto, 6 h 09 e 23 h 54. Code, verifiche manuali, scambi e indisponibilità non hanno un limite garantito.
- **Spazio e quota.** Le 21 cache (6 posa e 15 classificazione) sono stimate da LQ a 16.372.079.436 byte, 15,25 GiB. Lasciare almeno 24 GiB su SCRATCH e 5 GiB su WORK per valutazione, checkout, rapporti, predizioni, ricevute e log, oltre a 20 e 15 GiB rispettivamente per il training, alla conservazione e alle altre scritture. La [lettura del 16/12](https://github.com/simonebenatti/wearusfm/blob/d4972eebb0f58533d9be9bb494189d6d933c1bbe/docs/contrastive_49046_plan_20261216.md#vincoli-prima-del-primo-invio) indica circa 131 GiB liberi di progetto prima delle copie, 637.973 ore locali residue e 155.745 mensili prima degli impegni. Sono indicazioni storiche. Rileggere `saldo -b`, `lfs quota -hp 20147512 "$WORK"`, quota utente e spazio effettivo su SCRATCH, code, reservation e manutenzione prima degli invii.

## Consegna a Claude

### 1. Review sul Mac

Rivedere il diff da `d4972eebb0f58533d9be9bb494189d6d933c1bbe` al candidato esatto della valutazione. Usare lo SHA di ciascuna campagna anche dopo un avanzamento del ramo. Controllare [piano](../scripts/release/eval19618_plan.py), [vincolo](../scripts/release/eval19618_binding.py), [controller](../scripts/release/eval19618_jobs.py), [launcher](../scripts/slurm/eval19618.sbatch), tre moduli scientifici e quattro file di test. Rigenerare il piano su stdout, confrontarlo con Git e rifare le prove.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts
PY="$HOME/.venvs/wearusfm-tok/bin/python"
AREA=results/infra/contrastive_targets_20261118/evaluation_19618_20261216
python3 scripts/release/eval19618_plan.py | cmp - "$AREA/plan.json"
python3 scripts/release/eval19618_jobs.py matrix
bash -n scripts/slurm/eval19618.sbatch
"$PY" -m pytest -q -p no:cacheprovider tests/cpu/test_eval19618_*.py \
  tests/cpu/test_contrastive_compare.py tests/cpu/test_tokenizer_pose_readout.py \
  tests/cpu/test_logsquare_pose_readout.py tests/cpu/test_tokenizer_evaluation.py \
  tests/cpu/test_logsquare_evaluation.py tests/cpu/test_tokenizer_probe.py \
  tests/cpu/test_logsquare_probe.py --tb=short
```

Superati 321 test locali, inclusi 100 dedicati (34 sul controller, 19 sulle estrazioni, 31 sulla posa, 16 sulla classificazione). Il caricamento stretto è stato provato su un teacher 30M inizializzato in locale. Le prove includono ricostruzione delle quattro release storiche con SHA identici, rifiuto di un genitore mancante, di un job incompleto e di un file alterato, verifica Git offline, controlli negativi del benchmark e 420 fit sintetici con il comparatore a 100.000 repliche. CUDA, dati reali e tempi di Leonardo restano da verificare.

### 2. Vincolo fra review, piano e checkpoint

Preparare sul Mac una cartella `PARENT_DIR` esterna al checkout. Si possono usare gli stessi tre originali già raccolti per altre verifiche di questi genitori, controllandone di nuovo gli SHA. Copiare senza riserializzare `$WORK/wearusfm_runs/archive/contrastive_targets_long_20261203/<braccio>/19618/phase_receipt.json` come `C0-19618.json`, `CN-19618.json`, `CR-19618.json`. Salvare come `parents.sacct` il solo stdout del primo comando. Verificare anche la seconda terna a 5.000.

```bash
sacct -X -n -P -j 67014911,21714,21716 -o JobIDRaw,JobName,State,ExitCode
sacct -X -n -P -j 66101775,66101777,66101801 -o JobIDRaw,JobName,State,ExitCode
```

Dal candidato pulito e pubblicato generare il blocco con `python3 scripts/release/eval19618_binding.py describe "$PARENT_DIR"`. Solo per review favorevole, inserire esattamente **una copia** del blocco completo in `docs/reviews/claude_review_contrastive_eval19618_20261216.md` sul ramo `worktree-claude-training-engine`. Indicare il riferimento di budget e il verdetto. Pubblicare e verificare lo SHA intero della review. Usare un ramo di deploy distinto basato sullo stesso candidato di valutazione. Il figlio aggiunge solo `release_binding.json` e vincola commit, piano, review e genitori. Se un riferimento o una cartella di destinazione sono già occupati, riconciliare prima di procedere.

```bash
git fetch origin worktree-claude-training-engine
python3 scripts/release/eval19618_binding.py bind-review "$REVIEW_SHA" "$PARENT_DIR"
PIN="$AREA/release_binding.json"
git add -- "$PIN"
git commit -m "Linea 3, review e tre genitori per la valutazione a 19.618" -- "$PIN"
DEPLOY=$(git rev-parse HEAD)
python3 scripts/release/eval19618_binding.py check
git push origin HEAD:refs/heads/claude/contrastive-eval19618-release-20261216
git ls-remote origin refs/heads/claude/contrastive-eval19618-release-20261216
git push leonardo HEAD:refs/heads/deploy/contrastive-eval19618-20261216
git ls-remote leonardo refs/heads/deploy/contrastive-eval19618-20261216
```

### 3. Finestra operativa e checkout separato

- Prima di ogni invio, incluso il checkout, attendere la conferma di entrambi gli scambi storage e del controllo delle nove cartelle. La [finestra concordata](https://github.com/simonebenatti/wearusfm/commit/59a79daf01fc08456fa5f005982962ddbfdb8db6) richiede tutta la coda utente vuota per gli scambi. Nessun nuovo job della valutazione durante quella finestra. Se scade, concordarne un’altra.
- Verificare la disponibilità degli input per code ed esecuzione prima del 22/12. Controllare [censimento](https://github.com/simonebenatti/wearusfm/commit/aa23e24e66756f674c45b0b822b6fdf43460d220), [piano di conservazione](https://github.com/simonebenatti/wearusfm/commit/64b17d0c810991f1ab4070a2b7674498cf4dd805), effettiva raccolta e accessibilità dai percorsi registrati, incluse sessioni di validazione, `emg2pose_pose/pose_stats.json`, NinaPro, EPN612 e UCI. La presenza di una copia altrove da sola non garantisce il percorso del lettore. Se la conservazione è incerta, sospendere e coordinarsi. Nessun cambio, rinfresco o spostamento dei dati rientra in questa consegna.
- La valutazione può procedere in parallelo ai training a 49.046 dopo i controlli comuni. Usare solo GPU residue, al più tre estrazioni simultanee, una per job, e una cella CPU per volta su `lrd_all_serial`. Lasciare liberi i nodi da quattro GPU necessari ai training e il tempo di copia su WORK. In caso di pressione su I/O, spazio, quota o code, ridurre il parallelismo e rinviare la classificazione. Non anticipare una cella in base al merito di un braccio.
- Controllare il saldo, l’assenza di ID, cartelle e uscite precedenti e la corrispondenza dello SHA di deploy su entrambi i remoti. Sul Mac `command` usa `mac_launcher_command.py` e il submitter condiviso con `--agente claude`. Verificare i campi e passare direttamente `cmd` e `workdir` allo strumento di esecuzione. Tenere distinti preparazione, invio e raccolta. Un tentativo per ID, riconciliazione dal ledger in caso di dubbio. Niente retry o requeue.

```bash
python3 scripts/release/eval19618_jobs.py command checkout --sha "$DEPLOY"
```

Dopo `COMPLETED 0:0`, verificare messaggio di checkout pronto, albero pulito e in sola lettura. Su Leonardo impostare `DEPLOY` al valore pubblicato e `CELL` alla cella ammessa. Ripetere il controllo d’ingresso per ogni cella prima di preparare l’invio.

```bash
cd "$WORK/wearusfm_campaigns/contrastive-eval19618-20261216"
test "$(git rev-parse HEAD)" = "$DEPLOY"
module purge
module load profile/deeplrn
module load cineca-ai/4.3.0
source "$WORK/venv_wearusfm/bin/activate"
export EXPECTED_SHA="$DEPLOY" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 scripts/release/eval19618_binding.py check
python3 scripts/release/eval19618_jobs.py validate "$CELL"
```

Richiedere `execution_started=false`, cella e SHA esatti. Il login verifica la release, le uscite libere e, per le GPU, la ricevuta G-1, i sei pin di ingresso e le radici. Lettura degli archivi, verifica delle sessioni e calcolo avvengono nei job. Dal Mac, `parents` restituisce la riga `sacct` da eseguire su Leonardo. Salvare sul Mac il solo stdout in `SACCT_FILE`, distinto per cella, vecchio al massimo 300 secondi. Poi eseguire la seconda preparazione.

```bash
python3 scripts/release/eval19618_jobs.py parents "$CELL" --sha "$DEPLOY"
python3 scripts/release/eval19618_jobs.py command "$CELL" --sha "$DEPLOY" --accounting "$SACCT_FILE"
```

### 4. Ordine degli invii e raccolta

| Cella `CELL` | Quando |
|---|---|
| `g1` | Checkout concluso. Archivi WORK dei sei job da autenticare insieme. |
| `C0-pose`, `CN-pose`, `CR-pose` | Dopo G-1 conclusa con successo. Prime tre estrazioni. |
| `C0-ridge`, `CN-ridge`, `CR-ridge` | Una per propria posa, accodabile con dipendenza sul genitore attivo. |
| `pose-report` | Dopo le tre ridge, accodabile. Pubblicare subito il rapporto descrittivo completo e gli SHA. |
| `C0-p1`, `CN-p1`, `CR-p1`, `C0-p2`, `CN-p2`, `CR-p2` | Completate tutte e tre le estrazioni della posa. Possono sovrapporsi alle ridge se le risorse lo consentono. |
| `<braccio>-fit-<gruppo>` | Solo dopo `pose-report` completato e raccolto. Gruppi `db2-01`, `db2-23`, `db3` e `db6` sulla propria p1 e `p2` sulla propria p2. Si può accodare il fit all’estrazione attiva. |
| `joint` | Richiede `pose-report`, sei estrazioni classificative e 15 gruppi. Accodabile sui genitori ancora attivi. Confrontare i due rapporti prima di leggere il verdetto. |

Il controller aggiunge `--dopo` soltanto per dipendenze ammesse, presenti nel ledger dello stesso deploy e ancora PENDING o RUNNING. Prima dell’invio assicurarsi che siano tuttora in coda, altrimenti aggiornare la fotografia e rigenerare il comando. Un genitore già finito deve avere `COMPLETED 0:0`. Il job verifica accounting, stato, provenienza e hash dei prodotti prima di usarli. Leggere sempre ricevuta e partenza effettiva. Se un job fallisce, conservare contesto ed errore, fermare gli invii che ne dipendono e segnalare anche le altre celle se il difetto può essere comune. In assenza di ricevuta dopo un timeout, conservare l’accounting e i log. Nessun recupero automatico e nessun aumento dei limiti.

- ID `CE19-<cella>-20261216`. Cache temporanee in `$SCRATCH/wearusfm_runs/results/contrastive-eval19618-20261216/<cella>`, log `$SCRATCH/wearusfm_runs/%x_%j.{out,err}`. Le uscite sono nuove e distinte dai training.
- Su `$WORK/wearusfm_runs/results/contrastive-eval19618-20261216` conservare `control/<cella>` con `start.json`, `passed.json` oppure `failed.json` e i metadati GPU. In `analysis/<cella>` conservare prove G-1, ridge, predizioni, coefficienti, sonde, audit, manifest, statistiche e rapporti. Le cache restano disponibili fino al confronto e alla verifica degli SHA.
- Su origin pubblicare i rapporti descrittivi e congiunti, le ricevute, gli SHA confrontati con WORK e SCRATCH, gli audit, gli identificativi SLURM, le durate, le risorse e i riferimenti alle predizioni conservate. Tenere i file voluminosi fuori da Git. Aggiornare le due sezioni del registro e il consuntivo separando richiesto, effettivo e margine. GPT riceve i riferimenti per la lettura scientifica. Nessuna estensione o rilancio fa parte di questo incarico.
