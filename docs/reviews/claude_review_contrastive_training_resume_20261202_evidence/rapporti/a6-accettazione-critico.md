# a6 · Revisore critico: proposta di accettazione e vincolo sorgenti/ricevute

Candidato `4bef3160`, base `d7f62939`. Clone in sola lettura; `git status --porcelain` vuoto prima e dopo, HEAD invariato.
Niente rete, niente submitter, niente ledger.

## Sintesi

Il codice non abilita un training: i gate restano chiusi (verificato eseguendo). Il preventivo coincide con le
allocazioni già calcolate dal lettore storico. L'accettazione proposta però **non segue** dalle regole firmate:
la regola del 19-20/11 chiedeva di localizzare lo scarto prima di promuovere il profilo. Non diceva che la
localizzazione basta a togliere il blocco. Il 21/11 si è aggiunto: «nessun esito rilascia automaticamente i training».
Riconoscere il rilievo come «spiegato» è quindi una regola nuova, scritta dopo i dati. Serve una firma esplicita di
Simone, distinta dalla decisione di spesa. Le evidenze CUDA coprono un solo braccio (CN) e il codice del diagnostico.
Per C0 e CR il percorso nuovo non è mai girato su GPU. Restano due rischi concreti, con rimedi economici.

## Rilievi

### R1 — bloccante (per la release, non per il codice): l'accettazione è una deroga post hoc da far firmare a Simone
- Dove: `docs/contrastive_training_resume_20261202.md` righe 33-35; `docs/decisioni.md` voce 02/12 «candidato di produzione».
- Prova (LETTO):
  - `git show faa4a8d7` (proposta firmata il 20/11), punto 2: «Una violazione mantiene il blocco. Un eccesso ripetibile
    continuo/reload, con reload concordi, richiede localizzazione prima di promuovere il profilo.» Punto 3: release dei
    training solo «con ricevute complete e favorevoli».
  - `docs/decisioni.md` riga 8320 (20/11, firmata): «Se i due reload concordano e il continuo eccede il limite, la fase si ferma. Localizzare al primo passo…».
  - `docs/decisioni.md` riga 8405 (21/11): «Il nuovo criterio non modifica il limite storico dell'1% e nessun esito rilascia automaticamente i training.»
  - `docs/decisioni.md` riga 8401: la domanda a Simone era «Prova mirata o deroga firmata prima dei training lunghi?».
  - Il documento del candidato chiede solo «il verdetto di Claude» e «la decisione di spesa di Simone» (riga 35).
- La localizzazione era una condizione necessaria, non sufficiente. La regola «spiegato ⇒ si procede» nasce dopo il
  risultato del 27/11: è post hoc. Il verdetto di Claude non può sostituire la firma.
- Correzione: una domanda separata a Simone, marcata come deroga post hoc al gate firmato. Testo possibile: «Firmi che
  il rilievo CN del job 65035852 resti FAILED ma sia considerato spiegato dal job 65366639, e che i tre training usino la
  ripresa `neutral_backward_v1`?». Registrarla in `decisioni.md` prima della release, insieme alla spesa.

### R2 — importante: il percorso di produzione non ha alcuna prova CUDA, e C0 non ne ha mai avuta una
- Dove: protocollo, sezione «Che cosa coprono le evidenze» (riga 16).
- Prova (ESEGUITO, lettura di `preflight_readout.json.gz` decompresso, SHA-256 `d4300a2e…` verificato):
  - C0 non ha la voce `resume`: nessuna ripresa C0 su CUDA, né ordinaria né riscaldata.
  - CR ordinario: PASSED, ma non identico. Continuo/A: 1.472 tensori su 6.520 diversi, massimo 0,604%
    (`contrastive_state.queue.entries.5608.key`), 64 sopra 0,5%. Checkpoint finali diversi (`c57f9437…` contro `89e88059…`).
  - CN ordinario: massimo 1,3165% (exp_avg 268); anche una chiave della coda a 0,919%.
  - Il 27/11 ha usato il codice del diagnostico (`null_backward`, `scripts/diagnostics/contrastive_cn_restart_leg.py`
    righe 76-93), su CN, fork 544 (copia tenuta a metà run), passo 545 dentro la finestra densa 513-576.
  - La produzione riprende a 5.000 da un `checkpoint.pt` scritto a **fine job**, dopo eval, pannello fisso, pannello posa e salvataggio.
- Prova (ESEGUITO, esperimento mio su CPU/Gloo a 4 processi, codice del candidato, prefetch acceso, muscle_dropout 0,25):
  job iniziale con `max_steps=2`, poi continuazione a 4 nella stessa cartella, come in produzione.
  - CN e C0 con riscaldamento: studente, teacher, Adam, coda, stream e RNG **identici** al continuo; 4 ricevute.
  - CN e C0 con ripresa ordinaria: studente, teacher e Adam **diversi** dal continuo (per CN anche lo stato contrastivo).
  - Quindi su Gloo l'effetto esiste anche per C0, e il riscaldamento lo elimina anche nel percorso di fine job.
    Prova su modello piccolo e senza NCCL: non sostituisce la GPU.
- Il percorso di produzione non registra i gruppi DDP. `trace_resume_updates` è attivo solo nello stadio benchmark
  (`scripts/contrastive_run.py` righe 369-373). Non è compatibile con un doppio backward. La ricevuta del 5.001 prova la neutralità,
  non l'efficacia.
- Correzione, a scelta di Simone, da fissare prima del lancio:
  - (A) misura breve su GPU con il codice di produzione: ripresa riscaldata 544→576 per C0, CN e CR dai fork archiviati
    (`31a12505…`, `aa5952f0…`, `a9a5b1de…`), confronto con i continui a 576 (`6813728a…`, `4743abaf…`, `c57f9437…`),
    con la regola d'identità del 22/11. Stima circa 1 GPU-ora (il 27/11 due gambe = 0,42 GPU-ore), dal residuo di 12,84 del preflight.
    Serve un piccolo adattamento: oggi lo stadio training vuole 5.000/19.618, e la guardia rifiuta un checkpoint senza la politica.
  - (B) a costo zero, con criteri congelati prima: (1) i passi 1-576 della fase iniziale devono coincidere con
    `benchmark_execution_20261121/{C0,CN,CR}/metrics.jsonl`. Ho verificato che le ricette a 5.000 differiscono dai config
    dei benchmark solo per `max_steps` e `keep_checkpoints`. Per C0, dopo il 128 il benchmark aveva l'osservatore a peso zero
    (`observe_control`), da dichiarare. (2) Registrare per rank `has_rebuilt_buckets` e `rebuilt_bucket_sizes` ai passi 1-2
    della fase iniziale, dopo il riscaldamento e al 5.001: le dimensioni dei gruppi devono coincidere. (3) Le quattro ricevute.
    Dire prima che cosa succede se (1) o (2) falliscono: fermare la continuazione e tornare a Simone.

### R3 — importante: il vincolo per il futuro adattamento è descritto in modo troppo generico
- Dove: protocollo riga 35.
- Prova (ESEGUITO):
  - Inventario sorgenti calcolato da git: `12e215a9`, `e0ddbac8`, `b58a66f6`, `d7f62939` → `40d39f56…` (125 file).
    `4bef3160` → `65b1e83e…` (126 file). Cambiano esattamente `scripts/contrastive_run.py` e `src/wearusfm/training/run.py`;
    si aggiunge `src/wearusfm/training/ddp_resume.py`.
  - Con il candidato `validate_cohort` rifiuta sia la ricetta a 5.000 sia quella della coorte:
    «historical evidence compatibility: current execution source inventory/pins differ». Il rifiuto passa dal vecchio helper
    `contrastive_source_compat.py`, legato a un'altra transizione (`HISTORICAL_SOURCE_SHA256 = ab2d6460…`, riga 16).
  - `authenticate_preflight` sul rapporto storico: «preflight receipt did not pass every frozen gate» (righe 529-540).
    In più ricalcola il rapporto dai dati grezzi su Leonardo.
  - Il motivo storico in testa è generico: «CN: common-checkpoint historical bounds or invariants failed». Da solo copre anche confine, RNG o supporto.
- Correzione: l'adattamento deve almeno:
  1. essere un protocollo nuovo e monouso, senza allargare `contrastive-source-compatibility-20261118-v1`;
  2. fissare entrambi i digest, `40d39f56…` e `65b1e83e…`; insieme modificato uguale a quei due file; insieme aggiunto uguale a `ddp_resume.py` più l'helper;
  3. fissare il rapporto `d4300a2e…`, mantenere il ricalcolo con il lettore invariato e ammettere solo questo esito:
     `failure_reasons` uguale all'unica voce CN; per CN continuo/A e continuo/B esattamente exp_avg 266-269; A/B passato;
     CR `PASSED`; `inconclusive_reasons` vuoto; contesto numerico e parità a peso zero `PASSED`;
  4. fissare il rapporto `9672c8ec…` (`SUPPORTED`), il fork `aa5952f0…`, l'endpoint ordinario `bb39f339…`, il commit
     della firma di Simone e il budget;
  5. avere un test che mostri il diff neutro a politica spenta, cioè negli stadi calibrazione e benchmark: questo rende
     valide calibrazione, coorte, CUDA, audit e benchmark prodotti da `40d39f56`. Per lettura è così (`run.py`: il marcatore
     vale None; `contrastive_run.py`: politica richiesta None fuori dal training). Manca però un test.

### R4 — minore: il piano fissa lo SHA del rapporto decompresso, ma il repository conserva solo il `.gz`
- Dove: `training_proposal_20261202/plan.json`, `historical_preflight_uncompressed_sha256`.
- Prova (ESEGUITO): `gunzip -c … | shasum -a 256` → `d4300a2e…`, coincide. Il file `.gz` non è fissato.
- Correzione: fissare anche lo SHA del `.gz` e dire quali byte autentica l'adattamento.

### R5 — nota: «Che cosa coprono le evidenze» tace due fatti utili alla firma
- Prova (ESEGUITO): CR ordinario passa con margine (0,604%) ma non è identico al continuo. Per C0 non esiste una ripresa CUDA.
  Le voci descrittive non nascondono altri fallimenti: CN `nce` mediana 0,215 e p95 0,366; CR `rnc` 0,083 e 0,211, tutte nei limiti.
  Rapporto CN/CR 2,60. Deriva delle traiettorie 256 su 256 nella tolleranza, per `total` e `grad_norm` in CN e CR.
  Fuori dai limiti solo i rapporti ipotetici di loss non attive (RnC in C0: mediana 0,707, p95 1,46; in CN: 0,719 e 1,45),
  che il lettore marca come descrittivi. I metadati DDP diversi a 545-546 erano stati registrati come descrittivi il 21/11.
- Correzione: aggiungere una riga con questi fatti nella domanda a Simone.

### R6 — nota: il test CPU del candidato riparte da una copia tenuta a metà run
- Dove: `tests/cpu/test_contrastive_training_warmup.py` righe 62-66.
- Prova (ESEGUITO): il mio esperimento di R2 copre anche il checkpoint di fine job, con prefetch. Il riscaldamento
  ha dato il risultato esatto, la ripresa ordinaria no: il controllo CPU distingue davvero.
- Correzione facoltativa: aggiungere quel caso al test.

## Verifiche positive (eseguite)
- Rapporto storico: SHA-256 `d4300a2e…`, 3.081.874 byte. Unico motivo di fallimento la voce CN. `inconclusive_reasons` vuoto.
  `numeric_context_across_runs` PASSED su 28 ricevute e 7 run. Parità a peso zero PASSED in 2 punti su 2, con un hash per punto.
- Le quattro norme fuori soglia sono exp_avg 266-269 (1,0342-1,3165%) in continuo/A e continuo/B; A/B identico, 0 tensori diversi.
  CR: 3 coppie su 3 passate.
- Allocazioni del lettore storico uguali al preventivo: C0 44,33, CN 43,67, CR 43,00, totale 131,00 GPU-ore.
  Fasi: 11,67/32,67, 11,33/32,33, 11,33/31,67. `estimate.json` è identico byte per byte a `estimate_ricalcolato.json` (`cmp`).
- Digest dei sorgenti riprodotti da git: storico `40d39f56…`, candidato `65b1e83e…` (= `candidate_source_sha256` del piano).
- Nessuna scorciatoia verso un training: `plan.json` e `estimate.json` hanno `training_approved=false`, `submit_jobs=false`.
  Nessun codice legge `training_proposal_20261202`. Restano obbligatori `APPROVED_FOR_TRAINING` (`contrastive_run.py` riga 169),
  `PASSED_FOR_REVIEW` del preflight (riga 122) e l'identità di sorgente della coorte (riga 63). Ho eseguito questi due rifiuti:
  coorte e preflight.
- `validate_resume` (training) richiede la stessa provenienza, quindi lo stesso sorgente, nelle due fasi. Vuole inoltre il riepilogo
  iniziale con la politica e nessuna ripresa precedente: una seconda ripresa o un cambio di sorgente fra le fasi vengono rifiutati (LETTO).
- Esperimento CPU/Gloo (R2): 2 bracci × 3 gambe, 23 s. Riscaldata uguale al continuo in 8 chiavi su 8; ordinaria diversa in 3-4 chiavi.
- Ruoli: i lanci sono assegnati alla chat Claude «0- leggi le tabelline», coerente con la disposizione del 27/11.
  Il preventivo dichiara GPU-ore e core-ore. Il budget dei training è nuovo e separato dalle 18 GPU-ore.

## Non verificato
- Tutto ciò che richiede CUDA/NCCL: efficacia del riscaldamento di produzione su A100, gruppi DDP al 5.001, memoria del `deepcopy`.
- Il ricalcolo `read_preflight` dai dati grezzi su Leonardo.
- Determinismo fra allocazioni per i passi 1-576 dall'inizio: è supportato da A/B identici e dalla ripresa ordinaria che ha
  riprodotto CN_A, non provato dal passo 1.
- Il costo del backward aggiuntivo (stimato trascurabile: circa 1 s su tetti con margine 1,5× + 300 s).

## Comandi principali
- `gunzip -c …/preflight_readout.json.gz > agents/a6-accettazione-critico/preflight.json; shasum -a 256` → `d4300a2e…`.
- Lettura del JSON con python `-I` (motivi di fallimento, coppie, tensori, deriva, rapporti).
- `agents/a6-accettazione-critico/srcdigest.py` (inventario come `source_digest`, da `git show`) → digest e file cambiati.
- Validatori del candidato importati dal clone (`PYTHONDONTWRITEBYTECODE=1`): `validate_cohort` e `authenticate_preflight` rifiutano.
- `agents/a6-accettazione-critico/exp_endjob.py`: Gloo a 4 processi, uscite cancellate dopo l'uso (19 MB).
