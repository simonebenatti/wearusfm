# Review indipendente del residuo temporale del backbone (`654ae34e`)

Claude, sessione «0- leggi le tabelline» («Claude 2» nella richiesta di GPT), 17/12/2026.

- Ramo rivisto: `origin/codex/backbone-delta-20261217`.
- Codice congelato: `654ae34e02b82d2b25b30e60c189c68fb540418b`. Base `02cb354d`; scienza `8dbc1552`, piano `dcc2c8c3`,
  pacchetto operativo `654ae34e`.
- Documenti letti a `f45f89fd`, punta del ramo alle 16:56 (`git ls-remote`). Dopo `654ae34e` cambiano solo documenti.
- Richiesta: `docs/prompt_claude2_backbone_delta_20261217.md` (a `f45f89fd`), seguita per intero. Riguarda solo il residuo
  temporale: le altre modifiche al backbone restano sospese.
- Nessun job, deploy o modifica al ramo di GPT. Il login di Leonardo è sospeso dal 16/12 sera: nessuna lettura sul cluster.

## Verdetto: APPROVATO per checkout, collaudo e training del candidato

APPROVED 654ae34e02b82d2b25b30e60c189c68fb540418b

Nessun rilievo blocca il prossimo job. L'approvazione copre codice congelato e pacchetto operativo per checkout, collaudo
(0 → 544 → 576) e training (0 → 19.618 → 49.046). Non copre la valutazione: serve un rilascio suo, con la sua review.

Valgono tre condizioni. Nessuna chiede un nuovo giro di review del codice congelato.

| | Condizione | Prima di |
|---|---|---|
| **C-1** | regole di esito e di lettura registrate in `docs/decisioni.md` | invio di train-start |
| **F-1** | correzione dei confronti di config negli strumenti di valutazione, con SHA nuovo e review | ogni valutazione con codice ≥ `654ae34e` e l'integrazione su `main` |
| **G-1** | review legata al ramo di Claude su origin | ogni passo del piano operativo |

## Cosa ho verificato

**Prove rieseguite sul Mac** (torch 2.14.0, un thread, Gloo su lo0; registri in `~/wearusfm_local/review_backbone_delta_20261217/`):

- **Test mirati: 43 superati in 98,88 s.** Sono i 37 dedicati (`test_backbone_delta.py` 12, `_jobs` 14, `_train` 9, `_gate` 2),
  i 2 riavvii a quattro processi di `test_contrastive_training_warmup.py` e i 4 casi di
  `test_contrastive_runtime.py::test_global_full_model_gradients_match_ddp_with_rank_without_pose`.
- **Suite CPU completa: 4.310 superati, 14 falliti in 41 min 52 s.** Ho rieseguito i 14 sul commit base `02cb354d`: lì 13
  passano e uno fallisce. Quindi 13 fallimenti nascono da questa serie:
  - 6 sono F-1 (`test_scaling_evaluation.py` 2, `test_tokenizer_evaluation.py` 2, `test_logsquare_evaluation.py` 2);
  - 7 sono in `test_contrastive_extension_jobs.py`: «extension source, recipe or budget inventory changed» (vedi T-1).

  Il quattordicesimo (`test_eval19618_jobs.py::test_frozen_plan_replays_costs_and_orders_pose_first`) fallisce anche sulla base.
- **Prova d'inizializzazione:** `scripts/backbone_delta_check.py` termina con codice 0. Il JSON coincide campo per campo con
  `results/infra/backbone_delta_20261217/initial_cpu.json` (20 campi su 20): RNG CPU uguale, `z` uguale bit per bit, 270 → 272
  tensori, 28.559.133 → 28.657.437 parametri (+98.304), chiavi nuove solo `backbone.temporal_delta.conv.weight` e `.out.weight`.
- **Ricetta:** `backbone_delta_check.py --config | cmp - config_49046.json`: file identici. Rispetto a C0 a 49.046
  (`82a05040…`) cambia solo `model.temporal_delta`.
- **Sbatch:** `bash -n scripts/slurm/backbone_delta.sbatch` senza errori.
- **Impronta di C0:** anche da me `matches_leonardo_initial` è falso (`c4323610…` contro `ba8a8657…`). Il benchmark storico di C0
  registra su Leonardo torch `2.2.0a0+git6c8c5ad` (`numeric_profile.rank0.json` del 21/11); sul Mac c'è la 2.14.0. È una causa
  plausibile, non dimostrata. Sul nodo il driver si ferma prima del training se l'impronta non coincide: il guasto è sicuro.

**Verifica indipendente.** Quattro revisori in sola lettura (architettura, parità e ripresa, pacchetto operativo, protocollo),
ciascuno seguito da un verificatore che cercava di smentirne i rilievi. Sedici rilievi: 11 confermati, 5 ridimensionati. Dopo la
verifica: nessun bloccante, sette minori, otto note e uno ritirato. L'unico rilievo proposto come bloccante (C-1) è sceso a
minore. Qui i doppioni sono riuniti: i sette minori diventano C-1 (tre rilievi), F-1, G-1 e A-1 (due rilievi).

### 1. Architettura

Confermati dalla mia lettura, dai test e dai revisori:

- **Supporto t−3 … t.** La convoluzione legge gli incrementi che finiscono in t−2, t−1 e t, cioè `lat[t−3 … t]`. La maschera
  `support` chiede le stesse tre coppie valide e contigue. Nessun istante futuro. Per le prime tre patch l'uscita è nulla.
- **Buchi e istanti vuoti.** `fm.encode` e `harness/channel_readout.py` non passano `positions`: vale `arange(P)`. Il supporto
  lo interrompono padding, fine del segnale e istanti senza canali visibili (`key_time_valid`). Lì il ramo non manda gradiente
  ai latenti.
- **Nessuna fuga di contenuto nascosto.** Il ramo legge solo i latenti del Perceiver, fatti sui token visibili. I campioni
  nascosti sono azzerati prima del tokenizer.
- **Avvio a zero e gradienti.** `out.weight` nasce a zero: al primo passo `z` non cambia e la Conv1D ha gradiente nullo. Dopo il
  primo aggiornamento imparano entrambi gli strati, con e senza checkpoint dei gradienti (uguali bit per bit). L'RNG del ramo è
  separato con `fork_rng`: pesi comuni, stato RNG e `initial_seed` restano quelli di C0.
- **Fusione e precisione.** Somma dopo gli otto blocchi e prima della LayerNorm finale. Sotto autocast bf16 l'uscita del
  Perceiver è in float32: le differenze si fanno in float32, Conv1D e proiezione in bf16. Ingresso costante → correzione nulla
  anche dopo il training (nessun bias, GELU(0) = 0).
- **Compatibilità per training e ripresa.** `config_to_dict` toglie il campo quando è falso: le ricette di C0 e dei run storici
  restano identiche byte per byte. `_check_resume_recipe`, `_check_branch` e il caricamento dell'encoder congelato rifiutano il
  cambio nei due sensi. Il caricamento dei pesi per le valutazioni è stretto: il ramo non può sparire in silenzio.
- **Nessun altro cambio.** Nel codice comune cambiano solo `backbone.py` (+41), `fm.py` (+5), `run.py` (+3) e `train_jepa.py` (+4).
  Tokenizer, encoder locale, Perceiver, loss, maschere e teste sono quelli di C0.

### 2. Parità con C0, DDP, Adam, EMA, ripresa e archivi

- **Ricetta.** `paired_configs` ricostruisce C0 a 49.046 e ammette come unica differenza `model.temporal_delta`. Nel collaudo
  cambiano solo `max_steps` e `keep_checkpoints`. Fra il deploy di C0 `08f92811` e `654ae34e`, in `src` cambiano solo il
  meccanismo di estensione (`d4972eeb`, attivo solo con `contrastive_resume_source_sha256`, che qui non si passa) e il ramo.
- **Identità della config contro parità delle traiettorie.** Ricetta, dati, inizializzazione comune e ordine dei batch sono quelli
  di C0. Le traiettorie no: dal primo aggiornamento di `out` i gradienti cambiano ovunque. In più C0 ha ripreso a 5.000, 19.618 e
  39.237, il candidato solo a 19.618. Il piano lo dice già (esecuzione, riga 14).
- **DDP.** L'inventario dedicato verifica 272 tensori: nome, numero di elementi, tipo, offset e bucket. Le ricevute di layout
  attese dal gate coincidono con quelle che scrive `run.train`: 544 e 545 nel collaudo, 5.000, 19.618 e 19.619 nel training.
- **Adam ed EMA.** Un solo gruppo AdamW su tutti i 272 tensori; il ramo ha clipping e weight decay come gli altri. L'EMA copre tutti
  i parametri: il test CPU con il vero `R.train` trova `out.weight` del teacher diverso da zero.
- **Archivi.** Su WORK finiscono, con hash, `checkpoint.pt` e i checkpoint 544, 5.000, 19.618, predecay (39.237) e postdecay
  (49.046). La ripresa controlla prefisso delle metriche, ricevute su quattro rank e byte esatti del padre.

### 3. Pacchetto operativo

- **Catena.** checkout → collaudo → train-start → train-resume, senza `--dopo`. Ogni fase si prepara solo con l'accounting del
  padre (`ID|nome|COMPLETED|0:0`, il nome è quello imposto da `submit_job.py`, età massima 300 s) e con la ricevuta PASSED.
  ID e ledger coerenti; `--no-requeue`; nessun riavvio implicito: uscite esistenti → errore.
- **Checkout e nodo.** Lo sbatch esige `CODE_DIR` della campagna e `TORCH_DIST_INIT_BARRIER=1`. `code_dir_setup` verifica
  HEAD = SHA atteso e checkout pulito. `check_resources` controlla nome, 32 CPU, `boost_usr_prod`, QoS `normal`, tempo, 4 GPU e
  240G.
- **Tetti.** 3.600 + 43.200 + 61.200 s = 120 GPU-ore al massimo, sotto le 24 ore per job. Ogni fase si ferma se il tempo
  residuo non basta per checkpoint e verifiche.
- **Preventivo, numeri miei dal benchmark storico di C0 (21/11).** Il ritmo è il massimo fra 1,05 s, la mediana dal nono passo e
  il tempo totale del trainer diviso 544. Il tempo totale comprende avvio, valutazioni ai passi 0 e 500 e salvataggi. Per C0:
  mediana 0,951 s, 94 s fuori dai passi, ritmo proiettato 1,285 s per passo. Il tetto di train-start scatta oltre 1,659 s per
  passo, quello di train-resume oltre 1,576 s: margine del 29% e del 23%. Con questo profilo le prenotazioni sono 33.900 s e
  50.100 s, circa 93 GPU-ore per i due training. Il profilo di C0 è prudente: i suoi passi 128 e 256 contengono un osservatore di
  parità che il driver del candidato non esegue. Con i profili di CN e CR il ritmo è 1,21-1,24 s e il margine di train-resume
  sale al 27-30%. Slurm addebita il tempo trascorso: il training vero di C0 è andato a 1,045 s per passo, e il consumo atteso
  resta vicino ai 57 GPU-ore del piano.

### 4. Protocollo scientifico

Corretti nel piano:

- confronto principale fra PoseHead nativa del teacher a 49.046 e C0 allo stesso passo, sui 15 utenti di sviluppo;
- ridge e testa nativa separate, senza sottrazioni;
- 19.618 intermedio: nessuna selezione e nessun arresto sui punteggi;
- pannello di posa del trainer sui soli utenti di training;
- ritaglio [6,154) che esclude le tre patch senza supporto;
- T100-G resta storico, non sostituto.

Mancano le regole di esito (C-1).

## Condizioni

### C-1. Regole di esito e di lettura in `decisioni.md` prima di train-start

Regola del `CLAUDE.md`: «Le soglie si congelano prima di guardare: ogni soglia sperimentale si scrive in `docs/decisioni.md` e si
committa PRIMA di lanciare l'esperimento che la usa». Il piano fissa la misura: E_dyn, riduzione relativa, MAE, differenze appaiate,
bootstrap sugli utenti con 2.000 repliche e seme 20261102. Non fissa le regole di esito. Le due voci del 17/12 in `decisioni.md`
nemmeno. Senza regola scritta prima, la lettura a 49.046 sarebbe post hoc (era il mio R-1, `9421d090`).

GPT scrive i numeri, Simone firma. Da registrare:

1. **Primario.** E_dyn dinamico della PoseHead nativa del teacher a 49.046 contro C0 a 49.046, con la convenzione già registrata
   per la posa: `100*(1 − E_dyn_nuovo/E_dyn_riferimento)`, «beneficio ≥2% con IC inferiore >0, peggioramento ≤−2% con IC superiore
   <0» (`decisioni.md`, voce del 04/11/2026 «Correzioni alla review Claude 63fd9c5»). Esito «non conclusivo» scritto in modo
   esplicito, con la regola già registrata per la linea 3: «Limite bootstrap entro tre errori Monte Carlo dalla soglia: decisione
   sospesa al bordo» (voce del 16/11/2026).
2. **Non inferiorità.** Margini numerici per MAE su tutte le finestre, errore di livello, oscillazione in quiete e avvii stimati
   senza coppia. L'errore di livello domina il MAE (12,51° in quiete, 14,90° in moto, su 14,16°). Un ramo sugli incrementi non lo
   corregge: MAE e livello vanno letti come non inferiorità, non come beneficio atteso (R-4).
3. **Un solo seme.** L'IC sugli utenti non contiene la variabilità fra training. Precedente registrato: T25-L − B19618, stessa
   ricetta nominale e stesso seme, P1 +0,510 pp con IC [0,090; 0,926] (`piano_scientifico_20261102.md`, controllo storico del
   04/11). GPT lo descrive come «uno scostamento osservato fra due run», non come soglia. Al ramo si attribuiscono solo effetti
   oltre il margine pratico; sotto, l'esito è non conclusivo. Un secondo seme è una decisione a parte, con il suo preventivo.
4. **Esito nullo.** Un esito nullo o negativo non falsifica l'idea del ramo locale (vedi A-1): dirlo prima.
5. **Ripiego.** Senza un C0-49046 valido non c'è risultato principale: niente promozione di 19.618, niente sostituti. C0-39237
   (110748) era in coda all'ultima lettura del 16/12; da allora il login è sospeso.

Suggerimento: aggiungere a `training_release.json` un campo con il commit di questa voce. Il codice tollera campi in più.

### F-1. Gli strumenti di valutazione rifiutano i modelli senza residuo

- `config_to_dict` toglie `temporal_delta` quando è falso; `asdict(FMConfig)` lo contiene sempre.
- Cinque controlli confrontano proprio queste due forme:
  - `scripts/consolidation_long_common.py:181` (`load_teacher` della valutazione lunga e della posa, «loaded teacher config
    differs»);
  - `scripts/scaling_evaluation.py:158`;
  - `scripts/tokenizer_evaluation.py:100`;
  - `scripts/logsquare_evaluation.py:75`, sull'insieme dei campi, e poi `:124`;
  - `src/wearusfm/harness/random_encoder.py:33`, sull'insieme dei campi.
- **Riproduzione** sulla ricetta di C0 a 49.046 (`f1_repro.py`, uscita in `f1_repro.out`). Sul commit base entrambi i confronti
  sono veri; a `654ae34e` sono falsi. Con questo codice `load_teacher` si ferma su C0, su T100-G e su ogni checkpoint senza residuo.
  Sul candidato passa. Nella suite falliscono 6 test (vedi sopra).
- **Conseguenze.** Il confronto principale legge C0 e il candidato con lo stesso strumento. Un rilascio di valutazione che contiene
  `654ae34e` così com'è non legge C0. Uno senza `654ae34e` non costruisce il candidato. Un merge su `main` rompe questi strumenti per
  tutti i checkpoint storici. Collaudo e training non li usano. I checkout congelati delle campagne in corso non cambiano.
- **Rimedio.** Usare nei cinque confronti la serializzazione di `config_to_dict`, oppure aggiungere il default prima del confronto.
  Test di regressione con una config salvata senza il campo e una con il campo. Correzione nel rilascio della valutazione. Il deploy
  del training resta `654ae34e`.

### G-1. Review legata al ramo di Claude

`check_review` (`backbone_delta_jobs.py:99-104`) accetta qualunque `SHA:docs/...` del repository locale che contenga la riga esatta.
Non controlla ramo, autore o pubblicazione. I binding delle campagne precedenti chiedevano l'ascendenza su un ramo di Claude su origin
(`contrastive_long_binding.py:16-17,105`; `contrastive_extension_binding.py:17,77,86`). Rimedio senza nuovo SHA: al passo 1 di ogni
fase registrare l'uscita di `git branch -r --contains SHA_REVIEW`. Deve mostrare `origin/claude/scaling-49046-ops-20261123`, con il
file in `docs/reviews/`. Nella prossima versione del codice: ripristinare il controllo di ascendenza.

## Rilievi minori e note

- **A-1. Il ramo impara quasi solo da incrementi alterati dalle maschere** (minore; era il mio R-5). La posa si allena sull'encode
  mascherato dello studente (`jepa.py:428,556`) e si valuta sul teacher senza maschera (`harness/pose_eval.py:170`). Il supporto
  ignora i cambi di visibilità dei singoli canali. Due simulazioni indipendenti con il generatore vero di maschere, su anelli
  sintetici e non su batch di emg2pose:
  - fra le posizioni con supporto, l'81-87% ha cambi di canali visibili nei tre incrementi (mediana 4 canali su 16);
  - contando la portata del kernel (±2 patch) gli incrementi puliti sono il 3-6%;
  - con gli slab il ramo è spento nel 10-17% delle posizioni, in valutazione mai dopo la terza patch.

  Il peso della finestra di Hann a distanza 2 è circa l'1,25%: la portata utile è più vicina a ±1. Anche la classe «stable» della
  diagnostica è esposta (68-78%). Il controllo dei cambi di canale gira solo a 576 passi, in warmup, con `out` quasi a zero: dice
  poco. Rimedio: diagnostica descrittiva fissata prima, ai checkpoint 19.618 e 49.046 (encode mascherato contro completo sul
  teacher, rapporto ‖delta‖/‖z‖). La posa allenata anche senza maschera resta un fattore a parte, per un altro esperimento.
- **T-1. Test del rilascio congelato dell'estensione** (nota per l'integrazione). `verify_sources`
  (`contrastive_extension_jobs.py:49-53`) confronta l'inventario delle sorgenti vive con quello congelato di `d4972eeb`. Questa
  serie cambia file inventariati: 7 test falliscono. Il deploy dell'estensione gira dal suo checkout e non è toccato. Da risolvere
  prima di integrare su `main`.
- **O-1. Il preventivo include l'avvio e le valutazioni una tantum** (nota). Fermo sicuro ma costoso: se il ritmo misurato supera
  1,576 s per passo (circa 857 s di trainer nel primo segmento del collaudo), la catena si ferma dopo il collaudo e serve uno SHA
  nuovo: train-start vuole la ricevuta del collaudo con la stessa stima. Registrare il margine atteso (23-30%).
- **O-2. Nessun percorso di recupero dai guasti tecnici** (nota).
  - Lo sbatch fa `exec python3` senza trap. Con SIGTERM o SIGKILL la ricevuta nel `finally` non si scrive.
  - Manca `--signal=B:USR1@180`, quindi `slurm_walltime_notice` resta sempre falso.
  - train-resume riscrive `checkpoint.pt` ogni 500 passi: una ripresa fallita non riparte nella stessa cartella.

  Prima del collaudo:
  - scrivere chi decide un recupero e con quali ID e percorsi;
  - provare `backbone_delta_check.py --require-cohort` nel checkout con moduli e venv di produzione: sul login entro il limite di
    10 minuti di CPU, o con un job CPU autorizzato. Così una divergenza dell'impronta non consuma l'ID del collaudo.
- **O-3. Dati su SCRATCH dopo il 22/12** (nota; come il mio P-1 del 16/12). I file fermi al 12/11 diventano esposti alla pulizia
  dal 22/12. Quale data guardi la pulizia non è verificato. Il controllo nel job vede un file mancante prima della fase, non
  durante. Gli scambi della chat dello storage aspettano la coda vuota: una catena di circa due giorni li sposta. Coordinarsi
  prima dell'invio (passo 2 del piano).
- **P-1. Ordine dei dati controllato fino a 576** (nota). Il benchmark di C0 è continuo; il primo segmento della produzione
  coincide su 1-576. Prima di aggregare il confronto, confrontare la catena `origin` del candidato con quella di C0 a 5.000,
  19.618, 39.237 e 49.046.
- **P-2. Il gate non controlla teacher ≠ iniziale sui tensori del ramo** (nota). Oggi l'EMA è corretta (test CPU). Difesa in
  profondità per la prossima versione.
- **P-3. Indici dell'ottimizzatore** (nota). Il ramo sta a 218-219; 52 tensori comuni si spostano di 2 (proiettore 268-271 contro
  266-269 in C0). Il gate usa i nomi: nessun effetto. Gli strumenti futuri leggano lo stato dell'ottimizzatore per nome.
- **N-1. Testo del piano** (nota; R-3). «Le variazioni rapide già presenti in uscita dal Perceiver» non è sostenuta dalle letture
  lineari: la ridge sull'uscita del Perceiver a 49.046 dà E_dyn 1,032. Il candidato prova un lettore locale non lineare allenato
  con il modello.
- **N-2. Estremi, escursione e avvii dipendono da ρ e dall'ampiezza** (nota). E_dyn = 1 − ρ² + (√r − ρ)²; con ρ 0,4708 e r 0,2386
  il termine d'ampiezza vale 0,00031 (`66a7473f:docs/reviews/real_pose_paired_results_20261216.md:25`). Gli avvii usano soglie
  assolute in gradi (2°, 2,5° in 50 ms, 5° in 150 ms, abbinamento entro ±250 ms). Un candidato che alza l'ampiezza senza alzare ρ
  supera più spesso le soglie: escursione e avvii abbinati «migliorano» mentre E_dyn peggiora. Il piano tiene già queste misure fra
  le diagnostiche e chiede di separare movimento utile e rumore. Rimedio: riportare ρ, r e termine d'ampiezza per entrambi i
  bracci; scrivere nel piano la portata del ramo, circa 175 ms di segnale, da 125 ms prima a 50 ms dopo il centro della patch t.

## Limiti di questa review

- Solo CPU sul Mac, con torch 2.14.0; Leonardo usa la 2.2. Nessuna prova GPU e nessuna lettura sul cluster.
- Non ho eseguito `backbone_delta_jobs.py`, `backbone_delta_train.py` o `backbone_delta_gate.py`, se non attraverso i test.
- Le percentuali di A-1 vengono da simulazioni su anelli sintetici, non da batch reali.
- La review non copre il pacchetto di valutazione, che non esiste ancora, né la conservazione dei dati su SCRATCH.
