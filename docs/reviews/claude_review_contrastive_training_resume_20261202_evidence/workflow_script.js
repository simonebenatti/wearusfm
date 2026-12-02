export const meta = {
  name: 'review-ripresa-comune-tre-bracci',
  description: 'Review indipendente del candidato 4bef3160 (ripresa comune C0/CN/CR e preventivo dei training), con controprova dei rilievi seri',
  phases: [
    { title: 'Revisione', detail: 'sette revisori, uno per dimensione', model: 'opus' },
    { title: 'Controprova', detail: 'due scettici per ogni rilievo bloccante o importante', model: 'opus' },
  ],
}

const R = '/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_resume'
const CLONE = R + '/clone'
const WT = '/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-training-engine'
const RACCOLTA = WT + '/results/infra/contrastive_targets_20261118/cn_restart_probe_20261121/execution_20261127'

const COMUNE = `
## Contesto
Progetto WearUsFM (foundation model per sEMG), linea 3: confronto fra tre bracci di training a pari dose. C0 = ancore e posa; CN = C0 + InfoNCE; CR = C0 + Rank-N-Contrast. Modello 30M, quattro GPU con DDP, bf16.
Storia: il 21/11 il controllo preliminare («preflight») ha dato FAILED_REQUIRES_REVIEW perché, riprendendo CN da un checkpoint a 544 passi, quattro primi momenti di Adam del proiettore a 576 differivano più dell'1% dal training continuo. Un diagnostico approvato e lanciato il 27/11 su Leonardo (quattro A100, NCCL) ha dato SUPPORTED: lo scarto nasce nella riduzione DDP del primo backward dopo il riavvio (2 gruppi di gradienti invece dei 7 del regime), e un backward preparatorio «a effetto nullo» prima del primo aggiornamento vero fa coincidere a 576 tutti i tensori scientifici con il continuo.
Oggi GPT (che ha la responsabilità scientifica e del codice della linea 3) chiede a Claude la review di un candidato che porta quel backward preparatorio nel PERCORSO DI PRODUZIONE dei tre bracci e propone il preventivo dei training veri: per ogni braccio un job «iniziale» (passi 1-5.000) e un job di «continuazione» (5.001-19.618) che riprende dal checkpoint a 5.000 dello stesso braccio. Preventivo: 85,26 GPU-ore attese, 131 richieste, 133,4 di inviluppo contabile.
Tu sei uno dei revisori indipendenti che aiutano Claude. Il verdetto finale lo scrive Claude: a te si chiede un'analisi rigorosa della tua parte, con prove.

## Che cosa si rivede
- Ramo di GPT, candidato 4bef3160904bc2b48558fd17c77416634eb07c80, base d7f62939484c94c355e72ebf5add6cc97e1f5352. Il diff base..candidato tocca 13 file (793 righe aggiunte, 14 tolte).
- Clone git del candidato, in SOLA LETTURA: ${CLONE} (HEAD = candidato). Per il diff: git -C ${CLONE} diff d7f62939..4bef3160 [-- percorso]. Per un file alla base: git -C ${CLONE} show d7f62939:<percorso>.
- File principali del diff: src/wearusfm/training/ddp_resume.py (nuovo), src/wearusfm/training/run.py, scripts/contrastive_run.py, tests/cpu/test_contrastive_training_warmup.py (nuovo), tests/cpu/test_contrastive_run.py, tests/cpu/test_cn_restart_package.py, docs/contrastive_training_resume_20261202.md (protocollo e preventivo), docs/decisioni.md, results/infra/contrastive_targets_20261118/training_proposal_20261202/{plan.json,estimate.json,estimate.py,prepare_recipes.py}.
- Diagnostico congelato (già approvato ed eseguito), nel clone: scripts/diagnostics/contrastive_cn_restart_leg.py (funzioni null_backward e snapshot), contrastive_cn_restart_compare.py, contrastive_cn_restart_observe.py; protocollo docs/contrastive_cn_restart_probe_20261121.md; lettura scientifica di GPT docs/reviews/contrastive_cn_restart_science_20261202.md.
- Risultati raccolti del diagnostico del 27/11 (sola lettura): ${RACCOLTA}/run/report.json, run/ordinary/ e run/warm/ (ricevute per rank observation.rank*.json, boundary.rank*.json, post_update.rank*.json, tracce), operazioni/, logs/.
- Evidenze storiche nel clone: results/infra/contrastive_targets_20261118/ (benchmark_execution_20261121/{C0,CN,CR}, reloads_execution_20261121/{CN_A,CN_B,CR_A,CR_B}, readout_execution_20261121/preflight_readout.json.gz, calibration_execution_20261121, releases/, plan.json).
- Review precedenti di Claude (contesto): ${WT}/docs/reviews/claude_review_contrastive_targets_resume_science_20261121.md e ${WT}/docs/reviews/claude_review_contrastive_cn_restart_probe_20261121.md.
- Già fatto da Claude oggi: prepare_recipes.py riproduce le sei impronte del piano; estimate.py ridà estimate.json byte per byte; i tre file di test indicati da GPT passano (35 passati). Le sei ricette materializzate sono in ${R}/ricette/ ; la stima ricalcolata in ${R}/estimate_ricalcolato.json.
- Fatti già accertati da Claude leggendo il codice (puoi usarli, ma verificali se toccano la tua parte): le sei ricette differiscono fra loro solo per contrastive.arm e max_steps; schedule wsd con total_steps 49046 e warmup 1962 (il learning rate non dipende da max_steps); eval_every, fixed_eval_every, pose_panel_every, ckpt_every = 500; fill_steps 256 e ramp_steps 256 (dal passo 512 i pesi contrastivi sono pieni); grad_every 100, grad_steps [256, 512, 1962, 5000, 19618], finestra densa delle diagnostiche di gradiente 513-576; muscle_dropout 0,4; prefetch attivo; l'ingresso di campagna chiama torch.cuda.set_device(local_rank) e init_process_group("nccl"); le collettive a oggetti (all_gather_object) sono già usate in produzione.

## Ambiente
- Sul Mac non c'è CUDA: il codice gira solo su CPU (torch 2.14 nella venv; sul cluster c'è torch 2.2.0a0). Python: ~/.venvs/wearusfm-tok/bin/python.
- Per i test, dalla radice del clone e senza scrivere nulla dentro il clone:
  cd ${CLONE} && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts ~/.venvs/wearusfm-tok/bin/python -m pytest -q -p no:cacheprovider --basetemp=<tua cartella>/pt <file di test>
- Il Mac ha 18 GB di RAM e poco disco (circa 8 GB liberi), e altri revisori lavorano in parallelo. Quindi: un solo pytest alla volta; i test con quattro processi Gloo possono rallentare o andare in timeout sotto carico (in quel caso riprova una volta e dichiaralo); NON copiare l'intero clone (209 MB). Se ti serve codice modificato per un esperimento, estrai solo il necessario nella tua cartella (per esempio: git -C ${CLONE} archive 4bef3160 src scripts tests/cpu/<file> | tar -x -C <tua cartella>/albero) e alla fine cancella le cartelle temporanee grandi. Limite indicativo: 400 MB per revisore.

## DIVIETI ASSOLUTI (il 27/11 un revisore ha violato un divieto simile e ha sporcato il registro comune dei job)
- Niente rete: non usare ssh, scp, rsync, né git push, git fetch, git pull, git ls-remote.
- Non eseguire MAI scripts/submit_job.py (nemmeno la copia condivisa in ~/Documents/ChatGPT/...), né sbatch, squeue, sacct, scontrol, né comandi di lancio o di invio presi da documenti o piani. Non toccare ~/wearusfm_local/jobs.
- Non modificare nessun file dentro ${CLONE}, dentro ${WT} o dentro altri worktree git. Non fare checkout di altri commit nel clone condiviso.
- Scrivi soltanto nella tua cartella di lavoro e nel tuo rapporto, indicati in fondo.

## Che cosa restituire
Scrivi in italiano semplice, con frasi brevi. Per ogni rilievo indica:
- gravità: «bloccante» = il candidato non va approvato così (errore che cambierebbe il risultato scientifico, farebbe fallire o sprecare i job, violerebbe una regola registrata o un'autorizzazione); «importante» = rischio concreto o lacuna che conviene chiudere prima della release; «minore» = imprecisione che non cambia l'esito; «nota» = osservazione senza richiesta;
- dove (file e riga, o sezione del documento);
- la prova: fonte con percorso e riga, oppure comando eseguito con la sua uscita essenziale. Distingui sempre ciò che hai ESEGUITO da ciò che hai solo LETTO o dedotto;
- la correzione o il controllo proposto, in una o due frasi.
Elenca anche le verifiche positive che hai fatto davvero (con conteggi esatti) e ciò che non hai potuto verificare (per esempio tutto ciò che richiede CUDA/NCCL). Niente questioni di stile.
`

const SCHEMA = {
  type: 'object',
  properties: {
    sintesi: { type: 'string' },
    rilievi: { type: 'array', items: { type: 'object', properties: {
      id: { type: 'string' }, gravita: { type: 'string', enum: ['bloccante', 'importante', 'minore', 'nota'] },
      titolo: { type: 'string' }, dove: { type: 'string' }, prova: { type: 'string' }, correzione: { type: 'string' },
    }, required: ['id', 'gravita', 'titolo', 'dove', 'prova', 'correzione'] } },
    verifiche_positive: { type: 'array', items: { type: 'string' } },
    non_verificato: { type: 'array', items: { type: 'string' } },
  },
  required: ['sintesi', 'rilievi', 'verifiche_positive', 'non_verificato'],
}

const VERDETTO = {
  type: 'object',
  properties: {
    regge: { type: 'boolean' },
    gravita_corretta: { type: 'string', enum: ['bloccante', 'importante', 'minore', 'nota', 'infondato'] },
    motivo: { type: 'string' },
  },
  required: ['regge', 'gravita_corretta', 'motivo'],
}

const DIMENSIONI = [
  { key: 'a1-backward-neutro', compito: `
## La tua parte: il backward preparatorio di produzione confrontato con il diagnostico congelato (punto 1 della richiesta di GPT)
Confronta riga per riga src/wearusfm/training/ddp_resume.py (prepare_reducer, _boundary, _rng) e il suo punto di chiamata in run.py con null_backward e snapshot di scripts/diagnostics/contrastive_cn_restart_leg.py. Verifica sul codice, e dove puoi con esperimenti su CPU:
1. Sullo stesso DDP c'è UN SOLO backward preparatorio, prima del primo aggiornamento della ripresa, e ZERO aggiornamenti supplementari (nessun optimizer.step, EMA, commit della coda, incremento del passo, scrittura di metriche).
2. Viene riusato lo stesso batch già preparato; il caricatore dei dati e il prefetch non avanzano per colpa del passaggio preparatorio.
3. Ripristino dei generatori casuali attivi (Python, NumPy, Torch CPU, CUDA del dispositivo del rank) e dei buffer di studente e teacher. Esistono altri generatori o stati che il forward o _accumulate_terms toccano e che NON vengono ripristinati né controllati (generatori propri di moduli, contatori, cache, stato di amp, monitor degli allarmi, stato di DDP diverso dai gruppi, attributi dei micro-batch)? Leggi _accumulate_terms, jepa_loss_terms e ContrastiveRuntime.attach per elencare tutto ciò che un forward+backward modifica.
4. Isolamento della coda e della copertura: il deepcopy del runtime basta? Che cosa c'è dentro vars(runtime)? Ci sono oggetti condivisi che il deepcopy NON isola (riferimenti a tensori del modello, al gruppo di processi, a oggetti globali) o che non si possono copiare sul torch 2.2 del cluster?
5. Integrità di optimizer e teacher, controllo «grad_none», confronto before/after: che cosa copre l'impronta e che cosa resta fuori?
6. Ricevute dei quattro rank e arresto PRIMA dell'aggiornamento in caso di scarto, su tutti i rank. Percorsi d'errore: eccezione dentro il backward preparatorio su un solo rank; ricevuta non scrivibile; failure restituita da _accumulate_terms nel passaggio preparatorio; rischio di blocco (deadlock) in all_gather_object se un rank è morto; che cosa scrive il trainer dopo il break (STOP, summary, checkpoint: i byte del checkpoint a 5.000 restano intatti?).
7. Differenze di contesto fra diagnostico e produzione che possono contare: nel diagnostico era montato un comm hook (ReductionObservation) e al passo 545 le diagnostiche di gradiente erano attive (finestra 513-576), mentre al 5.001 in produzione wants_gradients è falso e non c'è hook; il diagnostico ripartiva da una copia del checkpoint intermedio a 544 in una cartella nuova, la produzione riparte nella stessa cartella dal checkpoint finale della prima fase.
Esperimenti consigliati (CPU): piccole mutazioni di ddp_resume.py e del punto di chiamata in una copia estratta (togliere il ripristino di un generatore, togliere il deepcopy, togliere zero_grad, eseguire due backward, saltare la raccolta fra rank) e vedere se tests/cpu/test_contrastive_training_warmup.py le rileva. Riporta quante mutazioni hai provato e quante sopravvivono.` },
  { key: 'a2-ingresso-e-fasi', compito: `
## La tua parte: le due fasi seguite dall'ingresso reale (punto 2 della richiesta di GPT, prima metà)
Segui scripts/contrastive_run.py dal main per lo stage «training», fase «initial» (max_steps 5000) e fase «resume» (max_steps 19618), fino a wearusfm.training.run.train. Verifica:
1. Riconoscimento del checkpoint del proprio braccio nella continuazione (validate_resume): quali campi lega (braccio nel config, nello stato contrastivo e nel riepilogo; provenienza; passo 5000; marcatore della politica; STOP assente; impronte di checkpoint e summary nella release). Prova a costruire controesempi: checkpoint di un altro braccio, di un'altra coorte, senza marcatore, con marcatore ma riepilogo incoerente, checkpoint a un passo diverso. Quali vengono rifiutati e da quale controllo? Ce n'è uno che passerebbe?
2. La politica registrata all'avvio: dove viene scritta (checkpoint, summary), quando viene controllata (train: confronto fra il marcatore del checkpoint e il flag), che cosa succede incrociando i casi (checkpoint storico senza marcatore con flag acceso; checkpoint nuovo con flag spento).
3. Nomi distinti delle ricevute numeriche (numeric_profile_path) e delle ricevute del passaggio preparatorio; che cosa succede se la continuazione viene rilanciata nella stessa cartella dopo un'interruzione (apertura esclusiva dei file, validate_resume che esige summary a 5000): è un comportamento voluto e dichiarato nel protocollo? Che cosa comporta per un job interrotto a metà della continuazione?
4. Comportamento storico dei chiamanti che lasciano la politica spenta: elenca TUTTI i chiamanti di train() e di validate_release/validate_resume nel repository (scripts, src, tests, altre linee) e verifica che con il flag spento il comportamento sia identico alla base d7f62939. Il diff di run.py introduce qualche cambiamento NON condizionato dal flag (import, controllo del marcatore, variabili)? Dimostralo con il diff e, se puoi, con un esperimento su CPU: stesso piccolo training eseguito con il codice della base e con quello del candidato a flag spento, confrontando i byte del checkpoint e delle metriche.
5. validate_release: il vincolo ddp_resume_policy per stage; l'ordine dei controlli; che cosa oggi impedisce comunque un training (cohort con source_sha256 diverso, validate_measured_budget che esige PASSED_FOR_REVIEW): descrivi con precisione quali controlli respingono il rilascio con il candidato così com'è, perché serve a capire che cosa dovrà fare il futuro «adattamento» che GPT annuncia nel protocollo.
6. Il summary e il checkpoint della prima fase vengono sovrascritti dalla continuazione (stessa cartella): che cosa resta della prima fase su disco (checkpoint_step0005000.pt da keep_checkpoints, numeric_profile.rank*.json, metrics.jsonl in append)? È sufficiente per la lettura della posa a 5.000 prevista dal piano, o serve davvero un'archiviazione manuale prima della continuazione come dice il protocollo?` },
  { key: 'a3-test-gloo-e-mutazioni', compito: `
## La tua parte: le regressioni e il test Gloo su quattro processi (punto 2 della richiesta di GPT, seconda metà)
1. Riesegui tests/cpu/test_contrastive_training_warmup.py, tests/cpu/test_contrastive_run.py e tests/cpu/test_cn_restart_package.py e riporta i conteggi. Poi riesegui la selezione più ampia che il protocollo chiama «504 test distinti della selezione contrastiva, DDP e del lettore storico»: individua nel repository (protocollo, registro docs/claude_GPT_shared, eventuali ricevute) quali file compongono quella selezione; se non è dichiarata, esegui tutti i tests/cpu/test_contrastive_*.py e test_cn_restart_*.py e i test DDP che trovi, e riporta quanti test passano. Dichiara se il numero 504 è riproducibile.
2. Potere discriminante del test Gloo. Il test confronta, con il passaggio preparatorio ACCESO, i checkpoint della ripresa con quelli del continuo. Domanda chiave: su Gloo e con questo modello piccolo, una ripresa SENZA passaggio preparatorio differisce dal continuo? Se non differisce, il test dimostra la neutralità ma non l'efficacia. Costruisci nella tua cartella una variante del test (senza modificare il clone) che esegue la ripresa a politica spenta e confronta gli stessi checkpoint; riporta se e dove differiscono (quanti gruppi DDP ha il modello del test prima e dopo la ricostruzione? usa model._get_ddp_logging_data() o il parametro bucket_cap_mb per capirlo). Se serve, prova con un bucket_cap_mb piccolo per forzare più gruppi.
3. Che cosa il test confronta e che cosa no: elenco SCIENTIFIC_CHECKPOINT (che cosa esclude, per esempio cuda_rng e il marcatore), metriche confrontate, numero di backward contati (come li conta: l'hook su anchor_heads.rms.bias è un buon contatore?), controllo negativo della ricevuta già presente sul rank 2.
4. Mutazioni: applica in una copia estratta almeno 25 mutazioni mirate a ddp_resume.py, al punto di chiamata in run.py e ai controlli nuovi di contrastive_run.py (validate_resume, validate_release, numeric_profile_path), ed esegui i tre file di test su ciascuna. Riporta quante sopravvivono e quali contano davvero (per esempio: nessun ripristino dell'RNG, nessun deepcopy, raccolta fra rank saltata, politica non controllata alla ripresa, braccio non controllato, nome della ricevuta uguale fra le fasi).
5. Distingui chiaramente nel rapporto: (a) che cosa prova il test CPU/Gloo del CANDIDATO (codice di produzione, tre bracci, modello piccolo); (b) che cosa prova la misura NCCL del 27/11 (codice del DIAGNOSTICO, solo CN, fork a 544, quattro A100); (c) che cosa non è provato da nessuna delle due.` },
  { key: 'a4-ricette', compito: `
## La tua parte: le sei ricette (punto 3 della richiesta di GPT, prima metà)
1. Verifica che le sei ricette (${R}/ricette/*.json, rigenerabili con prepare_recipes.py) corrispondano alla calibrazione RMS100/fast125: passa ciascuna ai validatori di produzione senza eseguire training (scripts/contrastive_run.py: validate_recipe con stage «training», e la logica di validate_cohort con split_expected; calibrated_configs in scripts/contrastive_prepare.py) usando il rapporto di calibrazione e la coorte storica archiviati nel clone. Riporta se validate_recipe le accetta e quale controllo, oggi, respinge la coorte (pin del sorgente).
2. «Dal benchmark cambiano solo dose e checkpoint nominati»: confronta ciascuna ricetta con la ricetta del benchmark dello stesso braccio (releases/benchmark_20261121/cohort/) campo per campo ed elenca TUTTE le differenze. Verifica i pesi calibrati (λ InfoNCE 0,11847082160202581 e λ Rank-N-Contrast 0,32885281420266826) contro calibration_execution_20261121/calibration_report.json.
3. Contenuto scientifico delle ricette rispetto alle regole del progetto (CLAUDE.md nel tuo contesto): target RMS 100 ms e spettro rapido 125 ms con la versione step1_psd_power_shape_energy_fast125_v3; tokenizer 100 ms + GELU scritti in modo esplicito; JEPA spento; seme, batch globale 32, quattro rank, sei worker; schedule wsd e warmup uguali fra le due fasi e indipendenti da max_steps; cadenze di valutazione e di checkpoint multiple di 500 (così a 5.000 la prima fase non fa nulla in più di un training continuo); keep_checkpoints [5000, 19618].
4. Che cosa distingue davvero i tre bracci nel codice: ContrastiveConfig.weights(step) e l'uso del braccio. Tutti e tre calcolano gli stessi termini e aggiornano la stessa coda? Il grafo di calcolo e l'insieme dei parametri che ricevono gradiente sono gli stessi nei tre bracci (270 parametri)?
5. Radici dei dati e percorsi nelle ricette (pose_root su SCRATCH): sono coerenti con il manifest e con le evidenze storiche? Segnala ciò che dipende da file su SCRATCH soggetti a cancellazione a 40 giorni.
6. Il piano plan.json: i pin (evaluation_and_targets, historical_cohort, calibration, targeted_measurement, config_sha256, training_budget, candidate_source_sha256) sono corretti? Ricalcola gli sha256 dei file citati e il digest dei sorgenti del candidato (source_digest in scripts/contrastive_prepare.py).` },
  { key: 'a5-preventivo', compito: `
## La tua parte: il preventivo (punto 3 della richiesta di GPT, seconda metà)
1. Ricalcola in modo INDIPENDENTE (con un tuo script, non rieseguendo soltanto estimate.py) le sei allocazioni e il costo del checkout a partire dalle evidenze originali archiviate nel clone: benchmark_execution_20261121/{C0,CN,CR}/metrics.jsonl e summary.json, allocation.sacct.tsv, readout_execution_20261121/preflight_readout.json.gz. Confronta con estimate.json e con la tabella del protocollo (docs/contrastive_training_resume_20261202.md): GPU-ore stimate per fase e per braccio, walltime richiesti, GPU-ore richieste, core-ore.
2. Tieni separati tre numeri e verifica ciascuno: 85,26 GPU-ore ATTESE (proiezione), 131 GPU-ore RICHIESTE (somma dei tetti dei sei job) con 1.048,27 core-ore compreso il checkout, 133,40 GPU-ore e 1.067,87 core-ore di INVILUPPO contabile (sei minuti per ciascuna delle sette allocazioni). Verifica anche il residuo dichiarato del preflight (12,84 GPU-ore) a partire dal tetto firmato di 18, dal consumato storico e dal consuntivo del diagnostico (raccolta in ${RACCOLTA}/operazioni/raccolta_remota.out.txt).
3. Il metodo: confronta la formula di estimate.py con scripts/contrastive_benchmark_readout.py::measured_allocation (è lo stesso stimatore registrato prima?). Il costo per aggiornamento usato (circa 1,28-1,32 s) è il massimo fra il tempo totale diviso 576 e la media dei passi normali corretta per le diagnostiche: è prudente o ottimistico per un training lungo? Guarda nelle metriche: tempo dei passi normali, dei passi con diagnostiche di gradiente (finestra densa 513-576 del benchmark, in produzione una ogni 100 passi), dei passi con valutazione e checkpoint (ogni 500), attese sui dati (t_data_s), avvio. Stima che cosa cambia su 19.618 passi.
4. Riscontro esterno: cerca nel repository (results/infra, docs/claude_GPT_shared, docs/decisioni.md) i tempi reali di training 30M a 19.618 passi già eseguiti su quattro GPU (per esempio T100-G e i bracci del tokenizer) e confrontali con la proiezione di circa 7,1-7,2 ore per braccio.
5. Che cosa il preventivo NON comprende e che cosa succede se un job fallisce o va in timeout: la continuazione interrotta si può riprendere da un checkpoint intermedio o va rifatta dal checkpoint a 5.000 (leggi validate_resume)? Quanto costerebbe un rilancio? Il tetto di 131 lo coprirebbe?
6. Il cancello di spesa nel codice (validate_measured_budget in scripts/contrastive_run.py): che cosa confronta (allocazioni per braccio e per fase, tetto approvato, pin delle decisioni)? È coerente con i numeri del preventivo?
7. Spazio su disco: stima l'occupazione delle uscite dei sei job (checkpoint da circa 463 MB, quanti ne restano per braccio con keep_checkpoints e ckpt_every 500, metriche, ricevute). Nota: Simone il 27/11 ha chiesto di salvare le uscite dei prossimi job su SCRATCH (WORK è quasi pieno); il protocollo dice dove andranno le uscite?` },
  { key: 'a6-accettazione-critico', compito: `
## La tua parte: revisore critico della proposta di accettazione e del vincolo fra nuovi sorgenti e vecchie ricevute (punto 4 della richiesta di GPT)
Sei un critico severo: cerca attivamente i punti deboli, e dove la proposta regge dillo con le prove.
1. Che cosa propone esattamente GPT (protocollo docs/contrastive_training_resume_20261202.md, sezioni «Che cosa coprono le evidenze» e «Dal verdetto tecnico al confronto scientifico»; docs/decisioni.md voce del 02/12; docs/reviews/contrastive_cn_restart_science_20261202.md): riconoscere il solo rilievo CN storico come «spiegato» dal diagnostico SUPPORTED, mantenendo le altre verifiche e le soglie originarie.
2. Che cosa era registrato PRIMA dei dati: leggi in docs/decisioni.md le voci della linea 3 del 20/11, del 21/11 e del 22/11 (criterio dell'1% sulla ripresa, limite «localizzare al primo passo, per rank, tensore e gruppo DDP», regole della prova mirata) e la proposta firmata da Simone (faa4a8d7: cercane il contenuto nel repository). La proposta di oggi è coerente con quelle regole o è una deroga a un criterio firmato, che va dichiarata come tale e firmata da Simone? Una regola scritta dopo i dati è post hoc: segnalalo dove vale.
3. Il rapporto storico del preflight (readout_execution_20261121/preflight_readout.json.gz, decomprimilo): quali altri controlli conteneva e con quale esito (failure_reasons, inconclusive_reasons, zero_weight_parity, numeric_context_across_runs, ripresa di CR, trajectory_drift_descriptive)? Il rilievo CN è davvero l'unico fallimento? Ci sono voci inconclusive o descrittive che la proposta lascerebbe passare in silenzio?
4. Le evidenze bastano per i TRE bracci? Che cosa copre la misura del 27/11 (solo CN, fork a 544, 32 aggiornamenti, un nodo, codice del diagnostico) e che cosa copre il test CPU/Gloo del candidato (codice di produzione, tre bracci, modello piccolo)? Per C0 non è mai esistita una prova di ripresa su CUDA; per CR la ripresa ordinaria aveva superato l'1% oppure no (leggi i numeri)? Indica i rischi CONCRETI rimasti e, per ciascuno, se serve una misura aggiuntiva su GPU oppure basta un'osservazione a costo zero durante i training (per esempio: i primi 576 passi della prima fase di ogni braccio confrontati con le metriche archiviate del benchmark continuo dello stesso braccio; i gruppi DDP registrati nelle due fasi; le ricevute dei quattro rank).
5. Il vincolo proposto per il futuro «adattamento» (autenticare la coppia dei rapporti storici esatti, lo stesso fork, il diff di esecuzione rivisto, pin del budget e della decisione; rifiutare un ulteriore fallimento, un rapporto diverso, un altro sorgente, un'altra coorte): è sufficiente? Che cosa manca perché non diventi un lasciapassare generico (per esempio: il motivo di fallimento ammesso deve essere ESATTAMENTE quello archiviato; i due digest dei sorgenti, vecchio e nuovo, vanno entrambi fissati; il diff ammesso deve essere dimostrato neutro a politica spenta; le ricevute storiche prodotte dal sorgente vecchio restano valide per calibrazione, coorte, benchmark e preventivo?). Guarda come il codice tratta oggi un caso simile: scripts/contrastive_source_compat.py (validate_historical_evidence).
6. Il piano plan.json del candidato ha training_approved=false e submit_jobs=false: nulla nel diff abilita di fatto un training? Cerca scorciatoie.
7. Coerenza con le regole del progetto (CLAUDE.md nel tuo contesto): soglie congelate prima di guardare, dichiarazione dei costi, firme di Simone, ruoli della linea 3 (lanci alla chat Claude «0- leggi le tabelline»).` },
  { key: 'a8-gruppi-ddp', compito: `
## La tua parte: i gruppi DDP («bucket») e l'equivalenza con un training continuo
Il meccanismo: dopo un riavvio il primo backward usa i gruppi di costruzione di DDP (2 gruppi); dal secondo backward DDP usa i gruppi ricostruiti secondo l'ordine in cui i gradienti sono diventati pronti nel primo backward (7 gruppi). Un training continuo ha ricostruito i gruppi una volta sola, dopo il PRIMO backward del run (passo 1). Il backward preparatorio fa sì che l'aggiornamento 5.001 usi gruppi ricostruiti; ma i gruppi ricostruiti alla ripresa nascono dall'ordine dei gradienti sul batch del passo 5.001, quelli del continuo dall'ordine sul batch del passo 1. La ripresa equivale al continuo solo se i due ordini coincidono.
1. Evidenze storiche su questo punto. Analizza: le tracce DDP archiviate nel clone (results/infra/contrastive_targets_20261118/benchmark_execution_20261121/{C0,CN,CR}/ e reloads_execution_20261121/{CN_A,CN_B,CR_A,CR_B}/: file trace-*.ddp.jsonl e simili) e le ricevute del diagnostico (${RACCOLTA}/run/{ordinary,warm}/observation.rank*.json con l'elenco dei gruppi e dei parametri, e actual_bucket_order in run/report.json). Per ogni run: quanti gruppi, di che dimensione, con quali parametri e in che ordine, prima e dopo la ricostruzione. I gruppi ricostruiti coincidono fra continuo (ordine del passo 1) e riprese (ordine del passo 545), per CN e per CR? Esiste un'evidenza per C0? I gruppi sono gli stessi nei tre bracci?
2. Che cosa determina l'ordine in cui i gradienti diventano pronti sul rank 0 in questo trainer: leggi _ddp_wrap (find_unused_parameters è acceso con queste ricette?), _Objective, _accumulate_terms, jepa_loss_terms e ContrastiveRuntime.attach. Il grafo di calcolo può cambiare STRUTTURA da un batch all'altro o da un passo all'altro (termini che escono dal grafo quando mancano i bersagli, posa assente su un rank, pesi contrastivi a zero nei primi 256 passi, diagnostiche di gradiente attive o no, termini RnC senza finestre valide)? Per ciascun caso di' se cambia l'insieme dei parametri con gradiente o soltanto i valori. Ricorda che con i pesi a zero il prodotto resta nel grafo solo se il codice non salta il termine: verificalo in backward_loss (src/wearusfm/training/jepa.py).
3. Semantica di PyTorch: leggi nel torch installato nella venv (2.14: site-packages/torch/nn/parallel/distributed.py e la documentazione nel sorgente) quando avviene la ricostruzione, se avviene una volta sola, se l'ordine è deciso dal rank 0 e trasmesso agli altri. Le letture del torch 2.2 del cluster fatte il 21/11 sono in ${WT}/docs/reviews/claude_review_contrastive_cn_restart_probe_20261121_evidence/leonardo/torch22_sorgente_20261121.out.txt e nella review ${WT}/docs/reviews/claude_review_contrastive_targets_resume_science_20261121.md.
4. Esperimento su CPU (facoltativo ma utile): con il piccolo modello dei test (vedi tests/cpu/test_contrastive_training_warmup.py e i suoi helper) e DDP su Gloo, registra i gruppi ricostruiti dopo il primo backward su batch diversi e nei tre bracci (per esempio con model._get_ddp_logging_data() o con un comm hook che elenca bucket.parameters()): l'ordine cambia con il batch o con il braccio?
5. Conclusione richiesta: quanto è concreto il rischio che al 5.001 i gruppi ricostruiti differiscano da quelli della prima fase? Il candidato registra da qualche parte i gruppi usati (nelle ricevute, nel summary)? Quale osservazione a costo zero permetterebbe di verificarlo in produzione per ciascun braccio (per esempio registrare _get_ddp_logging_data() nella prima fase dopo la ricostruzione e nella continuazione dopo il backward preparatorio, e confrontarli)?
6. Altro punto dello stesso tipo: nel diagnostico il backward preparatorio passava da un comm hook di riferimento, in produzione dal percorso nativo. La misura del 27/11 dimostra che i due percorsi danno lo stesso risultato su NCCL (gamba ordinaria con hook identica byte per byte alla ripresa storica nativa; gamba riscaldata con hook uguale al continuo nativo)? Controlla nei risultati raccolti.` },
]

const risultati = await pipeline(
  DIMENSIONI,
  (d) => agent(
    COMUNE + d.compito + `

## Dove scrivere
Cartella di lavoro tua: ${R}/agents/${d.key}/ (creala). Rapporto completo, con i comandi eseguiti e le uscite essenziali: ${R}/reports/${d.key}.md. Restituisci l'oggetto strutturato richiesto.`,
    { label: `revisione:${d.key}`, phase: 'Revisione', schema: SCHEMA, model: 'opus' }
  ),
  async (review, d) => {
    if (!review) return { key: d.key, review: null, verified: [] }
    const ordine = { bloccante: 0, importante: 1 }
    const seri = review.rilievi.filter((f) => f.gravita in ordine).sort((a, b) => ordine[a.gravita] - ordine[b.gravita])
    const scelti = seri.slice(0, 4)
    if (seri.length > scelti.length) log(`${d.key}: ${seri.length - scelti.length} rilievi seri oltre il quarto non passano dalla controprova`)
    const lenti = [
      'Lente dei fatti: il fatto affermato dal rilievo è vero? Controllalo sulle fonti (codice, evidenze archiviate) riga per riga, se serve con un piccolo esperimento su CPU, e prova a confutarlo.',
      'Lente delle conseguenze: ammesso che il fatto sia vero, cambia davvero il risultato scientifico, il costo o il rischio dei training? È già coperto da un altro controllo del codice o del protocollo? La gravità dichiarata è giusta?',
    ]
    const verified = await parallel(scelti.map((f) => () =>
      parallel(lenti.map((lente, i) => () => agent(
        COMUNE + `
## La tua parte: controprova di un rilievo
Un revisore ha segnalato il rilievo qui sotto. Il tuo compito è provare a CONFUTARLO. ${lente}
Se non riesci a confutarlo, di' che regge e indica la gravità corretta secondo le definizioni date sopra (oppure «infondato» se il rilievo è falso). Non proporre rilievi nuovi. Il rapporto del revisore è in ${R}/reports/${d.key}.md.

Rilievo ${f.id} (gravità dichiarata: ${f.gravita})
Titolo: ${f.titolo}
Dove: ${f.dove}
Prova portata dal revisore: ${f.prova}
Correzione proposta: ${f.correzione}

## Dove scrivere
Cartella di lavoro tua: ${R}/agents/controprova-${d.key}-${f.id}-${i + 1}/ (creala solo se ti serve). Rapporto: ${R}/reports/controprova-${d.key}-${f.id}-${i + 1}.md. Restituisci l'oggetto strutturato richiesto.`,
        { label: `controprova:${d.key}:${f.id}:${i + 1}`, phase: 'Controprova', schema: VERDETTO, model: 'opus' }
      ))).then((votes) => ({ finding: f, votes: votes.filter(Boolean) }))
    ))
    return { key: d.key, review, verified: verified.filter(Boolean) }
  }
)
return risultati.filter(Boolean)
