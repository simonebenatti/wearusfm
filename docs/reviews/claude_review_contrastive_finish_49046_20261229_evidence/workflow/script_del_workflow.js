export const meta = {
  name: 'review-finish-49046-79077c9f',
  description: 'Sei lettori in sola lettura sul pacchetto GPT delle cinque continuazioni a 49.046, verifica avversaria dei rilievi e critico di completezza',
  phases: [
    { title: 'Lettura', detail: 'sei dimensioni: genitori, primo aggiornamento, ingressi e monitor, invio, tetto e documenti, trainer e vincolo' },
    { title: 'Verifica', detail: 'un verificatore per dimensione prova a smontare i rilievi' },
    { title: 'Completezza', detail: 'che cosa non ha controllato nessuno' },
  ],
}

const R = '/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_finish'
const C = R + '/clone'
const S = C + '/scripts/release'
const A = C + '/results/infra/contrastive_targets_20261118'
const T = C + '/tests/cpu'

const PRE = `Sei un revisore in SOLA LETTURA: hai solo lo strumento Read. Non eseguire nulla, non scrivere nulla, non cercare sul web. Rispondi in italiano, con frasi brevi e concrete.

CONTESTO. Progetto di machine learning su un cluster SLURM (Leonardo). GPT ha preparato un pacchetto per lanciare cinque continuazioni di training («celle»): C0-49046 (da 39.237 a 49.046 aggiornamenti), CN-39237 e CR-39237 (da 19.618 a 39.237), CN-49046 e CR-49046 (da 39.237 a 49.046). C0, CN, CR sono tre «bracci» (tre obiettivi di training). Ogni cella è un job da 4 GPU con un ID logico monouso: un job che fallisce NON si può rilanciare (un tentativo per ID), quindi un difetto del controller che fa fallire un job sano costa la cella. Il genitore di C0-49046 è il «recupero» C0 a 39.237 (job 474339, campagna contrastive-c0-recovery-20261226, concluso bene il 29/12). Un tentativo precedente (job 110748, campagna contrastive-extension-20261216) è FALLITO a 33.416 e il suo archivio non va mai usato. I genitori di CN-39237 e CR-39237 sono i job 21714 e 21716 a 19.618 (campagna contrastive-long-20261203). Le celle a 49.046 di CN e CR partono solo dopo il proprio 39.237 e dopo che C0-49046 ha superato il primo aggiornamento 39.238 («lead»).
Il candidato è il commit 79077c9f, un solo commit sopra 4ef65e40 (candidato del recupero, già rivisto e usato in produzione). Io devo decidere se approvarlo per il deploy. Tu fai UNA parte della review, descritta sotto.

CHE COSA CONTA COME RILIEVO.
- BLOCCANTE: lasciato com'è, (a) ammette un genitore o una ricetta sbagliati, oppure (b) fa fallire un job GPU già inviato per una ragione che non è un guasto vero (consumando l'ID), oppure (c) permette un doppio invio o lascia aperta una vecchia via d'invio, oppure (d) supera il tetto approvato, oppure (e) rende impossibile superare i controlli previsti con i file VERI (il lancio si ferma finché non c'è un candidato nuovo).
- MINORE: difetto reale che non impedisce un lancio corretto (messaggio fuorviante, controllo debole, documento impreciso, caso limite improbabile).
- NOTA: osservazione utile senza difetto.
Segnala solo cose concrete, con file e righe. Niente stile, niente rifattorizzazioni. Se una cosa è giusta, mettila in controlli_superati in una riga, con file e righe. Se non puoi verificarla con i file indicati, mettila in non_verificabili e di' quale file o misura servirebbe. Non dare per buona un'ipotesi: quando una domanda sotto chiede «regge?», la risposta deve venire dal codice che leggi, non dal nome di una funzione o da un commento. I test sono indizi, non prove: di' se un test usa dati finti costruiti apposta per passare.

FILE COMUNI (percorsi assoluti; leggi solo quelli che ti servono, a pezzi se sono lunghi):
- Fatti già verificati oggi dal revisore principale, DA LEGGERE PER PRIMO: ${R}/fatti_verificati.md
- Letture complete su Leonardo: ${R}/leonardo/letture12_genitori_percorsi_coda_20261229.out.txt
- Diff completo 4ef65e40 → 79077c9f (3.618 righe): ${R}/diff_4ef65e40_79077c9f.patch ; elenco dei file cambiati: ${R}/file_cambiati.txt
- Versioni PRECEDENTI dei file modificati: ${R}/base/scripts/release/contrastive_c0_inputs.py, ${R}/base/scripts/release/contrastive_c0_monitor.py, ${R}/base/scripts/release/contrastive_extension_jobs.py, ${R}/base/tests/cpu/test_contrastive_c0_recovery.py
- Candidato estratto (albero completo): ${C}
  - Nuovi: ${S}/finish_49046.py (360 righe, controller sul cluster), ${S}/finish_review.py (182, inventario, blocco di review, vincolo), ${S}/finish_submit.py (211, preparazione degli invii sul Mac), ${C}/scripts/slurm/finish_49046.sbatch (30)
  - Storici su cui poggia: ${S}/contrastive_extension_jobs.py (456), ${S}/contrastive_long_jobs.py (363), ${S}/c0_recovery.py (294, controller del recupero, già usato in produzione: utile per confronto), ${S}/c0_review.py (149), ${S}/contrastive_long_binding.py (148), ${S}/contrastive_extension_binding.py (130), ${S}/contrastive_extension_recipe.py (147), ${S}/contrastive_extension_readout.py (252), ${S}/contrastive_long_readout.py (139), ${S}/contrastive_long_sources.py (78), ${S}/contrastive_c0_inputs.py (183), ${S}/contrastive_c0_monitor.py (205)
  - Invio comune: ${C}/scripts/submit_job.py (336), ${C}/scripts/slurm/campaign_checkout.sbatch (61), ${C}/scripts/slurm/lib_code_dir.sh (65); preparatore del comando sul Mac, fuori dal candidato: /Users/simonebenatti/dev/wearusfm/scripts/mac_launcher_command.py
  - Test nuovi: ${T}/test_contrastive_finish_budget.py (90), ${T}/test_contrastive_finish_jobs.py (257), ${T}/test_contrastive_finish_probes.py (116), ${T}/test_contrastive_finish_review.py (260), ${T}/test_contrastive_finish_submit.py (378)
  - Dati del pacchetto: ${A}/finish_49046_20261229/estimate.py, estimate.json, inventory.json, preflight_coordinamento.json, parents/C0-19619.json, parents/C0-39237.json, parents/recovery_binding.json
  - Dati storici: ${A}/c0_recovery_20261226/ (estimate.json, estimate.py, incident.json, inventory.json, original_binding.json), ${A}/extension_49046_20261216/ (estimate.json, estimate.py, inventory.json, parents/C0-19618.json, parents/C0-5000.json, parents/CN-5000.json, parents/CR-5000.json), ${A}/training_proposal_20261202/estimate.json, ${A}/releases/benchmark_20261121/benchmark_C0.job.json (e _CN, _CR)
  - Documenti: ${C}/docs/contrastive_finish_49046_20261229.md (121 righe, piano e sequenza), ${C}/docs/contrastive_finish_storage_20261229.md (47, coda, scadenze, spazio), ${C}/docs/decisioni.md (la voce nuova è in fondo: leggi le ultime 15 righe), ${C}/docs/contrastive_49046_handoff_20261216.md, ${C}/docs/contrastive_49046_plan_20261216.md
- Uscite dei comandi rieseguiti: ${R}/uscite/04_matrix.json (matrice delle celle), ${R}/uscite/05_describe.txt (blocco di review), ${R}/uscite/03_pytest.txt
`

const DIM = [
  { key: 'genitori', titolo: 'Ammissione dei genitori e verifica degli archivi', testo: `LA TUA PARTE: ammissione dei genitori e verifica degli archivi.
Leggi per intero finish_49046.py; poi in contrastive_extension_jobs.py le funzioni archive, check_accounting, receipt_for, verified_parent, stage, check_final; contrastive_extension_binding.py; in contrastive_long_jobs.py le funzioni cell_files, preserve, archive_phase, checked_checkpoint, check_resources; in finish_review.py la funzione evidence e le costanti; i tre file in parents/; test_contrastive_finish_jobs.py.
Domande.
1. Per ciascuna delle cinque celle: quale archivio genitore, quale ricevuta e quali impronte vengono controllati sul login (run --validate-only) e sul nodo (run)? Fai una tabella breve in controlli_superati.
2. Esiste un percorso che ammette: l'archivio del job fallito 110748 (campagna contrastive-extension-20261216, C0/39237), un C0 a 39.237 diverso da 474339, un genitore CN/CR di un altro deploy, un genitore cambiato dopo la validazione sul login? Segui il codice riga per riga, compreso il commento in verified_parent su base.verified_parent(arm, 39237, signed): è vero che quella chiamata si ferma a 19.618 e non tocca mai l'archivio di 110748?
3. Con i file VERI (struttura in fatti_verificati.md): c'è un controllo che l'archivio vero del recupero o gli archivi veri a 19.618 NON possono soddisfare (nomi di chiavi, insieme «required», uguaglianza del campo binding, campo campaign di allocation.json, summary["code"], numero di file)? Un controllo del genere fermerebbe tutte le celle alla validazione.
4. verify_completed sugli archivi FUTURI (CN-39237, CR-39237 e le tre celle a 49.046): ogni file dell'insieme «required» viene davvero scritto in archivio da old.archive_phase? Segui cell_files/preserve/archive_phase e di' per nome: lead_decay.json, first_update.json, input_check.json, allocation.json, <braccio>.<passo>.config.json, release.json, checkpoint_postdecay.pt. Se un file richiesto non viene archiviato, di' quale comando fallirebbe e quando.
5. Ordine e gestione degli errori in execute: che cosa succede se un controllo fallisce prima di control.mkdir (resta una ricevuta? l'ID è consumato?), quali eccezioni vengono inghiottite, se il blocco finale può dichiarare PASSED un training incompleto.
6. Dipendenze da file su SCRATCH che potrebbero sparire o cambiare prima della fine della tranche (per esempio la cartella di controllo del recupero): elencale tutte, con la riga.` },
  { key: 'lead', titolo: 'Primo aggiornamento, prova a 19.619 e filtro a 39.238', testo: `LA TUA PARTE: prova del primo aggiornamento, portabilità della prova a 19.619 e filtro a 39.238 («lead»).
Leggi per intero contrastive_extension_readout.py e contrastive_long_readout.py; in finish_49046.py: proof_for, first_update, lead_proof, recovery_gate, verify_completed, execute; in finish_submit.py: needs_lead, check_lead, validate_login, accounting_ok, required_jobs; in contrastive_extension_jobs.py: stage; parents/C0-19619.json e parents/C0-39237.json; i test test_contrastive_finish_jobs.py e test_contrastive_finish_submit.py dove toccano la prova.
Domande.
1. Che cosa restituisce ESATTAMENTE verify_first_update(folder, "C0", 49046, release, archivio di C0 a 39.237) per il job vero di decay? Ricava dal codice: chiavi, lista O-A.updates, nomi dei file in O-C e in profiles, prefix_sha256, update. Parti dai file che base.stage copia dal genitore (checkpoint, summary, metrics e tutti i file che cominciano per ddp_) e da quelli che il trainer scriverà dopo la ripresa. Confronta riga per riga con ciò che pretende check_lead (finish_submit.py). check_lead può RESPINGERE una prova vera e corretta? Se sì, CN-49046 e CR-49046 non partirebbero mai. Può ACCETTARNE una sbagliata? Usa come riscontro la prova vera a 19.619 (fatti_verificati.md): la relazione fra la O-A del primo aggiornamento e la O-A della ricevuta del genitore a 19.618 è la stessa che check_lead assume a 39.238?
2. I nomi attesi ddp_resume_warmup.step0039238.rank{0..3}.json e numeric_profile.resume49046.rank{0..3}.json: da dove vengono nel codice del readout (o dove sono fissati)? Sono coerenti con i nomi veri del recupero (step0019619, resume39237)?
3. La decisione dice: ciascun decay di CN/CR richiede il proprio 39.237 completo e verificato e il primo passo 39.238 di C0 verificato, con C0 attivo o completato bene. È imposto sia sul login sia sul nodo? Che cosa succede se C0-49046 è PENDING, FAILED, TIMEOUT, CANCELLED, oppure COMPLETED con ricevuta non valida? E se cambia stato fra la validazione sul login e la partenza sul nodo?
4. CN-39237 e CR-39237 dipendono dalla prova a 19.619 del recupero (recovery_gate)? È imposto prima di partire? La prova è confrontata byte per byte con parents/C0-19619.json?
5. lead_proof e first_update(LEAD) leggono i file di un job IN ESECUZIONE (metrics.jsonl che cresce, release.json, allocation.json): ci sono letture non atomiche o incoerenze possibili? Che cosa viene letto o ricalcolato sul nodo di login (limite: 10 minuti di CPU per processo; metrics.jsonl del genitore pesa circa 590 MB)?
6. verify_phase per endpoint 49.046: in produzione è stato eseguito solo fino a 39.237. C'è qualcosa nel readout che vale solo per 39.237 e può rompersi a 49.046 (confine dello schedule a 39.237, blocchi di «coverage», aggiornamenti attesi, nome checkpoint_postdecay.pt)?` },
  { key: 'ingressi', titolo: 'Scansione degli ingressi e monitor', testo: `LA TUA PARTE: scansione degli ingressi sul nodo e monitor.
Leggi per intero contrastive_c0_inputs.py e contrastive_c0_monitor.py (candidato) e le loro versioni precedenti in base/; nel diff le parti su questi due file; in finish_49046.py: check_scan, execute, main (azione scan); in c0_recovery.py: check_totals; i tre file benchmark_C0.job.json, benchmark_CN.job.json, benchmark_CR.job.json; contrastive_extension_recipe.py; test_contrastive_finish_probes.py.
Domande.
1. Che cosa entra in metadata_and_header_inventory_sha256? Dipende dal braccio, dall'endpoint, dall'ora, dalle date di accesso, dai percorsi assoluti, dall'ordine? check_scan pretende che la scansione di OGNI cella dia l'impronta 3786138b… ottenuta dal recupero (braccio C0, endpoint 39.237). A dati invariati, una scansione per CN-39237, CR-39237, C0-49046, CN-49046, CR-49046 dà quella stessa impronta PER COSTRUZIONE? Confronta nei tre benchmark_*.job.json i campi inputs e roots, e nelle ricette i campi che la scansione usa (datasets, nested, loader.pose_root). Se anche un solo campo usato dall'impronta differisce fra bracci o fra endpoint, è BLOCCANTE: il job fallirebbe dopo circa 4 minuti con l'ID consumato.
2. I totali 18.972 / 17.074 / 53.120 valgono per CN e CR (stessa eleggibilità, stessi pesi)?
3. Modi di fallire non dovuti ai dati: SLURM_JOB_ID, timeout di 1.800 s, stdout sporcato da altre stampe prima del JSON (execute fa json.loads dell'uscita del figlio), il controllo d'inventario e del vincolo rifatto dentro il figlio «scan».
4. Monitor: per ogni cella _bounds dà gli estremi giusti? Con cell=None il comportamento è identico a prima (formato del log del recupero)? Il monitor può influire sull'esito del training o ucciderlo? All'avvio metrics.jsonl contiene già le righe del genitore fino al passo di partenza: il primo campione è il limite inferiore; _tail e _Progress lo trattano bene? Un passo fuori dai limiti (per esempio una riga del genitore) genera solo un errore di lettura consultivo?
5. La scansione apre le intestazioni di 53.120 array e 18.972 metadati su SCRATCH: il documento dice che può aggiornare la data di accesso. È coerente con il codice (che cosa viene aperto, quanto viene letto)?` },
  { key: 'invio', titolo: 'Preparazione degli invii, ID, vecchie vie', testo: `LA TUA PARTE: preparazione degli invii sul Mac, indipendenza degli ID, blocco delle vecchie vie d'invio, launcher.
Leggi per intero finish_submit.py, finish_49046.sbatch, scripts/submit_job.py, /Users/simonebenatti/dev/wearusfm/scripts/mac_launcher_command.py, campaign_checkout.sbatch, lib_code_dir.sh; in finish_review.py: require_binding, bind, verify; le vecchie vie: in contrastive_extension_jobs.py command/prerequisites/submit_arguments, in c0_recovery.py command/prerequisites, in contrastive_long_jobs.py prepared_command/dependencies, e i rispettivi require_binding (contrastive_extension_binding.py, c0_review.py, contrastive_long_binding.py); test_contrastive_finish_submit.py; nel documento principale le sezioni «Sequenza riservata al coordinamento» e seguenti.
Domande.
1. Un tentativo per ID: esiste una sequenza di azioni dell'operatore che produce due invii per la stessa cella, o un invio con un ID già usato? Che cosa scrive submit_job.py alla prenotazione (crea la cartella dell'ID prima di sbatch?) e che valori può assumere «stato» in state.json? Un job inviato bene e poi concluso può avere uno stato diverso da "sottomesso"? Se sì, ledger_job e il controllo sul ledger del recupero lo rifiuterebbero: è BLOCCANTE solo se succede nel flusso normale (per esempio una riconciliazione che cambia lo stato).
2. Vecchie vie d'invio nel checkout di deploy della tranche (HEAD = candidato + un commit che aggiunge solo release_binding.json della finish): per ciascuna (estensione del 16/12, recupero del 26/12, campagna lunga del 03/12) indica la riga esatta che la ferma. Ne resta una capace di preparare un invio per una delle cinque celle o per C0-39237?
3. Argomenti resi per sbatch, per il checkout e per ogni cella GPU: ordine, --deadline, --time, --signal, --export (CODE_DIR, EXPECTED_SHA, TORCH_DIST_INIT_BARRIER, PARENT_JOB, PARENT_RECEIPT, PARENT_CHECKPOINT, LEAD_JOB), launcher e cella come argomenti posizionali. Confrontali con ciò che pretendono finish_49046.sbatch (variabili obbligatorie, numero di argomenti, uguaglianza di CODE_DIR) e finish_49046.py (os.environ, check_resources: nome del job, limite di tempo, risorse). submit_job.py aggiunge --job-name e --comment? C'è un'opzione che si scontra con l'intestazione #SBATCH (qos normal, partizione, output, error)? Per il checkout: --script-stdin e la posizione degli argomenti dopo «--».
4. accounting_ok: il formato delle righe coincide con l'uscita vera di sacct (fatti_verificati.md)? Che cosa succede con una riga in più, un job con più righe, un file più vecchio di 300 s? validate_login: logica per C0-49046, CN/CR-39237, CN/CR-49046.
5. check_window: fuso orario (CET fisso a +1), confronto con la semantica di --deadline di SLURM, casi al limite.
6. --gpu-ore passato al ledger per ogni cella: coincide con le GPU-ore richieste nella matrice?
7. Chi è l'operatore nel ledger (--agente) e come viene legato lo SHA di deploy (mac_launcher_command.py riceve worktree e SHA: che cosa controlla prima di restituire cmd e workdir? esegue qualcosa?).` },
  { key: 'tetto', titolo: 'Tetto, tempi, spazio e documenti', testo: `LA TUA PARTE: preventivo, tetto, orari, spazio, coerenza dei documenti.
Leggi estimate.py e estimate.json del pacchetto, i tre estimate.json storici (extension_49046_20261216, c0_recovery_20261226, training_proposal_20261202), uscite/04_matrix.json, in finish_review.py la funzione budget, in finish_submit.py allocation e check_window, in finish_49046.py limit, in contrastive_extension_jobs.py budget/trainer_limit/allocation, test_contrastive_finish_budget.py, preflight_coordinamento.json, i due documenti nuovi per intero e la voce nuova in fondo a docs/decisioni.md.
Compito: RICALCOLA ogni numero dei due documenti e della voce di decisioni partendo dai JSON e dall'aritmetica, e per ogni scarto riporta il valore scritto e quello ricalcolato. In particolare:
1. Tabella «Piano e costo incrementale»: aggiornamenti, stime, walltime, GPU-ore e ore locali richieste per riga, e i totali (68.665; 86,447; 151; 1.208,2667). Le ore locali: 32 CPU per ora di job GPU, 4 CPU per il checkout.
2. Frasi sui costi: 20.512/19.619, 16.435/14.618, 17.118/14.618; 86,446865 e 691,574923; 99,052799 e 792,422392; 1,478; «circa 9 h 34» per la catena CR; 177,38 con 2,325 s per passo; 153 e 1.224,666667; 59,651111 e 477,281111; 210,651111 e 1.685,547778; 271,333333 e 2.171,466667; «coincide con le cinque quote residue del piano da 194,67 GPU-ore».
3. Formula del walltime in estimate.py e uguaglianza con l'allocazione del 16/12 per ogni cella; minimum_trainer_s; trainer_limit_s = wall − 300; che cosa succede in limit() con la preparazione osservata (266 s).
4. Documento storage: tabella delle finestre (ora limite di avvio = scadenza − tempo massimo, per ogni riga), «24 h 24», «18 h 30», «63 h 26», «52 h 11 min», 63,9 GiB, 1.517.038.500 byte = 1,413 GiB, 13,587, 63,587, «circa 0,31 GiB», 7,48 GiB, 2,465 GiB, 55 GPU-ore e 440 ore locali per DELTA.
5. Coerenza fra documento principale, documento storage, decisioni.md, estimate.json e la matrice: scadenze (checkout 03/01 23:30, pre-decay 04/01 23:30, decay 05/01 23:30), ID, nomi di campagna, percorsi. Le scadenze stanno prima della fine del conto (07/01/2027) e prima della data di esposizione degli ingressi su SCRATCH citata (08/01/2027 03:47:19)?
6. budget() in finish_review.py: che cosa blocca davvero (uguaglianza con estimate.py, 151 e 1.208,266667, scadenze)? Il tetto di 151 GPU-ore può essere superato da una sequenza di invii permessa dal codice?
Un numero sbagliato in un documento è MINORE; diventa BLOCCANTE solo se il codice usa il valore sbagliato o se il tetto approvato può essere superato.` },
  { key: 'trainer', titolo: 'Identità del trainer, inventario, blocco e vincolo', testo: `LA TUA PARTE: identità del trainer, inventario dei sorgenti, blocco di review e vincolo.
Leggi per intero finish_review.py e c0_review.py; contrastive_long_sources.py; contrastive_long_binding.py (verify_proof, review_proof, clean, git, REVIEW_REF); in contrastive_extension_jobs.py: inventory, verify_sources, release_fields, validate_extension_release; in contrastive_long_jobs.py: runner_args (e da lì risali al programma che viene eseguito: leggi quel file, è il «runner», e trova dove valida la release e che cosa stampa con --validate-only); inventory.json del pacchetto e quello di c0_recovery_20261226; test_contrastive_finish_review.py; il diff di tests/cpu/test_contrastive_c0_recovery.py.
Domande.
1. Il diff cambia qualcosa di ciò che il trainer esegue (sorgenti sotto src/, ricette, ordine del loader, schedule)? Come viene imposta l'impronta dei sorgenti 3227df87… sul login, sul nodo e nel dry run? verify_sources ora delega sempre a finish_review.check_inventory(observed): un cambio di un sorgente di training o di una ricetta fa ancora fallire il controllo? Segui c0_review.inventory e c0_review.check_inventory con l'argomento observed.
2. DOMANDA CRUCIALE. finish_49046.dry_run fa json.loads dell'intera uscita standard del runner con --validate-only e poi finish_submit.runner_ok pretende l'uguaglianza ESATTA con il dizionario {recipe_valid: true, release_valid: true, execution_started: false, source_sha256, config_sha256}. Ricava dal codice del runner l'uscita ESATTA con --validate-only: quali chiavi, quali valori, una sola riga JSON o anche altre stampe su stdout? L'uscita vera soddisfa runner_ok? Nel controller del recupero (c0_recovery.py) l'uscita non veniva analizzata, quindi questo confronto non è mai stato provato in produzione. Di' anche se i test nuovi eseguono il runner vero o un sostituto.
3. validate_extension_release smista sulla chiave finish_campaign: chi lo chiama (il runner dentro il processo di training?) e con quali argomenti; una release con finish_campaign può saltare un controllo che la via storica faceva? La release della tranche conserva campaign = campagna storica del 16/12 e aggiunge finish_campaign, parent_receipt_sha256, recovered_c0_receipt_sha256: il runner o il trainer hanno un controllo sull'insieme delle chiavi della release che le chiavi nuove violerebbero?
4. Blocco e vincolo: che cosa deve contenere il file di review perché bind-review riesca (espressione regolare BLOCK, un solo blocco, uguaglianza del JSON, intestazione esatta del recinto)? Su quali rami deve stare il commit di review? require_binding impone che il deploy sia il candidato più un solo commit che aggiunge solo release_binding.json? Il vincolo può essere falsificato o riusato per un altro candidato? Un testo attorno al blocco (titoli, condizioni) dà fastidio? Una seconda occorrenza della riga d'apertura del recinto in una citazione farebbe fallire il vincolo?
5. Copertura dell'inventario: quali file eseguiti sul cluster o sul Mac sono fissati da inventory.json (EXTRA più l'inventario del recupero) e quali NO (per esempio finish_49046.sbatch, lib_code_dir.sh, submit_job.py, campaign_checkout.sbatch, contrastive_extension_readout.py, mac_launcher_command.py che sta fuori dal candidato)? Per ciascun file non fissato, di' se lo protegge comunque il fatto che il checkout è congelato su uno SHA.` },
]

const FINDINGS = {
  type: 'object',
  properties: {
    controlli_superati: { type: 'array', items: { type: 'string' } },
    rilievi: { type: 'array', items: { type: 'object', properties: {
      id: { type: 'string' },
      gravita: { type: 'string', enum: ['BLOCCANTE', 'MINORE', 'NOTA'] },
      certezza: { type: 'string', enum: ['alta', 'media', 'bassa'] },
      titolo: { type: 'string' },
      fonte: { type: 'string' },
      descrizione: { type: 'string' },
      scenario: { type: 'string' },
      rimedio: { type: 'string' },
    }, required: ['id', 'gravita', 'certezza', 'titolo', 'fonte', 'descrizione', 'scenario', 'rimedio'] } },
    non_verificabili: { type: 'array', items: { type: 'string' } },
  },
  required: ['controlli_superati', 'rilievi', 'non_verificabili'],
}

const VERDICTS = {
  type: 'object',
  properties: {
    verdetti: { type: 'array', items: { type: 'object', properties: {
      id: { type: 'string' },
      esito: { type: 'string', enum: ['CONFERMATO', 'RESPINTO', 'INCERTO'] },
      gravita_corretta: { type: 'string', enum: ['BLOCCANTE', 'MINORE', 'NOTA'] },
      motivo: { type: 'string' },
      fonte: { type: 'string' },
    }, required: ['id', 'esito', 'gravita_corretta', 'motivo', 'fonte'] } },
  },
  required: ['verdetti'],
}

const CRITIC = {
  type: 'object',
  properties: {
    buchi: { type: 'array', items: { type: 'object', properties: {
      area: { type: 'string' },
      perche_conta: { type: 'string' },
      come_verificarlo: { type: 'string' },
      urgenza: { type: 'string', enum: ['prima_del_deploy', 'prima_di_un_invio', 'dopo'] },
    }, required: ['area', 'perche_conta', 'come_verificarlo', 'urgenza'] } },
  },
  required: ['buchi'],
}

const out = await pipeline(
  DIM,
  d => agent(PRE + '\n' + d.testo + `\n\nNumera i rilievi con il prefisso «${d.key}-» (per esempio ${d.key}-1).`,
    { label: 'lettura:' + d.key, phase: 'Lettura', schema: FINDINGS, agentType: 'fact-checker', model: 'opus' }),
  (r, d) => {
    if (!r) return { key: d.key, errore: 'lettore senza risultato' }
    const seri = r.rilievi.filter(x => x.gravita !== 'NOTA')
    if (!seri.length) return { key: d.key, lettura: r, verifica: null }
    return agent(PRE + `\nLA TUA PARTE: VERIFICA AVVERSARIA. Un altro revisore ha letto la dimensione «${d.titolo}» e ha prodotto i rilievi qui sotto. Il tuo compito è provare a SMONTARLI uno per uno rileggendo le fonti citate (file e righe) e il codice attorno. Per ogni rilievo: CONFERMATO se, rileggendo, il difetto c'è e lo scenario descritto può accadere davvero nel flusso previsto; RESPINTO se il codice o i fatti verificati lo escludono (cita la riga che lo esclude); INCERTO se dipende da qualcosa che non puoi leggere (di' che cosa). Indica anche la gravità che ritieni corretta secondo le definizioni sopra: non confermare «BLOCCANTE» se lo scenario richiede un errore dell'operatore che i controlli successivi fermerebbero, o se il danno si ferma alla validazione prima di qualunque invio senza bisogno di un candidato nuovo. Non aggiungere rilievi nuovi.\n\nRILIEVI DA VERIFICARE (JSON):\n` + JSON.stringify(seri, null, 1),
      { label: 'verifica:' + d.key, phase: 'Verifica', schema: VERDICTS, agentType: 'fact-checker', model: 'opus' })
      .then(v => ({ key: d.key, lettura: r, verifica: v }), e => ({ key: d.key, lettura: r, verifica: null, errore_verifica: String(e && e.message) }))
  }
)

const fatti = out.filter(Boolean)
log(`letture concluse: ${fatti.filter(x => x.lettura).length} su ${DIM.length}`)
const sintesi = fatti.map(x => ({
  dimensione: x.key,
  controlli: x.lettura ? x.lettura.controlli_superati.length : 0,
  rilievi: x.lettura ? x.lettura.rilievi.map(r => ({ id: r.id, gravita: r.gravita, titolo: r.titolo })) : [],
  non_verificabili: x.lettura ? x.lettura.non_verificabili : [],
}))

phase('Completezza')
const critico = await agent(PRE + `\nLA TUA PARTE: CRITICO DI COMPLETEZZA. Sei lettori hanno già coperto: genitori e archivi; primo aggiornamento e filtro a 39.238; scansione degli ingressi e monitor; preparazione degli invii, ID e vecchie vie; tetto, tempi, spazio e documenti; identità del trainer, inventario, blocco e vincolo. Qui sotto trovi che cosa hanno trovato e che cosa hanno dichiarato di non poter verificare. Il tuo compito NON è rifare il loro lavoro: è dire che cosa NON ha controllato nessuno e che conta per decidere il deploy. Leggi il documento principale (sezioni «Review e pubblicazione», «Sequenza riservata al coordinamento», «Sul nodo e alla chiusura») e finish_49046.py, e chiediti per ogni passo della sequenza: quale controllo lo protegge, e qualcuno l'ha letto? Pensa anche a: interazioni fra celle in esecuzione nello stesso momento (tre job che leggono gli stessi dati, due celle dello stesso braccio), che cosa succede se un job va in TIMEOUT o viene cancellato dal --deadline, comandi del documento che non corrispondono alle opzioni vere degli script, differenze fra l'ambiente del login e quello del nodo. Al massimo 10 buchi, solo concreti.\n\nSINTESI DEI LETTORI (JSON):\n` + JSON.stringify(sintesi, null, 1),
  { label: 'critico', phase: 'Completezza', schema: CRITIC, agentType: 'fact-checker', model: 'opus' })

return { dimensioni: fatti, critico }
