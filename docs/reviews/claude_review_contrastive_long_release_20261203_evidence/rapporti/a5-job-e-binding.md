# a5-job-e-binding

## Sintesi
Area del punto 3 (costruttore dei job, binding, launcher): non ho trovato difetti bloccanti. Ho controllato tre cose e sono giuste: (1) i sei tempi SLURM, i limiti del trainer (tempo SLURM meno 300 s) e le quote GPU, che sommano a 131 e coincidono con estimate.json e con la matrice del protocollo; (2) il formato dell'allocazione letto da scontrol, confrontato con le misure su Leonardo; (3) le condizioni di rifiuto del binding. Ci sono quattro rilievi non bloccanti, tutti gestibili con accortezze dell'operatore. Primo: il codice accetta `--dopo` (afterok) anche quando il prerequisito è ancora in coda o in esecuzione. Per le fasi iniziali questo fa fallire l'invio e brucia l'ID. Per le continuazioni apre una corsa con l'accounting (sacct) letto dentro il job, che non ammette ritardi. Secondo: la chiamata a sacct dal nodo di calcolo non ha precedenti nel progetto, e se fallisce chiude la cella di continuazione. Terzo: se la quota di WORK si esaurisce (EDQUOT) durante la copia d'archivio della fase 1, la continuazione di quel braccio diventa impossibile in questa release. Quarto: un invio rifiutato da sbatch chiude comunque la cella nel costruttore. Non ho eseguito test: avevo solo strumenti di lettura.

## Verificato
- Matrice (D1): estimate.json requested_wall_s = C0 10500/29400, CN 10200/29100, CR 10200/28500; duration() da' 02:55:00/08:10:00, 02:50:00/08:05:00, 02:50:00/07:55:00 come la tabella di docs/contrastive_long_release_20261203.md:38-40; time_limit_s = allocation-300 (contrastive_long_jobs.py:195) = 10200/29100, 9900/28800, 9900/28200 come la colonna 'Limite trainer'. Checkout 240 s = 00:04:00, 4 CPU, 2G (righe 119-122; estimate shared_checkout).
- Quote GPU-ore: quota = wall*4/3600 (riga 115); somma 117900*4/3600 = 131,0 esatto = estimate requested_including_checkout.gpu_h 131.0; checkout 0. Ore locali 117900*32/3600 + 240*4/3600 = 1048,27 = estimate core_h 1048.266667. Il test test_complete_signed_matrix asserisce entrambe.
- Tutti i tempi sono < 24 h, quindi TimeLimit di scontrol ha il formato HH:MM:SS prodotto da duration() (riga 71-72) senza prefisso dei giorni.
- checked_allocation (righe 137-145) sul formato vero: le chiavi JobId, JobName, QOS, TimeLimit, Partition, NumNodes, NumCPUs, AllocTRES esistono nell'elenco dei campi di letture_20261203.out.txt:33; AllocTRES storico 'billing=32,cpu=32,gres/gpu=4,mem=240G,node=1' (riga 35) da' gres/gpu=4 e mem=240G attesi; JobName = ID logico perche' submit_job.py:224 impone --job-name={id}; --comment=wearusfm:{id} senza spazi, quindi non disturba lo split; QOS=normal coerente con #SBATCH --qos=normal dello sbatch:9.
- checked_allocation fallisce PRIMA di control.mkdir (execute righe 292-294): nessuna cartella di controllo o archivio, costo di pochi secondi; la cella resta chiusa solo perche' l'ID e' gia' nel registro (dependencies riga 87-88).
- Un tentativo per ID: dependencies() rifiuta se ~/wearusfm_local/jobs/<ID> esiste (riga 87), quindi qualunque stato del submitter (sottomesso, ambiguo, duplicato, rifiutato, assente) chiude la cella per il costruttore; sul cluster control.mkdir(exist_ok=False) e' atomico (riga 294) e viene prima di validazione e training: due job della stessa cella non possono entrambi addestrare; X-5000 rifiuta un out esistente (riga 284) e il trainer lo ricontrolla su ogni rank prima della barriera di init (contrastive_run.py:351-352, 361, 387; TORCH_DIST_INIT_BARRIER=1 imposto da sbatch:16 e righe 124).
- --validate-only (sul login, passo 4) NON crea la cartella di uscita: contrastive_run.py:353-356 ritorna prima di qualsiasi mkdir (387); execute usa una cartella temporanea per il controllo (righe 286-290). Quindi il controllo d'ingresso non provoca il falso allarme 'existing phase' sul job vero.
- Nessun precedente rischio di sovrascrittura del primo endpoint: la fase 19618 riscrive solo SCRATCH runs/ARM; l'archivio WORK/ARM/5000 non viene toccato; numeric_profile della ripresa ha prefisso distinto 'numeric_profile.resume19618' (contrastive_run.py:270-273), quindi open('x') non collide.
- Nomi d'archivio: first_phase_pins richiede numeric_profile.rank{r}.json e ddp_layout.step0005000.rank{r}.json (righe 168-170), prodotti da contrastive_run.py:388 e ddp_layout._path (ddp_layout.py:25-26, formato 07d) e catturati dai glob di preserve (righe 243-244). Nessuna collisione fra file d'uscita (nomi fissi + ddp_* + numeric_profile*) e file di controllo (<ARM>.<END>.config.json, release.json); phase_receipt.json di controllo non esiste ancora al momento del glob.
- verify_phase(archive, arm, 5000) usato da first_phase_pins legge solo config.json, summary.json, numeric_profile*, ddp_layout* e metrics.jsonl (contrastive_long_readout.py:88-127, ddp_layout.py:118-132), tutti archiviati; le osservazioni sono dict/list/int/str, quindi il confronto dopo il giro JSON (riga 174) non da' falsi scarti dovuti a tuple.
- preserve: la ricevuta d'archivio e' scritta per ultima dentro il try (riga 264); in caso di OSError/ValueError (incluso EDQUOT) la ricevuta FAILED viene scritta comunque sul controllo SCRATCH (riga 268, fuori dal try); lo stato PASSED richiede la coincidenza byte per byte delle due ricevute (269-270); il job esce con errore se lo stato non e' PASSED (323-324), quindi COMPLETED 0:0 implica ricevuta PASSED.
- sbatch: exec python3 sostituisce la shell batch, quindi --signal=B:USR1@180 arriva al processo Python che ha il gestore installato (riga 304); i figli di torchrun non ricevono il segnale (B:); il gestore non solleva eccezioni, e subprocess.run/waitpid riprende dopo EINTR (PEP 475). --no-requeue evita la ripartenza automatica che urterebbe 'existing phase'. Le uscite SLURM vanno su SCRATCH/wearusfm_runs (sbatch:10-11; la cartella esiste: letture riga 15). Esiste un precedente con set -euo pipefail + gli stessi module/activate (scripts/slurm/step1_ab_train.sbatch:16,32-35).
- Il percorso ROOT == CHECKOUT regge: sbatch:15 impone CODE_DIR, code_dir_setup fa cd nel checkout (lib_code_dir.sh:60) e non ci sono link simbolici (letture righe 6-8); EXPECTED_SHA = SHA del commit di deploy = HEAD del checkout = deployment_commit del binding (righe 124, 278).
- Il checkout e' un worktree del canonico completo (campaign_checkout.sbatch:45), non un clone shallow: git rev-list --parents e diff-tree in require_binding (binding.py:117-122) funzionano anche sul nodo.
- Binding: rifiutati un commit di review la cui prova non ricostruisce commit, alberi e blob (verify_proof 53-71), un blocco con reviewed_commit diverso dal padre del deploy o un verdetto diverso da APPROVED_FOR_DEPLOY (confronto esatto con approved_block, riga 80), zero o due blocchi (len(blocks) != 1), un file in un percorso diverso (il percorso REVIEW_PATH e' fisso e verificato componente per componente; il file deve avere modo 100644), un commit di binding che aggiunge altro o e' un merge (righe 117-122). Le pin di decisione e budget sono ricalcolate dall'albero del deploy.
- Preparatore sul Mac (scripts/mac_launcher_command.py): accetta solo 'python3 scripts/submit_job.py' del worktree e richiede che quel file e il submitter condiviso coincidano byte per byte con 'git show <sha>:scripts/submit_job.py'; restituisce cmd con la venv e il submitter condiviso e workdir = worktree, per cui --script-stdin relativo si risolve nel commit di deploy.
- dependencies(): codice_sha del prerequisito = EXPECTED_SHA estratto da submit_job.code_sha_from (submit_job.py:190-195), presente sia per il checkout (CAMPAIGN_SHA ed EXPECTED_SHA) sia per i training; il test test_exact_prerequisite_then_no_implicit_retry copre RUNNING, COMPLETED, FAILED, 1:0, ID diverso, troncato, estratto vecchio e ID gia' usato.

## Rilievi
### R1 [non_bloccante] Continuazione inviata con afterok: corsa con sacct dentro il job, senza tolleranza
Affermazione: dependencies() restituisce ['--dopo', <ID 5000>] quando la fase 5000 e' RUNNING, PENDING, CONFIGURING o COMPLETING. Il job 19618 parte appena slurmctld considera il prerequisito concluso, e first_phase_pins interroga subito sacct (slurmdbd) pretendendo esattamente 'COMPLETED|0:0'. Non c'e' attesa ne' secondo tentativo.
Prova: scripts/release/contrastive_long_jobs.py:108-109 (afterok ammesso); :164-167 (sacct con timeout=30 e confronto esatto); l'eccezione e' catturata in execute :311-312, poi preserve crea ARCHIVE/ARM/19618 (:247) e il controllo esiste gia' (:294). Il protocollo al passo 5 chiede invece di attendere la fase a 5.000 completa e archiviata (docs/contrastive_long_release_20261203.md:71).
Riproduzione: Lettura del codice: con l'estratto sacct del prerequisito in RUNNING, dependencies() restituisce --dopo (lo stesso test lo asserisce: tests/cpu/test_contrastive_long_jobs.py:62-64). Se all'avvio del job 19618 slurmdbd mostra ancora RUNNING o COMPLETING per il job 5000, la riga :166 solleva 'first phase allocation was not COMPLETED 0:0'. Il ritardo dell'accounting su Leonardo non l'ho misurato.
Conseguenza: La cella ARM-19618 si chiude in questa release per un falso allarme (cartella di controllo, archivio 19618 e ID gia' usati). Il costo GPU e' piccolo (pochi minuti su 4 GPU), ma la continuazione di quel braccio richiede una nuova release con nuova review.
Rimedio: Accortezza dell'operatore: inviare ogni X-19618 solo dopo aver letto 'COMPLETED|0:0' del job 5000 e la ricevuta PASSED in archivio, cioe' con dependencies() che restituisce [] e mai con --dopo. In futuro: ammettere --dopo solo per il checkout, oppure ritentare sacct per qualche minuto prima di dichiarare il fallimento.

### R2 [non_bloccante] Fase iniziale con checkout in coda o in esecuzione: invio rifiutato e ID bruciato
Affermazione: Per X-5000 il prerequisito e' il checkout. Se questo e' PENDING o RUNNING, il costruttore produce --dopo e passa a sbatch il percorso CHECKOUT/scripts/slurm/contrastive_long_training.sbatch, che non esiste ancora (sbatch legge lo script all'invio). sbatch rifiuta, il submitter registra 'rifiutato' e dependencies() da quel momento rifiuta l'ID ('logical ID already used'). Il costruttore non prevede --dopo-rifiuto.
Prova: contrastive_long_jobs.py:82 (genitore = checkout), :108-109, :125 (percorso dello script nel checkout), :87-88; submit_job.py:185-186 (classificazione 'rifiutato') e :12 (risottomissione solo con --dopo-rifiuto, che submit_arguments non emette).
Riproduzione: Preparare 'command C0-5000' con un estratto sacct del checkout in RUNNING: gli argomenti contengono --dopo CONTRAST-LONG-checkout-20261203 e lo script nel percorso del checkout ancora inesistente.
Conseguenza: Nessuna GPU-ora persa, ma la cella X-5000 e la sua continuazione restano chiuse per il costruttore di questa release.
Rimedio: Seguire l'ordine del protocollo (passo 4): checkout COMPLETED 0:0 e controllo --validate-only riuscito dal checkout prima di preparare ogni comando iniziale. In futuro: rifiutare --dopo quando il prerequisito e' il checkout.

### R3 [non_bloccante] sacct dal nodo di calcolo senza precedenti: se fallisce chiude la continuazione
Affermazione: Il controllo dell'accounting della fase 1 avviene dentro il job 19618 sul nodo di calcolo (subprocess sacct, timeout 30 s). Se sacct non e' disponibile, va in timeout o slurmdbd non risponde, l'eccezione finisce negli errori. Poi verify_phase(out, ARM, 19618) fallisce sui file della fase 1 e preserve crea ARCHIVE/ARM/19618, copiandovi il checkpoint a 5.000 (0,46 GB) e i file della fase 1 con ricevuta FAILED.
Prova: contrastive_long_jobs.py:164-165 dentro cell_files (:203), chiamato nel try di execute (:307), except generico (:311-312), verify_phase (:315), preserve (:320, :247-264). letture_20261203.out.txt:123-124: l'unica traccia di comandi SLURM dentro un job e' scontrol in step1_ab_train.sbatch, nessun sacct.
Riproduzione: Lettura del percorso del codice. Il test test_controller_uses_archive_before_continuation_and_keeps_failures sostituisce check_output, quindi non esercita sacct vero.
Conseguenza: Se sacct non funziona sui nodi, si chiudono tutte e tre le celle di continuazione, con un costo di circa 0,1-0,3 GPU-ore ciascuna e circa 1,4 GB copiati inutilmente su WORK. La fase 1 archiviata resta intatta.
Rimedio: Prima della prima continuazione l'operatore verifichi che sacct risponda da un nodo di calcolo. Il --validate-only sul login esercita sacct solo sul login. Se una prova a parte non e' coperta dal via, si accetta il rischio sapendo che il primo braccio ne fa da sonda: inviare la prima continuazione da sola e le altre due dopo l'esito.

### R4 [non_bloccante] Quota di WORK quasi piena: EDQUOT nella copia d'archivio della fase 1 rende impossibile la continuazione
Affermazione: Un OSError durante shutil.copyfile verso WORK porta la ricevuta a FAILED e lascia l'archivio parziale. Il job esce con errore, quindi first_phase_pins non potra' mai ammettere la continuazione di quel braccio. L'endpoint resta solo su SCRATCH.
Prova: contrastive_long_jobs.py:255, 265-268, 323-324, 154-160. letture_20261203.out.txt:66: WORK a 993G su 1T, quota condivisa dal progetto. Dimensione di un checkpoint: 463190144 byte (letture:128).
Riproduzione: Lettura del codice; nessuna verifica dello spazio al momento dell'avvio del job.
Conseguenza: Il risultato della fase 1 (circa 7,1-7,4 GPU-ore misurate, fino a 11,7 richieste) resta su SCRATCH ma la cella di continuazione non e' ammissibile in questa release. Serve il recupero manuale descritto nel protocollo.
Rimedio: L'operatore controlla con lfs quota prima di OGNI invio, non solo prima del checkout, con un margine di qualche GiB (sei checkpoint fanno circa 2,8 GB, piu' le metriche), tenendo conto che la quota e' condivisa con altri utenti e linee.

### R5 [osservazione] I 300 s di riserva non coprono tutto: il limite del trainer parte dopo il lavoro preparatorio
Affermazione: time_limit_s = tempo SLURM - 300 e' contato da R.train. Prima di quel momento il job ha gia' consumato i module, require_binding, scontrol, cell_files (per il 19618 anche 3 hash da 0,46 GB, verify_phase e sacct), il sottoprocesso --validate-only, l'avvio di torchrun e la validazione su ogni rank (che per la ripresa rilegge il checkpoint). Dopo il trainer servono verify_phase, torch.load, la copia di 0,46 GB e due riletture. Se il trainer arrivasse all'endpoint a ridosso del suo limite, SLURM potrebbe terminare il job durante preserve.
Prova: contrastive_long_jobs.py:195, 288-310, 315-320; contrastive_run.py:394-396 (time_limit_s passato a R.train).
Riproduzione: Lettura del codice.
Conseguenza: Il rischio e' trascurabile con i margini proposti: proiezioni 6405-6615 s contro limiti di 9900-10200 s, e 18726-19340 s contro 28200-29100 s, circa +46-55%. Se il trainer raggiunge il proprio limite, la fase fallisce comunque.
Rimedio: Nessuno per questa release. Il protocollo potrebbe precisare che i 300 s sono una riserva lorda, non garantita per la chiusura.

### R6 [osservazione] Una cella resta chiusa anche dopo un invio rifiutato a costo zero
Affermazione: Poiche' dependencies() rifiuta qualunque cartella ID esistente, anche un rifiuto esplicito di sbatch (nessun job creato) chiude la cella per il costruttore. Questo e' piu' severo del submitter, che ammette --dopo-rifiuto.
Prova: contrastive_long_jobs.py:87-88; submit_job.py:12, 155.
Riproduzione: Lettura del codice.
Conseguenza: Si perde la cella, non GPU-ore; per riaprirla serve una nuova release. Coerente con 'Ogni ID e' monouso' (protocollo:71).
Rimedio: Nessuno in questa release; prima di ogni invio controllare risorse e QOS con l'output del --validate-only e della matrice.

### R7 [osservazione] La regex del blocco di review conta anche i blocchi citati
Affermazione: BLOCK riconosce qualunque blocco che inizia in colonna 0, anche dentro un recinto piu' lungo (````). Una review che cita il blocco come esempio, oltre a includerlo, viene rifiutata (due blocchi: errore sicuro). Una review che contiene il blocco una sola volta viene accettata qualunque cosa dica il testo intorno: il verdetto vincolante e' il blocco.
Prova: scripts/release/contrastive_long_binding.py:17, 79-81.
Riproduzione: Lettura della regex (re.M | re.S, ^``` in colonna 0, chiusura minima).
Conseguenza: Nessun rischio di esecuzione se il revisore include il blocco esattamente una volta e solo con verdetto favorevole. Se lo cita altrove, il binding fallisce sul Mac prima del deploy.
Rimedio: Nella review finale incollare l'output di 'describe' una volta sola, senza altre righe che inizino con ```contrastive-long-release-review e con terminatori di riga LF.

## Non verificato
- Che sacct funzioni dai nodi di calcolo boost_usr_prod e con quale ritardo slurmdbd registri COMPLETED 0:0 dopo la fine del job (vedi R1, R3).
- Che il submitter condiviso '/Users/simonebenatti/Documents/ChatGPT/FM per EMG/wearusfm-gpt-science/scripts/submit_job.py' coincida byte per byte con scripts/submit_job.py del commit di deploy. Se no, mac_launcher_command.py rifiuta la preparazione (costo zero, ma blocca).
- Formato reale di 'scontrol show job -o' per un job in esecuzione della campagna (NumNodes=1 e non '1-1', NumCPUs=32, QOS=normal): in letture compaiono solo i nomi dei campi e l'AllocTRES storico, nessun job vivo.
- Che l'account sia ammesso alla QOS 'normal' su boost_usr_prod: letture mostra la QOS senza limiti, non un job del progetto eseguito con QOS=normal.
- Che step1_ab_train.sbatch (precedente di set -euo pipefail con gli stessi module e activate) sia terminato con successo: l'ho solo letto.
- Comportamento di R.train al limite di tempo (quando controlla il limite, se salva checkpoint.pt) e copertura dei test sul lettore reale delle ricevute O-C mancanti (warm_receipts): tests/cpu/test_contrastive_long_readout* non letto.
- Simulazioni chieste da GPT, solo per lettura dei test, senza eseguirli: ricevuta di fase FAILED in tests/cpu/test_contrastive_long_jobs.py::test_failed_training_and_endpoint_have_durable_evidence (preserve e first_phase_pins veri; il caso di ricevuta del tutto assente non e' testato esplicitamente: read() solleverebbe FileNotFoundError); hash diverso in ::test_first_phase_archive_stays_immutable_and_binds_resume (first_phase_pins vero, sacct e verify_phase sostituiti) e in test_contrastive_long_binding.py::test_rejects_replaced_proof (git vero); continuazione interrotta in ::test_controller_uses_archive_before_continuation_and_keeps_failures (execute, cell_files, preserve e first_phase_pins veri; trainer, scontrol, sacct, verify_phase, checked_checkpoint e require_binding sostituiti); review riferita a un altro commit in test_rejects_replaced_proof[reviewed_commit] (cambia solo il campo del record, non il blocco della review) e ::test_requires_authorship_ref_and_signed_bounds (ref che non contiene la review, budget cambiato). Non esiste un test con una review il cui blocco nomina un altro candidato; lo protegge comunque il confronto esatto di binding.py:80.
- Non verificabile offline su Leonardo: che il commit di review stia sul ramo worktree-claude-training-engine di origin (merge-base solo in bind sul Mac contro un ref remoto locale, che puo' essere vecchio, e non ricontrollato in require_binding: il test lo cancella apposta); l'autore del commit di review; che una review successiva non abbia ritirato l'approvazione; che il commit di deploy sia stato pubblicato su origin.
- Esecuzione dei test e di 'matrix': non eseguiti (solo strumenti di lettura).

Rapporto: AREA: punto 3 (costruttore dei job, binding, launcher). Commit d58b12f0, letto nella copia in sola lettura. Non ho eseguito nulla.

D1. Tempi e quote: coincidono. Codice, estimate.json e tabella del protocollo dicono la stessa cosa:
- C0: 02:55:00 / 08:10:00, limite del trainer 10200 / 29100 s.
- CN: 02:50:00 / 08:05:00, limite 9900 / 28800 s.
- CR: 02:50:00 / 07:55:00, limite 9900 / 28200 s.
- Checkout: 00:04:00.

Le quote GPU-ore passate al submitter sommano a 131,0 esatte. Le ore locali sono 1048,27.

D2. Un tentativo per ID. dependencies() rifiuta qualunque cartella ID già presente nel registro (riga 87). Quindi la cella è chiusa per il costruttore dopo qualsiasi invio, anche uno rifiutato senza job creato (R6).

Sul cluster:
- Morte prima di control.mkdir (binding, scontrol, checked_allocation, module): nessuna cartella creata, ma l'ID è usato e la cella resta chiusa.
- Morte dopo mkdir: preserve scrive le ricevute FAILED, l'archivio diventa definitivo e la cella è chiusa.
- Uccisione da SLURM durante il training o l'archivio: restano il controllo senza ricevuta ed eventualmente un archivio parziale. La cella è chiusa e una fase 1 interrotta non ammette continuazione.

Non trovo casi di doppio training o di sovrascrittura: control.mkdir(exist_ok=False) è atomico e precede validazione e training; X-5000 rifiuta un out esistente; i rank ricontrollano prima della barriera di init. --validate-only non crea out (contrastive_run.py:353-356).

D3. Accounting del prerequisito.
- Fasi iniziali: con il checkout ancora in coda o in esecuzione il costruttore produce afterok verso uno script che non esiste ancora. È un tranello reale: sbatch rifiuta e l'ID è bruciato (R2).
- Continuazioni: afterok è ammesso, ma first_phase_pins pretende subito COMPLETED|0:0 da sacct, senza attesa (R1). Se sacct fallisce sul nodo di calcolo, il job finisce negli errori, preserve crea ARCHIVE/ARM/19618 con una copia della fase 1 e ricevuta FAILED, e la cella si chiude. La fase 1 archiviata resta intatta (R3).
- Rimedio operativo: inviare le continuazioni solo dopo aver visto COMPLETED 0:0 e la ricevuta PASSED, e verificare sacct da un nodo di calcolo prima della prima continuazione.

D4. checked_allocation è coerente col formato vero: QOS=normal dallo sbatch, NumCPUs=32, TimeLimit HH:MM:SS sotto le 24 h, AllocTRES con gres/gpu=4 e mem=240G come nello storico. JobName è l'ID, perché il submitter impone --job-name. Se fallisce, nessuna cartella viene creata, ma la cella resta chiusa per l'ID.

D5. Lo sbatch:
- exec rende Python il processo batch, quindi USR1 arriva al gestore. Il gestore non solleva eccezioni e l'attesa di subprocess riprende.
- --no-requeue è corretto. Le uscite vanno su SCRATCH. set -euo pipefail con module e activate ha un precedente in step1_ab_train.sbatch.
- I 300 s sono una riserva lorda, perché il limite del trainer parte dopo la preparazione. Con margini del 46-55% il rischio è trascurabile (R5).
- Se il trainer si ferma al limite: phase incomplete, archivio con ricevuta FAILED, endpoint parziale su SCRATCH, cella chiusa.

D6. preserve: la ricevuta d'archivio è scritta per ultima; quella di controllo su SCRATCH è scritta comunque. Se WORK si riempie (EDQUOT) durante la copia, l'esito è FAILED e il job esce con errore: la fase 1 non ammette continuazione (R4). Nessuna collisione di nomi nell'archivio piatto.

D7. Binding:
- Rifiutati: review di un altro commit, verdetto non favorevole, zero o due blocchi, file in un altro percorso, commit di binding che cambia altri file o che è un merge.
- La regex conta anche un blocco citato dentro un recinto più lungo: con due blocchi la review viene rifiutata, il che è sicuro (R7).
- Non verificabile offline su Leonardo: che il commit di review stia sul ramo di Claude, l'autore, un eventuale ritiro successivo, la pubblicazione su origin.

D8. Mappatura dei test: vedi non_verificato. I test esercitano il codice vero di execute, preserve, first_phase_pins e binding, ma sostituiscono trainer, scontrol, sacct, verify_phase e checked_checkpoint.

Nessun rilievo bloccante. Restano tre accortezze per l'operatore: niente --dopo; quota di WORK controllata a ogni invio; sacct verificato da un nodo di calcolo, oppure la prima continuazione usata come sonda.
