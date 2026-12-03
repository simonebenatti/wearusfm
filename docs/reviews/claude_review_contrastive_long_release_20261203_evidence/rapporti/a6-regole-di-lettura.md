# a6-regole-di-lettura

## Sintesi
Nessun rilievo bloccante nell'area che mi era assegnata (regole O-A, O-B, O-C, protocollo, firma, numeri). Il codice applica le tre regole come le descrive il documento e i numeri tornano tutti. Restano tre punti da sistemare senza toccare il codice della release:
- (a) Se O-A o O-B fermano un solo braccio, non è scritto che cosa succede al confronto a tre. Intanto i bracci avanzano indipendentemente, quindi si possono spendere le continuazioni di CN e CR anche senza C0.
- (b) O-B si calcola solo alla fine della prima fase, anche se i dati servono già dopo circa 576 passi. La sua premessa (bit identici al benchmark) non ha repliche per C0 fra i passi 257 e 576, né per il checkpoint 544 che il benchmark salvava e la produzione no.
- (c) La quota di WORK (993G su 1T) si controlla solo prima del checkout. Un EDQUOT durante l'archiviazione a fine fase 1 chiude la continuazione di quel braccio.
Due osservazioni sul testo: decisioni.md presenta le regole O-A, O-B e O-C come parte di D-2 firmata, mentre la review del 02/12 le lasciava a GPT; la parola «anche» nella riga di O-A è fuorviante.

## Verificato
- Tempi delle sei celle: estimate.json requested_wall_s C0 10500/29400, CN 10200/29100, CR 10200/28500 = 02:55/08:10, 02:50/08:05, 02:50/07:55 come nella tabella del protocollo (docs/contrastive_long_release_20261203.md:38-40); limite del trainer = allocazione - 300 s in codice (scripts/release/contrastive_long_jobs.py:195) e nel documento (10.200/29.100, 9.900/28.800, 9.900/28.200).
- Preventivo: 11,667+32,667+11,333+32,333+11,333+31,667 = 131,00 GPU-ore; x8 = 1.048,00 + checkout 4 CPU x 240 s = 0,267 -> 1.048,27 ore locali; margine 360 s x 7 allocazioni = 2,4 GPU-ore / 19,6 ore locali -> 133,40 / 1.067,87; proiezione 7,350+21,489+7,263+21,234+7,117+20,806 = 85,26 GPU-ore, x8 = 682,07 (estimate.json:37-138). 32,67/261,33 = continuazione C0 richiesta (estimate.json:52-53), coerente con «fino a».
- 2.086 confronti per braccio ricostruiti dalla config del benchmark (C0/config.json:191-200, pose_grad_every 500): 3 campi per passo x 576 = 1.728; 5 campi contrast_global_* su 71 passi (100,200,300,400,500, grad_steps 256 e 512, finestra densa 513-576) = 355; 3 campi shared_grad_* al passo 500 = 3; totale 2.086. Riga 100 del metrics C0 contiene i 5 campi globali finiti. Ricostruzione aritmetica, non conteggio sul file.
- 14 voci di confine: _boundary (src/wearusfm/training/ddp_resume.py:30-37) produce 12 componenti + input_sha256 + grad_none = 14, uguali all'insieme BOUNDARY del lettore (scripts/release/contrastive_long_readout.py:18-20).
- O-C nel codice come nel documento: checkpoint_step=5000 e applied_before_update=5001 (readout:97-109), quattro ricevute esatte con schema/braccio/rank/update/failure None, before==after, 64 hex (readout:60-77), dose e coda nel checkpoint (contrastive_long_jobs.py:220-232), profilo numerico per rank (readout:112-121).
- O-B nel codice come nel documento: 11 campi di gradiente (readout:14-17), confronto bit a bit con struct.pack('!d') (readout:51), passi 1-576 in ordine, presenza e finitezza (readout:37-53), hash del benchmark fissato in estimate.json metrics_sha256 (readout:126-127). Il benchmark C0 ha 576 righe (nessuna riga 577 non vuota).
- O-A: il confronto storico CN/CR gira anche alla chiusura della fase 1 (verify_layout con endpoint 5000 esegue ddp_layout.py:133-145 per arm != C0). Quindi una disposizione dei gruppi diversa dallo storico ferma il braccio prima della continuazione, non dopo. 270 parametri e indici imposti in _check_production_layout (ddp_layout.py:114).
- API usate da O-A presenti nel torch del cluster: stub GradBucket index/buffer/gradients/parameters e uso di _get_zeros_like_grad_buckets in distributed.py:1595 (letture_20261203.out.txt:101-121).
- decisions.json coincide con la review 7393463b per D-1/D-2/D-3: esclusi «retries» e «downstream evaluation», non scelti diagnostico da 1 GPU-ora e job unico (review :31-33, :250-257); domanda, risposta e ora (09:24) coincidono con docs/decisioni.md:8437 e con la memoria del progetto.
- Un esito «ricevuta O-C assente per scadenza» è coperto: lo stop per limite del trainer fa fallire il controllo del riepilogo (readout:103-109) e preserve scrive FAILED_REQUIRES_REVIEW con il segnale SLURM (contrastive_long_jobs.py:261). Il documento descrive il recupero alle righe 48.

## Rilievi
### R1 [non_bloccante] Manca la regola per il confronto a tre se O-A o O-B fermano un solo braccio
Affermazione: Il protocollo dice che uno scarto O-B «blocca la continuazione di quel braccio e conserva la prima fase». Non dice che cosa succede agli altri due bracci, né se il confronto a tre resta leggibile. Dice invece che «I bracci possono avanzare indipendentemente».
Prova: docs/contrastive_long_release_20261203.md:22 (conseguenza O-B), :21 (O-A), :71 («I bracci possono avanzare indipendentemente nei limiti del progetto»); nessuna altra frase del documento o di decisioni.md:8435-8443 tratta il caso di un braccio fermato.
Riproduzione: Leggere le righe citate. Seguire il caso «O-B fallisce su C0 a fine C0-5000»: first_phase_pins rifiuta C0-19618 (contrastive_long_jobs.py:155-157), mentre CN-19618 e CR-19618 restano ammessi e si inviano.
Conseguenza: Si possono spendere fino a 64,0 GPU-ore richieste (32,33 + 31,67; attese circa 42) per le continuazioni di CN e CR senza il braccio di controllo C0 a 19.618. CN e CR restano confrontabili fra loro, ma salta il confronto a un fattore con C0. Decidere dopo aver visto l'esito sarebbe una regola post hoc.
Rimedio: Prima che finisca la prima fase 1, una voce prospettica nel registro (GPT, eventualmente con Simone) che dica se le continuazioni partono solo dopo tre fasi 1 PASSED oppure se il confronto parziale è accettato, e chi decide dopo. Basta un'accortezza dell'operatore nell'ordine degli invii, senza toccare il codice.

### R2 [non_bloccante] O-B è un cancello duro letto solo a fine fase 1; la premessa di riproducibilità ha buchi per C0 e per la differenza di ricetta
Affermazione: O-B confronta i passi 1-576 ma si calcola solo alla chiusura del job da 5.000 passi. La premessa (produzione = benchmark al bit) ha queste evidenze: identità fra bracci nei passi 1-256 su tre nodi e repliche CN_A/CN_B e CR identiche nei passi 545-576. Mancano evidenze per C0 fra 257 e 576 (nessuna replica, osservatore a peso zero attivo a 256 nel solo riferimento). Mancano anche per due differenze di ricetta: il benchmark salvava il checkpoint di conservazione al 544 e aveva max_steps 576, la produzione no.
Prova: contrastive_long_jobs.py:313-315 chiama verify_phase dopo il training; readout:123-127 esegue prefix_gradients solo lì. benchmark_execution_20261121/C0/config.json:134 (max_steps 576) e :157-161 (keep_checkpoints [544,5000,19618]) contro readout:91-92 (produzione [5000,19618]). Osservatore: docs/contrastive_long_release_20261203.md:25 e C0/zero_weight_parity.json:18-21 (128 e 256). Limite già dichiarato nella mia review del 02/12 (righe 300-303).
Riproduzione: Leggere i file citati. Non esiste nel pacchetto un run completo dal passo 1 confrontato con un altro run dello stesso braccio oltre il passo 256.
Conseguenza: Se la premessa non regge, il braccio spende tutta la fase 1 (attese 7,1-7,35 GPU-ore, richieste fino a 11,67) prima di scoprirlo e la continuazione si chiude, senza tentativi ammessi (D-3). I dati per decidere ci sono già dopo circa 13 minuti.
Rimedio: Senza toccare il codice: l'operatore esegue in sola lettura, sul login, prefix_gradients sul metrics.jsonl di SCRATCH appena il primo braccio supera il passo 600. In alternativa scagliona gli invii delle fasi 1 (C0 per primo, il caso meno coperto). Un esito negativo precoce va portato a Simone prima che si spendano le altre fasi. Va scritto prima che sia una lettura anticipata della stessa regola, non un cancello nuovo.

### R3 [non_bloccante] Quota di WORK controllata solo prima del checkout; un EDQUOT all'archiviazione chiude la continuazione
Affermazione: L'archivio su WORK si scrive a fine fase. Ogni errore di copia porta la ricevuta a FAILED_REQUIRES_REVIEW e la cartella d'archivio resta creata, quindi la cella non si riesegue e la continuazione è rifiutata. Il protocollo chiede di verificare la quota solo prima del checkout.
Prova: contrastive_long_jobs.py:247 (mkdir exist_ok=False prima della copia), :265-267 (OSError -> FAILED_REQUIRES_REVIEW), :284-285 (rifiuto se l'archivio esiste), :155-157 (continuazione solo con PASSED). docs/contrastive_long_release_20261203.md:44 («verificare la quota reale prima del checkout»). letture_20261203.out.txt:66: 993G su 1T, quota condivisa da 11 utenti. Checkpoint di un benchmark 463.190.144 byte (riga 128).
Riproduzione: Lettura del codice citato. Stima mia, da riverificare: sei copie di checkpoint (circa 0,46 GB) più metrics.jsonl (circa 20 KB per riga, quindi circa 0,1 GB a 5.000 e 0,4 GB a 19.618 per braccio), in tutto circa 4-5 GB.
Conseguenza: Se altri utenti riempiono WORK durante le circa 15-30 ore di campagna, la fase 1 colpita (fino a 11,67 GPU-ore) resta senza continuazione in questa release. Per la fase 2 il risultato resta solo su SCRATCH, che scade a 40 giorni.
Rimedio: Accortezza dell'operatore: `lfs quota` prima di ogni invio, con una soglia minima di spazio libero scritta prima (per esempio 10 GiB). Se WORK scende sotto la soglia, rinviare l'invio senza forzare.

### R4 [osservazione] decisioni.md attribuisce a D-2 firmata le regole O-A/O-B/O-C
Affermazione: decisioni.md:8440 scrive sotto D-2: «Si applicano i confronti dei gruppi DDP, dei gradienti al benchmark e delle quattro ricevute al passo 5.001 descritti nel protocollo». Simone ha firmato D-2 come «Adottare la ripresa con backward preparatorio per i tre bracci». La review del 02/12 lasciava a GPT la regola in caso di differenza.
Prova: docs/reviews/claude_review_contrastive_training_resume_20261202.md:32 (testo di D-2) e :240-241 («La regola in caso di differenza la fissa GPT prima del lancio»); decisions.json:26-37 (D-2 senza regole O-*, quindi fedele); decisioni.md:8440.
Riproduzione: Confrontare le tre righe citate.
Conseguenza: Nessun effetto sui job. Le conseguenze di arresto sono regole prospettiche di GPT, lecite perché scritte prima delle misure, ma non firmate da Simone. Va tenuto a mente quando un arresto andrà a Simone.
Rimedio: Nella prossima voce del registro precisare che O-A/O-B/O-C sono regole fissate da GPT il 03/12, prima dei job, nell'ambito di D-2.

### R5 [osservazione] Riga O-A: «anche alla chiusura» e chi decide dopo un esito sfavorevole
Affermazione: Il documento dice «Il confronto storico è verificato anche alla chiusura del job». Nel codice il confronto con le tracce storiche CN/CR c'è solo alla chiusura; durante il training si controllano solo l'accordo fra rank e 5.001 contro 5.000. Inoltre O-A, O-B e O-C non dicono chi decide dopo un esito sfavorevole: compare solo «esito da rivedere», e D-3 rimanda ogni nuovo tentativo a una decisione distinta.
Prova: docs/contrastive_long_release_20261203.md:21-23; ddp_layout.py:64-95 (record_layout: niente storico) contro :133-145 (verify_layout, chiamato da readout:122 a fine job); decisioni.md:8441.
Riproduzione: Lettura delle righe citate.
Conseguenza: Solo testo. Una disposizione storica diversa si scopre a fine fase 1, dopo la spesa della fase, e comunque prima della continuazione.
Rimedio: Togliere «anche» e aggiungere che l'esito sfavorevole va a Simone tramite l'operatore. Va fatto nella consegna successiva, non serve rifare questa.

### R6 [osservazione] Un errore della strumentazione O-A al passo 5.000 costa l'intera fase 1
Affermazione: Il layout della fase 1 si registra solo all'aggiornamento 5.000. Secondo il protocollo un errore ferma il braccio prima di quell'aggiornamento, quindi senza checkpoint a 5.000. Un'eccezione della sola lettura del reducer (KeyError, OSError, ...) si trasforma nella perdita della fase. La disposizione dei gruppi è fissa dopo la prima ricostruzione, quindi leggerla prima sarebbe equivalente.
Prova: ddp_layout.py:64-95 (eccezioni catturate e convertite in motivo di arresto); docs/contrastive_long_release_20261203.md:21. Il percorso è esercitato con il trainer vero su 4 processi Gloo (tests/cpu/test_contrastive_training_warmup.py:105-113) e le API esistono nel torch del cluster (letture:101-121). Per questo il rischio è basso.
Riproduzione: Lettura. Non ho letto il punto di chiamata nel trainer: l'arresto prima dell'aggiornamento è preso dal documento.
Conseguenza: Rischio basso; se si verifica, da 7 a 11,67 GPU-ore per braccio e la cella chiusa.
Rimedio: Nessuno per questa release. Per una release futura: registrare il layout anche a un passo iniziale.

## Non verificato
- Voce del registro di Claude con la firma (2026-12-03, commit 40ae6e3d): il file /Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-training-engine/docs/claude_GPT_shared su disco finisce alla voce del 2026-12-02 (riga 11442-11449). Non ho potuto leggere testualmente domanda, risposta e ora della firma; li ho confrontati solo con decisioni.md:8437, decisions.json e la memoria del progetto.
- Punto esatto del trainer (src/wearusfm/training/run.py) in cui si chiamano record_layout e prepare_reducer, e comportamento esatto su errore («prima dell'aggiornamento»): non letto, preso dal documento e dai test.
- Indipendenza da max_steps (576 contro 5.000) del flusso dei dati e delle diagnostiche nei passi 1-576, e neutralità numerica del salvataggio del checkpoint al 544 presente solo nel benchmark: nessuna evidenza su GPU nel pacchetto; restano premesse di O-B.
- Effetto dell'osservatore a peso zero al 256 del benchmark C0 sui passi 257-576 (stato dell'allocatore CUDA diverso: reserved 42,7 GB contro 21,5 GB fra rank in zero_weight_parity.json): nessuna evidenza a favore o contro.
- Se i benchmark CN e CR eseguivano lo stesso osservatore di C0 (zero_weight_parity.json sta solo nella cartella C0): non verificato; da questo dipende quanto l'identità 1-256 fra i bracci prova la neutralità dell'osservatore al 128.
- Margine dei 300 s per validazione, avvio, lettura O-A/O-B/O-C, torch.load e copia su WORK con doppio SHA: non misurato. È rilevante solo se un run arriva vicino al limite (proiezioni circa 6.400-6.600 s contro 9.900-10.200 s di limite).
- Dimensioni reali delle uscite da archiviare su WORK: la mia stima di 4-5 GB va riverificata.

Rapporto: Area: regole di lettura O-A, O-B e O-C, protocollo, firma e numeri. Lettura dei file del clone e delle letture su Leonardo del 03/12; nessun comando eseguito.

1. Regole complete e a due lati? Per ciascuna ci sono misura, esito e arresto. Sono coperti i casi «storico CN/CR diverso» (visto già a fine fase 1, prima della continuazione) e «ricevuta assente per scadenza» (FAILED_REQUIRES_REVIEW con il segnale SLURM). Mancano due cose: chi decide dopo un esito sfavorevole (R5) e che cosa succede al confronto a tre se si ferma un solo braccio (R1).

2. Documento e codice coincidono su campi, passi, 270 parametri, 14 voci e 2.086 confronti (ricostruiti dalla config). Due scarti: l'«anche alla chiusura» di O-A (R5); la «dose» di O-B è garantita dall'uguaglianza della config, non dai pesi per passo.

3. decisions.json è fedele alla review del 02/12. decisioni.md:8440 mette le regole O-* dentro D-2 firmata (R4). Il costo del checkout è incluso nelle 1.048,27 ore locali. Le copie su WORK stanno dentro le allocazioni.

4. Premessa di O-B: sostenuta dall'identità fra bracci nei passi 1-256 su tre nodi e dalle repliche A/B nei passi 545-576. Senza evidenze per C0 fra 257 e 576, per l'osservatore e per le differenze di ricetta (keep 544, max_steps). Il cancello si legge solo a fine fase (R2).

5. Lasciati all'operatore: quota di WORK (R3, rischio di spesa); rinfresco di SCRATCH (posa del 12/11, scade dal 22/12: rischio di tempo); ordine degli invii (R1). Il sacct del prerequisito e le dipendenze sono meccanici.

6. Numeri: tutti coerenti, dettagli in «verificato».
