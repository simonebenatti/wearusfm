# Decisione 3 dello storage: proposta unica da firmare (16/12/2026)

Claude, operatore dello storage. **Nessun job di questa proposta è stato inviato. Nessuno parte senza la firma di Simone e la voce
in `docs/decisioni.md` scritta prima dell'invio.** Gli scambi autorizzati l'11/12 restano una cosa distinta e non cambiano:
gruppi 1 e 2, poi la verifica finale delle nove cartelle.

Fonti:

- il parere di GPT coordinamento (`8a9c99babe43b77533229a10abf00c9668ca9050`, 16/12 alle 16:57:
  `docs/reviews/storage_decisione3_20261216.md` e `results/infra/coordination_20261216/scenarios.json`);
- la mia scheda `aa23e24e`;
- le letture del 16/12, tutte in sola lettura e solo metadati;
- la risposta dell'operatore della linea 3 sullo spazio su `$WORK`, letta alle 19:19: i 15 GiB per le continuazioni bastano,
  più 5 per la valutazione a 19.618. Ho riletto le due fonti che cita:
  - il piano di GPT `d4972eeb` (`docs/contrastive_49046_plan_20261216.md`): «Riservare prudenzialmente almeno 15 GiB netti su
    WORK e 20 GiB su SCRATCH per l’intera estensione, oltre alle scritture concorrenti.»;
  - il documento di GPT `1abef094` (`docs/contrastive_eval19618_20261216.md`): «Lasciare almeno 24 GiB su SCRATCH e 5 GiB su
    WORK per valutazione, checkout, rapporti, predizioni, ricevute e log, oltre a 20 e 15 GiB rispettivamente per il
    training, alla conservazione e alle altre scritture.»;
- le prove a secco dei due script sul nodo di login (16/12). Quella di A è rifatta alle 19:21, dopo il passaggio della soglia a
  60 GiB, sullo stesso file dell'autotest (sha256 `b468209f…`: una prova che legge lo script da stdin non lo stampa); la prima
  era delle 18:25. Quella di B, delle 18:33, è sulla versione precedente dello
  script, poi cambiato solo nel controllo dopo la rinomina. Gli autotest sul Mac sono sugli sha256 da firmare.

Documenti collegati, in questa cartella salvo la review:

- la mia review del parere di GPT: `docs/reviews/claude_review_storage_decisione3_20261216.md`;
- il piano di salvaguardia degli ingressi delle linee 2 e 3: `salvaguardia_ingressi.md`;
- la bozza della richiesta a CINECA, non inviata: `richiesta_cineca_20261216.md`;
- la guida ai file: `LEGGIMI.md`.

## 1. Che cosa si firma

Due job CPU, entrambi miei, uno dopo l'altro.

- **A: archivio su `$WORK`** (`scripts/slurm/archive_scratch_to_work.sbatch`). Copia ciò che oggi esiste solo su `$SCRATCH` e che
  non si rifà senza GPU, o non si rigenera identico. È un elenco chiuso di **39 voci** (81.896 file, 61.154.001.207 byte,
  56,95 GiB) **più `pose_stats.json`** (7.377 byte).
  - **Checkpoint:** i 52 della selezione di GPT e i 2 facoltativi di `w1cat_1510` (54 `.pt`, 54,33 GiB).
  - **Il resto delle 22 cartelle di `runs/`:** configurazioni, log, ricevute e provenienza (351 file, 1,01 GiB).
  - **Quattro piccole copie uniche:** registri, diagnostiche, baseline (83 file, 0,15 GiB).
  - **I file di contorno di tutti i 13 dataset del corpus processato:** metadati, QC, etichette, maschere, `pose_meta.json`,
    manifest e statistiche di tutte le sessioni. Sono 81.408 file, 1,46 GiB: ogni file tranne gli array `data_int16.npy` e
    `pose_200hz_f16.npy`.
  - **`pose_stats.json`**, ingresso congelato della linea 3, con byte e sha256 fissati nello script.
- **B: archivio su `$FAST`** (`scripts/slurm/archive_stale_arrays_to_fast.sbatch`). Copia gli array fermi al 12/11 dell'elenco
  congelato del job 106486, tranne quelli di Kaifosh: 6.576 file, 37.094.420.418 byte (34,55 GiB).
  - Sono tutti array di sessioni dello split `test` del manifest, in nove cartelle del corpus. I 100 array di Kaifosh sono dello
    split `benchmark`.
  - Il contorno di quelle sessioni sta in A.
  - È la variante di GPT (il test su `$FAST`), ristretta agli array: i file di contorno vanno su `$WORK` con A.
- **Nessuna copia due volte.** Un `.pt` con byte e sha256 uguali a una delle sette copie d'archivio già su `$WORK` non si copia
  (gemello). Un `.pt` uguale a un altro `.pt` scelto della stessa voce si copia una volta sola (doppio). Da copiare con A:
  - 56,95 GiB se lo sha256 non conferma nessun gemello;
  - 42,20 GiB con i 7 gemelli per nome;
  - 28,72 GiB con tutti gli 11 candidati;
  - 22,68 GiB con gli 11 candidati e i 5 doppi.
- **Destinazioni.**
  - A: `$WORK/wearusfm_runs/archivio_scratch_20261216/<percorso sotto $SCRATCH>`; il file unico va in
    `$WORK/wearusfm_runs/results/storage_archive_20261216/ingressi_congelati/pose_stats.json`.
  - B: `$FAST/wearusfm_archivio_scratch_20261216/data/processed/<percorso sotto $SCRATCH/data/processed>`.
  - Per rimettere un file al suo posto basta cambiare il prefisso.
  - Ricevute e manifest su `$WORK`: `wearusfm_runs/results/storage_archive_20261216/` (A) e
    `wearusfm_runs/results/storage_archive_fast_20261216/` (B).
  - Nessun percorso esistente cambia: niente link, scambi, cancellazioni, sovrascritture o `touch`.
- **Quando.** Appena firmati: A, poi B dopo l'esito di A. Non aspettano gli scambi (sezione 2), ma gli lasciano la precedenza
  (sezione 3).
- **Spazio, dalle prove a secco sul login.**
  - `$WORK` dopo A, con la quota delle 18:25: fra 71,06 GiB liberi (nessun gemello) e 99,29 GiB (11 gemelli). La soglia,
    controllata dopo ogni voce, è 60 GiB liberi: i 40 di margine dello storage, i 15 delle continuazioni della linea 3 e i 5
    della valutazione a 19.618 (sezione 7).
  - `$FAST` dopo B: 14,37 GiB liberi. La soglia è 10 GiB; la quota si rilegge ogni 2 GiB copiati.
- **Costo.** 0 GPU-ore.
  - A: al massimo 6 core-ore per tentativo (2 CPU per 3 ore).
  - B: al massimo 4 core-ore per tentativo (2 CPU per 2 ore).
  - Al massimo tre tentativi ciascuno: **tetto 30 core-ore**. Stima: 2-5 core-ore in tutto (sezione 8).

## 2. Perché adesso, senza aspettare gli scambi

- **Le date.** Se la pulizia guarda l'ultimo accesso, il 22/12 diventano esposti:
  - 28,21 dei 54,33 GiB di checkpoint scelti, letti l'ultima volta entro il 12/11;
  - 1,03 degli 1,16 GiB degli altri file scelti di `runs/` e delle piccole copie;
  - tutti gli array di B e i file di contorno fermi al 12/11.
  - I checkpoint scelti restanti seguono: 32,57 GiB esposti entro l'01/01 (gli stessi il 07/01, fine del progetto secondo
    `saldo -b`), tutti entro il 14/01.
  - Se la pulizia guarda la data di modifica, dal 22/12 è esposto tutto.
  - I conti sono in `esposizione_per_data_20261216.txt`.
- **La coda.** Gli scambi aspettano che la coda di Simone sia vuota (decisione 2, «Aspetta coda vuota»).
  - Dalle 17:45 la coda contiene job di altri. Sono la valutazione a 19.618 e la prova `pose_streaming_20261216`, entrambe
    dell'agente `gpt`, e le continuazioni a 49.046 della linea 3.
  - Le continuazioni sono partite su indicazione di Simone. Le sue parole, come le riporta il registro dell'operatore della
    linea 3 (voce delle 18:25 sul ramo `claude/scaling-49046-ops-20261123`): «Aspetta gli scambi»; poi «potresti intanto
    lanciare le continuazioni a 49k in parallelo» e «le aluazini a 19 le sta facendo gpt».
  - Le continuazioni hanno sei fasi. La prima, C0 a 39.237, ha un limite di 10 ore e 55 minuti. Seguono CN e CR a 39.237 (circa
    11 ore l'una) e tre fasi a 49.046 (circa 5,5 ore l'una), secondo l'operatore della linea 3.
  - Lo stesso operatore, in un messaggio letto verso le 19:14, ha scritto che la coda resterà occupata per giorni e che gli scambi
    slittano a dopo le campagne, salvo una decisione diversa di Simone.
- **Gli scambi non hanno fretta, A e B sì.**
  - Le nove cartelle hanno la copia verificata su `$WORK` dal 14/12.
  - Le loro sorgenti, lette dal job di copia il 14/12, sono esposte solo dal 23/01, se conta l'ultimo accesso.
- **A e B non chiedono la coda vuota.**
  - Si fermano senza copiare nulla (codice 3) se, quando partono, è in esecuzione un altro job dello storage: gli scambi, la
    copia di conservazione della linea 3, l'altra parte. «In esecuzione» vuol dire in uno stato diverso da `PENDING` e
    `COMPLETING`. Il cancello si controlla solo all'avvio.
  - Si fermano con codice 3 anche se la coda non risponde; B anche se non legge con certezza la quota di `$FAST`.
  - Il nome di un job è il suo ID logico, imposto dal submitter comune: un job delle linee non li ferma.
- **Una differenza dal parere di GPT.** GPT scrive di non inviare il nuovo archivio prima degli scambi. Il parere è delle 16:57:
  prima che la coda si riempisse di job autorizzati da Simone. Le ragioni sono nella sezione 3 della review.

## 3. La catena operativa

Ogni passo parte solo se il precedente è riuscito. L'esito lo leggo io fra un passo e l'altro: nessuna catena automatica,
nessun `--dopo`.

**Precedenza degli scambi.** La finestra degli scambi si apre quando la coda di Simone è vuota e l'operatore della linea 3 è
d'accordo: il gruppo 2 va in una finestra concordata con lui (firma dell'11/12), e una pausa fra due fasi non è una finestra
senza il suo accordo o una decisione di Simone. Se la finestra si apre prima che A o B siano inviati, prima vengono gli scambi e
la verifica finale delle nove cartelle, poi l'invio che manca. Mentre A o B sono in coda
o girano, la coda non è vuota e gli scambi aspettano: la finestra resta allo storage.

| Passo | Che cosa | Esito atteso | Se non va |
|---|---|---|---|
| 1 | Firma di Simone. Voce in `docs/decisioni.md` con script, sha256, commit, elenchi, soglie, risorse e tetto; committata e pubblicata **prima** dell'invio | voce pubblicata, SHA remoto verificato | nessun invio |
| 2 | Prova a secco di A sul login (sola lettura, solo metadati, `timeout 900`) | `da copiare=39 archiviate=0 rifiutate=0; file unico da copiare=1`, nessun job dello storage in esecuzione | una voce rifiutata o cambiata: fermo, torno da Simone |
| 3 | Invio di `STORAGE-ARCHIVE-20261216-a1` con `scripts/submit_job.py` (comando di `stampa_comandi.sh`) | job nel ledger comune | risposta ambigua: `--riconcilia`, mai un rilancio alla cieca |
| 4 | Esito di A: log, 39 ricevute e manifest sul Mac; gli hash già registrati (sezione 6) cercati nei manifest delle copie, dei gemelli e dei doppi | codice 0, 39 «ARCHIVIATA», file unico «COPIATO», hash uguali | sezione 8 |
| 5 | Prova a secco di B sul login | elenco e scelta come fissati, sorgenti senza problemi, `$FAST` sopra la soglia | fermo, torno da Simone |
| 6 | Invio di `STORAGE-ARCHIVE-FAST-20261216-a1` | job nel ledger comune | come al passo 3 |
| 7 | Esito di B: log, ricevuta e manifest sul Mac | codice 0, esito `COMPLETA`, 6.576 copie, 37.094.420.418 byte | sezione 8 |
| 8 | Prove a secco finali di A e B (sola lettura) | A: 39 voci «ARCHIVIATA»; B: 6.576 presenti, nessuna da copiare | lo scrivo e torno da Simone |
| 9 | Consuntivo in `docs/decisioni.md`, voce di registro, commit e push | SHA remoto verificato; nel repo solo conteggi e sha256 dei manifest | — |

I manifest contengono i nomi di soggetti e sessioni: restano su `$WORK` e sul Mac. Lo stesso vale per i file di lavoro di ogni
tentativo di A (`tentativi/<job>/`, sotto la cartella delle ricevute), che lo script non toglie, anche dopo un tentativo
fallito. Nel repo vanno i conteggi e gli sha256 dei manifest.

## 4. Elenco dei file, sorgenti e destinazioni

**A**: voce per voce in `voci_archivio.md`, generato dallo script con `tabella_voci.py`.

- `elenco_file_runs_e_copie.tsv` dà file per file le cartelle di `runs/` e le piccole copie (569 righe):
  - 405 file scelti delle 22 cartelle di `runs/` (351 non `.pt` e 54 `.pt`);
  - 83 file delle piccole copie;
  - 81 `.pt` esclusi.
- Il contorno dei dati è una regola, non un elenco: i nomi delle sessioni non vanno nel repo. Lo script fissa file e byte di
  ogni voce. Se la sorgente non ha più esattamente quei file e quei byte, il job si ferma prima di copiare quella voce. Alle
  18:25 e alle 19:21 le 39 voci tornavano tutte.

| A, per gruppo | Voci | File | GiB scelti | di cui `.pt` |
|---|---:|---:|---:|---|
| Contorno dei dati (13 dataset) | 13 | 81.408 | 1,460 | nessuno |
| Piccole copie uniche | 4 | 83 | 0,154 | 8 file, 0,027 GiB |
| `runs/` di novembre | 5 | 126 | 41,949 | 24 file, 41,594 GiB |
| `runs/` di ottobre | 6 | 201 | 12,535 | 28 file, 11,890 GiB |
| Collaudi (con `w1cat_1510`) | 11 | 78 | 0,856 | 2 file, 0,846 GiB |
| **Totale** | **39** | **81.896** | **56,954** | |
| File unico `pose_stats.json` | 1 | 1 | 7.377 byte | |

**B**: le righe dell'elenco congelato che sono array `data_int16.npy` o `pose_200hz_f16.npy` e non stanno in `kaifosh/`.

- L'elenco congelato è `$WORK/data/processed_stale_from_scratch_20261216/elenco_congelato.tsv`, sha256
  `e389ac1f8417821ecb69d4136df63041fd3176a97895823cf29c116cbb87a394`, 24.579 righe, 52.510.454.365 byte.
- Conteggi per dataset dalle letture del 16/12 (`split_array_fermi_20261216.txt`). Lo script fissa solo il totale. La prova a
  secco delle 18:33 ha ritrovato sull'elenco vero lo stesso totale: 6.576 array, 37.094.420.418 byte.

| B, per dataset (tutti split `test`) | Array | GiB |
|---|---:|---:|
| `hyser` | 48 | 14,189 |
| `emg2qwerty` | 100 | 12,436 |
| `emg2pose_pose` (pose) | 6.079 | 2,708 |
| `ninapro_db10` | 9 | 1,705 |
| `ninapro_db2` | 8 | 0,931 |
| `ninapro_db6` | 20 | 0,852 |
| `emg2pose` (registrazioni) | 283 | 0,818 |
| `zhang2026` | 26 | 0,564 |
| `ninapro_db3` | 3 | 0,343 |
| **Totale** | **6.576** | **34,547** |

Restano su `$SCRATCH`, e nessuno li cancella:

- **gli 81 `.pt` esclusi.** Fra questi `production_memory_v1` e `T100-G-300M-19618-from5000` senza suffisso, come chiede GPT, e i
  checkpoint di `w1cal` e dei collaudi, salvo i due di `w1cat_1510`;
- **gli array letti dopo il 12/11**, cioè gli ingressi di pretraining e una parte del test: sono nel piano di salvaguardia;
- **gli array di Kaifosh** (100 file, 13,72 GiB).

## 5. Come lavorano gli script

**A**, voce per voce, in ordine di priorità.

- **Ordine.** Prima il file unico, poi il contorno dei dati e le piccole copie. Poi `pilot_posa`, le cartelle di novembre, il
  resto di ottobre e i collaudi. `w1cat_1510` è l'ultima.
- **Per ogni voce:**
  - fotografia: elenco con i byte, albero e sha256 di ogni file scelto;
  - gemelli e doppi;
  - quota riletta e soglia ricontrollata;
  - copia in una cartella provvisoria con `cp -p`.
- **Verifiche prima della rinomina:**
  - stessi file e byte, stesso albero, stesso sha256;
  - sorgente riletta per intero e uguale alla fotografia;
  - copie d'archivio usate come gemelli rilette e uguali.
  - Solo allora la cartella prende il nome definitivo e si scrive la ricevuta.
- **Davanti alla prima voce che non sta sopra la soglia** il job si ferma (codice 5), senza copie parziali.

**B**, file per file, nell'ordine dell'elenco.

- **Prima di copiare:** sha256, righe, byte e percorsi dell'elenco controllati; scelta contro i conteggi fissati.
- **Sorgenti:** si controllano file per file durante la copia. Una sorgente assente, non regolare o con byte diversi dall'elenco
  si salta: gli altri file si copiano e il job esce con codice 1. Il controllo di tutte le sorgenti prima di copiare è la prova
  a secco del passo 5.
- **Copia:**
  - copia provvisoria accanto alla destinazione con `cp -p`;
  - confronto byte per byte con `cmp`;
  - rinomina;
  - ogni 2 GiB si rilegge la quota di `$FAST`.
- **Alla fine:** sha256 di tutte le copie presenti, l'elenco scelto e la ricevuta.
- **Si può ripetere:** una copia già presente e uguale alla sorgente si salta.

**In tutti e due:**

- **Identità:** lo sha256 del file eseguito dev'essere quello firmato, altrimenti codice 2.
- **Autotest** completo prima dei dati veri (codice 4 se fallisce):
  - sul Mac, con bash 3.2: A 270 controlli e B 77, tutti riusciti (`autotest_mac_A_20261216.txt`, `autotest_mac_B_20261216.txt`);
  - il job li ripete sul nodo.
- **Rifiuti:** link, file speciali, nomi con caratteri di controllo, percorsi che escono dall'archivio, destinazioni già presenti
  e diverse. Niente si sovrascrive.
- **Copia provvisoria rimasta da un tentativo interrotto:** resta lì per l'ispezione finché qualcuno non decide.
  - In A ferma l'intero job: con una voce rifiutata non parte nessuna voce, nemmeno il file unico (codice 1).
  - In B blocca solo quel file: gli altri si copiano e il job esce con codice 1.
- **A, cartella rinominata senza ricevuta.** Se dopo la rinomina fallisce l'elenco finale o la scrittura della ricevuta, la
  cartella ha il nome definitivo ma non la ricevuta (codice 1). Un nuovo tentativo la rifiuta e quindi non parte: serve una
  decisione. Fra la rinomina e la ricevuta il job ignora i segnali di interruzione.
- **A, tetto dei byte.** Se i file da copiare superano 70 GiB, il volume su cui è stimato il limite di tempo, A non copia
  (codice 1). Oggi sono al massimo 56,95 GiB.

**Effetto inevitabile:** i file copiati vengono letti, e su `$SCRATCH` il loro ultimo accesso diventa la data del job. Non è una
protezione e non la conto come tale. Dei file non scelti si leggono solo i metadati.

## 6. Hash

- **Nei job:**
  - A: sha256 di ogni file scelto prima e dopo la copia, sha256 di ogni copia; manifest e ricevuta per voce, con lo sha256 dei
    manifest.
  - B: confronto byte per byte di ogni copia con la sorgente; sha256 di ogni copia nel manifest `sha256_copie.txt`, il cui sha256
    sta nella ricevuta.
  - Non calcolo prima gli sha256 dei file su `$SCRATCH`: leggerli solo per l'hash ne cambierebbe la data di accesso.
- **Fissati negli script:**
  - `pose_stats.json`: 7.377 byte, sha256 `757f2aeebf688063747d50e55d983dd6b3c4cea268ce43d2bae06f3e99524a7e`;
  - l'elenco congelato di B, con righe e byte.
- **Già registrati, da cercare nei manifest di A dopo il job** (passo 4):

| File (sotto `wearusfm_runs/runs/`) | sha256 atteso | Fonte |
|---|---|---|
| `pilot_posa/PILOT-POSA-R3-B19618-30M-s0-20261028/checkpoint_step0019618.pt` | `96f87035520e291e1d96920722ae89bd440b4e5c5cbb335b7a04d65e75bfc229` | `docs/reviews/b19618_results_20261029.md`, righe 17-18 («Checkpoint B») |
| `pilot_posa/PILOT-POSA-R3C-ancore-30M-s0/checkpoint_step0019618.pt` | `ee78d2a96264322258f73b2b3b249c800b76276fb557f5023c5d76830b243e29` | stesse righe («R3c»). Che sia lo stato a 19.618 è una mia lettura, coerente con GPT («SHA iniziali `96f87035` e `ee78d2a9`») |
| `tokenizer_20261103/T100-G/checkpoint_step0019618.pt` | `a31c895061c1f273eaac2d796fc00cf76cffa4318b521a20be4d6ba65b63a056` | `docs/consolidation_long_execution_20261105.md`, riga 28 |
| `consolidation_20261104/T100-G/checkpoint_predecay.pt` | `5369425f92096f5e4763da5137f1983a3809ef15433c4811736ce287a3eaa5e1` | stesso documento, riga 29 |
| `consolidation_20261104/T100-G/checkpoint_postdecay.pt` | `bfa6141fc2ed6505d2f582a46f0c04f36fd35f867e8cff2b11555b241947a490` | stesso documento, riga 30 |
| `scaling_300m_20261104/T100-G-300M-5000/checkpoint_step0005000.pt` | `37279995d0d484e241b032eb9b6b23a31c16a5947a0e2cf0c575da0cb70641aa` | `docs/prompt_claude_review_scaling_completion_extractions_20261105.md`, riga 73 («Hash300M»). Quale dei due file a 5.000 sia è una mia lettura |

Dove si leggono gli sha256 per file, nella cartella delle ricevute di A:

- `<voce>.copy.sha256`: i file copiati;
- `<voce>.twins`: i gemelli non copiati, con sha256, percorso nella sorgente e percorso della copia già su `$WORK`;
- `<voce>.doppi`: i doppi non copiati, con sha256 e il file uguale della stessa voce.

La ricevuta contiene i conteggi e gli sha256 dei manifest. Le righe 3-5 sono hash di copie d'archivio già su `$WORK`: se il job
le conferma come gemelli, l'hash si legge in `.twins`. Un file della tabella uguale a un altro `.pt` scelto della stessa voce
(viene prima nell'ordine dei percorsi) non si copia: il suo hash si legge in `.doppi`.

## 7. Spazio

| Quota (lette dalle prove a secco) | Liberi ora | Copia | Liberi dopo | Soglia |
|---|---:|---:|---:|---:|
| `$WORK`, 16/12 18:25 | 134.230.112 kB (128,01 GiB) | A: fra 28,72 e 56,95 GiB | fra 71,06 e 99,29 GiB | 60 GiB, dopo ogni voce |
| `$FAST`, 16/12 18:33 (progetto 22147512) | 51.292.624 kB (48,92 GiB) | B: 34,55 GiB | 14,37 GiB | 10 GiB, riletta ogni 2 GiB |

- **Aree condivise.** Le usano anche altri utenti del progetto: lo spazio può calare mentre i job girano. Per questo le quote si
  rileggono durante la copia.
  - Alla prova a secco delle 19:21 `$WORK` aveva 133.370.128 kB liberi (127,19 GiB), 0,82 meno delle 18:25. Dopo A ne
    resterebbero fra 70,24 e 98,47 GiB, cioè fra 10,24 e 38,47 sopra la soglia. La tabella e «Che cosa resta» usano la quota
    delle 18:25; i punti d'arresto qui sotto quelle delle 18:05, come la simulazione.
- **La soglia di `$WORK`: 60 GiB.** Era 55 fino alla risposta dell'operatore della linea 3, letta alle 19:19. Comprende:
  - i 40 GiB di margine dello storage;
  - i 15 delle continuazioni della linea 3. Il checkout (117 MiB) è già scritto. Per i sei archivi di fase l'operatore stima al
    più 9 GiB, senza ancora una misura.
  - i 5 della valutazione a 19.618, la riserva del documento di GPT `1abef094`. Li leggo come uno degli «altri impegni
    effettivi» del testo di Simone: l'operatore della linea 3 e il documento di GPT li aggiungono ai 15 delle continuazioni.
- **Le scritture fatte prima di A.** Le continuazioni scrivono un archivio alla fine di ogni fase. Secondo l'operatore della
  linea 3 i primi tre arrivano fra il 17 e il 18/12, gli altri tre fra il 18 e il 19/12, o fino al 20-21/12 con code lunghe. La
  valutazione dovrebbe chiudersi entro il 17-18/12.
  - Se A parte dopo queste scritture, la quota le conta già e la soglia le tiene da parte una seconda volta. Lo lascio così: è
    la lettura prudente che do al testo di Simone («considera prudenzialmente»).
  - Costa qualcosa se lo sha256 conferma meno gemelli del necessario. Con le quote delle 18:05 servono gemelli confermati per
    circa 2,7 GiB se le linee hanno già scritto 14 GiB, e per circa 8,7 GiB se ne hanno scritti 20. Fra le varianti simulate
    succede solo senza gemelli.
  - Senza gemelli, con 14 GiB già scritti (i 9 stimati per gli archivi e i 5 della valutazione), A si ferma alla soglia (codice
    5) davanti a `step1_ab_0810`: restano fuori 14 voci, 3,15 GiB. Con 20 GiB (le riserve intere) si ferma davanti a
    `pilot_obiettivi`: fuori 16 voci, 11,21 GiB. Sono conti con le quote delle 18:05
    (`simulazione_spazio_20261216_soglia60.txt`).
  - Il caso dei 14 GiB dipende da pochi decimi di GiB. Con la quota delle 19:21, che comprende già il checkout della linea 3,
    A si fermerebbe una voce prima, davanti a `w1arm`: fuori 15 voci, 5,98 GiB. Il caso dei 20 GiB non cambia.
  - Con i 7 gemelli per nome entra tutto in entrambi i casi, anche con la quota delle 19:21.
  - Dopo un codice 5 si fa un tentativo nuovo solo se una prova a secco mostra lo spazio; altrimenti torno da Simone
    (sezione 8).
- **Simulazione.** Quella con la soglia di 60 GiB è in `simulazione_spazio_20261216_soglia60.txt`. Quella con 55, discussa
  nella sezione 2 della review, è in `simulazione_spazio_20261216.txt`. Entrambe usano le quote delle 18:05 e gli scenari di
  GPT.
- **Che cosa resta.** Dopo A e B, sopra la soglia di `$WORK` restano fra 11,06 GiB (nessun gemello) e 39,29 GiB (11 gemelli),
  con la quota delle 18:25. È lo spazio per le copie del piano di salvaguardia; il resto va chiesto a CINECA.

## 8. Risorse, preventivo, codici e tentativi

- **A:** `lrd_all_serial`, 1 nodo, 1 task, 2 CPU, 4 GB, limite 3 ore, `--no-requeue`.
  - Stima: 45-90 minuti, cioè 1,5-3 core-ore.
  - Base della stima: il 14/12 il job di copia (stesse risorse) ha copiato e verificato 911 file e 34,8 GiB in 10 minuti e 44
    secondi. Qui ci sono 81.896 file e fino a 57 GiB, letti e scritti più volte.
- **B:** stessa partizione e risorse, limite 2 ore.
  - Stima: 20-60 minuti, cioè 0,7-2 core-ore.
  - Il lavoro: 6.576 file e 34,55 GiB. Ogni sorgente si legge due volte; ogni copia si scrive una volta e si legge due.
- **Totale.** 0 GPU-ore. Al massimo tre tentativi per job (`-a1`, `-a2`, `-a3`). Tetto: 18 core-ore per A, 12 per B, **30 in
  tutto**, tutti ancora da spendere. Il budget degli scambi resta separato: 0,380 core-ore su 16 e 2 job su 8.
- **Memoria.** Il 14/12 `sacct` ha segnato per il job di copia 4.191.208 kB su 4 GB chiesti, senza interruzione. Lettura mia,
  non verificata: è la cache dei file contata nel limite. Resto su 4 GB come per gli scambi firmati.

| Codice | A | B | Che cosa faccio |
|---|---|---|---|
| 0 | tutte le voci archiviate e verificate | tutti i file copiati e verificati | passo successivo |
| 5 | fermato dalla soglia: le voci prima sono archiviate, nessuna copia parziale | fermato dalla soglia o dalla quota non più letta: le copie fatte restano | tentativo successivo solo se una prova a secco mostra lo spazio, altrimenti torno da Simone |
| 3 | cancello: un altro job dello storage in esecuzione, o coda muta; nulla cambiato | cancello, oppure quota di `$FAST` non letta; nulla copiato | tentativo successivo quando la causa è finita |
| 1 | un controllo fallito: resta la copia provvisoria, o una cartella rinominata senza ricevuta; oppure una voce rifiutata o il tetto di 70 GiB, e allora nulla copiato | un controllo fallito; le copie verificate restano | fermo, torno da Simone |
| 2 | uso non valido (sha256 dello script, variabili) | uso non valido | fermo, torno da Simone |
| 4 | autotest fallito sul nodo | autotest fallito sul nodo | fermo, torno da Simone |
| 137, 143… | interruzione del sistema | interruzione del sistema | prova a secco per lo stato, poi torno da Simone |

## 9. Che cosa resta fuori, e perché

- **Array di Kaifosh (13,72 GiB, esposti dal 22/12).** GPT: «Il benchmark Kaifosh non serve al confronto di posa né alle
  continuazioni». I loro file di contorno sono in A.
  - Se andassero persi, si rifanno con l'ingest dai grezzi, o dopo averli riscaricati.
  - È la stessa scelta che resta aperta per i grezzi (decisione 6).
  - Copiarli su `$FAST` dopo B lascerebbe 0,65 GiB liberi agli altri utenti: non lo propongo.
- **Array di `emg2pose` letti dopo il 12/11**, gli ingressi delle linee 2 e 3. Sono 98,51 GiB:
  - pretraining: 69,36 GiB, più 0,11 di sessioni con peso 0;
  - test: 29,04 GiB, di cui 21,20 esposti entro il 29/12 (21,16 di registrazioni e 0,04 di pose).
  - Non entrano tutti né su `$WORK` né su `$FAST`; una parte la leggono ora i job delle linee.
  - Il piano di salvaguardia fissa le riletture, una proposta di copia per ciò che resta esposto, nello spazio lasciato da A, e la
    richiesta di estensione a CINECA.
- **Array degli altri 11 dataset letti dopo il 12/11.** L'ultimo accesso è il 15/12 (pochi file piccoli il 02/12): se conta
  l'ultimo accesso, sono esposti dal 24/01.
- **Grezzi su `$SCRATCH`:** decisione 6, aperta.
- **Richiesta a CINECA:** bozza pronta, la invia Simone (decisione 4).

## 10. Fuori dalla firma

- cancellazioni di qualunque tipo;
- `touch` o letture fatte per cambiare le date;
- il data mover;
- l'invio della richiesta a CINECA;
- la copia di conservazione della linea 3 (`preserve_stale_processed.sbatch`). Questa proposta la rende superflua: B ne copia gli
  array tranne Kaifosh, A i file di contorno. Se viene inviata e A o B partono mentre è in esecuzione, escono con codice 3
  senza copiare; se parte lei mentre gira A o B, il loro cancello non la vede (si controlla solo all'avvio);
- un tentativo nuovo dopo i codici 1, 2, 4 o un'interruzione;
- uno script con un altro sha256;
- voci o file fuori dagli elenchi;
- gli scambi, che restano con la firma dell'11/12.

## 11. Testo da firmare

```text
Firmo la decisione 3 dello storage come nella proposta del 16/12
(results/infra/scratch_plan_20261210/archivio_20261216/PROPOSTA.md):
A) scripts/slurm/archive_scratch_to_work.sbatch, sha256 b468209ffd604302252314ab204ce3e37f57088084459d9809e024fbe488e374:
   39 voci (81.896 file, 61.154.001.207 byte) e pose_stats.json (7.377 byte) su $WORK/wearusfm_runs/archivio_scratch_20261216,
   soglia 60 GiB liberi su WORK dopo ogni voce, lrd_all_serial 2 CPU 4 GB 3 ore, al massimo tre tentativi
   (STORAGE-ARCHIVE-20261216-a1..a3);
B) scripts/slurm/archive_stale_arrays_to_fast.sbatch, sha256 05379c60e389588c8f468b0a227729e02a8ee078c903b9c28a19bce822bdfdfd:
   6.576 array dell'elenco congelato e389ac1f (37.094.420.418 byte) su $FAST/wearusfm_archivio_scratch_20261216,
   soglia 10 GiB liberi su FAST, lrd_all_serial 2 CPU 4 GB 2 ore, al massimo tre tentativi
   (STORAGE-ARCHIVE-FAST-20261216-a1..a3), dopo l'esito di A;
0 GPU-ore, tetto 30 core-ore; invio appena firmati, senza aspettare gli scambi ma con la loro precedenza se la finestra
degli scambi (coda vuota e accordo dell'operatore della linea 3, sezione 3) si apre prima; tentativi successivi solo dopo un
codice 3 o 5, come nella sezione 8.
```
