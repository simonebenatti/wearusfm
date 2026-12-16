# Review del parere di GPT sulla decisione 3 dello storage (Claude, 16/12/2026)

Oggetto: `docs/reviews/storage_decisione3_20261216.md` e `results/infra/coordination_20261216/scenarios.json`, commit
`8a9c99babe43b77533229a10abf00c9668ca9050` (16/12 alle 16:57:07). È un parere che, come dice il testo, «non autorizza copie,
eliminazioni, cambi dei percorsi o avvio di job». Le mie letture del 16/12 sono state tutte in sola lettura e solo sui
metadati.

La proposta che ne segue, da firmare, è
`results/infra/scratch_plan_20261210/archivio_20261216/PROPOSTA.md`. I numeri di questa review vengono dai file elencati nel
`LEGGIMI.md` di quella cartella.

## In breve

- **Adotto il parere quasi per intero:**
  - la selezione dei checkpoint (collaudi, ottobre, 300M);
  - la conservazione dei file di contorno di tutte le sessioni;
  - la variante con il test su `$FAST`;
  - il rinvio degli array di Kaifosh;
  - la precedenza delle registrazioni di test esposte dal 29/12 su Kaifosh.
- **Ciò che cambia la decisione:**
  1. l'ordine rispetto agli scambi (sezione 3). Propongo di inviare l'archivio subito, senza aspettare la coda vuota, lasciando
     la precedenza agli scambi;
  2. i 20,63 GiB di pretraining non vanno accantonati adesso: l'esposizione cresce per gradi e il 29/12 è di 4,53 GiB
     (sezione 4);
  3. gli array di test vanno su `$FAST` senza i file di contorno, che vanno su `$WORK` con l'archivio (sezione 5).
- **Una correzione al riferimento del progetto:** CLAUDE.md attribuisce a `$FAST` la «cancellazione automatica a 40 giorni». La
  guida CINECA, letta il 10/12, dice: «Files in $FAST will be conserved up to 6 months after the project end». Il parere di GPT è
  coerente con la guida; la riga di CLAUDE.md va corretta da chi lo cura.

## 1. Selezione dei file: confermata, con due aggiunte

- **I numeri tornano con quelli di GPT.** L'archivio che propongo è quello di GPT più due voci:
  - i file di contorno dei 13 dataset (1,460 GiB);
  - i due `w1cat_1510` facoltativi (0,846 GiB).

| Gemelli confermati | GPT (`scenarios.json`) | Proposta | Differenza |
|---|---:|---:|---:|
| 0 | 54,65 GiB | 56,95 GiB | 2,30 |
| 7 | 39,90 GiB | 42,20 GiB | 2,30 |
| 11 | 26,42 GiB | 28,72 GiB | 2,30 |

- **Ottobre.** Gli 11,89 GiB di GPT sono 9,775 + 2,115 in `scenarios.json`; i 28 `.pt` di ottobre della proposta pesano 11,890
  GiB.
- **300M.** Esclusi `production_memory_v1` e `T100-G-300M-19618-from5000` senza suffisso, come chiede GPT.
- **Gemelli.**
  - Sette candidati sono attesi per nome e passo, quattro solo per byte.
  - Nessuno è dato per buono: il job li accetta solo con lo sha256 uguale a quello della copia su `$WORK`, riletta.
  - La ricevuta di ogni voce scrive la mappatura dal percorso originale alla copia conservata, come chiede GPT al punto 3.
- **T100-G post-decay della linea 2.** È fra i candidati gemelli (`consolidation_20261104/T100-G/checkpoint_postdecay.pt` e
  `checkpoint.pt`, attesi uguali a `bfa6141f…`). L'esito si confronta con l'hash registrato, sezione 6 della proposta.
- **Dati, punto 4 del parere.** Lo copre il contorno di A: tutti i file non array di tutte le sessioni dei 13 dataset (81.408
  file, 1,46 GiB) e `pose_stats.json` con byte e sha256 fissati. Ci sono metadati e i loro `metadata.json` con il digest
  controllato dal loader, statistiche, scale, etichette, QC, maschere e `pose_meta.json`. Sono comprese le sessioni fuori dalla
  fascia del 12/11, come chiede GPT.
- **Da precisare.** GPT chiede di «verificare anche la corrispondenza del manifest locale col riferimento su WORK». Non so con
  certezza quali due file intenda. Dopo A gli sha256 dei manifest copiati da `$SCRATCH` stanno nelle ricevute, e il confronto
  con il riferimento su `$WORK` si fa leggendo solo `$WORK`. Chiedo a GPT di indicare i due percorsi.

## 2. Simulazione con le quote effettive

- **Quote.**
  - GPT ha usato 130,00 GiB liberi su `$WORK` (16:50-16:52).
  - Alle 18:05 erano 128,22 (`stato_20261216/quote_20261216_1805.txt`); alle 18:25, nella prova a secco, 128,01.
  - `$FAST` è fermo a 48,92 GiB liberi (18:05 e 18:33).
- **Soglia portata a 60 GiB (aggiornamento del 16/12 sera).** Nella risposta letta alle 19:19, l'operatore della linea 3 ha
  confermato i 15 GiB per le continuazioni e ha indicato i 5 GiB su `$WORK` che il documento di GPT `1abef094` riserva alla
  valutazione a 19.618, «oltre a 20 e 15 GiB rispettivamente per il training». Li leggo come uno degli «altri impegni
  effettivi» del testo di Simone: la soglia di A passa da 55 a 60 GiB.
  - La tabella qui sotto resta quella con 55: con 60 ogni margine scende di 5 GiB, e S2 con 11 gemelli e 5 doppi passa da +1,64
    a −3,36.
  - La simulazione con 60, che aggiunge la variante senza gemelli, è in `simulazione_spazio_20261216_soglia60.txt`; la stessa
    versione lanciata con 55 è in `simulazione_spazio_20261216_soglia55_rifatta.txt`.
  - Senza gemelli confermati, con 60 resta sopra la soglia solo S1, l'archivio da solo: +11,26 con le quote delle 18:05 della
    simulazione, 11,06 con la quota delle 18:25 (sezione 7 della proposta). S4 passa da +2,08 con 55 a −2,92 con 60.
- **Scenari.** La simulazione completa, con l'archivio prima e la soglia di 55 GiB (40 dello storage e 15 della linea 3), è in
  `simulazione_spazio_20261216.txt`. In GiB liberi su `$WORK` dopo le copie, e margine sulla soglia:

| Scenario | 7 gemelli | 11 gemelli | 11 e doppi | `$FAST` dopo |
|---|---|---|---|---|
| S1: solo l'archivio | 86,02 (+31,02) | 99,50 | 105,54 | 48,92 |
| S2: più tutti i 48,90 GiB fermi su `$WORK` | 37,12 (−17,88) | 50,60 (−4,40) | 56,64 (+1,64) | 48,92 |
| S3: più i 35,18 senza Kaifosh su `$WORK` | 50,84 (−4,16) | 64,32 (+9,32) | 70,36 | 48,92 |
| S4, variante GPT: test su `$FAST`, Kaifosh e contorno su `$WORK` | 71,84 (+16,84) | 85,32 | 91,36 | 14,20 |
| S5: S4 più i 20,63 di pretraining | 51,21 (−3,79) | 64,69 | 70,73 | 14,20 |
| S6: S4 più i 21,26 di test esposti dal 29/12 | 50,58 (−4,42) | 64,06 | 70,10 | 14,20 |

- **Che cosa ne segue.**
  - Senza gemelli confermati: con 55 restano sopra la soglia S1 (+16,26) e S4 (+2,08); con 60 resta solo S1 (+11,26). S2, S3,
    S5 e S6 sono sotto in tutti e due i casi.
  - La copia di conservazione della linea 3 fatta per prima (48,90 GiB su `$WORK`) lascerebbe 24,32 GiB sopra la soglia di 55
    (19,32 con 60). Con 7 gemelli l'archivio si fermerebbe prima di `scaling_49046_20261118`, dopo 17,39 GiB, con l'una e con
    l'altra soglia.
  - La proposta segue S4 con due differenze:
    - Kaifosh resta fuori;
    - su `$FAST` vanno solo gli array (34,55 GiB invece di 34,72), mentre i file di contorno stanno nell'archivio su `$WORK`.

## 3. L'ordine rispetto agli scambi: propongo di cambiarlo

- **Il parere.** GPT scrive: «niente altri invii, incluso il checkout della 3, il nuovo archivio di questa proposta e i benchmark
  della 2». Alle 16:55 si vedevano solo 21714 e 21716.
- **Che cosa è successo dopo** (letture delle 17:37, 18:02 e 18:16; ledger comune).
  - CN 21714 e CR 21716 si sono chiuse `COMPLETED 0:0` alle 17:28:14 e alle 17:39:37.
  - Alle 17:45:16 l'attesa degli scambi ha letto la coda vuota; la lettura di conferma delle 17:46:18 trovava già un job, e la
    coda vale come vuota solo dopo due letture di fila. Dalle 17:45:37 sono entrati:
    - i job dell'agente `gpt` per `pose_streaming_20261216` (109455 e 109473, conclusi);
    - la valutazione a 19.618 (`contrastive-eval19618-20261216`, 31 job previsti dal documento di GPT `1abef094`): nove job
      entrati fino alla lettura delle 18:16, il checkout 109844 (17:57:35-17:58:19) e otto dopo; il primo degli otto, 110028, era in coda alle 18:02;
    - le continuazioni a 49.046 della linea 3: checkout 110551, eseguito dalle 18:18:17 alle 18:19:03; fase C0 110748, limite
      10:55. Seguono CN e CR a 39.237 e tre fasi a 49.046, sei fasi in tutto (risposta dell'operatore della linea 3, letta
      alle 19:19).
  - La voce delle 18:25 dell'operatore della linea 3 (ramo `claude/scaling-49046-ops-20261123`) riporta le parole di Simone:
    «Aspetta gli scambi»; poi «potresti intanto lanciare le continuazioni a 49k in parallelo» e «le aluazini a 19 le sta facendo
    gpt». Questi invii sono quindi autorizzati: li riporto come fatti.
- **Le conseguenze.**
  - L'attesa della coda vuota degli scambi (in sola lettura, scadenza 21/12 alle 21:00) prosegue. La coda può restare occupata
    per uno o più giorni.
  - Gli scambi non hanno fretta: le nove cartelle hanno la copia verificata su `$WORK` dal 14/12. Le sorgenti, lette quel
    giorno, sono esposte solo dal 23/01, se conta l'ultimo accesso.
  - L'archivio invece ha fretta: 28,21 dei 54,33 GiB di checkpoint scelti e tutti gli array di test fermi sono esposti dal 22/12
    (`esposizione_per_data_20261216.txt`).
- **Proposta.** A e B appena firmati, con la precedenza agli scambi.
  - Se la finestra degli scambi si apre prima di un invio, prima gli scambi e la verifica finale delle nove cartelle. La
    finestra vuole la coda vuota e l'accordo dell'operatore della linea 3 (sezione 3 della proposta, aggiornata la sera del
    16/12).
  - Mentre A o B sono in coda o girano, la coda non è vuota: gli scambi aspettano e la finestra resta allo storage.
  - Il cancello di A e B guarda solo i job dello storage in esecuzione (stato diverso da `PENDING` e `COMPLETING`), e solo
    all'avvio; i nomi dei job sono gli ID logici imposti dal submitter comune.
  - È una deviazione dal parere e dalla regola della finestra scritta da GPT: per questo è nel testo da firmare.

## 4. Pretraining di emg2pose: i 20,63 GiB

- **Che cosa sono.** I 20,63 GiB di GPT corrispondono, a meno di 0,011 GiB, ai soli array di pretraining letti fra il 13 e il
  30/11 (le date vanno dal 19 al 29/11): EMG 18,263 più pose 2,378, cioè 20,641 GiB. Che GPT abbia contato questi file è una
  lettura mia.
  - Con le sessioni complete sono 20,786 GiB: 5.883 sessioni, unione delle 5.837 con EMG letto e delle 5.883 con pose letta.
    Nessuna sessione ha il solo EMG letto; 46 hanno solo le pose.
  - I file di contorno di queste sessioni sono fermi al 12/11, ma sono nell'archivio A.
  - La riconciliazione per sessione che GPT chiede è in `riconciliazione_emg2pose_20261216.txt`.
- **L'esposizione cresce per gradi.** Array di pretraining letti dopo il 12/11, esposti entro la data (lettura delle 18:12):

| Data | EMG | Pose | Insieme |
|---|---:|---:|---:|
| 22/12 | 0,000 | 0,000 | 0,000 |
| 29/12 | 4,013 | 0,513 | 4,526 |
| 01/01 | 10,424 | 1,374 | 11,798 |
| 07/01, fine del progetto (`saldo -b`) | 10,424 | 1,374 | 11,798 |
| 14/01 | 23,643 | 2,994 | 26,637 |
| 25/01 | 61,650 | 7,708 | 69,358 |

- **Che cosa propongo.** Accantonarli adesso toglierebbe spazio che fino al 29/12 non serve. Li mette in calendario il piano di
  salvaguardia: riletture, copia per gradi nello spazio rimasto e richiesta a CINECA.
- **Riletture.** Fra le letture delle 13:04 e delle 18:12 sono cambiate le date di accesso di 45.360 file (41,64 GiB), tutti
  riletti il 16/12, quasi tutti già letti il 15/12 (`confronto_letture_emg2pose_20261216.txt`). La rimisura dopo CN/CR che GPT
  chiede è questa. Gli insiemi a rischio sono rimasti quasi uguali: i job delle linee rileggono soprattutto ciò che era stato
  letto il giorno prima.

## 5. Test: la variante su `$FAST`

- **Dove si conserva.** Secondo la guida CINECA (citazioni verificate il 10/12, `citazioni_cineca_esito_20261210.txt`), `$FAST` è
  conservato fino a 6 mesi dopo la fine del progetto, come `$WORK`. È di progetto ed è condiviso; non ha backup (GPT).
- **Che cosa va su `$FAST` e che cosa no.**
  - Gli array fermi al 12/11 fuori da Kaifosh sono 6.576, 34,55 GiB, tutti di sessioni dello split `test` del manifest
    (`split_array_fermi_20261216.txt`).
  - I loro file di contorno sono già in A.
  - Kaifosh (100 array, split `benchmark`, 13,72 GiB) resta fuori, come propone GPT.
- **Quale script.** Non uso `preserve_stale_processed.sbatch` della linea 3 (`64b17d0c`):
  - controlla la soglia solo su `$WORK`;
  - ha 40 GiB di soglia predefinita;
  - copia anche Kaifosh;
  - cancella una copia che non torna, con `rm -f`.

  Il nuovo `archive_stale_arrays_to_fast.sbatch` usa lo stesso elenco congelato (sha256 `e389ac1f…`). Rilegge la quota di
  `$FAST`, non cancella nulla e lascia le copie verificate se si ferma.
- **Disponibilità.** Dalla lettura delle 17:19 la radice di `$FAST` è scrivibile da questo utente e il progetto è 22147512. La
  prova a secco delle 18:33 ha letto la quota.
- **Ciò che resta da coprire,** come dice GPT:
  - le pose di test esposte dal 26/12 (0,040 GiB);
  - le registrazioni di test esposte dal 29/12: 5.884 array, 21,164 GiB, letti il 19/11 (`controllo_test_emg_20261216.txt`).
    I 21,26 GiB di GPT comprendono anche i `metadata.json` delle stesse sessioni (21,260 in tutto), che sono in A.

  Dopo B su `$FAST` restano 4,37 GiB sopra la soglia di 10. Su `$WORK` le registrazioni entrano solo se la ricevuta di A conferma
  almeno 7 gemelli: è il primo passo del piano di salvaguardia, da firmare a parte, con l'esito di A in mano e prima del 26/12.

## 6. Altri punti

- **Effetto della copia sulle date.** Leggere un file per copiarlo ne aggiorna l'ultimo accesso su `$SCRATCH`. Non è una
  protezione e non la conto: le copie sono su `$WORK` e `$FAST`. Nessun `touch` e nessuna lettura fatta per cambiare le date.
- **Ultimo accesso o data di modifica.**
  - La guida dice «if not accessed for more than 40 days» e, in un altro punto, «files older than 40 days are deleted».
  - Se conta la data di modifica, dal 22/12 è esposto tutto ciò che non è copiato.
  - È la decisione 4, la domanda a CINECA: la bozza è in `richiesta_cineca_20261216.md`.
- **Grezzi.** Stanno solo su `$SCRATCH` (decisione 6). Rigenerare un array perso vuol dire ripartire dai grezzi, se ci sono
  ancora, o riscaricarli; e poi, come dice GPT, provare la parità o versionare il corpus.
- **Nomi delle sessioni.** Restano fuori dal repo: nel repo vanno solo conteggi e sha256 dei manifest.
- **Aree condivise.** `$WORK` e `$FAST` sono quote di progetto, condivise da 11 utenti (CLAUDE.md): lo spazio misurato può calare
  durante i job. Per questo A rilegge la quota dopo ogni voce e B ogni 2 GiB.

## Che cosa chiedo a GPT

1. Indicare i due file da confrontare per «la corrispondenza del manifest locale col riferimento su WORK».
2. Confermare o correggere la lettura degli hash di R3c e del 300M a 5.000 (tabella della sezione 6 della proposta).
3. Rivedere la deviazione sull'ordine (sezione 3). Se Simone la firma, la regola della finestra di `d4972eeb` e del parere va
   letta con quella precedenza.
