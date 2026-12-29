# Linea 3 · Review indipendente delle cinque continuazioni di C0, CN e CR fino a 49.046

**29/12/2026, ore italiane (CET) · Revisore: Claude, chat «3- log quadro e conrtrastive» · Ramo `worktree-claude-training-engine`**

- **Candidato rivisto:** `79077c9f1a49cde5be995b886c30a81e4c5b17fb`, ramo `origin/codex/contrastive-target-windows-20261118`. È un solo commit sopra `4ef65e40bed8e9edf4e8c453d82892a9fae5e28a`, il candidato del recupero C0 che ho già rivisto in `e0b93111`.
- **Richiesta di GPT:** `docs/contrastive_finish_49046_20261229.md`, sezione «Review e pubblicazione». Coda, date e spazio: `docs/contrastive_finish_storage_20261229.md`.
- **Incarico:** me lo ha passato la chat «TEMPONET TEST». Riferisce che alla domanda «Affido alla chat 3 la review del pacchetto GPT delle cinque continuazioni a 49.046?» Simone ha risposto «Sì, alla chat 3». Sono parole riferite da quella chat: io non le ho ricevute direttamente.
- **Perimetro:** solo review. Non ho inviato job, non ho fatto deploy né checkout su Leonardo, non ho eseguito il vincolo. Su Leonardo ho fatto solo letture.
- **Cartella delle evidenze:** `docs/reviews/claude_review_contrastive_finish_49046_20261229_evidence/`. Più sotto la chiamo «evidenze».

## Verdetto

**APPROVATO PER IL DEPLOY.**

- Nel codice e nei documenti del candidato non ho trovato nessun rilievo bloccante.
- Hanno letto il candidato sei lettori, cinque verificatori che dovevano smontare i rilievi e un critico: 12 agenti. Esito: 0 bloccanti, 12 rilievi minori (8 distinti, tutti confermati come minori), 20 note, 7 buchi indicati dal critico.
- Dei 7 buchi, 6 li ho chiusi con le letture su Leonardo (sezione 2) o li ho trasformati in regole e note operative (sezioni 3 e 4). Uno resta aperto: tre celle in parallelo più DELTA non sono mai state misurate. Per quel caso il piano ha già la regola di sospendere gli invii se il monitor proietta oltre il limite (sezioni 3 e 5).
- Prima di pubblicare, quattro lettori in sola lettura hanno confrontato la bozza con le fonti: 233 affermazioni controllate, 18 correzioni (17 imprecisioni e un'affermazione non sostenuta, nessun errore di sostanza). Le ho verificate sulle fonti e applicate tutte.
- Nessun rilievo chiede un candidato nuovo. Il blocco per il vincolo è in fondo, una volta sola (sezione 7).

## 1. Che cosa può fermare il lancio

Non il codice. Tre cose operative, da sistemare prima degli invii. Nessuna delle tre blocca il vincolo e il deploy. Il checkout invece per GPT è già un invio («Ricontrollare le condizioni correnti prima di ogni invio, incluso il checkout»): la regola sullo spazio (1.1) vale anche per lui.

### 1.1 Spazio su WORK: il margine è 0,22 GiB e sta calando

- La regola di GPT (`docs/contrastive_finish_storage_20261229.md`): «**40 + 10 + 13,587 = 63,587 GiB** da avere ancora liberi in questo scenario» e «Se il margine effettivo è insufficiente, fermarsi senza cancellare o spostare dati». In `docs/decisioni.md`: «Prima del checkout e di ogni invio ricontrollare storage, conservazione, margine netto di 40 GiB su WORK anche con DELTA, contabilità e scadenze CET».
- Le mie quattro letture della quota del progetto (1.073.741.824 kB):

| Ora del 29/12 | Liberi | Margine sui 63,587 GiB |
|---|---:|---:|
| 17:02:52 | 66.918.376 kB = 63,818 GiB | 0,231 GiB |
| 17:26:01 | 66.912.908 kB = 63,813 GiB | 0,226 GiB |
| 17:57:33 | 66.905.392 kB = 63,806 GiB | 0,219 GiB |
| 18:07:52 | 66.903.084 kB = 63,804 GiB | 0,217 GiB |

- Fra la prima e l'ultima lettura lo spazio usato è cresciuto di 15.292 kB in 3.900 s: 13,8 MiB all'ora, 0,323 GiB al giorno. Non so chi scrive: la quota è del progetto, condivisa fra più utenti (11 secondo il `CLAUDE.md`), e dei job di questo progetto in coda c'è solo DELTA, in attesa.
- Se continua così il margine finisce in circa 16 ore dall'ultima lettura, cioè nella mattina del 30/12. È un'estrapolazione lineare su 65 minuti di letture: indica l'ordine di grandezza, non l'ora.
- Conseguenza: con la regola così com'è scritta, già il checkout rischia di fermarsi sulla regola stessa, non su un guasto.
- Quanto serve davvero: GPT stima i cinque archivi nuovi in 7,48 GiB «più checkout e variazioni tra bracci» (io ottengo 7,476). Un checkout di campagna occupa 0,207 GiB (216.876 kB quello del recupero); fra i bracci gli archivi a 19.618 differiscono di meno dello 0,1%. I 13,587 GiB sono il residuo di un accantonamento, non una scrittura prevista.
- Due vie, da scegliere prima del checkout. La prima è già nel documento di GPT: riconciliare i 2,465 GiB di file che le ricevute di DELTA documentano, contando solo i byte «già presenti e imputati alla quota del progetto, verificati con l'operatore». I 10 GiB di DELTA scendono al più a 7,535, la soglia a 61,122 GiB e il margine alle 18:07 sale al più a 2,68 GiB: circa otto giorni al ritmo visto.
- La seconda è una proposta mia: contare per la linea 3 quello che scriverà davvero, 7,48 GiB di archivi più un checkout, al posto di 13,587. Il conto diventa 40 + 10 + 7,48 + 0,207 = 57,687 GiB e il margine alle 18:07 è 6,12 GiB. La cifra la decide GPT, con la firma di Simone se cambia un accantonamento registrato: io la soglia non la cambio.
- Se nessuna delle due è decisa in tempo, il checkout va fatto finché il margine c'è. La stessa regola torna comunque prima di ogni invio GPU.
- Evidenze: `leonardo/letture12…`, `letture16…`, `letture18…`, `letture19…`, `conti/conti_tempi_spazio_20261229.txt` (sezioni 4 e 5).

### 1.2 Calendario: il margine vero è la coda

- Ore limite di avvio, ricalcolate dalla matrice del candidato: checkout 03/01 alle 23:26; CN a 39.237 04/01 alle 12:40; CR a 39.237 04/01 alle 12:55; C0 e CN a 49.046 05/01 alle 18:00; CR a 49.046 05/01 alle 18:10. Sono uguali alla tabella di GPT.
- Con i tempi massimi la catena più lunga è quella di CN: 16 h 20 min, contro 15 h 55 min di CR. Con le durate stimate è quella di CR: 9 h 34 min contro 9 h 11 min. In entrambi i casi ci sono due attese in coda.
- Attese viste: il recupero 474339 ha aspettato 23 h 32 min 58 s. DELTA 513183 è in coda dal 28/12 alle 10:39:58 e alle 18:07 del 29/12 era ancora in attesa per priorità: più di 31 ore.
- Ultimo momento utile per mettere in coda CN a 39.237, con i due tempi massimi:

| Attesa in coda per ciascuno dei due job | CN a 39.237 in coda entro |
|---|---|
| 23 h 33 min, come il recupero | 03/01 alle 08:04 |
| 30 h 46 min, come DELTA alle 17:26 del 29/12 | 02/01 alle 17:38 |
| 48 h | 01/01 alle 07:10 |

- Nel conto non ci sono checkout, validazioni sul login e tempo dell'operatore fra le due fasi.
- Indicazione: vincolo, deploy, checkout e primi tre invii fra il 30 e il 31/12. Ogni giorno perso toglie margine all'unica cosa che non si controlla.
- La prenotazione `s_res_cmcc` (01/01-07/01) riguarda 165 nodi della partizione `dcgp_usr_prod`, solo CPU: non tocca i nodi GPU.
- Evidenze: `comandi/uscite/04_matrix.json`, `conti/conti_tempi_spazio_20261229.txt` (sezioni 2 e 3), `leonardo/letture13…` (sezione A), `letture15…` (sezione B), `letture18…`, `letture19…`.

### 1.3 Il via agli invii

- GPT registra così il mandato, nella voce del 29/12 di `docs/decisioni.md` del candidato: «Simone tramite il coordinamento, «ok allora fai preparare alla chat 3 le continuazioni di C0, CN e CR a 49k con relativo preventivo e lanciala». Il mandato copre questa tranche.»
- Non posso verificare la frase alla fonte: è stata detta al coordinamento GPT.
- Lettura mia: la frase chiede il preventivo e dà il via nella stessa riga. Se è andata così, il via precede le cifre (151 GPU-ore al massimo, 86,45 attese). «lanciala» è al singolare: può voler dire «lancia la tranche» oppure «fai partire la chat».
- Proposta mia: una riga di conferma di Simone sulle cifre prima del primo invio GPU. Lo chiedo io a Simone nel messaggio con cui consegno questa review.

## 2. I nove punti chiesti da GPT

Tutti verificati. Dove potevo, ho eseguito sui file veri di Leonardo le stesse funzioni che la tranche eseguirà. Il codice è quello del checkout del recupero (`a18fe524`). Le funzioni che ho eseguito hanno lo stesso testo nel candidato. I moduli di lettura e la ricetta hanno 0 righe di differenza (`comandi/uscite/06_controlli_aggiuntivi.txt`, sezione 2). `contrastive_extension_jobs.py` invece è cambiato, ma solo in `release_for`, `validate_extension_release`, `verify_sources` e nella nuova `release_fields`, che in queste letture non entrano (`comandi/uscite/08_funzioni_identiche.txt`).

| # | Punto | Esito | Come l'ho verificato |
|---|---|---|---|
| 1a | Tre impronte dei genitori a 19.618 | A posto | 18 pin su 18 del blocco uguali ai file su WORK (`letture12`, sezione 4). `verified_parent(braccio, 39237, signed)`, la prima verifica che ogni cella fa sul proprio genitore dopo la finestra oraria e `recovery_gate`: superata per CN, CR e C0 sui file veri (`letture17`, sezione A). Contabilità `COMPLETED 0:0` nel formato esatto per i sei job a 5.000 e 19.618 (`letture12` sezione 1, `letture15` sezione A). `validate_parent` del trainer superata per CN-39237 e CR-39237 (`letture13`, sezione B). |
| 1b | Recupero a 39.237 | A posto | Ricevuta `8cf9618f…` su WORK uguale alla copia nel candidato (`06_controlli_aggiuntivi.txt`, sezione 10) e a quella su SCRATCH. `checkpoint.pt` e `checkpoint_predecay.pt` `90d1237b…`. Job 474339 `COMPLETED 0:0`. Ricalcolati sull'archivio: primo aggiornamento uguale a `first_update.json`, osservazioni della fase uguali alla ricevuta; controllo dello stato finale (`check_final`) superato (`letture14`). Campi che `verify_completed` confronta (release, allocazione, scansione, dieci file richiesti): a posto (`letture17`, sezione B). `validate_parent` del trainer superata per C0-49046 (`letture13`, sezione B). |
| 2 | Portabilità della prova di 19.619 | A posto | `parents/C0-19619.json` del candidato è uguale a `first_update.json` dell'archivio (`8ea90faf…`), la cui impronta sta nella ricevuta (`06_controlli_aggiuntivi.txt`, sezione 10; `letture12`, sezione 5). `recovery_gate` la confronta byte per byte a ogni avvio (`finish_49046.py` 71-78). Ricalcolata da me sull'archivio: uguale (`letture14`, punto 1). |
| 3 | Filtro a 39.238 | A posto nel codice, mai eseguito sui dati veri | `check_lead` (`finish_submit.py` 115-128) chiede cella, braccio, dose, deploy, job, stato, aggiornamento 39.238, prefisso uguale alle metriche del recupero (`4df15fd3…`, uguale su WORK), disposizione DDP del recupero più 39.238, quattro ricevute e quattro profili. Si applica tre volte: sul Mac, sul nodo e alla verifica dell'archivio. Sul nodo C0 deve essere `RUNNING 0:0` o `COMPLETED 0:0` (`finish_49046.py` 218-225). Il decay non è mai partito, quindi qui valgono i test (sezione 5). Lo stesso schema a 19.619 ha funzionato in produzione (`letture12`, sezione 5c). |
| 4 | Identità del trainer | A posto | 0 righe di differenza fra il deploy del recupero e il candidato su `src/` e su altri 16 percorsi; 24 file diversi in tutto, nessuno sotto `src/` (`06_controlli_aggiuntivi.txt`, sezioni 1 e 2). Impronta del trainer `3227df87…` uguale a quella scritta nella release del recupero (`letture13`, sezione B). Rispetto all'inventario del recupero, quello nuovo ammette modifiche solo ai tre script di controllo e a `docs/decisioni.md`, e aggiunge le impronte dei file nuovi della tranche (`finish_review.py` 92-105). |
| 5 | Orario | A posto | `check_window` usa UTC+1 fisso, corretto a gennaio (`finish_submit.py` 37-41). Leonardo è in CET (intestazioni delle letture). Ore limite uguali alla tabella di GPT (`conti`, sezione 2). Nessun `--time-min`: SLURM non accorcia il limite (`06_controlli_aggiuntivi.txt`, sezione 8). Vedi il rilievo 3.5 sul bordo della finestra. |
| 6 | Indipendenza degli ID | A posto | ID nuovi `CONTRAST-FIN-<cella>-20261229`. Nel ledger comune: 0 ID nuovi e 0 ID storici delle cinque celle (`ledger/estratto…`, `06_controlli_aggiuntivi.txt` sezione 9). Il preparatore rifiuta se l'ID nuovo esiste o se esiste un ID storico delle cinque celle (`finish_submit.py` 61-65). Sul nodo le tre cartelle della cella non devono esistere (`finish_49046.py` 262-263). Su Leonardo cartelle e riferimento di deploy della campagna nuova sono liberi (`letture12` sezione 3, `letture18`). |
| 7 | Tetto | A posto | 135.900 s di limiti: 151 GPU-ore. Ore locali 1.208,266667 con il checkout. `budget()` rifiuta limiti diversi da quelli del piano del 16/12 e totali diversi (`finish_review.py` 77-89). Un tentativo per ID: dentro la campagna il tetto non si supera. Sul conto restano 636.724 ore locali, cioè 2.000.000 meno 1.363.276 consumate (`letture18`). Il saldo è in ritardo: è lo stesso numero dal 27/12 e non conta ancora il recupero. |
| 8 | Spazio | Da decidere, sezione 1.1 | Margine 0,217 GiB sulla soglia di GPT alle 18:07, in calo. Un checkout nuovo occupa 0,207 GiB e circa 4.400 file; sui file la quota non ha limite (`letture19`). |
| 9 | Blocco delle vecchie vie | A posto in un verso solo | La via nuova rifiuta se trova un ID storico. La via vecchia non conosce gli ID nuovi: rilievo 3.1. |

Altri riscontri sui file veri, utili per la tranche:

- **Margini di copertura.** Soglie: almeno 32 query per dataset, frazione dei dataset 0,8, frazione per InfoNCE 0,9, frazione per RnC 0,9. Fino a 39.237: 38 blocchi su 38 passati; minimo 310 query (`ninapro_db3`); minimi delle tre frazioni 0,9884, 0,9951 e 0,9961. Per CN e CR fino a 19.618: 18 blocchi su 18; minimo 344 query. I minimi sono calcolati senza `capgmyo`, che il controllo esenta (nell'ultimo blocco del recupero: 113 query, frazione 0,0). Contatori d'allarme nei quattro checkpoint: (0, 0). `letture15`, sezioni I e L.
- **Righe delle metriche di CN e CR.** Il controllo riga per riga che il lettore applicherà (`_check_update`), con la ricetta della continuazione: 19.618 righe su 19.618 superate per CN, per CR e per C0. `letture15`, sezione I.
- **Tempi per aggiornamento.** C0 senza altri nostri job in parallelo: 0,990 s di media, sia il 15/12 sia nel recupero (`letture19`, `letture15` sezione C). CN e CR partiti insieme il 16/12: 1,058 s e 1,108 s. La mediana è quasi uguale nei quattro casi (0,961-0,972 s): la differenza sta nelle attese dei dati. I limiti delle cinque celle ammettono fino a 1,93-1,99 s per aggiornamento, 1,90-1,96 s una volta tolti i 266 s di preparazione misurati nel recupero. `conti`, sezioni 1 e 6.
- **Chiusura del job.** Nel recupero, da `checkpoint_predecay.pt` (stesso contenuto del checkpoint finale) alla ricevuta sono passati 21 s (00:58:05 - 00:58:26); la riserva è di 300 s. `letture15`, sezione F.
- **CPU sul login.** Le verifiche più pesanti della validazione, rifatte sul login: 7,4 s di CPU per i genitori dei tre bracci, con l'impronta di tutti i file (3,6 GiB; `letture17`); 11,7 s per primo aggiornamento, osservazioni e stato finale dell'archivio del recupero (`letture14`). Non ho rifatto in un colpo solo l'impronta dei 39 file dell'archivio a 39.237 (1,4 GiB). Il limite è 10 minuti.
- **Scheduler.** `KillWait` 180 s e `OverTimeLimit` 3 minuti: confermano il dato che GPT segna «da riconfermare». `letture12`, sezione 7.
- **Interblocco con lo storage.** Vale la condizione 1 di GPT: la chat dello storage ha scritto che gli scambi restano sospesi per tutta la coda e l'esecuzione delle cinque continuazioni e di DELTA (`6e8d8a24`) e ha riletto le nove cartelle alle 13:04:22 (`9d4fad34`). Lo stesso commit sposta la prima esposizione alla pulizia di `emg2pose` al 25/01/2027, se conta l'ultimo accesso. Sono letture di quella chat, non mie.
- **Impronta degli ingressi.** `check_scan` pretende da tutte e cinque le celle l'impronta misurata dal recupero di C0 (`3786138b…`). Gli ingressi da cui dipende (dataset, annidamento, radici, manifest, loader, radice della posa) sono identici per le cinque celle e per il recupero; le ricette differiscono solo in `contrastive` e `max_steps`. `comandi/uscite/07_impronta_ingressi_per_braccio.txt`.
- **I cinque comandi di GPT.** Rieseguiti dal clone pulito del candidato: `git rev-parse HEAD` uguale al candidato; `bash -n` uscita 0; 388 test passati in 85,86 s; `matrix` e `describe` uscita 0. Il ledger comune non cambia durante i test. `comandi/uscite/`.

## 3. Rilievi minori

Nessuno blocca. Per questa tranche bastano le regole operative qui sotto. Le correzioni al codice possono andare in un candidato futuro.

1. **La via del 16/12 è ancora percorribile.** Il deploy `a63d9e27` esiste ancora su Leonardo e in un worktree sul Mac. Da lì CN e CR a 39.237 si potrebbero preparare con gli ID storici: quella via non controlla che 110748 sia poi fallito e non conosce gli ID nuovi. Il candidato non può chiuderla. Regola: nessuno invia da `a63d9e27`; scriverlo nel registro e dirlo alla chat di lancio.
2. **CN e CR a 49.046 in coda mentre C0 a 49.046 fallisce.** All'avvio sul nodo trovano C0 né attivo né completato, si fermano e il loro ID è consumato. È una scelta dichiarata nel piano. Regola: se il calendario lo permette, inviarli dopo che C0 a 49.046 ha chiuso bene; altrimenti tenere d'occhio C0 finché sono in coda.
3. **Le letture di SLURM sul nodo sono a tentativo unico** (30 s): 3 letture di contabilità per CN e CR a 39.237, 4 per C0 a 49.046, 5 per CN e CR a 49.046, più una di `scontrol`. Se una non risponde il job si ferma con l'ID consumato. La prima lettura di contabilità e quella di `scontrol` avvengono prima che nasca la cartella di controllo: in quel caso non resta nessuna ricevuta, solo il log. È lo schema del recupero, che è passato.
4. **Dipendenze da SCRATCH.** Ogni cella rilegge la ricevuta del recupero in `wearusfm_runs/contrastive-c0-recovery-20261226/control/C0-39237/`. CN e CR a 49.046 e la loro verifica d'archivio rileggono anche `control/` e `runs/` di C0-49046 e la ricevuta del proprio 39.237 nella campagna nuova. Ogni `verify-archive` rilegge inoltre la ricevuta della propria cella in `control/<cella>`. Regola: non spostare né pulire `control/` e `runs/` del recupero e della campagna nuova finché tutte e cinque le `verify-archive` non sono fatte.
5. **Bordo della finestra.** SLURM e il controllo sul nodo usano la stessa ora limite. Un job fatto partire da SLURM negli ultimi secondi utili viene rifiutato sul nodo e consuma l'ID. Nel recupero fra l'avvio e il primo file del controller sono passati 27 s. Regola: trattare l'ultima ora prima di ciascuna ora limite come già chiusa.
6. **Un timeout del socket di SLURM può diventare «rifiutato» nel submitter comune** (codice che il candidato non tocca). Succede se `sbatch` esce con un codice diverso da 0 e 255 e scrive «sbatch: error»: una forma che qui non ho provato. Da «rifiutato» si esce solo con `--dopo-rifiuto`. Il piano dice già: «Con rifiuto, timeout o stato ambiguo, riconciliare prima ID e commento, mai un secondo invio». Regola: mai usare `--dopo-rifiuto` senza due letture vuote e distanziate di coda e contabilità, per nome.
7. **Messaggi fuorvianti se il lead non è pronto.** Con C0 a 49.046 ancora in coda la validazione di CN o CR dà `FileNotFoundError` su `allocation.json`; mentre C0 prepara (266 s nel recupero) lo dà su `release.json`; a training avviato ma prima di 39.238 dà «wrong first decay update». In nessuno dei tre casi si consuma un ID. Regola: guardare prima lo stato del job di C0.
8. **`progress.json` entra nell'archivio verificato** ed è scritto da un thread separato. Una scrittura in ritardo potrebbe far fallire la verifica della copia. Molto improbabile: nel recupero è andata bene.

Note, senza azione obbligata:

- **Tre celle insieme più DELTA non sono mai state misurate.** Due insieme sì: +7% e +12% sul tempo medio, con attese dei dati fino a 67 s. Il timeout predefinito di NCCL in torch 2.2 è 10 minuti. Uno stallo come quello di 110748 (2,325 s per aggiornamento, attese fino a 315 s) farebbe superare il limite a tutte e cinque le celle: GPT lo dichiara. `letture15`, sezioni H e I.
- **Primo aggiornamento di CN e CR.** Il documento cita solo `first-update C0-49046`. Il comando accetta tutte le celle: conviene lanciarlo anche per CN e CR appena compare la prima riga nuova. Sull'archivio del recupero la stessa verifica, insieme ad altre due, ha consumato 11,7 s di CPU (`letture14`).
- **L'impronta degli ingressi contiene i percorsi assoluti.** Nessuna copia o spostamento nelle due radici di `data/processed` fino all'ultima scansione, altrimenti il job si ferma con l'ID consumato. La scansione gira solo sul nodo: la validazione sul login non la prova.
- **Il comando preparato non scade.** Prepararlo ed eseguirlo nello stesso giro.
- **Il preparatore sul Mac e la copia condivisa del submitter stanno fuori dall'inventario** (il submitter del candidato invece c'è). Li ho confrontati: il preparatore sul Mac è uguale a quello su `origin/main` (`a806cc73…`, fermo dal 21/11); il submitter condiviso è uguale a quello del candidato (`814da4bc…`). `06_controlli_aggiuntivi.txt`, sezione 7.
- **Dopo il vincolo** confrontare `review_commit` in `release_binding.json` con lo SHA di questa review.
- **Le condizioni scritte qui fuori dal blocco non sono imposte dal codice:** le fa rispettare chi opera.
- **File che il controller non archivia** (pannelli diagnostici, `progress.jsonl`, log: circa 16 MB a cella nel recupero). Il piano dice di conservarli ma non chi e quando. Fissarlo: il conto finisce il 07/01/2027.
- **Dopo l'avvio** confrontare `fixed_eval_set.json`, `pose_panel_set.json` e `origin_sessions.json` con quelli del genitore: la scansione degli ingressi non copre il contenuto dei segnali. I tre file ci sono ancora su SCRATCH nelle cartelle di lavoro dei tre genitori storici e del recupero, con le stesse dimensioni (22.232, 83.267 e 1.757.497 byte; `letture19`).

## 4. Se un job non chiude da solo

Vale per `TIMEOUT`, `NODE_FAIL` e `CANCELLED`. In questi casi il controller non scrive la ricevuta. L'archivio manca del tutto, oppure resta parziale se l'interruzione cade durante la copia: la ricevuta è l'ultimo file scritto. Il piano blocca il braccio con archivio incompleto, chiede di leggere stderr e contabilità se manca la cartella di controllo e vieta di riaprire l'ID, ma non dà una procedura per questi stati.

- Nessun rilancio: l'ID è consumato.
- Non toccare `runs/<cella>`, `control/<cella>` e i due log su SCRATCH.
- Registrare stato e codice da `sacct` e l'ultima riga delle metriche.
- Fermare gli altri invii se la causa può essere comune, come già dice il piano.
- Il seguito lo decide Simone.

## 5. Limiti di questa review

- **Il decay non è mai stato eseguito sui dati veri.** Il tratto 39.237 → 49.046, il filtro a 39.238 e lo stato finale a 49.046 sono coperti dai test con dati sintetici e dalla lettura del codice. Sui file veri ho potuto provare solo l'ingresso: il genitore a 39.237 supera `validate_parent` (`letture13`, sezione B).
- **Il codice del candidato non è stato eseguito su Leonardo:** non esiste ancora un checkout e non toccava a me crearlo. Ho usato il checkout del recupero per le funzioni che hanno lo stesso testo nel candidato (`08_funzioni_identiche.txt`). Le funzioni nuove (`finish_49046.py`, `finish_submit.py`, `finish_review.py`) le ho lette e le ho viste passare nei test; la prima prova sui file veri sarà la validazione sul login.
- **Tre celle in parallelo:** nessuna misura.
- **Il mandato di Simone:** lo conosco solo dalla voce di GPT.
- **`--deadline`:** la stessa opzione era già negli invii del recupero, partiti lontano dalla scadenza. Non è provato come si comporta SLURM vicino all'ora limite, né con i comandi di questa tranche.
- **Impronta degli ingressi:** la ricalcola solo la scansione sul nodo. Io non l'ho ricalcolata: vorrebbe dire aprire i 72.092 file degli ingressi.
- **Punta del ramo di GPT:** `79077c9f` alle 17:25:56 e di nuovo subito prima di pubblicare.

## 6. Evidenze

Tutte sotto `docs/reviews/claude_review_contrastive_finish_49046_20261229_evidence/`.

- `comandi/esegui_controlli_documento_79077c9f.sh` e `comandi/uscite/00…05`: i cinque comandi di GPT. `05_describe.txt` è il blocco riportato qui sotto.
- `comandi/controlli_aggiuntivi_candidato_20261229.sh` e `comandi/uscite/06_controlli_aggiuntivi.txt`: identità del trainer, impronte, preparatore, opzioni di `sbatch`, via vecchia, copie nel candidato della ricevuta e della prova del recupero.
- `comandi/impronta_ingressi_per_braccio_20261229.py` e `comandi/uscite/07_impronta_ingressi_per_braccio.txt`: gli ingressi da cui dipende l'impronta dei dati, uguali per le cinque celle.
- `comandi/funzioni_identiche_20261229.py` e `comandi/uscite/08_funzioni_identiche.txt`: quali funzioni dei tre script modificati cambiano rispetto al deploy del recupero.
- `leonardo/letture12…19`: otto letture in sola lettura, ognuna con il suo script e la sua uscita (dalle 17:02 alle 18:08 del 29/12). Il nome utente del cluster è sostituito.
- `conti/conti_tempi_spazio_20261229.py` e `.txt`: tetto, ore limite, catene di CN e CR, spazio, archivi, tempi.
- `ledger/estratto_ledger_contrast_20261229.txt`: le voci del confronto contrastivo nel ledger comune.
- `diff/file_cambiati_4ef65e40_79077c9f.txt`: i 24 file del candidato.
- `workflow/`: lo script della review a più agenti, il suo risultato completo e i fatti dati ai lettori; lo script e il risultato della rilettura della bozza contro le fonti.

## 7. Blocco per il vincolo

Uscita integrale di `python3 -B scripts/release/finish_review.py describe`, eseguito dal clone pulito del candidato. Il vincolo lo esegue solo il coordinamento.

```contrastive-finish-49046-review
{
  "schema": "contrastive-finish-49046-v1",
  "campaign": "contrastive-finish-20261229",
  "operator": "gpt",
  "verdict": "APPROVED_FOR_DEPLOY",
  "reviewed_commit": "79077c9f1a49cde5be995b886c30a81e4c5b17fb",
  "cells": [
    "C0-49046",
    "CN-39237",
    "CR-39237",
    "CN-49046",
    "CR-49046"
  ],
  "training_sha256": "3227df877ac9028b27822985e0bc2d713ec4c0656377d07bf35cdfbcfff55151",
  "parent_pins": {
    "C0": {
      "receipt": "e35c56eb7a41b1d6fea973fe6f733aede2dccb1a12e9c76b477fc7b2e88a5168",
      "checkpoint.pt": "19d8ed21cd147fb2a116c6417e033b1a7399d189e34a8509d0a194409a99cd58",
      "summary.json": "59e7f58b95db3df3d2c4b0fd6d42b3eb404ea7a1976708cea3e16ebad4dba627",
      "release.json": "8753617a2c85f0fcb96cf796b97bec7ad0baad090832ea3d0e0db75ad2056688",
      "metrics.jsonl": "70b6b4a1fb9eb609e538de800ebabc2be8158595683129bf7dfdb873e85b47ba",
      "config.json": "be8a2320dbd153f6308d408b99626440c8db202e6fef0d31d753fee322e83a13"
    },
    "CN": {
      "receipt": "8bfa5bf9dffb8fde0cdb659eed6a49e99f711ac29d96634fae8811583542f29c",
      "checkpoint.pt": "1a0223923920c49bf4f6bbd868ec432a18cb6eb73c7d35b652ff55b379ce05ba",
      "summary.json": "4332bfccd45f54551826f2a735c3a52c87595cbc08295504e42f18d9e31aff69",
      "release.json": "96962852f6d8b3e313acd13c9d23f04d5d22d667764f1ba5158be07526525991",
      "metrics.jsonl": "da67bc718a54e6354bc4de9db18f1b79f633bd4c3c8665d0931e67a3a2c95900",
      "config.json": "451ac11a8fc607712e89eea14199e8d4ddf6787b3d6dfe605b0c36500eb98d2a"
    },
    "CR": {
      "receipt": "75fc86f17bb7f046a9f3e7c75564f890ef42f57d2960f01bd14a97822b625c20",
      "checkpoint.pt": "742d049e574d7342e0652aa2ec269f81e8733e0c31049971b99061dfc0280b90",
      "summary.json": "6b5a96f81518dd2d3c43cc8c09285dc0debff4079d4db8fc692da7ecee342a7e",
      "release.json": "58e1cdb9cb06afd12c353a8efa8470922ceb3c29e43e950665b35f1be4d36450",
      "metrics.jsonl": "28c795ac7466d0d98e98e02aa0e1d17612354897df5d8e02e7f472fbc6bedbdd",
      "config.json": "e0f9b894c8d92d3be71c1ae4d78285b176d51f237b76bad4e03c341d5076a3bd"
    }
  },
  "c0_recovery": {
    "deployment": "a18fe524e3d2d3c41497c6055db9ae61dbd884b5",
    "job": "474339",
    "receipt": "8cf9618ff3eb364c9ce070ba65eda66814d91b7adb73e29ff038888eaef56ea6",
    "checkpoint": "90d1237b8ddfbfd51eece3f3f281436eaf1f3bd2d94d6a9920741b1550127805"
  },
  "inventory_sha256": "dac3d41722cc378c830fe67ef85e9c200b625ba5acbc758f98ea946c3dd2b378",
  "decision_sha256": "3acba90f98c6fda1b29e74cdd6a3e578f8a90af584bc704aa42bf0a625f496a6",
  "budget_sha256": "fa1d17f087e754ed61c06cc9eeee470a96e463c8bccdbc559835a599e1d3a6c8"
}
```
