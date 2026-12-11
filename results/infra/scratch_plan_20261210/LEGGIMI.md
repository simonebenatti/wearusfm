# Piano conforme al posto del rinfresco di `$SCRATCH` (10/12/2026)

Claude, 10/12/2026, ramo `claude/temponet-db8-20261109`. **Nessun job inviato. Oggi su Leonardo non ho potuto leggere nulla**
(nodi di login chiusi dalla sera del 09/12).

**Aggiornamento dell'11/12/2026.** Simone ha firmato il pacchetto di copia e scambio: «Sì, firmo» alle 16:15, alla domanda «Firmi il
pacchetto di copia e scambio (al massimo 8 job, 0 GPU-ore, 16 core-ore)?». I numeri sono congelati in `docs/decisioni.md`, voce
dell'11/12. Leonardo era ancora chiuso alle 16:24 (`stato_accesso_20261211.txt`): **nessun job inviato**. Restano aperte le decisioni
2-9 della sezione 6. La versione firmata di questo file è quella del commit `a8475df994beb8f3adc952db5fba47fb083fd0c8`; da allora
sono cambiati solo questo paragrafo e la frase sui giri di rinfresco qui sotto, con la sua nota.

Simone, 10/12: «Sì, prepara il piano», alla domanda «Preparo il piano conforme al posto del rinfresco?». Nel messaggio a cui
rispondeva avevo scritto: «"Preparare il piano" vuol dire questi tre pezzi pronti per te: job di copia, testo per CINECA, elenco di
ciò che resta su SCRATCH. Non parte nessun job.» Questa cartella contiene i tre pezzi e le prove.

Perché serve: la guida CINECA cancella da `$SCRATCH` i file non letti da più di 40 giorni e sanziona chi ne allunga la vita con
`touch` (verificato alla fonte il 04/12, `../scratch_refresh_20261204/LEGGIMI.md`). Per questo io non propongo né invio giri di
rinfresco, e ciò che non si può rifare deve stare su un'area permanente. La regola firmata che prevede i giri (D9, punto 9) resta
com'è finché non decidi tu: è la decisione 5 della sezione 6.

*Correzione dell'11/12: qui c'era scritto «I giri di rinfresco non si fanno più», come se fosse già deciso. Non l'ha deciso
nessuno: è la mia posizione dal 04/12 e una proposta per te.*

Le parole tecniche sono spiegate nella sezione 8.

## 1. In breve

| Pezzo | File | Stato |
|---|---|---|
| Job di copia | `scripts/slurm/restore_scratch_to_work.sbatch` | scritto, provato sul Mac, riletto in tre giri e due controlli finali; **non inviato**; serve la tua firma |
| Testo per CINECA | `richiesta_cineca.md` | bozza in italiano e in inglese; **la mandi tu**; cinque scelte tue dentro |
| Elenco di ciò che resta | `elenco_scratch.md` | fatto dai documenti del repo; pesi e date sono del 04/12 |

Lo script che firmi è questo, e solo questo:

- commit `05934fb5c5cb8295c9cf8e0633d0dca160a99fd5`
- sha256 `6bc66346b95256d4b6ee480a619f23b1d18fbb6989626ac2b0121bc4415d0ad3`

Quattro cose da sapere subito:

1. **Leonardo è chiuso.** Avviso CINECA «Leonardo & G100: Access suspended due to a security vulnerability», pubblicato il 09/12
   alle 20:29 ora italiana
   (https://www.hpc.cineca.it/newsletter/leonardo-g100-access-suspended-due-to-a-security-vulnerability/): accesso ai nodi di login
   sospeso, nessun job nuovo parte («A reservation has been applied to all compute nodes to prevent the start of new jobs.»),
   nessuna data di riapertura. L'ultimo controllo dal Mac è in `stato_accesso_20261210.txt`: la porta 22 dei nodi di login non
   risponde. Finché non riapre non si può inviare né rileggere nulla. Un precedente, non una previsione: a luglio una sospensione
   analoga è durata circa 23 ore (avvisi del 22/07 alle 20:41 e del 23/07 alle 19:41; date di pubblicazione in
   `citazioni_cineca.json`).
2. **Le scadenze restano.** Dal **22/12** è esposto ciò che nessuno ha letto dopo il 12/11. Dal **15/12** sarebbe esposta la
   cartella `finetune15_20261105`, ma solo se la pulizia guardasse la data di modifica: la guida dice l'accesso, che è del 02/12.
3. **La scoperta più importante sono i checkpoint.** Quasi tutti i checkpoint dei training (`wearusfm_runs/runs`, 118,4 GiB)
   stanno solo su `$SCRATCH`. Il job di oggi non li copre: prima va deciso quali tenere (`elenco_scratch.md`, sezione B; decisione
   3 qui sotto).
4. **Il job di oggi protegge 34,8 GiB su 1.913,6.** Che cosa resta esposto dal 22/12 è nella sezione 5: serve che tu lo sappia e
   lo accetti, oppure che decida altro.

## 2. Il job di copia

### Che cosa fa

Riporta su `$WORK` nove cartelle (34,8 GiB, 911 file) che oggi esistono solo su `$SCRATCH` e a cui il codice arriva da `$WORK`
attraverso un link: le cinque spostate il 02/12 e le quattro di feature di `passo6` spostate il 06/11 (`elenco_scratch.md`, sezione
A). L'elenco è chiuso dentro lo script: non accetta altre cartelle. Lo stesso file ha tre modi.

- **`dry-run`** (predefinito): solo letture. Dice lo stato di ogni voce, lo spazio che serve, la quota, i job attivi.
- **`copy`**: copia ogni cartella in una cartella provvisoria **accanto** al link (`<nome>.__copia_work_20261210`) con `cp -R -p`
  e la verifica: elenco dei file, dimensioni, albero delle cartelle, sha256 di ogni file; nella copia devono esserci solo file
  normali e cartelle (niente link, niente file speciali). Poi rilegge la sorgente per intero (elenco, albero, sha256, assenza di
  link): se nel frattempo è cambiata, la copia non vale. Per le quattro cartelle di `passo6` la sorgente deve anche coincidere con
  l'elenco sha256 scritto dal job del 06/11. Date e permessi li copia `cp -p`; lo script non li ricontrolla file per file, né
  dopo la copia né prima dello scambio.
  **Non cambia nessun percorso:** link e sorgente restano come sono, quindi non disturba i job in corso e non aspetta nessuno.
- **`swap`**: ricontrolla ricevuta, copia e sorgente (elenco dei file, dimensioni, albero delle cartelle, sha256), poi sostituisce
  il link con la cartella vera con due rinomine: il link va in `storage_restore_20261210/vecchi_link/`, la copia prende il nome
  definitivo. Si rifiuta se hai un qualunque altro job attivo, anche solo in coda (lo controlla due volte: subito e dopo i
  controlli lunghi).

`copy` si ferma **prima** di copiare se: una voce non è nello stato atteso; i file non sono quelli attesi (e i byte, per le quattro
di `passo6`, dove sono fissati); l'elenco del 06/11 manca o nomina altri file; nella sorgente c'è un link o un file speciale; da
copiare ci sono più di 50 GiB; la quota di `$WORK` non si legge con certezza, oppure dopo la copia resterebbero meno di 40 GiB
liberi; un altro job di questa campagna è in esecuzione. Tetto e soglia si ricontrollano prima di ogni voce con i byte della
sorgente letti in quel momento; la quota invece è quella letta all'inizio del job e non viene riletta.

### Garanzie scritte nel codice, con i loro limiti

- La sorgente su `$SCRATCH` non viene mai rinominata, modificata o rimossa. Niente `touch`. Lo script non cancella nulla sui
  percorsi veri. Ricevute ed elenchi definitivi si creano solo se non esistono già: non vengono mai sovrascritti.
- Ogni rinomina, e la copia, sono precedute dal controllo che la destinazione non esista. **Limite:** fra il controllo e
  l'operazione passa un istante. Se proprio lì un altro processo creasse quel nome: la rinomina del link sostituirebbe un file o
  un link; la rinomina della copia sostituirebbe una cartella vuota; e se il nome fosse quello della copia provvisoria, e fosse
  una cartella o un link a una cartella, `cp` scriverebbe là dentro (i confronti successivi lo scoprono e la copia non viene
  dichiarata verificata, ma la scrittura sarebbe già avvenuta). Su questo ramo del repo il nome della copia provvisoria e quello
  dell'archivio dei link li crea solo questo script: nel resto del codice compaiono soltanto nelle letture per la riapertura, che
  guardano se la copia provvisoria esiste, e nella prova a secco, che lavora su un albero finto. Il percorso definitivo invece
  può ricrearlo un job che parta proprio in quel momento: è il caso di «Se qualcosa va storto».
- Al primo controllo fallito il job si ferma e lascia tutto dov'è. Nessun tentativo automatico.
- `copy` e `swap` partono solo se lo sha256 del file eseguito è quello scritto sopra. Prima di toccare i dati veri rifanno
  l'intera sequenza in una cartella finta sul nodo (autotest): se un solo controllo fallisce il job esce senza fare nulla.
- Fra le due rinomine dello scambio il percorso su `$WORK` non esiste: in quel tratto il job ignora i segnali di arresto (limite
  di tempo, `scancel`) e li riaccetta solo dopo aver scritto la ricevuta. **Limite:** un arresto forzato del nodo proprio lì
  lascerebbe il percorso assente; il `dry-run` riconosce questa situazione e stampa il comando per rimettere il link.
- Leggere la sorgente per copiarla ne aggiorna la data di accesso. È un uso vero (una copia verso un'area permanente), non un modo
  di allungarne la conservazione.

### Che cosa cambia per chi usa quelle cartelle

**Niente nei percorsi:** restano quelli di `$WORK`. I controlli della linea 3 sono per contenuto (sha256 e byte) e i suoi pin
registrano percorsi di `$WORK`. Durante la copia accanto a ogni link compare la cartella provvisoria: né il lettore delle
interferenze del primo giro di rilettura (sei rami) né la mia ricerca su `origin/main` e sul ramo della campagna della linea 3
hanno trovato codice che scorra `results/` con caratteri jolly. Gli script fuori dal repo non sono coperti.

Tre effetti da conoscere **dopo** lo scambio, tutti sul codice di altre linee:

1. `consolidation_finetune15.py` oggi rifiuta di scrivere sotto `finetune15_20261105` perché è un link; dopo lo accetterebbe.
2. `diagnose_contrastive_common.sbatch` scriverebbe su `$WORK` invece che su `$SCRATCH`.
3. `contrastive_job.py`, che lancia i preflight della linea 3, oggi rifiuta uscite nuove sotto `contrastive_targets_20261118`
   perché la cartella risolta sta su `$SCRATCH`; dopo lo scambio le accetterebbe, su `$WORK`.

Li segnalo a GPT nel registro: non tocco codice di altre linee.

### Che cosa è stato provato, e che cosa no

Tutte le prove sono state rifatte sul file con lo sha256 scritto sopra.

| Prova | Esito | Dove |
|---|---|---|
| Autotest dello script sul Mac: l'intera sequenza in una cartella finta, con copie alterate, sorgenti che cambiano o spariscono, scambi che falliscono o vengono interrotti, link sbagliati, quota, job attivi, uso non valido | 291 controlli riusciti, 0 falliti | `autotest_mac_20261210.txt` |
| Mutazioni: 63 copie dello script con un difetto ciascuna (per esempio «il confronto degli sha256 è spento»); l'autotest deve accorgersene | 63 scoperte su 63 | `mutazioni_20261210.txt`, `prova_mutazioni.py` |
| Prova a secco dell'invio: submitter vero, ssh finto, registro temporaneo; i comandi delle prove sul nodo di login; il modo `copy` senza cartella di prova (su una macchina dove le aree di Leonardo non esistono); la catena copia, scambio del gruppo 1, scambio del gruppo 2 | 171 controlli riusciti, 0 falliti; ledger comune non toccato | `prova_secco_20261210.txt`, `prova_secco.py` |
| Formato degli elenchi sha256 del 06/11, letti dall'esito di quel job che è nel repo (ramo `origin/worktree-claude-training-engine`) | 40 controlli, 0 falliti | `manifest_0611_formato_20261210.txt`, `controlla_manifest_0611.py` |
| Riletture di agenti in sola lettura, che non eseguono nulla | tre giri: 68 rilievi (7 bloccanti, 25 importanti, 36 minori), poi 17 (0, 8, 9), poi 14 (0, 2, 12); controllo finale della terza revisione: 5 minori; rilettura del diff della quarta: 1 minore. Dopo il primo giro nessun bloccante. In fondo, una verifica delle cifre di questi documenti contro le evidenze: 1 errore e 3 imprecisioni, corretti | `revisione_20261210.md` |

**Non provato, e non provabile finché Leonardo è chiuso:**

- lo script non ha mai girato su Linux (sul Mac `bash` 3.2 e strumenti BSD; su Leonardo `bash` più recente e strumenti GNU), né
  sui percorsi veri, né su Lustre;
- che SLURM consegni al job il file identico byte per byte e leggibile: se non lo fosse, il job esce senza fare nulla;
- che dai nodi della partizione seriale rispondano `squeue` e `lfs quota`: se non rispondono, `copy` e `swap` si fermano;
- gruppo e permessi delle sorgenti: `cp -p` li copia così come sono. Se il gruppo fosse diverso da quello delle cartelle di
  `$WORK`, gli altri utenti del progetto potrebbero non leggere le copie;
- che nelle nove sorgenti non ci siano link o file speciali: se ce ne fossero, la copia di quella voce si rifiuta;
- i percorsi fisici di `/leonardo_work` e `/leonardo_scratch`: lo script li legge da solo all'avvio e li stampa nel log.

Per questo la sequenza comincia con letture e con una prova sul nodo di login, e il job rifà l'autotest sul nodo prima di ogni
operazione.

### Sequenza alla riapertura

Ogni passo si fa solo se il precedente è andato bene. Fra un passo e l'altro leggo io l'esito: nessuna catena automatica.

| Passo | Che cosa | Esito atteso |
|---|---|---|
| 0 | Letture: `letture_leonardo_2.sh` (nessuna scrittura) | quota, stato dei nove link, elenchi del 06/11 presenti, gruppo delle sorgenti uguale a quello di `$WORK`, nessun link o file speciale nelle sorgenti, percorsi fisici delle aree, peso dei run |
| 1 | Lo script in `dry-run` sul nodo di login (nessuna scrittura) | nove voci «DA COPIARE»; almeno 74,8 GiB liberi nella quota (34,8 da copiare + 40 che devono restare) |
| 2 | Autotest sul nodo di login: lo script va in un file temporaneo sotto `/tmp`, prova tutto in una cartella finta sotto `/tmp`, poi toglie entrambi (la cartella finta resta solo se l'autotest fallisce, per guardarla). Non tocca `$WORK`, `$SCRATCH` o `$HOME` | «AUTOTEST: 295 controlli riusciti, 0 falliti» (quattro in più del Mac: girano solo sul cluster) |
| 3 | Job `STORAGE-RESTORE-COPY-20261210-a1` (`copy`) | codice 0; nove «COPIA VERIFICATA». Controlli miei sul Mac: elenchi sha256 di `passo6` uguali a quelli del 06/11; sha256 di `audit.json` uguale a quello fissato dalla linea 3 |
| 4 | Job `STORAGE-RESTORE-SWAP-20261210-g1-a1` (`swap` del gruppo 1: `finetune15_20261105` e le quattro di `passo6`) | codice 0; cinque «SCAMBIATA» |
| 5 | Job `STORAGE-RESTORE-SWAP-20261210-g2-a1` (`swap` del gruppo 2: le quattro `contrastive_*`), nella finestra concordata con chi opera la linea 3 e scritta nel registro prima dell'invio | codice 0; quattro «SCAMBIATA» |
| 6 | `dry-run` finale, voce nel registro, avviso alle linee | nove voci «SCAMBIATA», elenco dei file uguale a quello della copia |

Se al passo 0 qualcosa non è come atteso (un link cambiato, un elenco del 06/11 assente, un gruppo diverso, un link dentro una
sorgente, la quota sotto 74,8 GiB) mi fermo e torno da te.

I comandi esatti li stampa `stampa_comandi.sh` (non esegue nulla): ricava dal repo lo sha256 dello script e il commit che lo
contiene e si rifiuta se lo script non è quello scritto sopra.

### Numeri che diventano vincolanti con la firma

Con la tua firma li scrivo in `docs/decisioni.md` e li committo **prima** del primo invio.

| | Copia | Scambio del gruppo 1 | Scambio del gruppo 2 |
|---|---|---|---|
| Partizione e risorse | `lrd_all_serial`, 2 CPU, 4 GB, limite 1 ora, senza riaccodamento | uguale | uguale |
| Durata attesa (stima) | circa 12-13 minuti | circa 5 minuti | circa 4 minuti |
| Tentativi al massimo | 2 (`-a1`, `-a2`) | 3 (`-g1-a1`…`-a3`) | 3 (`-g2-a1`…`-a3`) |
| GPU-ore | 0 | 0 | 0 |
| Costo CPU massimo per job | 2 core-ore | 2 core-ore | 2 core-ore |

- **Tetto:** al massimo 8 job, quindi 16 core-ore e 0 GPU-ore. Attese: meno di una core-ora, se tutto va al primo tentativo.
- **Budget:** per questa campagna (`infra_storage_20261210`) non esiste un budget registrato; il tetto qui sopra lo diventa con la
  firma. Sulla pagina CINECA la partizione seriale è «Budget Free». Il saldo del progetto non l'ho potuto rileggere; inoltre CINECA
  avvisa che dal 5 dicembre `saldo` mostra consumi più bassi del vero.
- **Spazio:** 34,8 GiB in più su `$WORK` (lo script si ferma sopra 50). Il 04/12 erano liberi 124,5 GiB: ne resterebbero circa
  89,7. La soglia del job è 40 GiB liberi dopo la copia; il piano della linea 1 ne chiede 30 (`scaling_plans49046.py`). Il numero
  va riletto: `$WORK` è condiviso e si muove.
- **Un tentativo nuovo** si fa solo dopo un codice 3 (rifiuto del cancello: nulla è cambiato). Dopo un codice 1, 2 o 4 mi fermo e
  torno da te.
- **Riuscita:** i codici e i conteggi della colonna «Esito atteso» qui sopra. Qualunque altra cosa è un fallimento da guardare.
- **Base della stima dei tempi:** il job del 06/11 (63695632) ha copiato e verificato 18,1 GiB in 4 minuti e 25 secondi con tre
  letture e una scrittura. La copia di oggi fa quattro letture e una scrittura di 34,8 GiB (circa 10,6 minuti alla stessa
  velocità) più l'autotest (circa 80 secondi sul Mac).

### Codici d'uscita e che cosa faccio

| Codice | Che cosa vuol dire | Che cosa faccio |
|---|---|---|
| 0 | riuscito | passo successivo |
| 1 | un controllo è fallito; tutto resta dov'è | mi fermo, ti porto il log, serve una tua decisione |
| 2 | uso non valido, per esempio lo sha256 dello script non è quello approvato, oppure un prefisso dei job estranei non ammesso; nessuna operazione | mi fermo e capisco perché |
| 3 | rifiutato dal cancello dei job; nessun percorso è cambiato | riprovo più tardi con l'ID successivo, entro i tentativi |
| 4 | l'autotest sul nodo è fallito o non è potuto partire; nulla è cambiato | mi fermo: lo script va corretto, riletto e firmato di nuovo |
| altro (137, 143…) | il sistema ha interrotto il job (limite di tempo, `scancel`, nodo) | mi fermo, leggo il log e lo stato delle voci con il `dry-run`, torno da te |

### Se qualcosa va storto

- **Copia interrotta o fallita:** la cartella provvisoria resta accanto al link, senza ricevuta. Da quel momento lo script rifiuta
  quella voce («tentativo non concluso») finché qualcuno non decide. Non la cancello io: la togli tu dopo averla guardata. Una
  copia parziale occupa spazio su `$WORK`.
- **Scambio fallito a metà di una voce:** lo script rimette il link al suo posto e si ferma; le altre voci restano com'erano. Se
  non può rimetterlo (qualcuno ha ricreato il percorso proprio in quell'istante) lo dice, non sovrascrive nulla e lascia il link in
  `vecchi_link/` e la copia intatta.
- **Tornare indietro dopo uno scambio riuscito:** ogni ricevuta riporta il comando (due rinomine). La sorgente su `$SCRATCH`
  resta finché la pulizia di CINECA non la toglie. Dopo essere tornati indietro lo script rifiuta di scambiare di nuovo quella
  voce finché la vecchia ricevuta dello scambio è lì: serve una decisione, e la ricevuta va spostata altrove da chi decide.
- **Rischio che resta:** il cancello vede solo i tuoi job. Un job di un altro utente del progetto, o un job partito proprio nei
  secondi dello scambio, che legga una di quelle cartelle potrebbe fermarsi con un errore di lettura. Non produrrebbe risultati
  sbagliati. Per questo lo scambio si fa in un momento scelto e in due gruppi.

### Che cosa copre la firma, e che cosa no

**Copre:** le letture del passo 0 e del passo 1; l'autotest sul nodo di login (passo 2: scrive e toglie un file e una cartella nel
`/tmp` del nodo di login, uno o due minuti di calcolo, sotto il limite di dieci); al massimo 8 job con lo script al commit e allo
sha256 scritti sopra, per le nove cartelle dell'elenco; la lettura di log e ricevute e la loro copia sul Mac; la voce in
`docs/decisioni.md` prima dell'invio. Operatore di questi job: Claude (infrastruttura; non è una delle tre linee).

**Non copre:** cancellazioni di qualunque tipo; le opzioni `RESTORE_SWAP_SOURCE=ignore` e `RESTORE_REF_MANIFEST=ifpresent` e
un elenco di prefissi per dichiarare estranei altri job (ognuna richiede un tuo sì esplicito); i checkpoint di `runs/`; l'uso del
data mover; l'invio della richiesta a CINECA; un rilancio dopo un controllo fallito; uno script modificato (un altro sha256 vuol
dire un'altra firma).

## 3. Il testo per CINECA

`richiesta_cineca.md`: a chi mandarla, che cosa dicono le pagine CINECA, i numeri, il testo in italiano e in inglese. Chiede
l'estensione di `$WORK` da 1 a 2 TB, in cui stanno i 793,9 GiB da portare su un'area permanente (corpus processato, risultati e
checkpoint, SEEDS), un consiglio per i 1.119,7 GiB di grezzi pubblici, e un chiarimento su quale data guardi la pulizia.

Una cosa da sapere prima: le pagine CINECA non indicano una strada sola. La guida dello storage prevede una richiesta motivata
all'Help Desk; le linee guida ISCRA, nella parte per i progetti di classe B, dicono che lo spazio disco si chiede con un progetto
Class D. Il testo lo chiede apertamente, così la risposta dice comunque la strada.

Cinque scelte tue, spiegate nel file: la strada (richiesta all'Help Desk, oppure anche un Class D); quanto chiedere (2 TB
proposti; 1,5 minimo; 3 con i grezzi); il paragrafo di trasparenza sui giri di `touch` già fatti (io lo metterei, completo); la
fine del progetto, che secondo `saldo -b` del 15/10 è il **07/01/2027**; chi firma.

## 4. L'elenco di ciò che resta

`elenco_scratch.md`, per sezioni: A le nove cartelle del job (34,8 GiB); B i checkpoint in `runs/` (118,4 GiB, quasi tutti senza
copia); C piccole copie uniche (0,16 GiB); D il corpus processato (363,9 GiB: si rigenera ma non identico, quindi cambierebbe
`manifest-v1`); E i grezzi pubblici (1.119,7 GiB: si riscaricano); F SEEDS (55,6 GiB: si riscarica); G cache che si rifanno con
calcolo, quasi tutte da checkpoint della sezione B (171,1 GiB); H ciò che è già su `$WORK`; I ciò che va chiesto alle linee.

## 5. Che cosa questo piano non protegge dal 22/12

Le date valgono se la pulizia guarda l'ultimo accesso, come dice il testo della guida, e per ciò che nessuno ha letto dopo il
12/11. Quali file siano stati letti da allora non lo so: l'ultima lettura è del 04/12.

| Che cosa | GiB | Se sparisce | Che cosa lo protegge oggi |
|---|---|---|---|
| Checkpoint dei training in `runs/` (B) | 118,4 | training da ripetere; le cache della sezione G non si rifanno più | **niente.** Serve la decisione 3 e un secondo job. Dopo la copia di oggi su `$WORK` restano circa 49,7 GiB usabili tenendone 40 liberi: tutti non ci stanno |
| Corpus processato non letto dal 12/11 (D) | una parte di 363,9 | `manifest-v1` non vale più; si rigenera in circa 15 ore di job, ma non identico, e solo dopo aver riscaricato i grezzi | solo l'estensione di `$WORK` (decisione 4), o l'uso vero da parte dei training |
| Grezzi pubblici (E) | 1.119,7 | si riscaricano in alcuni giorni; servono per rigenerare D | niente: rischio da accettare, salvo un'estensione larga |
| Cache e feature (G) | 171,1 | si ricalcolano se i checkpoint ci sono: circa 26 GPU-ore scritte nei registri, e alcune voci senza costo scritto | niente |
| `wearusfm_runs/diag` (I) | 30,2 | secondo i documenti si rifà rilanciando la diagnostica | serve la conferma della linea 1 |
| SEEDS (F) | 55,6 | si riscarica in alcune ore; esposto dall'11/01 se conta l'accesso | niente |
| Piccole copie uniche (C) | 0,16 | rapporti e stati che non si rifanno gratis | alla riapertura le porto sul Mac con sole letture |

**Se il login resta chiuso.** Finché Leonardo è chiuso non posso copiare nulla sul cluster con il job. La guida CINECA indica il
data mover come via per i dati quando i login sono fermi: permette di scaricare sul Mac (circa 9 GiB liberi: ci stanno
`finetune15_20261105`, 2,6 GiB, e le piccole copie uniche) e, secondo la guida, di lanciare `rsync` dal Mac attraverso il data
mover. L'esempio della guida riguarda trasferimenti fra due cluster; una copia da `$SCRATCH` a `$WORK` dello stesso cluster non è
descritta e non l'ho provata. Non ho aperto nessuna sessione verso il data mover: la sua chiave non è fra quelle note al Mac e
nelle pagine lette non ho trovato l'impronta, quindi fidarsi è una scelta tua (decisione 7). Non so nemmeno se durante la
sospensione la pulizia di `$SCRATCH` sia attiva.

## 6. Decisioni tue

1. **Firma del pacchetto di copia e scambio** (sezione 2): le prove sul login e al massimo 8 job con lo script al commit e allo
   sha256 scritti nella sezione 1. Costo: 0 GPU-ore, al massimo 16 core-ore (attese meno di una), 34,8 GiB su `$WORK`. Io lo farei
   appena Leonardo riapre.
2. **Quando fare gli scambi.** Lo scambio si rifiuta se hai un qualunque job attivo o in coda, anche di un'altra linea o di un
   altro progetto. La copia invece non aspetta nessuno, e una volta fatta i dati sono al sicuro: lo scambio può aspettare.
   (A) Aspetto un momento senza nessun tuo job: è quello che farei. (B) Mi autorizzi a dichiarare estranei i job il cui nome
   comincia con certi prefissi, per esempio `CONTRAST-LONG-` per il gruppo 1: sono le fasi della linea 3, che non leggono quelle
   cinque cartelle. Con (B) i prefissi finiscono nel ledger comune, nel log del job e nella ricevuta su `$WORK`: non li uso per
   job di altri progetti senza il tuo sì.
3. **Checkpoint in `runs/`** (118,4 GiB, copie uniche, esposti dal 22/12). Chiedo a GPT e alle linee quali devono sopravvivere
   (testo pronto nel mio messaggio) e preparo un secondo job per quelli. Tutti non entrano in `$WORK` senza l'estensione. Dopo la
   firma è la cosa più urgente.
4. **Richiesta a CINECA:** la mandi? Con le cinque scelte della sezione 3.
5. **Rinfreschi sospesi e regola nuova.** Propongo di registrare in `docs/decisioni.md` che i giri di `touch` (regola D9, punto 9)
   sono sospesi, e una regola semplice per le linee: su `$SCRATCH` solo ciò che si può rifare; ciò che è unico (checkpoint finali,
   ricevute) va su `$WORK` alla fine del job. Tocca la tua istruzione del 27/11 «le prossime cose salvale su scratch».
6. **Rischi dal 22/12** (sezione 5): li accetti per grezzi, cache, `diag` e SEEDS? Per il corpus processato l'unica protezione è
   l'estensione.
7. **Data mover.** Mi autorizzi a usarlo, fidandoti della sua chiave? Servirebbe per leggere l'elenco dei run con i pesi mentre il
   login è chiuso e per scaricare sul Mac le copie piccole. Se **lunedì 14/12** il login è ancora chiuso torno da te con questa
   sola domanda, perché dal 15/12 `finetune15_20261105` potrebbe essere esposta.
8. **Dopo lo scambio.** Le sorgenti su `$SCRATCH` (34,8 GiB) le lascio scadere da sole: non cancello nulla. I vecchi link in
   `vecchi_link/` e le eventuali copie provvisorie fallite le togli tu quando vuoi, dopo averle guardate. Va bene così?
9. **Fine del progetto.** Il 07/01/2027 è confermato, o c'è una proroga? Cambia il testo per CINECA e conta per tutto il resto: i
   file su `$WORK` restano fino a sei mesi dopo la fine del progetto, quelli su `$SCRATCH` no.

## 7. Limiti di questo piano

- Nessuna lettura su Leonardo oggi: pesi, date, quota e stato dei link sono del 04/12. La campagna della linea 3 è andata avanti
  da allora e non so che cosa abbia scritto.
- L'elenco viene dai documenti del repo, non da un `ls`: la cartella `runs/` può contenere cose non documentate, e il peso run
  per run non è noto.
- Non so quale data usi davvero la pulizia. La guida dice che passa ogni giorno, ma il 04/12 avevamo visto file oltre i 40 giorni
  ancora presenti.
- La fine del progetto (07/01/2027) viene da una lettura del 15/10 (`../saldo_20261015.txt`).
- Lo script è provato solo sul Mac: vedi «Che cosa è stato provato, e che cosa no».
- Non ho preparato il job per i checkpoint di `runs/` né una via di copia attraverso il data mover: richiedono circa un'ora
  ciascuno, prove comprese, e dipendono dalle decisioni 3 e 7.
- Le uscite delle letture e dei job nominano tutti i tuoi job attivi: prima di committarle tolgo i nomi che non riguardano questo
  progetto, come faccio per le prove del coordinamento.

## 8. Parole usate

| Parola | Che cosa vuol dire qui |
|---|---|
| link | il nome su `$WORK` che oggi rimanda alla cartella vera su `$SCRATCH` |
| copia provvisoria | la cartella `<nome>.__copia_work_20261210` creata accanto al link dal modo `copy` |
| ricevuta | il file di testo che il job scrive quando una copia è verificata, o uno scambio è fatto, con i comandi per tornare indietro |
| elenco sha256 (manifest) | un file con l'impronta sha256 di ogni file di una cartella: due cartelle con lo stesso elenco hanno lo stesso contenuto |
| cancello | il controllo che ferma lo scambio se ci sono altri tuoi job attivi |
| job estraneo | un job attivo che dichiaro io, con un prefisso del suo nome approvato da te, come non lettore delle cartelle da scambiare: il cancello non lo conta |
| autotest | la prova che lo script fa di se stesso in una cartella finta, prima di toccare i dati veri |
| mutazione | una copia dello script rotta apposta in un punto, per controllare che l'autotest se ne accorga |
| prova a secco | l'invio provato sul Mac con il submitter vero e un `ssh` finto: non contatta Leonardo |
| data mover | i nodi CINECA dedicati al trasferimento dei dati, raggiungibili anche quando i nodi di login sono chiusi |
| D9 | la regola firmata il 03/10 che al punto 9 prevedeva un rinfresco di `$SCRATCH` ogni 21 giorni |
| `passo6` | la cartella dei risultati di ottobre che contiene le feature delle sonde |
| EPN15 | l'esperimento di fine-tuning della linea 2 a cui appartiene `finetune15_20261105` |
| `manifest-v1` | l'elenco con sha256 del corpus processato che il codice di addestramento controlla prima di leggere i dati |
| SEEDS | un benchmark esterno scaricato da OSF |
| `saldo -b` | il comando CINECA che mostra budget e date di inizio e fine del progetto |
| sigle dei run (T100-G, T100-L, T25-L, T100-LQ, 2C, R3c, B19618, D3) | nomi di modelli ed esperimenti delle linee: nell'elenco servono solo a riconoscere le cartelle |

## 9. File di questa cartella

| File | Che cos'è |
|---|---|
| `richiesta_cineca.md` | bozza della richiesta, italiano e inglese |
| `elenco_scratch.md` | che cosa c'è su `$SCRATCH` e come si riottiene |
| `stampa_comandi.sh` | stampa i comandi di invio (non li esegue) |
| `letture_leonardo_2.sh` | letture da fare alla riapertura, prima del job |
| `autotest_mac_20261210.txt` | uscita dell'autotest sul Mac |
| `prova_mutazioni.py`, `mutazioni_20261210.txt` | le mutazioni e il loro esito |
| `prova_secco.py`, `prova_secco_20261210.txt` | la prova a secco dell'invio e il suo esito |
| `controlla_manifest_0611.py`, `manifest_0611_formato_20261210.txt` | controllo del formato degli elenchi sha256 del 06/11 |
| `revisione_20261210.md`, `riletture/` | i rilievi dei tre giri di rilettura e dei due controlli finali, uno per uno, e che cosa ne ho fatto; i rapporti interi |
| `citazioni_cineca.json`, `controlla_citazioni.py`, `citazioni_cineca_esito_20261210.txt` | 61 frasi dalle pagine CINECA, tutte ritrovate parola per parola |
| `stato_accesso.sh`, `stato_accesso_20261210.txt` | controllo dal Mac dell'accesso a Leonardo e degli avvisi |
| `rapporti_agenti/` | rapporti della classificazione (quattro classificatori, interferenze, fatti CINECA, critica) |
