# Riletture del piano del 10/12/2026 e che cosa ne ho fatto

Claude, 10/12/2026. Tre giri di rilettura, due controlli finali e una verifica delle cifre dei documenti, tutti con agenti in
**sola lettura**: leggono i file, non eseguono comandi, non contattano Leonardo e non scrivono nel ledger. I rapporti interi sono in `riletture/`. Qui c'è ogni rilievo,
con la gravità data dal lettore e quello che ne ho fatto. Dove scrivo «corretto» la correzione è nel file indicato, alla versione
di questa cartella.

| Passaggio | Che cosa hanno letto | Lettori | Rilievi | Bloccanti | Importanti | Minori |
|---|---|---|---|---|---|---|
| Giro 1 | script (prima versione), comandi, piano, elenco, testo per CINECA | 8 | 68 | 7 | 25 | 36 |
| Giro 2 | script dopo le correzioni del giro 1 (commit `d39c4084`), comandi, prova a secco | 2 | 17 | 0 | 8 | 9 |
| Giro 3 | il diff dello script dopo le correzioni del giro 2, comandi, prova a secco | 2 | 14 | 0 | 2 | 12 |
| Controllo finale | il diff della terza revisione, comandi, prova a secco, mutazioni, letture | 2 | 5 | 0 | 0 | 5 |
| Rilettura della quarta revisione | il diff fra la terza e la quarta revisione, le mutazioni | 2 | 1 | 0 | 0 | 1 |

I sette rilievi bloccanti del primo giro erano tutti sui documenti e sulle prove, non sul codice: prove citate ma assenti, firma
su uno sha256 non ancora fissato, preventivo che non corrispondeva ai comandi, paragrafo di trasparenza incompleto, una frase delle
linee guida ISCRA usata fuori dal suo ambito.

Dopo il terzo giro lo script è cambiato ancora due volte, e nessuna delle due revisioni ha avuto un giro intero. La terza revisione
(sha256 `f199c64d…`, mai committata) ha chiuso i rilievi del terzo giro e l'ha letta un controllo finale. La quarta, quella
committata e firmabile, corregge i cinque rilievi minori di quel controllo ed è stata riletta nel solo diff. I due passaggi sono
descritti in fondo. Dove una riga dei giri 1 e 2 parla dell'«espressione» dei job estranei, vale la nota del giro 3:
l'espressione regolare è stata sostituita da prefissi letterali.

## Giro 1: otto lettori, 68 rilievi

### `cifre-piano` (12 rilievi: 1 bloccante, 3 importanti, 8 minori)

| N. | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| R1 | bloccante | tre prove citate nel piano non erano nella cartella | ora ci sono (`mutazioni_…`, `prova_secco_…`, questo file), rifatte sul file firmabile |
| R2 | importante | il conteggio dell'autotest nel piano non era quello del file di prova, che non diceva su quale versione era fatto | l'autotest stampa lo sha256 del file provato; il piano riporta i conteggi dei file |
| R3 | importante | `stampa_comandi.sh` aveva uno sha256 segnaposto e lo script non era in nessun commit | script committato; `ATTESO_PIANO` è lo sha256 del file; lo stampatore si rifiuta se non coincide |
| R4 | importante | il testo per CINECA diceva che rigenerare il corpus «costa giorni di calcolo» | corretto: circa 15 ore di job, dopo aver riscaricato i grezzi (alcuni giorni) |
| R5 | minore | 793,8 GiB: ricalcolato dai MiB vale 793,9 | corretto ovunque |
| R6 | minore | il totale della tabella non era la somma delle righe | tabella rifatta sui MiB: 793,9 + 1.119,7 = 1.913,6 |
| R7 | minore | ora dell'avviso, porta 22 e date di luglio senza fonte | `stato_accesso_20261210.txt`; date di pubblicazione in `citazioni_cineca.json` |
| R8 | minore | due frasi di CINECA citate come una | controllate come una voce sola: sulla pagina sono di seguito |
| R9 | minore | due delle quattro informazioni chieste dall'Help Desk non erano fra le citazioni controllate | aggiunte e ritrovate |
| R10 | minore | «il resto» di `wearusfm_runs` era 65,5 invece di 65,6 | corretto in `elenco_scratch.md` |
| R11 | minore | rimando a `letture_leonardo_1.sh`, che non esiste | corretto: `letture_leonardo_2.sh`, sezioni 1 e 4 |
| R12 | minore | gli elenchi sha256 di `passo6` del 06/11 «sono nel repo», ma non su questo ramo | il piano nomina il ramo: `origin/worktree-claude-training-engine` |

### `completezza` (12 rilievi: 4 bloccanti, 6 importanti, 2 minori)

| N. | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| R1 | bloccante | prove citate e assenti; `letture_leonardo_1.sh` inesistente | come `cifre-piano` R1 e R11 |
| R2 | bloccante | la firma copriva «lo script al commit indicato», ma lo sha256 non era fissato e lo script non era committato | commit e sha256 sono scritti nella sezione 1 del piano; le prove sono rifatte su quel file |
| R3 | bloccante | perimetro della firma e preventivo non corrispondevano ai comandi stampati | piano riscritto sui comandi veri: due gruppi di scambio, al massimo 8 job, 16 core-ore |
| R4 | bloccante | il paragrafo di trasparenza per CINECA ometteva i 37 file aggiornati a mano il 01/10 e altri giri | storia completa dai registri (fine settembre, 01/10 a mano e con un job, 04/10, 15/10, 12/11), con le righe di `docs/decisioni.md` |
| R5 | importante | dalla pagina ISCRA era citata solo la frase favorevole alla richiesta per e-mail | la bozza dice le tre cose che le pagine dicono, compresa la strada del Class D; è la scelta 1 |
| R6 | importante | i 793,8 GiB «che devono durare» erano definiti in modi diversi nei tre documenti | tabella che scompone i 793,9 GiB; il minimo indispensabile è 517,3 |
| R7 | importante | mancavano decisioni date per scontate: chi cancella copie fallite e vecchi link, che cosa si fa delle sorgenti | decisioni 5, 8 e 9 del piano |
| R8 | importante | dal 22/12 il piano non proteggeva, e non indicava come rischio, grezzi, corpus non letto, cache, `diag`, checkpoint | sezione 5 del piano e decisioni 3 e 6 |
| R9 | importante | i nomi dei job di altri progetti sarebbero finiti in log e ricevute portati sul Mac | piano, sezione 7: si tolgono prima del commit; decisione 2: ciò che dichiara estraneo un job finisce nel ledger, quindi non lo uso per altri progetti senza un sì |
| R10 | importante | il preventivo non diceva il budget; le soglie non erano congelate in `docs/decisioni.md` | «Numeri che diventano vincolanti con la firma»: nessun budget registrato, tetto proposto, voce in `docs/decisioni.md` prima del primo invio |
| R11 | minore | non era detto chi opera questi job; lo scambio del gruppo 2 tocca gli ingressi della campagna della linea 3 | operatore dichiarato; finestra concordata e scritta nel registro prima dell'invio (passo 5) |
| R12 | minore | sigle non spiegate | sezione 8 del piano |

### `cifre-elenco` (11 rilievi: 3 importanti, 8 minori)

| N. | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| R1 | importante | rimando a uno script di lettura che non esiste | corretto |
| R2 | importante | dava per sicuro che la lettura dei job tenga vivi i file | ora è condizionale: vale se la pulizia guarda l'accesso; quale data usi non lo sappiamo |
| R3 | importante | `download_small_public.sbatch` scarica in `$WORK` anche il tar di emg2qwerty (287 GiB): rilanciato così riempirebbe la quota | avvertenza esplicita nella sezione E, anche per `download_physionet.sbatch` |
| R4 | minore | somma di controllo di `wearusfm_runs` sbagliata di 0,1 | corretta; nota sugli arrotondamenti |
| R5 | minore | «rileggono `audit.json` a ogni fase» diceva più della fonte | ora: i job dei training controllano `audit.json` per sha256, con il file e la riga |
| R6 | minore | per `diag` presentava come incoerenza un dato compatibile | corretto: compatibile con i documenti, contenuto non verificato |
| R7 | minore | «indici sha256» faceva pensare a un indice file per file | corretto: un digest per cartella, dice se la copia è identica e non quale file differisce |
| R8 | minore | una riga della sezione G dava origine e costo oltre la fonte | riga divisa; dove il costo non è scritto lo dice |
| R9 | minore | `results/scaling_300m_20261104` contiene anche log e ricevute che non si rifanno | aggiunto, con il ramo dove stanno le evidenze |
| R10 | minore | «unica copia» valeva per tutta la sezione E, ma due voci hanno una copia su `$WORK` | ora: dieci voci su dodici, con le due eccezioni |
| R11 | minore | mancavano `q_sample` e `step1_smoke_0710` | aggiunti |

### `interferenze` (3 rilievi minori)

| N. | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| R1 | minore | il rapporto della classificazione citava una riga che nella campagna lunga non gira (`contrastive_run.py:201`) | l'elenco cita il controllo vero (`contrastive_long_evidence.py`, riga 213). Il rapporto in `rapporti_agenti/` resta com'è: è un'evidenza, la correzione è questa nota |
| R2 | minore | dopo lo scambio cambia anche il comportamento di `contrastive_job.py` | aggiunto al piano: «Tre effetti» |
| R3 | minore | il cancello dello scambio guardava solo i job in esecuzione | ora ferma lo scambio ogni job attivo, anche in coda, e lo controlla due volte; provato dall'autotest e dalla mutazione M30 |

### `script-avversario` (8 rilievi: 5 importanti, 3 minori)

| N. | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| R1 | importante | fra le due rinomine il percorso non esiste e un segnale poteva fermare il job lì | i segnali sono ignorati in quel tratto; lo stato «scambio interrotto» è riconosciuto e dice come tornare a prima (autotest 7, mutazioni M27 e M35) |
| R2 | importante | se qualcuno ricrea il percorso fra le due rinomine, la copia poteva finirci dentro | `mv -T` dove esiste, controllo che il percorso non sia ricomparso, controllo dello stato finale (autotest 7, M36) |
| R3 | importante | una cartella vera su `$WORK` era presa per «già fatta» senza verifiche | ora vale solo con la ricevuta dello scambio; senza, la voce è rifiutata (autotest 8, M25) |
| R4 | importante | nessun blocco fra due job di copia partiti insieme | la copia si rifiuta se un altro job della campagna è in esecuzione; cartella di lavoro per job; ricevute mai sovrascritte (autotest 11, M32, M33) |
| R5 | importante | con la sorgente cancellata il controllo del link non funzionava per link relativi | vale il testo del link registrato alla copia (autotest 6, M24, M38) |
| R6 | minore | uno scambio riuscito senza ricevuta sarebbe stato preso per «niente da fare» | stato riconosciuto e rifiutato con un messaggio che dice che cosa è successo |
| R7 | minore | una variabile di prova ereditata con `--export=ALL` poteva mettere il job vero in modo prova | la cartella di prova non è ammessa dentro un job SLURM (M37) e non può portare alle aree vere (M49) |
| R8 | minore | conteggio dell'autotest diverso fra piano e file | come `cifre-piano` R2 |

### `script-linux` (5 rilievi: 2 importanti, 3 minori)

| N. | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| R-1 | importante | l'autotest nel job usa la `TMPDIR` che trova, la prova sul login no | l'autotest usa `TMPDIR` solo se esiste e non sta nelle aree vere, altrimenti `/tmp`; il job stampa il valore; `letture_leonardo_2.sh` lo legge sul login. Resta un limite dichiarato: nel job la cartella può stare su un altro disco rispetto alla prova sul login |
| R-2 | importante | se l'elenco sha256 del 06/11 mancava, la copia di `passo6` proseguiva senza confronto | ora è obbligatorio: se manca la voce è rifiutata già dal `dry-run` (autotest 10, M23) |
| R-3 | minore | controllo del link con sorgente assente | come `script-avversario` R5 |
| R-4 | minore | conteggio dell'autotest | come `cifre-piano` R2 |
| R-5 | minore | il piano diceva che l'autotest sul login «cancella entrambi» i file temporanei | corretto: la cartella finta resta se l'autotest fallisce, per guardarla |

### `sequenza-invio` (8 rilievi: 1 bloccante, 3 importanti, 4 minori)

| N. | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| R1 | bloccante | preventivo e perimetro della firma non corrispondevano ai comandi stampati | come `completezza` R3 |
| R2 | importante | la prova a secco citata riguardava comandi di una versione precedente | rifatta sul file firmabile, con gli otto comandi veri |
| R3 | importante | il cancello ferma lo scambio per qualunque job, e i comandi non dichiaravano estranei | è una scelta, ora spiegata (decisione 2): senza un sì non dichiaro estraneo nessun job; i prefissi dei nomi, se approvati, si passano allo stampatore |
| R4 | importante | nome e formato degli elenchi del 06/11 non verificati | verificati dall'esito di quel job (`manifest_0611_formato_20261210.txt`: 40 controlli); il `dry-run` confronta l'elenco dei file; `letture_leonardo_2.sh` li rilegge |
| R5 | minore | pulizia dei file temporanei dell'autotest sul login | come `script-linux` R-5 |
| R6 | minore | conteggi dell'autotest e delle mutazioni di una versione precedente | prove rifatte |
| R7 | minore | l'espressione passava per `awk -v`, che interpreta le barre rovesciate, e per `sbatch --export`, dove la virgola separa le variabili | i job estranei si leggono dall'ambiente; lo stampatore ammette solo certi caratteri (niente virgole né barre rovesciate); le voci si separano con i due punti. Dal giro 3 non è più un'espressione regolare ma un elenco di prefissi letterali |
| R8 | minore | i comandi usavano `python` invece di `python3` | corretto |

### `testo-cineca` (9 rilievi: 1 bloccante, 3 importanti, 5 minori)

| N. | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| R1 | bloccante | la frase ISCRA sulla richiesta «dopo l'avvio» sta in una sezione che vale solo per i progetti C | non la uso più come regola per noi; la bozza lo dice e cita la sezione per i progetti B |
| R2 | importante | «`$DRES` non si chiede per e-mail» era contraddetto dalla guida | corretto con le due frasi delle pagine |
| R3 | importante | TB e TiB mescolati nella stessa frase | il testo usa GiB per le misure e «da 1 TB a 2 TB (2.048 GiB)» per la richiesta |
| R4 | importante | «fino alla fine del progetto» quando il progetto finisce il 07/01/2027 | due varianti alternative nel testo; è la scelta 4 |
| R5 | minore | se non scrive il PI, l'Help Desk può chiederne il consenso | frase con il PI in copia; è la scelta 5 |
| R6 | minore | «da 40 giorni» invece di «da più di 40 giorni»; le due formulazioni della guida | corretto; la differenza fra accesso ed età del file è la domanda 3 del testo |
| R7 | minore | italiano e inglese dicevano cose leggermente diverse sulla fine dei rinfreschi | allineati |
| R8 | minore | inglese innaturale in alcuni punti | riscritto |
| R9 | minore | `$CINECA_SCRATCH` invece di `$SCRATCH` | corretto |

## Giro 2: due lettori, 17 rilievi, nessuno bloccante

### `linux-e-logica` (7 rilievi: 3 importanti, 4 minori)

| N. | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| R1 | importante | file e byte attesi controllati solo all'inizio del job, non prima di copiare ogni voce | ricontrollati subito prima di ogni copia (autotest 12, M39) |
| R2 | importante | i valori della quota fra parentesi quadre, che `lfs` stampa quando un server non risponde, venivano letti come zero | si accettano solo numeri: altrimenti la copia si ferma (autotest 12, M41). Il formato vero è stato confrontato con l'uscita del 06/11 |
| R3 | importante | una `TMPDIR` sotto le aree vere avrebbe fatto fallire l'autotest nel job | come `script-linux` R-1 del giro 1 |
| R4 | minore | il commento su `mv -T` non era esatto | corretto: sostituisce una cartella vuota, per questo c'è il controllo prima di ogni rinomina |
| R5 | minore | `squeue` senza `-a` non mostra le partizioni nascoste | aggiunto `-a` |
| R6 | minore | i segnali tornavano attivi prima della ricevuta dello scambio | restano ignorati fino alla ricevuta |
| R7 | minore | i byte di cinque voci non sono fissati: se fossero molti di più, un'ora non basterebbe | la copia si ferma sopra 50 GiB e il `dry-run` avvisa (autotest 12, M42) |

### `avversario-garanzie` (10 rilievi: 5 importanti, 5 minori)

| N. | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| R1 | importante | un file della sorgente riscritto con la stessa dimensione durante la copia sfuggiva | dopo la copia la sorgente viene riletta per intero e confrontata con il primo sha256 (autotest 3, M40) |
| R2 | importante | dopo la seconda rinomina i messaggi di errore non dicevano che lo scambio era avvenuto | ogni messaggio lo dice e dà il comando per tornare a prima (autotest 7, M47) |
| R3 | importante | un'espressione dei job estranei che accetta tutto avrebbe spento il cancello | nel giro 2: doveva cominciare con `^` e non accettare la stringa vuota. Il giro 3 ha mostrato che non bastava (`avversario-garanzie-nuove` R1-G5): ora sono prefissi letterali, nello script e nello stampatore (autotest 12, M43, M44) |
| R4 | importante | `TMPDIR` diversa fra login e job | come `script-linux` R-1 del giro 1 |
| R5 | importante | mancava la prova del rifiuto di un link ripuntato altrove a sorgente cancellata | aggiunta (autotest 6, M38) |
| R6 | minore | la cartella di prova poteva portare alle aree vere attraverso un link | controllo anche sul percorso fisico, per la cartella e per le sue quattro parti (M49; alcune prove girano solo sul cluster). Esteso nel giro 3 ai livelli intermedi |
| R7 | minore | il link veniva rimesso sopra un percorso ricreato da altri | ora non sovrascrive: lo dice e lascia il link in `vecchi_link/` (autotest 7, M45) |
| R8 | minore | un elenco del 06/11 in un altro formato si scopriva solo a metà della copia | il `dry-run` confronta già l'elenco dei file (autotest 10, M46); formato verificato dall'esito del 06/11 |
| R9 | minore | le letture alla riapertura percorrevano `runs/` senza limite di tempo | limite di 300 secondi per lettura e di 2.000 righe |
| R10 | minore | parti non coperte dalle prove: i comandi sul login, il contenuto delle sorgenti finte, l'autotest dentro il job, l'archivio dei link già occupato | tutte aggiunte: prova a secco (comandi 0 e 0b, sha256 delle sorgenti finte, modo `copy` senza cartella di prova) e autotest 7 con M48 |

## Giro 3: due lettori sul diff dello script, 14 rilievi, nessuno bloccante

Hanno letto la seconda revisione (sha256 `8ca37be0…`, mai committata: stava fra il commit `d39c4084` e la versione firmabile) e
il suo diff rispetto al commit. Tutte le correzioni sono entrate con la terza revisione e sono nella versione committata (la quarta).

### `regressioni-linux` (7 rilievi: 1 importante, 6 minori)

| N. | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| R1 | importante | per riconoscere le aree vere attraverso un link lo script dava per scontato che il percorso fisico di `/leonardo_work` cominci con `/leonardo`; se non fosse così, ogni job uscirebbe con 4 senza fare nulla | lo script legge all'avvio i percorsi fisici delle aree vere, confronta anche con quelli e li stampa nel log; provato sul Mac con un'area finta (autotest 12, M59) e con una prova in più che gira solo sul cluster; `letture_leonardo_2.sh` li legge al passo 0 |
| R2 | minore | il controllo sull'espressione dei job estranei lasciava passare espressioni troppo larghe, come `^[A-Z]` | l'espressione regolare non c'è più: vedi `avversario-garanzie-nuove` R1-G5 |
| R3 | minore | la cartella di prova poteva portare fuori attraverso un link a un livello intermedio, e le prove scrivono e cancellano nelle sorgenti finte | all'avvio lo script controlla che ogni sorgente finta e le cartelle che contengono le voci stiano fisicamente dentro la cartella di prova (autotest 8, M54) |
| R4 | minore | dopo il ripristino manuale scritto nella ricevuta, la vecchia ricevuta dello scambio restava: un nuovo scambio sarebbe partito senza poter scrivere la sua | la voce è rifiutata finché quella ricevuta è lì: serve una decisione (autotest 7, M58) |
| R5 | minore | lo stampatore provava l'espressione con l'`awk` del Mac, il job con `gawk` | senza espressioni regolari la differenza non conta più: stampatore e script fanno lo stesso controllo sui caratteri, con `case` |
| R6 | minore | la stima dei tempi non contava la lettura in più della sorgente | il piano la conta: quattro letture e una scrittura, circa 10,6 minuti per 34,8 GiB; al tetto di 50 GiB circa 15 minuti, su un limite di un'ora |
| R7 | minore | `ATTESO_PIANO` nello stampatore era ancora lo sha256 della versione precedente | aggiornato allo sha256 del file committato; la prova a secco è rifatta su quello |

### `avversario-garanzie-nuove` (7 rilievi: 1 importante, 6 minori)

| N. | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| R1-G5 | importante | un'espressione come `^CONTRAST-LONG-\|-` passava i controlli e dichiarava estraneo quasi ogni job: la promessa «non può accettare qualunque nome» non reggeva | tolta l'espressione regolare. I job estranei si dichiarano con prefissi letterali (`RESTORE_SWAP_IGNORE_PREFIXES`): almeno 4 caratteri fra lettere, cifre, `_`, `.` e `-`; un job è estraneo solo se il suo nome comincia con uno dei prefissi; stesso controllo nello stampatore (autotest 1 e 12; M31, M43, M44, M56, M57) |
| R2-G2 | minore | la rilettura dopo la copia non vedeva un link, un file speciale o una cartella vuota comparsi nella sorgente mentre `cp` lavorava; «modi e date conservati» diceva più di quanto è verificato | dopo la copia: la copia deve contenere solo file regolari e cartelle; l'albero delle cartelle della sorgente si rilegge; il controllo su link e file speciali della sorgente si rifà; prima dello scambio lo stesso controllo sulla copia. La ricevuta dice «copiati con `cp -p`, non riverificati file per file» (autotest 3 e 5, M50, M51, M52, M53) |
| R3-G7 | minore | la frase sull'istante che resta era incompleta: la rinomina sostituisce anche un file o un link; e se il nome provvisorio compare come link a una cartella, `cp` scrive là dentro | intestazione dello script e piano allineati. La copia resta `cp -R -p`: l'alternativa proposta (`mkdir` e poi `cp -T`) usa un'opzione solo GNU, che sul Mac non si può provare. Resta un limite dichiarato |
| R4-G8 | minore | due parti: il prefisso `/leonardo` dato per scontato; i livelli intermedi della cartella di prova | come `regressioni-linux` R1 e R3 |
| R5-G4 | minore | tetto di 50 GiB e soglia della quota calcolati una volta sola: le cinque voci senza byte fissati potevano crescere dopo i controlli iniziali | prima di ogni voce i byte letti in quel momento si sommano a quelli già copiati e si confrontano con il tetto e con la soglia (autotest 12, M55) |
| R6-G9 | minore | un ramo del codice («autotest impossibile», codice 4) non era raggiungibile; l'elenco dei codici non parlava dei job interrotti dal sistema | ramo tolto; intestazione e piano dicono che lo script letto da stdin esce con 2 e che altri codici (137, 143) vogliono dire job interrotto |
| R7-P3 | minore | la prova a secco guardava i nomi delle voci del registro comune, non le righe del ledger | controllo in più, bloccante: le righe del ledger che nominano questa campagna sono le stesse prima e dopo la prova |

Una correzione in più, trovata dalle mutazioni sulla seconda revisione (48 scoperte su 49): la mutazione M22, che spegne il
secondo elenco della sorgente dopo la copia, non veniva scoperta, perché la prova cercava l'inizio di un messaggio comune a due
controlli. Ora la prova cerca il messaggio di quel solo controllo.

## Controllo finale della terza revisione

Due lettori in sola lettura hanno letto il diff fra la seconda e la terza revisione (sha256 `f199c64d…`, mai committata), i due
rapporti del terzo giro, lo stampatore dei comandi, la prova a secco, le mutazioni e le letture per la riapertura. **Nessun rilievo
bloccante e nessuno importante.** `finale-linux-e-logica`: nessun rilievo. `finale-avversario`: cinque rilievi minori, tutti
corretti nella quarta revisione.

### `finale-avversario` (5 rilievi minori)

| N. | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| A1 | minore | lo stato di un job era letto dal terzo campo della riga della coda. Con un nome che contiene la barra verticale, un job in esecuzione chiamato per esempio `x\|COMPLETING` non avrebbe fermato lo scambio, e un job della campagna con `\|PENDING` nel nome non avrebbe fermato la copia. Serve un nome scelto apposta | lo stato si legge dall'ultimo campo, nelle tre funzioni del cancello (autotest 11 e 12, M60, M61) |
| A2 | minore | la frase sull'istante che resta non era esatta: la rinomina del link può sostituire un file o un link, quella della copia solo una cartella vuota; e `cp` copia dentro anche una cartella vera con il nome provvisorio, non solo un link a una cartella | intestazione dello script e piano riscritti con i tre casi distinti |
| A3 | minore | il rifiuto con la vecchia ricevuta dello scambio non vedeva un link rotto con quel nome: lo scambio sarebbe avvenuto senza poter scrivere la sua ricevuta. Il messaggio non diceva che cosa fare | il controllo vede anche un link rotto; il messaggio dice che la vecchia ricevuta va spostata altrove da chi decide (autotest 7, M62) |
| A4 | minore | prima dello scambio l'albero delle cartelle della sorgente non era confrontato con quello scritto dalla copia: una cartella vuota creata nella sorgente dopo la copia si sarebbe persa | confronto aggiunto prima dello scambio (autotest 5, M63) |
| A5 | minore | «tetto e soglia della quota si ricontrollano voce per voce» si poteva leggere come se la quota venisse riletta; il codice la legge una volta, all'inizio del job | intestazione e piano lo dicono: byte della sorgente letti in quel momento, quota letta all'inizio e non riletta. Lo spazio che altri utenti occupano durante il job non entra nel ricontrollo: la soglia di 40 GiB serve anche a questo |

Lo stesso lettore ha notato un'omissione senza numerarla: l'intestazione non diceva che l'autotest ripiega su `/tmp` anche quando
`TMPDIR` nomina una cartella che non esiste. Aggiunto.

Una correzione in più, trovata dalle mutazioni sulla terza revisione (58 scoperte su 59): la mutazione M12, che spegne il
controllo iniziale della quota, non veniva scoperta, perché il ricontrollo voce per voce aggiunto con la terza revisione fermava
comunque la copia con lo stesso codice. Ora la prova cerca anche il messaggio del controllo iniziale.

## Quarta revisione: rilettura del solo diff

Due lettori in sola lettura hanno letto il diff fra la terza e la quarta revisione (142 righe), il rapporto con i rilievi A1-A5 e
le mutazioni. **Nessun rilievo bloccante e nessuno importante.** `quarta-linux-e-logica`: nessun rilievo; ha seguito A1-A5 uno per
uno e li dà per chiusi. `quarta-avversario`: un rilievo minore.

### `quarta-avversario` (1 rilievo minore)

| N. | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| Q1 | minore | l'intestazione elencava che cosa lo scambio ricontrolla sulla sorgente, ma non diceva in chiaro che cosa non ricontrolla: modi, date, proprietari e attributi estesi. Se cambiano sulla sorgente dopo la copia, lo scambio procede e la cartella definitiva resta con i valori del momento della copia. I contenuti restano identici | frase aggiunta nell'intestazione, nel piano e fra i limiti dichiarati qui sotto. Il codice non è cambiato |

Il file che i due lettori hanno letto aveva sha256 `49e62d69…`; quello committato ha sha256 `6bc66346…`. La differenza è solo la
frase di commento di Q1:

```
43c43,44
< #          file, dimensioni, albero delle cartelle, sha256, assenza di link e file speciali), poi
---
> #          file, dimensioni, albero delle cartelle, sha256, assenza di link e file speciali; NON modi, date, proprietari
> #          e attributi estesi: se cambiano sulla sorgente dopo la copia, la copia resta com'era uscita da `cp`), poi
```

Autotest, mutazioni e prova a secco sono rifatti sul file committato.

Due cose che i lettori hanno messo fra quelle non verificabili leggendo, da guardare sul cluster:

- quale `awk` c'è sui nodi della partizione seriale, e se `squeue` aggiunge spazi o tronca i nomi dei job. Secondo
  `quarta-linux-e-logica` una differenza farebbe bloccare un job in più, non ne lascerebbe passare uno; `quarta-avversario` nota
  solo che il dubbio vale allo stesso modo per il terzo campo e per l'ultimo;
- se la pulizia di `$SCRATCH` può togliere le cartelle vuote lasciando i file. In quel caso il controllo nuovo sull'albero delle
  cartelle rifiuterebbe lo scambio (codice 1, nulla cambia): si passerebbe solo con `RESTORE_SWAP_SOURCE=ignore`, che richiede un
  sì esplicito di Simone.

## Verifica finale delle cifre dei documenti

Non è una rilettura del codice. Tre lettori in sola lettura hanno confrontato cifre, nomi, conteggi e affermazioni del piano, di
questo resoconto e delle due voci del registro con le evidenze di questa cartella, con lo script e con i sedici rapporti. Hanno
trovato **un errore e tre imprecisioni**, tutti corretti; il resto delle cifre confrontate torna (rapporti in `riletture/verifica/`).
L'esito delle mutazioni l'ho letto io dal file, perché durante la verifica era in rigenerazione.

| Lettore | Gravità | Rilievo | Che cosa ho fatto |
|---|---|---|---|
| `registro-elenco-cineca` | errore | la voce del registro sui checkpoint diceva che hanno una copia su `$WORK` «solo» tre gruppi di checkpoint; l'elenco ne riporta un quarto, il T100-G a 19.618 di `tokenizer_20261103` («da confermare») | aggiunto alla voce del registro, con il «da confermare» |
| `piano-contro-prove` | minore | il piano diceva che il nome della copia provvisoria compare «solo in questo script»; compare anche nelle letture per la riapertura, che guardano soltanto se esiste | il piano ora dice che solo lo script crea quei nomi, e dove altro compaiono |
| `resoconto-contro-rapporti` | minore | per il rilievo R1-G5 del giro 3 rimandavo all'autotest 12 anche per la mutazione M31, la cui prova sta nell'autotest 1 | rimando corretto |
| `resoconto-contro-rapporti` | minore | attribuivo a tutti e due i lettori della quarta revisione una frase che è di uno solo | attribuzione corretta |

## Che cosa resta un limite dichiarato

- Lo script non ha mai girato su Linux, sui percorsi veri o su Lustre. Lo scoprono, in ordine, la prova sul nodo di login e
  l'autotest che il job rifà sul nodo prima di toccare i dati.
- Fra il controllo che una destinazione non esiste e la rinomina (o la copia) passa un istante. Se in quell'istante un altro
  processo crea quel nome: la rinomina del link sostituisce un file o un link; quella della copia una cartella vuota; e se il nome
  è quello della copia provvisoria, ed è una cartella o un link a una cartella, `cp` copia là dentro (i confronti successivi lo
  scoprono, ma la scrittura è avvenuta).
- La quota di `$WORK` si legge una volta, all'inizio del job di copia: lo spazio occupato intanto da altri utenti non entra nel
  ricontrollo voce per voce.
- Modi, date, proprietario e gruppo sono copiati da `cp -p` e non riverificati file per file, né dopo la copia né prima dello
  scambio; gli attributi estesi non sono controllati. Se cambiano sulla sorgente dopo la copia, la cartella definitiva resta
  con i valori del momento della copia.
- Il cancello vede solo i job dell'utente che invia, non quelli degli altri utenti del progetto.
- La cartella dell'autotest nel job può stare su un disco diverso da quello della prova sul login.
- Che SLURM consegni lo script identico e leggibile si scopre solo al primo job: se non è così il job esce senza fare nulla.
- La ricerca di codice che scorra `results/` con caratteri jolly ha coperto i rami letti, non gli script fuori dal repo.
