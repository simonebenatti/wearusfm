# Stato del 14/12/2026: `-a1` cancellato dal sistema, `-a2` autorizzato, inviato e riuscito

Campagna `infra_storage_20261210` (ritorno da `$SCRATCH` a `$WORK` di nove cartelle; pacchetto firmato da Simone l'11/12,
`docs/decisioni.md`). Seguito di `../attesa_20261212/LEGGIMI.md`.

## Che cosa è successo

- **Mattina.** L'attesa in background è uscita alle 09:04:47 alla scadenza che le avevo dato, senza letture: dal 12/12 alle
  07:22 nell'agente ssh non c'era un certificato valido. Nessun contatto con Leonardo.
- **Pomeriggio.** Con un certificato di nuovo valido nell'agente (il rinnovo lo fa Simone), letture in sola lettura fra le
  17:16 e le 17:25:
  - il job di copia `STORAGE-RESTORE-COPY-20261210-a1` = 66835079 è partito il 12/12 alle 13:17:04, un minuto dopo il rientro
    dei due nodi seriali, ed è stato cancellato dopo 40 secondi insieme ad altri nove job della partizione. `sacct` dice
    `CANCELLED by 0`: ha cancellato l'utente con identificativo 0, cioè `root`. Che sia stato un amministratore, e non un
    automatismo del sistema, è una mia lettura;
  - non ha scritto nulla: niente log, niente ricevute, le nove voci su `$WORK` ancora link, 120,9 GiB liberi;
  - la partizione seriale funziona di nuovo (60 job in esecuzione alle 17:17).
- **Decisione.** La firma dell'11/12 (punto 8) dice che dopo un'interruzione del sistema ci si ferma e si torna da Simone.
  Simone ha autorizzato il secondo tentativo `STORAGE-RESTORE-COPY-20261210-a2`: testo in `docs/decisioni.md`, prima voce
  del 14/12, pubblicata prima dell'invio (commit `273fd85a7e856b07feb85395ebcc3697c77d11f7`, delle 17:44:15; push alle
  17:44:19 secondo il registro locale di git; prenotazione di `-a2` nel ledger alle 17:44:55).
- **Invio ed esito.** `-a2` = job 67016708, inviato alle 17:44:57: `COMPLETED 0:0` in 10 minuti e 44 secondi, nove «COPIA
  VERIFICATA» (911 file, 34,8 GiB). Controlli sul Mac: 84 riusciti, 0 falliti. Consuntivo in `docs/decisioni.md`, seconda
  voce del 14/12.
- **Stato alle 20:02** (ultima lettura delle nove voci). Su `$WORK` le nove voci sono ancora link verso `$SCRATCH`; accanto a
  ciascuna c'è la copia verificata `<voce>.__copia_work_20261210`. Gli scambi (link → cartella vera) non sono stati inviati:
  la firma li ammette solo con la coda di Simone vuota, e alle 20:53 c'era un job in attesa della linea 3 (67014911,
  `CONTRAST-LONG-C0-19618-20261203`). Un job con quel nome non c'era alle 17:16 e alle 17:17 (0 job attivi) e c'era alle 17:22
  (prova a secco): non è di questa campagna.
- **Decisione sugli scambi.** Alla domanda «Come procedo con gli scambi, ora che in coda c'è un job della linea 3?» Simone ha
  scelto «Aspetta coda vuota» (`docs/decisioni.md`, terza voce del 14/12): nessun prefisso di job estranei. La coda si legge
  con `strumenti/aspetta_coda_vuota.py`, che non invia nulla: alla prima coda vuota (due letture di fila) rileggo lo stato e
  invio lo scambio del gruppo 1, già firmato. Intervallo (15 minuti), numero di letture e scadenza (21/12 alle 21:00) sono
  scelte operative mie, non di Simone. L'attesa in corso è partita alle 23:55:51: in coda c'era ancora lo stesso job della
  linea 3. Una prima partenza, alle 23:50:30, l'ho fermata per correggere lo strumento dopo la rilettura.

## File di questa cartella

| File | Che cos'è |
|---|---|
| `attesa_20261212_14.txt` | Le righe scritte dall'attesa in background dal 12/12 alla lettura delle 17:18 del 14/12 (job `-a1`) |
| `agente_ssh_20261214.txt` | Lettura locale delle 09:25: agente ssh vuoto, nessuna connessione condivisa aperta |
| `certificato_20261214.txt` | Due letture locali della validità del certificato (17:16 e 21:04, con due scadenze diverse) e quante identità ha l'agente alle 21:04: due, con certificato. Nessun seriale, nessuna chiave |
| `esito_copia_66835079_20261214_1717.txt` | Stato del job `-a1` (`sacct`), coda, log e ricevute assenti, le nove voci, quota |
| `stato_seriale_20261214_1717.txt` | Nodi e partizione seriale, conteggi della coda, storia dei due nodi dall'11/12, riga del job |
| `cancellati_seriale_20261212_1317.txt` | Conteggi per stato dei job della partizione presenti fra le 13:10 e le 13:30 del 12/12 |
| `passo1_dryrun_login_20261214_1722.txt` | La prova a secco firmata rifatta sul login prima del secondo tentativo: nove «DA COPIARE» |
| `avvisi_cineca_20261214.txt` | Avvisi pubblici di CINECA che nominano Leonardo, riletti alle 17:24: il più recente è quello di riapertura dell'11/12 |
| `comando_invio_a2_20261214.txt` | Il comando eseguito per `-a2` |
| `ledger_infra_storage_20261210.tsv` | Le righe di questa campagna nel ledger comune dopo l'invio (quattro: due per `-a1`, due per `-a2`) |
| `job_67016708_stato_20261214_1745.txt` | Prima lettura dopo l'invio: job in esecuzione, autotest sul nodo in corso |
| `attesa_a2_20261214.txt` | Le righe scritte dall'attesa in background per il job `-a2` |
| `sospensione_mac_20261214.txt` | Sospensioni e risvegli del Mac fra le 17:30 e le 19:50 (registro locale di `pmset`): spiegano il buco nell'attesa |
| `esito_copia_67016708_20261214_2002.txt` | Esito completo di `-a2`: `sacct`, log, ricevute, elenchi sha256 e dimensioni, stato delle nove voci, quota |
| `controllo_esito_a2_20261214.txt` | Uscita dei controlli sul Mac sull'esito di `-a2`: 84 riusciti, 0 falliti |
| `coda_utente_20261214_2053.txt` | Coda di Simone alle 20:53: un job in attesa della linea 3 (gli scambi chiedono la coda vuota) |
| `prova_controlla_esito_20261214.txt` | Prova del controllo dell'esito nella versione di oggi, su esiti finti: 44 casi come attesi, 0 no |
| `prova_aspetta_coda_vuota_20261214.txt` | Prova dell'attesa della coda vuota con un ssh finto: 28 casi come attesi, 0 no |
| `coda_utente_20261214_2344.txt` | Una lettura vera della coda fatta con lo strumento dell'attesa (un solo giro): lo stesso job della linea 3, in attesa. Fatta prima delle correzioni allo strumento, che non toccano il comando di lettura |
| `attesa_coda_vuota_avvio_20261214.txt` | Le prime tre righe (avvio, certificato, prima lettura: lo stesso job in attesa) delle due partenze dell'attesa, entrambe con scadenza il 21/12 alle 21:00: quella delle 23:50:30, fermata per correggere lo strumento, e quella in corso, delle 23:55:51 |
| `strumenti/` | Gli strumenti nuovi o cambiati oggi (vedi sotto) |

Note sulle letture:

- **che cosa vuol dire «COPIA VERIFICATA»:** per ogni file sha256 e dimensione uguali fra sorgente e copia, stesso albero di
  cartelle, sorgente riletta uguale dopo la copia. Il confronto con gli elenchi del 06/11 c'è solo per le quattro cartelle di
  `passo6`; per le altre cinque un elenco storico non esiste e il log dice «confronto con il 06/11 NON fatto» (per
  `contrastive_targets_20261118` c'è il confronto di `audit.json` con lo sha256 fissato dalla linea 3). Modi e date sono
  copiati con `cp -p` e non riverificati file per file;
- per il job `-a1`, nei passi `.batch` e `.extern` `sacct` segna una durata di 00:01:33, più dei 40 secondi del job (partito
  alle 13:17:04, finito alle 13:17:44): la differenza non è spiegata;
- i due nodi risultano «Not responding» dalle 19:27:44 (`login08`) e dalle 19:27:45 (`login13`) dell'11/12 fino alle 13:16:01
  del 12/12, dopo un primo periodo, per entrambi, dalle 18:20:41 alle 19:14:18 dell'11/12;
- in `cancellati_seriale_20261212_1317.txt` gli identificativi numerici diversi da 0 sono tolti (resta il conteggio): `sacct`
  dice solo chi ha cancellato, non se è il proprietario del job. L'intestazione `@@PARTITI_PER_MINUTO` dice «fra le 13:10 e
  le 13:30», ma il filtro prende i job partiti fra le 13:00 e le 13:59 (prime 25 righe);
- la selezione di `sacct` con inizio e fine prende i job presenti nell'intervallo in qualunque stato: lo stato stampato è
  quello finale, raggiunto anche dopo le 13:30;
- la prova a secco è passata da una connessione ssh condivisa aperta da un'altra sessione, che si è chiusa a fine comando
  (una riga in più su stderr, riportata in testa al file); l'uscita è completa;
- in `attesa_a2_20261214.txt` le ore sono quelle delle letture: il job è finito alle 17:55:43, l'attesa lo ha letto alle
  19:46:56 perché il Mac era in sospensione dalle 17:45:36 (coperchio chiuso);
- gli elenchi dentro `esito_copia_67016708_20261214_2002.txt` contengono solo sha256, dimensioni in byte e nomi di file:
  nessun contenuto di file, quindi nessun dato da wearable. I nomi sono 911: 440 `.json`, 206 `.jsonl`, 182 `.npz`, 65 `.pt`,
  10 `.log`, 2 `.txt` e 6 senza estensione; nessun nome di persona o di utente. Sono gli elenchi che lo strumento di
  controllo legge;
- nel commento di `comando_invio_a2_20261214.txt` «nella stessa cartella di questo file» vale per la cartella da cui il
  comando è stato preparato, `~/wearusfm_local/scratch_plan_20261210/`; nel repo il wrapper è
  `../attesa_20261212/strumenti/sshl.sh`.

## Strumenti

| File | Che cosa fa |
|---|---|
| `strumenti/stato_seriale_remoto.sh` | Lettura in sola lettura di nodi, partizione, conteggi della coda e storia dei nodi |
| `strumenti/conta_cancellati_remoto.sh` | Conteggi per stato dei job della partizione attorno alle 13:17 del 12/12 (nessun nome) |
| `strumenti/coda_utente_remoto.sh` | Coda dell'utente: per nome solo i job della linea 3 e di questa campagna, degli altri il conteggio |
| `strumenti/leggi_validita_cert.py` | Lettura locale della validità del certificato nell'agente. Importa `aspetta_esito_job.py` dalla propria cartella: per lanciarlo dal repo va copiato in `../attesa_20261212/strumenti/`, dove quel file c'è |
| `strumenti/aspetta_coda_vuota.py` | Aspetta che la coda dell'utente sia vuota: lo `squeue` del cancello dello script firmato, due letture vuote di fila. Senza un certificato valido non tenta accessi; gli errori di rete (solo se lo dice l'ultima riga di stderr e nessuna riga porta un segno di rifiuto del nodo) non contano fra i cinque che la fermano. Legge soltanto, non invia nulla. Importa `aspetta_esito_job.py` dalla propria cartella e usa `sshl.sh` della stessa cartella: eseguito da `~/wearusfm_local/scratch_plan_20261210/`; per lanciarlo dal repo va copiato in `../attesa_20261212/strumenti/`, dove quei due file ci sono |
| `strumenti/prova_aspetta_coda_vuota.py` | La sua prova con un ssh finto e senza contatti con Leonardo (28 casi). Va nella stessa cartella dello strumento; i casi con certificato chiedono un certificato valido nell'agente |
| `strumenti/leggi_agente_ssh.sh`, `strumenti/leggi_avvisi_cineca.py` | Agente ssh locale; pagina pubblica degli avvisi |
| `strumenti/leggi_sospensione_mac.sh` | Lettura locale delle sospensioni e dei risvegli del Mac dal registro di `pmset` |
| `strumenti/prepara_invio_a2_20261214.py` | Prepara (non esegue) il comando di `-a2` dallo stampatore firmato e lo confronta con quello di `-a1`. Eseguito prima dell'invio da `~/wearusfm_local/scratch_plan_20261210/` (dove stanno anche `sshl.sh` e il comando di `-a1`) con dieci controlli riusciti; dopo l'invio non si può rieseguire (nel ledger la riga di `-a2` ora c'è). Limite: l'ultimo dei dieci controlli viene dopo l'ultimo punto in cui lo strumento si ferma e prima della scrittura del file: se fallisse, il file del comando verrebbe scritto lo stesso e solo l'ultima riga direbbe «PREPARAZIONE FALLITA» |
| `strumenti/controlla_esito_copia.py` | Controllo dell'esito della copia. Rispetto alla versione del 12/12 legge la partizione attesa dalla variabile `PARTIZIONE_ATTESA` (predefinita `lrd_all_serial`, quella firmata e usata qui) |
| `strumenti/prova_controlla_esito.py` | La sua prova (44 casi); va lanciata dalla radice del worktree; l'esito del 06/11 lo prende da `../attesa_20261212/strumenti/` |

Gli altri strumenti (`aspetta_esito_job.py`, `esito_copia_remoto.sh`, `sshl.sh`, le loro prove) non sono cambiati e restano in
`../attesa_20261212/strumenti/`.

In tre strumenti ho corretto i commenti dopo averli eseguiti, senza toccare i comandi: `conta_cancellati_remoto.sh`,
`coda_utente_remoto.sh` e `controlla_esito_copia.py`. Per quest'ultimo ho rifatto dopo la correzione sia il controllo
dell'esito di `-a2` sia la prova: uscite uguali a quelle pubblicate qui (nella prova cambia solo il nome di una cartella
temporanea, che nel file pubblicato è mascherato).

La variabile `PARTIZIONE_ATTESA` viene da un'alternativa preparata la mattina sul Mac (la stessa copia su `boost_usr_prod`),
mai proposta a Simone, non firmata e non usata: la partizione seriale funziona. Nel repo di quell'alternativa c'è solo questa
variabile, con tre casi di prova.
