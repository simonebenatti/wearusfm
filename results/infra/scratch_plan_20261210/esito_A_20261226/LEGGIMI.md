# Esito di A e invio di B (decisione 3 dello storage), notte fra il 26 e il 27/12/2026

Claude, chat «2- new TCN head», operatore dello storage. La catena è quella della voce del 17/12 in `docs/decisioni.md`
(commit `2c334f107a942820749ad2b1e814341c4ecd6934`). Qui ci sono:

- il passo 4, cioè l'esito di `STORAGE-ARCHIVE-20261216-a1` (job 426432);
- il passo 5, cioè la prova a secco di B;
- il passo 6, cioè l'invio di `STORAGE-ARCHIVE-FAST-20261216-a1` (job 429667).

Le prove dei passi 2 e 3 sono in `riapertura_20261226/`. In `esito_B_20261227/` ci sono:

- le prove dei passi 7 e 8 (esito di B e prove a secco finali);
- le righe dell'attesa dell'esito di B;
- le prove dei due controlli sul Mac su copie alterate.

## File

| File | Che cosa |
|---|---|
| `attesa_esito_A_righe_20261226.txt` | l'attesa dell'esito di A sul Mac, dalle 21:34:43 alle 23:40:43: stato del job ogni 5 minuti, fino a `COMPLETED` (codice 0:0) |
| `letture_esito_A_20261226_2341.txt` | `letture_esito_A_20261226.sh` alle 23:41. Contiene: sacct del job, coda dell'utente, conteggi del log, riepilogo, voci archiviate, ricevute (quante e prima riga), ricevuta del file unico, manifest che contengono i sei sha256 registrati, quota di `$WORK` |
| `log_A_426432_20261226.txt` | il log del job, intero, con la radice dello scratch personale scritta `$SCRATCH` |
| `sintesi_manifest_A_20261226.txt` | controllo indipendente sul Mac delle 39 ricevute e dei loro manifest (vedi sotto), con l'ora d'esecuzione. Contiene una riga per voce, i totali, il file unico, i sei sha256 registrati e `PROBLEMI: 0` |
| `sha256_copia_prove_A_20261226.txt` | confronto degli sha256 della copia sul Mac con l'originale su Leonardo: 977 file e log, valori uguali |
| `dryrun_login_B_20261226_2344_login07.txt` | coda dell'utente e prova a secco di B alle 23:44 su login07: riepilogo atteso (il codice d'uscita del comando non è nel file) |
| `confronto_riga_B_a1_20261226.txt` | la riga eseguita per B-a1 confrontata con quella stampata alle 21:10: uguali, tolta la sola opzione `--ssh` |
| `comando_invio_B_a1_20261226.txt` | il comando eseguito |
| `invio_B_a1_20261226.txt` | uscita del submitter comune e righe del ledger per `STORAGE-ARCHIVE-FAST-20261216-a1` |
| `stato_B_dopo_invio_20261226.txt` | stato del job 429667 alle 23:49 e ultime righe del suo log (autotest riuscito, quota, inizio della copia) |
| `comandi_ristampati_a_posteriori_20261227.txt` | lo stampatore della proposta rieseguito alle 00:13:08 del 27/12, dopo l'esito di B: stampa uguale a quella delle 21:10, riga di B-a1 compresa (vedi «Scostamento») |
| `sha256_script_e_strumenti_20261226.txt` | sha256 di A e B, dello stampatore e degli strumenti usati, con le copie nel repo |
| `rilettura_esito_A_20261227.json` | prima rilettura in sola lettura, prima del commit (dalle 23:52 del 26/12 alle 00:10 del 27/12): due verificatori, rilievi e note |
| `strumenti/letture_esito_A_20261226.sh` | le letture delle 23:41 |
| `strumenti/sintesi_esito_A_20261226.py` | il controllo indipendente sul Mac |
| `strumenti/salva_prove_esito_A_20261226.sh` | lo script che ha copiato e ripulito queste prove |
| `strumenti/scrivi_rilettura_esito_A_20261226.py` | lo script che ha scritto le due riletture dal risultato dei verificatori |

## Il passo 4, prima della prova a secco di B

Gli orari vengono dal registro della sessione di Claude e dalle intestazioni delle prove. Tutto quello che il passo 4 chiede è
stato fatto prima della prova a secco di B (23:44:15):

- alle 23:41, sul nodo di login, le letture dell'esito: codice, ricevute, file unico, i sei sha256 nei manifest, quota;
- alle 23:42 la copia sul Mac di log, ricevute, manifest e file del tentativo;
- alle 23:43 il primo confronto dei loro sha256 con l'originale. La sua uscita non è stata salvata; la seconda esecuzione, delle
  23:48, è nelle prove.

## Il controllo indipendente sul Mac

È un controllo in più rispetto al passo 4: la prima volta l'ho eseguito alle 23:47:55, dopo l'invio di B.
`sintesi_manifest_A_20261226.txt` è l'uscita delle 00:46:04 del 27/12, con i controlli aggiunti dopo le due riletture.

Le ricevute, i manifest e i file del tentativo di A (977 file, tutta la cartella `storage_archive_20261216` senza
`ingressi_congelati`) e il log sono copiati sul Mac. Lì `sintesi_esito_A_20261226.py` controlla, per ognuna delle 39 voci
elencate nel log:

- le prime due righe della ricevuta: `stato: ARCHIVIATA`, e il job 426432 con il commit e lo sha256 dello script firmati;
- gli sha256 degli otto manifest scritti nella ricevuta, uguali a quelli dei file arrivati sul Mac;
- la sorgente uguale a copiati + gemelli + doppi, riga per riga:
  - negli sha256: `.source.sha256` contro `.copy.sha256`, `.twins` e `.doppi`;
  - nelle dimensioni: `.source.sizes` contro `.copy.sizes`, `.twins` e `.doppi`;
- gli stessi percorsi negli elenchi degli sha256 e delle dimensioni, per la sorgente e per la copia;
- le cartelle della sorgente uguali a quelle della copia;
- file e byte della sorgente uguali agli attesi del log;
- file e byte copiati, gemelli e doppi uguali alla riga dei conteggi della ricevuta e alla riga `ARCHIVIATA` del log;
- ogni doppio rimanda a un file copiato con lo stesso sha256 e gli stessi byte;
- ogni gemello rimanda a una delle sette copie d'archivio su `$WORK` elencate nel log, con i byte e lo sha256 che il log scrive
  per quella copia;
- i sei sha256 registrati (PROPOSTA.md del 16/12, sezione 6) nella voce in cui sono attesi.

Controlla anche:

- che le voci siano 39, con nomi tutti diversi, uguali ai nomi delle ricevute e alle righe `voce … DA COPIARE` del log;
- che il totale della sorgente sia quello firmato: 81.896 file e 61.154.001.207 byte;
- per il file unico, la prima riga (`stato: COPIATO`), il job, i 7.377 byte e lo sha256 fissato.

Limite: il contenuto delle copie d'archivio su `$WORK` usate come gemelli non si rilegge sul Mac. Che abbiano lo stesso sha256
lo dicono `.twins`, le righe del log con lo sha256 di ogni copia d'archivio e la rilettura del job dopo la copia (riga
«verifiche» delle ricevute).

Controlli aggiunti dopo le riletture:

- dopo la prima: percorsi, doppi, gemelli per byte, numero delle voci, file unico. Prima, una voce senza la riga dei conteggi
  sarebbe sparita dal conto senza contare come problema;
- dopo la seconda: nomi delle voci, seconda riga delle ricevute, sha256 dei gemelli, totale firmato.

Le prove su copie alterate in una cartella temporanea sono in `esito_B_20261227/prove_copie_alterate_20261227.txt`, con lo
script che le rifà. Per A:

- la copia intatta dà `PROBLEMI: 0`;
- tre prove, con 4, 2 e 3 difetti: tutti trovati.

Ricevute e manifest non entrano nel repo: contengono i percorsi dei file di contorno. Restano sul Mac, in
`~/wearusfm_local/scratch_plan_20261210/riapertura_20261226/esito_A_426432/`, e su Leonardo, in
`$WORK/wearusfm_runs/results/storage_archive_20261216/`.

## Scostamento: la stampa dei comandi per B

La voce del 17/12, punto 4, dice che i comandi sono quelli stampati da `stampa_comandi.sh` «subito prima di ogni invio». Per
B-a1 Claude ha usato la stampa delle 21:10, fatta prima dell'invio di A, senza ristampare prima dell'invio di B (23:45:30).

- Lo stampatore legge dal repo lo stato di git, gli sha256 e i commit dei due script (`stampa_comandi.sh`, righe 17-35).
- Rieseguito alle 00:13:08 del 27/12, dopo l'esito di B, dà una stampa uguale a quella delle 21:10, riga di B-a1 compresa
  (`comandi_ristampati_a_posteriori_20261227.txt`).
- Lettura di Claude: alle 23:45 la stampa sarebbe stata la stessa.

## Pulizie

- Nelle prove la radice dello scratch personale è scritta `$SCRATCH` e la cartella di casa sul Mac `~`.
- Tolti gli avvisi di ssh sullo scambio di chiavi e le righe che cominciano con il prefisso di un altro account (filtro comune a
  tutte le prove dello storage). Nel log nessuna riga è stata tolta.
- Nessun certificato e nessun job di altri utenti. Il solo dato del certificato è l'ora di scadenza, nelle righe dell'attesa.
- Nelle prove nessun nome di persona, salvo il nome di Simone nel testo fisso dello stampatore («si torna da Simone»), nella
  ristampa dei comandi.
- La coda dell'utente mostra anche il job DELTA della linea di GPT, come nelle prove della riapertura: è dello stesso account del
  progetto.
- Gli strumenti sono copiati com'erano, quindi contengono i percorsi del Mac, con il nome utente del Mac, come già
  `docs/decisioni.md`. Il nome utente di Leonardo lo leggono da un file locale fuori dal repo.

## Strumenti già nel repo

Identici alle copie già nel repo (stessi sha256, nel file degli sha256):

- `attesa_20261212/strumenti/sshl.sh`;
- `attesa_20261212/strumenti/aspetta_esito_job.py`;
- `archivio_20261216/stampa_comandi.sh`, solo sha256: lo stampatore della proposta, rieseguito dalla sua posizione nel repo.
