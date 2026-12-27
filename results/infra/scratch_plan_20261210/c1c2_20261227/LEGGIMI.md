# C1/C2 firmata ed eseguita (27/12/2026): prove

Claude, chat «2- new TCN head», operatore dello storage. Simone ha firmato C1/C2 il 27/12 alle 16:30:26: alla domanda «Firmi
C1/C2 come nella sezione 7 della proposta?» ha risposto «Sì, firmo». La proposta è `../c1c2_20261226/PROPOSTA_C1C2.md` (commit
`33d1e8de`). In `docs/decisioni.md` ci sono due voci del 27/12 su C1/C2:

- la catena congelata prima del primo invio (commit `e0c079ae`);
- il consuntivo.

Le uscite per file restano sul Mac e su Leonardo, perché contengono i nomi di soggetti e sessioni. Sono:

- gli elenchi congelati e previsti;
- i percorsi mancanti, se ce ne fossero stati;
- le ricevute delle copie;
- le righe per soggetto dei log di elenco.

Qui ci sono solo conteggi, byte e sha256.

## Esito

Tutti e quattro i job sono finiti con codice 0 e con l'esito atteso, su login08.

| ID | Job | Dalle | Alle | Esito |
|---|---|---|---|---|
| `STORAGE-C12-LIST-EMG-20261226-a1` | 464992 | 16:41:25 | 16:43:44 | 7.667 righe, 28.314.352.960 byte, sha256 `aaf60681…`: uguale al previsto |
| `STORAGE-C12-COPY-EMG-20261226-a1` | 465234 | 16:45:26 | 17:01:38 | `COPIATI 7667 GIA_PRESENTI 0 PROBLEMI 0 SU 7667`, `ESITO: COPIA VERIFICATA` |
| `STORAGE-C12-LIST-POSE-20261226-a1` | 466571 | 17:04:31 | 17:07:30 | 1.977 righe, 785.195.016 byte, sha256 `c07430c0…`: uguale al previsto |
| `STORAGE-C12-COPY-POSE-20261226-a1` | 466739 | 17:08:28 | 17:09:48 | `COPIATI 1977 GIA_PRESENTI 0 PROBLEMI 0 SU 1977`, `ESITO: COPIA VERIFICATA` |

- In tutto 9.644 file e 29.099.547.976 byte su `$WORK`, in `data/processed_exposed_from_scratch_20261226/`.
- Alle 17:10:40 `$WORK` aveva 71.797.712 kB liberi.
- 2.740 secondi-core (0,761 core-ore), 0 GPU-ore.
- Lettura dei metadati delle 17:21:58, dopo le copie, in sola lettura:
  - i 9.644 array copiati hanno l'ultimo accesso al 27/12;
  - nessun file delle due cartelle ha l'ultimo accesso prima del 28/11;
  - gli array più vecchi del pretraining sono del 29/11, e se conta l'ultimo accesso superano i 40 giorni dall'08/01/2027;
  - il calendario completo degli array è nella sezione 5 di `date_accesso_c12_20261227.txt`.

## File

| File | Che cosa |
|---|---|
| `letture_stato_20261227_1633.txt`, `letture_stato_20261227_1641.txt` | Passo 1 per l'elenco di `emg2pose`, in sola lettura: coda dell'utente, quota di `$WORK` calcolata come la calcola lo script, `$WORK/data`, destinazione, archivio della linea 3 su `$WORK` |
| `letture_dopo_list_emg_1644.txt`, `letture_dopo_copy_emg_1703.txt`, `letture_dopo_stato_pose_1704.txt`, `letture_dopo_list_pose_1707.txt`, `letture_dopo_copy_pose_1710.txt` | Letture in sola lettura dopo ogni job e, alle 17:04, prima dell'elenco delle pose; quelle delle 16:44, delle 17:04 e delle 17:07 fanno da passo 1 per l'invio successivo. Contengono: `sacct` del job, coda, righe del log senza quelle per soggetto, contenuto di primo livello della destinazione, righe e sha256 di elenco e ricevuta, quota |
| `prova_a_secco_comandi_20261227.txt` | I quattro comandi stampati da `stampa_comandi_c12.sh` ed eseguiti con un ssh finto e un registro temporaneo, alle 16:36:33, prima del commit della catena (`e0c079ae`) e del primo invio |
| `comandi_stampati_*.txt` | Le stampe dei comandi, fatte subito prima di ogni invio |
| `comando_invio_*.txt` | La riga eseguita per ogni invio |
| `invio_*.txt` | L'uscita del submitter comune per ogni invio |
| `attesa_*.txt` | Le righe delle attese degli esiti sul Mac (`aspetta_esito_job.py`) |
| `log_STORAGE-C12-*.txt` | I log dei quattro job, senza le righe per soggetto (178 e 158 nei due log di elenco) |
| `controllo_elenco_emg2pose.txt`, `controllo_elenco_emg2pose_pose.txt` | Passo 3 sul Mac: sha256 di elenco e log sui due lati, sha256 stampato dal job, confronto con l'elenco previsto |
| `controllo_ricevuta_emg2pose.txt`, `controllo_ricevuta_emg2pose_pose.txt` | Esito delle copie sul Mac: sha256 di ricevuta e log sui due lati, ricevuta contro elenco e log |
| `prove_controllo_elenco_c12_20261227.txt` | Il controllo del passo 3 in otto prove: sei copie alterate dell'elenco previsto, la copia intatta (P0) e la copia intatta con uno sha256 stampato diverso (P6). Per ogni prova l'alterazione, le righe del controllo e il codice d'uscita |
| `prove_controllo_ricevuta_c12_20261227.txt` | Il controllo dell'esito su una ricevuta e un log finti e su otto loro alterazioni |
| `sacct_c12_20261227.txt` | `sacct` dei quattro job, letto alle 17:17:19 dopo la fine dell'ultimo, e le loro righe del ledger comune, senza la colonna del comando (che contiene la radice dello scratch con il nome utente) |
| `date_accesso_c12_20261227.txt` | Conteggi della lettura dei metadati delle 17:21:58, dopo le copie: tutte le date di accesso per cartella, tipo e split del manifest; il calendario degli array per split (sezione 5); i file dei due elenchi; i file con accesso prima del 28/11; il confronto con la lettura del 26/12. La lettura è di `../decisione3_20261216/strumenti/letture_decisione3_20261216_e.sh`: il suo sha256, quello del manifest e quelli delle due letture confrontate sono in `sha256_strumenti_c12_20261227.txt`. L'uscita per file della lettura resta sul Mac. La prima versione dello strumento (17:23), usata per i messaggi delle 17:24:23, 17:24:58 e 17:50:04, stampava solo le tre date più vecchie di ogni gruppo; questa uscita è della seconda (18:17), sulla stessa lettura |
| `conteggio_array_c12_20261227.txt` | Conteggio indipendente dalla stessa lettura, senza il manifest e senza il codice di `date_accesso_c12.py`: array per tipo e data, altri file per data. Dà gli stessi totali per data |
| `messaggi_alla_linea3_20261227.txt` | I cinque messaggi di Claude all'operatore della linea 3: 17:07:34, 17:11:03, 17:24:58, la correzione delle 17:50:04 e l'aggiunta delle 18:36:52 |
| `messaggi_al_revisore_c0_20261227.txt` | I due messaggi di Claude alla chat «3- log quadro e conrtrastive», che rivede il recupero C0 di GPT (17:24:23 e 17:29:06) |
| `sha256_strumenti_c12_20261227.txt` | sha256 della copia dello script firmato, dei due elenchi previsti, dello strumento della lettura dei metadati, del manifest e delle due letture usate da `date_accesso_c12.py`, e degli strumenti con le loro copie nel repo |
| `rilettura_c12_20261227.json` | I tre giri di rilettura in sola lettura prima del commit del consuntivo: verificatori, rilievi, trattamento dei rilievi del giro precedente, note ed esito |
| `strumenti/letture_stato_c1c2_20261227.sh` | le letture dello stato prima del primo invio |
| `strumenti/letture_dopo_c12.sh` | le letture dopo ogni job |
| `strumenti/stampa_comandi_c12.sh` | lo stampatore dei comandi: ricontrolla lo sha256 dello script e legge il nome utente di Leonardo da un file locale |
| `strumenti/ssh_finto_c12.sh` | l'ssh finto della prova a secco: non si collega a niente |
| `strumenti/passo3_c12.sh` | il passo 3: letture, copia sul Mac di elenco e log, sha256 sui due lati, controllo |
| `strumenti/controllo_elenco_c12.py` | il controllo dell'elenco sul Mac |
| `strumenti/esito_copia_c12.sh` | l'esito di una copia: letture, copia sul Mac di ricevuta e log, sha256 sui due lati, controllo |
| `strumenti/controllo_ricevuta_c12.py` | il controllo della ricevuta sul Mac |
| `strumenti/prove_controllo_elenco_c12.sh`, `strumenti/prove_controllo_ricevuta_c12.sh` | gli script che rifanno le prove dei due controlli, in una cartella temporanea |
| `strumenti/date_accesso_c12.py` | i conteggi della lettura dopo le copie, sul Mac, nella seconda versione |
| `strumenti/conta_array_c12.sh` | il conteggio indipendente, con `awk` |
| `strumenti/estrai_messaggi_c12.py` | estrae dal registro della sessione di Claude i messaggi fra sessioni: i file dei messaggi inviati e, solo sul Mac, quello dei ricevuti |
| `strumenti/scrivi_rilettura_c12_20261227.py` | scrive `rilettura_c12_20261227.json` dai risultati dei workflow, con le sostituzioni per la riservatezza |
| `strumenti/salva_prove_c12_20261227.sh` | lo script che copia e ripulisce queste prove |

## Il controllo del passo 3

`controllo_elenco_c12.py` confronta l'elenco congelato del job, copiato sul Mac, con l'elenco previsto dalla lettura delle 21:54
del 26/12. Le regole sono quelle della proposta (sezione 4, passo 3):

- una riga fuori dall'elenco previsto, cioè un percorso assente o byte diversi, ferma tutto: codice 1;
- fermano tutto anche, con codice 1:
  - righe malformate;
  - percorsi ripetuti;
  - un ordine diverso da quello dello script (`LC_ALL=C` sul percorso);
  - uno sha256 stampato dal job diverso da quello della copia sul Mac;
- righe previste che mancano: codice 4. I loro percorsi si scrivono solo sul Mac e se ne rileggono i metadati prima della copia;
- elenchi uguali: codice 0, con lo sha256 previsto.

Per tutti e due gli elenchi l'esito è stato «UGUALE», codice 0.

Le otto prove, sei su copie alterate:

| Prova | Alterazione | Esito | Codice |
|---|---|---|---:|
| P0 | nessuna, con lo sha256 previsto come sha256 stampato | uguale | 0 |
| P1 | una riga prevista tolta | sottoinsieme | 4 |
| P2 | una riga in più | fermo | 1 |
| P3 | byte cambiati in una riga | fermo | 1 |
| P4 | una riga ripetuta | fermo | 1 |
| P5 | due righe scambiate | fermo | 1 |
| P6 | nessuna, ma sha256 stampato diverso | fermo | 1 |
| P7 | una riga malformata | fermo | 1 |

## Il controllo dell'esito

`controllo_ricevuta_c12.py` controlla la ricevuta `sha256_copie.txt` contro l'elenco congelato e il log del job:

- una riga per riga dell'elenco, con gli stessi percorsi nello stesso ordine;
- sha256 di 64 cifre esadecimali;
- le righe «COPIATI n GIA_PRESENTI 0 PROBLEMI 0 SU n», «ESITO: COPIA VERIFICATA» e «RICEVUTA … righe n sha256 h», con h
  uguale allo sha256 della ricevuta sul Mac;
- nessuna riga `MANCA`, `DIVERSO`, `CANCELLO` o `ERRORE`;
- lo sha256 dell'elenco uguale a quello passato alla copia.

Per tutte e due le copie: «PROBLEMI: 0».

Le prove usano una ricevuta finta, con sha256 finti costruiti dai percorsi dell'elenco previsto di `emg2pose`, e il log di una
copia riuscita:

- R0, intatte: 0 problemi;
- R1-R8, un difetto alla volta, tutti trovati:
  - una riga tolta;
  - due righe scambiate;
  - uno sha256 non esadecimale;
  - `PROBLEMI 1` nel log;
  - nessuna riga d'esito;
  - lo sha256 della ricevuta nel log diverso;
  - una riga `DIVERSO`;
  - lo sha256 atteso dell'elenco diverso.

Limite: il contenuto delle copie non si rilegge sul Mac. Che ogni copia sia uguale al suo originale lo ha controllato il job, con
`cmp` e con i byte, prima di rinominarla.

## Pulizie

- La radice dello scratch personale è scritta `$SCRATCH`, la cartella di casa sul Mac `~`, la cartella temporanea della sessione
  «(cartella temporanea)», il nome utente di Leonardo «(utente)».
- Tolti gli avvisi di ssh sullo scambio di chiavi e le righe che cominciano con il prefisso di un altro account.
- Dai log di elenco sono tolte le righe per soggetto.
- Nessun certificato e nessun job di altri utenti. Nessun nome di persona, salvo Simone.
- La coda dell'utente mostra il job DELTA della linea di GPT, dello stesso account del progetto.
- Gli strumenti sono copiati com'erano, quindi contengono i percorsi del Mac, con il nome utente del Mac, come già
  `docs/decisioni.md`.
