# Esito di B e prove a secco finali (decisione 3 dello storage), notte del 27/12/2026

Claude, chat «2- new TCN head», operatore dello storage. La catena è quella della voce del 17/12 in `docs/decisioni.md`
(commit `2c334f107a942820749ad2b1e814341c4ecd6934`). Qui ci sono:

- il passo 7, cioè l'esito di `STORAGE-ARCHIVE-FAST-20261216-a1` (job 429667);
- il passo 8, cioè le prove a secco finali di A e di B;
- i consumi dei due job, per il consuntivo del passo 9;
- le prove dei due controlli sul Mac (di A e di B) su copie alterate.

Le prove dei passi 4-6 (esito di A, prova a secco e invio di B) sono in `esito_A_20261226/`, quelle dei passi 2 e 3 in
`riapertura_20261226/`.

## File

| File | Che cosa |
|---|---|
| `attesa_esito_B_righe_20261227.txt` | l'attesa dell'esito di B sul Mac, dalle 23:45:39 del 26/12 alle 00:05:45 del 27/12: stato del job ogni 5 minuti, fino a `COMPLETED` (codice 0:0) |
| `letture_esito_B_20261227_0006.txt` | `letture_esito_B_20261227.sh` alle 00:06. Contiene: sacct del job, coda dell'utente, righe e righe di problema del log, riepilogo, ricevuta, righe e sha256 del manifest delle copie, file della cartella del tentativo, quote di FAST e WORK |
| `log_B_429667_20261227.txt` | il log del job, intero |
| `ricevuta_B_429667_20261227.txt` | la ricevuta del tentativo, intera: percorsi di cartella e dell'elenco congelato, nessun percorso di array |
| `sintesi_manifest_B_20261227.txt` | controllo indipendente sul Mac della ricevuta, dell'elenco scelto e del manifest delle copie (vedi sotto), con l'ora d'esecuzione: `PROBLEMI: 0` |
| `prove_copie_alterate_20261227.txt` | prove dei due controlli sul Mac, di A e di B, su copie alterate in una cartella temporanea: per ogni prova, i difetti introdotti e i problemi trovati (vedi sotto) |
| `sha256_copia_prove_B_20261227.txt` | confronto degli sha256 della copia sul Mac con l'originale su Leonardo: cartella delle ricevute (3 file) e log, valori uguali; sha256 dell'elenco congelato copiato |
| `dryrun_finale_A_20261227_0008_login07.txt` | prova a secco finale di A, 00:08:18-00:09:45: 39 voci `ARCHIVIATA` con l'elenco dei file uguale al manifest della copia, file unico `COPIATO`, nulla da copiare |
| `dryrun_finale_B_20261227_0008_login07.txt` | prova a secco finale di B, 00:08:18-00:08:53: 6.576 presenti, nulla da copiare, nessun problema su sorgenti e destinazioni |
| `sacct_consumi_A_B_20261227.txt` | `sacct` dei due job: nodo, CPU, memoria chiesta e massima, durata, secondi-core, tempo di CPU |
| `sha256_strumenti_20261227.txt` | sha256 dei quattro strumenti di questa cartella, con le copie nel repo. Gli sha256 di `sshl.sh`, `aspetta_esito_job.py`, dello stampatore, della sintesi di A e dello script delle riletture sono in `esito_A_20261226/sha256_script_e_strumenti_20261226.txt` |
| `rilettura_esito_B_20261227.json` | seconda rilettura in sola lettura, prima del commit, della voce completa, del consuntivo e di queste prove |
| `strumenti/letture_esito_B_20261227.sh` | le letture delle 00:06 |
| `strumenti/sintesi_esito_B_20261227.py` | il controllo indipendente sul Mac |
| `strumenti/prove_copie_alterate_20261227.sh` | lo script che rifà le prove su copie alterate |
| `strumenti/salva_prove_esito_B_20261227.sh` | lo script che ha copiato e ripulito queste prove |

La seconda rilettura la scrive `esito_A_20261226/strumenti/scrivi_rilettura_esito_A_20261226.py`, lo stesso script della prima.

## Il controllo indipendente sul Mac

Sono copiati sul Mac:

- la cartella delle ricevute di B (`storage_archive_fast_20261216`: ricevuta, elenco scelto, manifest delle copie);
- il log;
- l'elenco congelato del job 106486, con lo sha256 della ricevuta.

Lì `sintesi_esito_B_20261227.py` controlla:

- sha256, righe e byte dell'elenco congelato uguali a quelli della ricevuta e a quelli firmati (sha256 `e389ac1f…`, 24.579 righe,
  52.510.454.365 byte);
- l'elenco scelto è la selezione dell'elenco congelato secondo la regola della ricevuta, nello stesso ordine:
  - i file `data_int16.npy` e `pose_200hz_f16.npy`;
  - tranne quelli di `kaifosh`;
- file e byte dell'elenco scelto uguali a quelli della ricevuta e a quelli firmati (6.576 file, 37.094.420.418 byte);
- la prima riga della ricevuta: il job 429667, con il commit e lo sha256 dello script firmati;
- il manifest delle copie ha:
  - lo sha256 scritto nella ricevuta;
  - una riga per file scelto, con gli stessi percorsi nello stesso ordine;
  - sha256 di 64 cifre esadecimali e nessun percorso ripetuto;
- la ricevuta dice «esito: COMPLETA (codice 0)», 0 problemi, copie presenti uguali ai file e ai byte scelti.

Quando, dal registro della sessione: la prima volta alle 00:07:37, dopo l'esito di B e prima delle prove a secco finali.
`sintesi_manifest_B_20261227.txt` è l'uscita delle 00:46:04, con i controlli dei valori firmati e della riga del job, aggiunti
dopo la seconda rilettura.

Limite: il manifest contiene gli sha256 delle copie su FAST. Il confronto con le sorgenti l'ha fatto il job, con `cmp`, durante la
copia (riga «copiati e verificati» della ricevuta); sul Mac non si rilegge nessun array.

L'elenco scelto, il manifest delle copie e l'elenco congelato non entrano nel repo: contengono i percorsi dei singoli array, con i
nomi delle sessioni. Restano sul Mac, in `~/wearusfm_local/scratch_plan_20261210/riapertura_20261226/esito_B_429667/`, e su
Leonardo, in `$WORK/wearusfm_runs/results/storage_archive_fast_20261216/run_429667/` e
`$WORK/data/processed_stale_from_scratch_20261216/`.

## Prove su copie alterate

`prove_copie_alterate_20261227.sh` copia in una cartella temporanea le ricevute, i manifest, gli elenchi e i log arrivati sul
Mac. Introduce i difetti e riesegue i due controlli; alla fine cancella la cartella. Le copie sul Mac non si toccano e non c'è
nessun accesso a Leonardo.

| Prova | Difetti | Problemi trovati |
|---|---|---|
| A 0 | nessuno | 0 |
| A 1 | 4: riga dei conteggi tolta da una ricevuta; un doppio che rimanda a un file non copiato; 7.378 byte nella ricevuta del file unico; una riga in più in un `.source.sizes` | 10 |
| A 2 | 2: un gemello che rimanda a una copia d'archivio assente dal log; una riga `voce … DA COPIARE` tolta dal log | 7 |
| A 3 | 3, per i controlli aggiunti dopo la seconda rilettura: un nome di voce ripetuto nel log, il job sbagliato in una ricevuta, lo sha256 di una copia d'archivio cambiato nel log | 6 |
| B 0 | nessuno | 0 |
| B 1 | 2: una riga tolta dal manifest delle copie e una dall'elenco scelto | 7 |
| B 2 | 2, per i controlli aggiunti dopo la seconda rilettura: il job sbagliato nella ricevuta; una riga in più nell'elenco congelato, con la ricevuta aggiornata, quindi coerenti fra loro ma diversi dai valori firmati | 2 |

Ogni difetto compare almeno una volta fra i problemi trovati. Il file riporta gli sha256 dei due controlli provati: sono quelli
degli strumenti nel repo.

## Pulizie

- Nelle prove la radice dello scratch personale è scritta `$SCRATCH` e la cartella di casa sul Mac `~`.
- Il nome utente di Leonardo, che compare nella colonna del proprietario di `ls -la`, è scritto «(utente)».
- Tolti gli avvisi di ssh sullo scambio di chiavi e le righe che cominciano con il prefisso di un altro account. Nel log nessuna
  riga è stata tolta.
- Nessun certificato e nessun job di altri utenti. Il solo dato del certificato è l'ora di scadenza, nelle righe dell'attesa.
- Nelle prove nessun nome di persona.
- La coda dell'utente mostra anche il job DELTA della linea di GPT, dello stesso account del progetto.
- Gli strumenti sono copiati com'erano, quindi contengono i percorsi del Mac, con il nome utente del Mac, come già
  `docs/decisioni.md`. Il nome utente di Leonardo lo leggono da un file locale fuori dal repo.
