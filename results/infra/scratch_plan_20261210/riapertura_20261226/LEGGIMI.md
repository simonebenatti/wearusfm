# Ripresa della catena firmata il 17/12 (decisione 3 dello storage), sera del 26/12/2026

Claude, chat «2- new TCN head», operatore dello storage. La catena è quella della voce del 17/12 in `docs/decisioni.md`
(commit `2c334f107a942820749ad2b1e814341c4ecd6934`): alla riapertura riparte senza una nuova richiesta di via. Il passo 1 (voce
pubblicata) è del 17/12; qui ci sono il passo 2 (prova a secco di A) e il passo 3 (invio di `STORAGE-ARCHIVE-20261216-a1`).

## File

| File | Che cosa |
|---|---|
| `letture_20261226_2105.txt` | `letture_firma_20261217.sh` alle 21:05: coda dell'utente, job dal 16/12 alle 19:00, quote di WORK e FAST, `saldo -b`. Tolta la riga del saldo di un altro account |
| `avvisi_cineca_ultimi_20261226_2106.json` | gli ultimi dieci avvisi del sito CINECA HPC alle 21:06 (titolo, date, collegamento); nessuna pagina del personale fra questi |
| `avvisi_leonardo_controllo_20261226.txt` | i due avvisi su Leonardo dopo il 18/12: titolo, date, collegamento, numero di parole. Il testo non è copiato |
| `motd_estratto_e_clean_20261226_2106.txt` | le righe del messaggio del giorno sulla pulizia di `$SCRATCH`, sulla versione di SLURM e sugli avvisi; data e nome dei registri `CLEAN_*` |
| `dryrun_login_A_20261226_2106_login01_scaduta.txt` | prima prova a secco di A, su login01: fermata da `timeout 900` (codice 124) dopo la prima delle 39 voci |
| `dryrun_login_A_20261226_2123_login07.txt` | seconda prova a secco di A, su login07, 21:23:30-21:33:03: uscita 0, riepilogo atteso |
| `confronto_voci_A_20261216_20261226.txt` | le 39 righe delle voci della prova del 16/12 alle 19:21 e di quella delle 21:23: identiche |
| `coda_prima_invio_A_20261226_2133.txt` | coda dell'utente alle 21:33:33, subito prima dell'invio: un job attivo, in attesa |
| `comandi_stampati_20261226_2110.txt` | `stampa_comandi.sh` della proposta, alle 21:10 |
| `comando_invio_A_a1_20261226.txt` | il comando eseguito: la riga `-a1` stampata, con la sola aggiunta di `--ssh` (confronto con `cmp`: uguali) |
| `invio_A_a1_20261226.txt` | uscita del submitter comune e righe del ledger per `STORAGE-ARCHIVE-20261216-a1` |
| `stato_job_426432_20261226_2136.txt` | stato del job 426432 alle 21:36 e ultime righe del suo log (autotest in corso) |
| `certificato_validita_20261226.txt` | intervallo di validità del certificato ssh nell'agente sul Mac, nient'altro del certificato |
| `attesa_coda_vuota_righe_20261218_20261226.txt` | righe dell'attesa della coda vuota del 18/12, dall'ultimo avvio (19:49:47) alla fine del file (22:04:55 del 18/12) |
| `sha256_script_e_strumenti_20261226.txt` | sha256 di A e B e degli strumenti usati, con le copie già nel repo |
| `rilettura_riapertura_20261226.json` | rilettura in sola lettura prima del commit: due verificatori, rilievi e note |
| `strumenti/salva_prove_riapertura_20261226.sh` | lo script che ha copiato e ripulito queste prove |
| `strumenti/scrivi_rilettura_riapertura_20261226.py` | lo script che ha scritto la rilettura dal risultato dei verificatori |

Nell'intestazione di `comando_invio_A_a1_20261226.txt` il file `riapertura_20261226/comandi_stampati_2110.txt` è la copia locale
sul Mac (`~/wearusfm_local/scratch_plan_20261210/riapertura_20261226/`); nel repo è `comandi_stampati_20261226_2110.txt`.

## Pulizie

- Nelle prove la radice dello scratch personale è scritta `$SCRATCH`, la cartella di casa sul Mac `~`.
- Tolti gli avvisi di ssh sullo scambio di chiavi.
- Nessun certificato, nessun job di altri utenti, nessun nome di persona.
- Dei due avvisi CINECA su Leonardo il testo non è copiato.
- Gli strumenti sono copiati com'erano, come quelli delle cartelle precedenti: contengono i percorsi del Mac. Il nome utente
  di Leonardo lo leggono da un file locale fuori dal repo.

## Strumenti

Tutti identici alle copie già nel repo (stessi sha256, nel file degli sha256):

- `attesa_20261212/strumenti/sshl.sh`;
- `firma_20261217/strumenti/letture_firma_20261217.sh`;
- `stato_20261214/strumenti/coda_utente_remoto.sh`;
- `attesa_20261218_sera/strumenti/leggi_avviso_20261218_sera.py`;
- `attesa_20261212/strumenti/aspetta_esito_job.py`.

L'attesa dell'esito di A gira sul Mac: `aspetta_esito_job.py 426432 … --ogni 5 --scadenza 2026-12-27T09:00:00`.
