# Stato del 14/12/2026: `-a1` cancellato dal sistema, secondo tentativo `-a2` autorizzato

Campagna `infra_storage_20261210` (ritorno da `$SCRATCH` a `$WORK` di nove cartelle; pacchetto firmato da Simone l'11/12,
`docs/decisioni.md`). Seguito di `../attesa_20261212/LEGGIMI.md`.

## Che cosa è successo

- **Mattina.** L'attesa in background è uscita alle 09:04:47 alla scadenza che le avevo dato, senza letture: dal 12/12 alle
  07:22 nell'agente ssh non c'era un certificato valido. Nessun contatto con Leonardo.
- **Pomeriggio.** Con il certificato rinnovato, letture in sola lettura fra le 17:16 e le 17:25:
  - il job di copia `STORAGE-RESTORE-COPY-20261210-a1` = 66835079 è partito il 12/12 alle 13:17:04, un minuto dopo il rientro
    dei due nodi seriali, ed è stato cancellato dall'amministratore del sistema dopo 40 secondi (`CANCELLED by 0`), insieme
    ad altri nove job della partizione;
  - non ha scritto nulla: niente log, niente ricevute, le nove voci su `$WORK` sono ancora link, 120,9 GiB liberi;
  - la partizione seriale ora funziona (60 job in esecuzione alle 17:17).
- **Decisione.** La firma dell'11/12 (punto 8) dice che dopo un'interruzione del sistema ci si ferma e si torna da Simone.
  Simone ha autorizzato il secondo tentativo `STORAGE-RESTORE-COPY-20261210-a2`: testo in `docs/decisioni.md`, voce del 14/12.

## File di questa cartella

| File | Che cos'è |
|---|---|
| `attesa_20261212_14.txt` | Le righe scritte dall'attesa in background dal 12/12 alla lettura finale delle 17:18 del 14/12 |
| `agente_ssh_20261214.txt` | Lettura locale delle 09:25: agente ssh vuoto, nessuna connessione condivisa aperta |
| `certificato_20261214.txt` | Lettura locale del pomeriggio: fino a quando vale il certificato (nessun seriale, nessuna chiave) |
| `esito_copia_66835079_20261214_1717.txt` | Stato del job (`sacct`), coda, log e ricevute assenti, le nove voci, quota |
| `stato_seriale_20261214_1717.txt` | Nodi e partizione seriale, conteggi della coda, storia dei due nodi dall'11/12, riga del job |
| `cancellati_seriale_20261212_1317.txt` | Conteggi per stato dei job della partizione presenti fra le 13:10 e le 13:30 del 12/12 |
| `passo1_dryrun_login_20261214_1722.txt` | La prova a secco firmata rifatta sul login prima del secondo tentativo: nove «DA COPIARE» |
| `avvisi_cineca_20261214.txt` | Avvisi pubblici di CINECA che nominano Leonardo, riletti alle 17:24 |
| `prova_controlla_esito_20261214.txt` | Prova del controllo dell'esito nella versione di oggi: 44 casi come attesi, 0 no |
| `strumenti/` | Gli strumenti nuovi o cambiati oggi (vedi sotto) |

Note sulle letture:

- in `cancellati_seriale_20261212_1317.txt` gli identificativi numerici degli altri utenti sono tolti (resta il conteggio).
  L'intestazione `@@PARTITI_PER_MINUTO` dice «fra le 13:10 e le 13:30», ma il filtro prende i job partiti fra le 13:00 e le
  13:59 (prime 25 righe);
- la selezione di `sacct` con inizio e fine prende i job presenti nell'intervallo in qualunque stato: lo stato stampato è
  quello finale, raggiunto anche dopo le 13:30;
- la prova a secco è passata da una connessione ssh condivisa aperta da un'altra sessione, che si è chiusa a fine comando
  (una riga in più su stderr, riportata in testa al file); l'uscita è completa.

## Strumenti

| File | Che cosa fa |
|---|---|
| `strumenti/stato_seriale_remoto.sh` | Lettura in sola lettura di nodi, partizione, conteggi della coda e storia dei nodi |
| `strumenti/conta_cancellati_remoto.sh` | Conteggi per stato dei job della partizione attorno alle 13:17 del 12/12 (nessun nome) |
| `strumenti/leggi_validita_cert.py` | Lettura locale della validità del certificato nell'agente |
| `strumenti/leggi_agente_ssh.sh`, `strumenti/leggi_avvisi_cineca.py` | Agente ssh locale; pagina pubblica degli avvisi |
| `strumenti/controlla_esito_copia.py` | Controllo dell'esito della copia. Rispetto alla versione del 12/12 legge la partizione attesa dalla variabile `PARTIZIONE_ATTESA` (predefinita `lrd_all_serial`, quella firmata) |
| `strumenti/prova_controlla_esito.py` | La sua prova (44 casi); va lanciata dalla radice del worktree; l'esito del 06/11 lo prende da `../attesa_20261212/strumenti/` |

Gli altri strumenti (`aspetta_esito_job.py`, `esito_copia_remoto.sh`, `sshl.sh`, le loro prove) non sono cambiati e restano in
`../attesa_20261212/strumenti/`.

La variabile `PARTIZIONE_ATTESA` viene da un'alternativa preparata la mattina sul Mac (la stessa copia su `boost_usr_prod`),
mai proposta a Simone, non firmata e non usata: la partizione seriale funziona.
