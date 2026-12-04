# Rinfresco di `$SCRATCH` previsto per il 03/12/2026: preparato e NON proposto per il lancio

Claude, 04/12/2026. Richiesta di Simone: «Sì, preparalo» (alla domanda «Preparo il rinfresco di SCRATCH del 03/12 per la tua firma?»).
Nessun job inviato, nessuna scrittura su Leonardo: solo letture.

## 1. Esito in breve

Il giro era pronto (comando provato a secco, nessuna interferenza con i job in coda). Uno dei revisori ha però trovato che la
documentazione CINECA **sconsiglia espressamente l'uso di `touch` «o metodi simili» per allungare la conservazione dei file su
`$SCRATCH`**, lo dichiara monitorato e prevede restrizioni fino al ban; l'avviso di attivazione della pulizia su Leonardo dice che
modificare di proposito le date di accesso per aggirare la regola è proibito. L'ho ricontrollato io sulle pagine originali, parola per
parola (§2). Il job `refresh_scratch` fa esattamente questo. **Non lo propongo per il lancio e non lo invio.** La regola firmata D9
(«rinfresco ogni 21 giorni», `docs/decisioni.md`) poggiava su un'informazione non verificata; va riesaminata da Simone.

Tempi: nel perimetro nessun file letto oggi ha più di 40 giorni con nessuna delle tre date (per `data/processed` valgono il campione
e il registro del giro del 12/11, vedi §9). Le prime scadenze: **dal 15/12** per i 110 file di `finetune15_20261105` se conta la data
di modifica (70 file del 05/11, 40 del 06/11; accesso e cambio di stato del 02/12, quindi 11/01 se conta l'accesso); **22/12** per
tutto ciò che non è stato letto dopo il giro del 12/11.

## 2. Che cosa dicono le fonti CINECA

Lette il 04/12/2026. Le frasi sono controllate parola per parola sul testo delle pagine con `scripts/check_quotes.py`
(`citazioni_cineca.json`, esito `citazioni_cineca_esito_20261204.txt`: 20 su 20 trovate). Stato: **raccolto, non firmato da Simone**
(`docs/fatti_da_verificare.md`, riga 29).

Guida «File Systems and Data Management», https://docs.hpc.cineca.it/hpc/hpc_data_storage.html

- `$SCRATCH` è temporanea e personale: «It is user specific (not project specific).»
- Criterio: «On this area, a periodic cleaning procedure could be applied, with a normal retention time of 40 days: files are daily
  cancelled by an automatic procedure if not accessed for more than 40 days.» La regola è scritta sull'**ultimo accesso**; la tabella
  riassuntiva della stessa pagina dice «files older than 40 days are deleted». Quale data del file system usi la procedura non è scritto.
- Registro delle cancellazioni: «In each user's home directory ($HOME) a file lists all deleted files for a given day.» (file `CLEAN_<aaaammgg>.log`).
- `touch`: «Users are warned against using "touch" commands or similar methods to extend the retention of files beyond the 40-day
  limit. The use of such "improper" procedures will be monitored, and users will be subject to various degrees of restrictions up to
  a ban».
- `$WORK`: «The default quota is 1 TB per project, but extensions can be considered by the Help Desk if motivated.» I file restano
  fino a sei mesi dopo la fine del progetto.
- `$FAST` (solo Leonardo): area **permanente** di progetto, come `$WORK` per la durata; «The fixed quota is 1 TB per project, and due
  to the total dimension of the storage, extensions cannot be considered.»
- `$DRES`: area permanente da chiedere al supporto («You need to explicitly ask for this kind of resource»); «compute nodes cannot
  access to data in $DRES.»

Avviso «FINAL REMINDER: activation of the automatic cleaning procedure for Leonardo SCRATCH area»,
https://www.hpc.cineca.it/newsletter/final-reminder-activation-of-the-automatic-cleaning-procedure-for-leonardo-scratch-area-2/

- Pulizia attiva sullo SCRATCH di Leonardo «starting from next Monday, October 7th» (l'anno non è sulla pagina; il 7 ottobre era un
  lunedì nel 2024).
- «All the different areas (i.e. HOME, PUBLIC, WORK, FAST) will not be affected by this procedure».
- «Please do not leave important data on SCRATCH for more than 40 days.» I dati da tenere vanno spostati fuori dal cluster oppure su
  WORK o FAST, con il datamover o con un job sulla partizione seriale.
- «Deliberately modifying file access times to bypass the retention policy may impact other users negatively and is highly prohibited.»

Partizione seriale, https://docs.hpc.cineca.it/hpc/leonardo.html: `lrd_all_serial`, 4 ore, 4 core, 30.800 MB, «Budget Free».

**Differenze con quello che avevamo scritto.** `CLAUDE.md` dice che `$FAST` ha la «cancellazione automatica a 40 giorni»: per la
guida e per l'avviso `$FAST` non è toccata dalla pulizia. `docs/decisioni.md` (righe 1035-1050) e la memoria del progetto dicevano
che il purge conta «dalla data di modifica (informazione di Simone, non verificata)»: la guida parla di ultimo accesso.

## 3. Che cosa si osserva nella nostra area (letture del 04/12, 17:31-18:07)

- **Messaggio del giorno di Leonardo** (righe 36-37): «The automatic cleaning procedure for $SCRATCH is active. Each day all files
  older than 40 days will be removed.»
- **Registri della pulizia in `$HOME`:** quattro file, `CLEAN_20260424.log` (6.272 righe), `CLEAN_20260518.log` (32.246),
  `CLEAN_20260529.log` (346.147), `CLEAN_20260617.log` (256.706): 641.371 righe in tutto, nessuna sotto il perimetro del progetto
  (riguardano quindi altre cartelle di `$SCRATCH`: deduzione, i percorsi non li ho letti). Dopo il 17/06/2026 nessun registro. I
  file li ho letti solo per contare le righe e quelle del perimetro.
- **File oltre i 40 giorni ancora presenti:** tre file alla radice di `$SCRATCH` con accesso e cambio di stato del 23/09/2026
  (72 giorni) e due file di un'altra cartella con tutte e tre le date al 29/09/2026 (66 giorni). La pulizia quindi non passa ogni
  giorno su tutto; la cadenza reale non è documentata. In primavera ha cancellato file dell'utente in quattro giorni fra il 24/04
  e il 17/06.
- **Date nel perimetro** (`letture_leonardo_3_20261204.txt`, `letture_leonardo_4_20261204.txt`):

| Bersaglio | File | Link | Data di modifica più vecchia | Accesso più vecchio | Cambio di stato più vecchio |
|---|---|---|---|---|---|
| `data/raw` | 93.551 | 0 | 12/11 (tutti) | 12/11 (tutti: nessuno letto dopo il giro) | 12/11 |
| `data/processed` | 133.754 | 0 | 12/11 nel campione | fra 12/11 e 29/11 nel campione | 12/11 nel campione |
| `data/external_benchmarks` (SEEDS) | 5.881 | 0 | 18/11 | 02/12 | 18/11 |
| `wearusfm_runs` | 13.865 | 0 | 05/11 | 12/11 | 12/11 |
| `external` | 96 | 0 | 12/11 | 12/11 | 12/11 |
| **Totale** | **247.147** | **0** | | | |

  Per `data/raw` le date vengono dalla lettura delle 17:31 (una passata completa); per `data/processed` da un campione di cinque file
  per voce (65 file): la passata completa era troppo lenta per il nodo di login. I file con modifica anteriore al 12/11 sono 110,
  tutti in `wearusfm_runs/results/finetune15_20261105` (letti alle 17:55 con `find ! -newermt`), copiati il 02/12 con `rsync -a`,
  che conserva la data di modifica: 70 del 05/11 e 40 del 06/11, tutti con accesso e cambio di stato del 02/12 (lettura delle 18:06).
- **Le letture aggiornano la data di accesso:** i file di SEEDS scaricati dal 18/11 hanno accesso minimo 02/12 (giorno della verifica
  dei checksum); nei dati processati i file letti dai job hanno accesso al 19, 22 o 29/11. I dati in uso restano quindi «acceduti»
  per il normale lavoro, senza alcun `touch`.

## 4. Spazio (unità binarie; `lfs quota`, 04/12 alle 17:47)

| Area | Usato | Quota | Libero | Note |
|---|---|---|---|---|
| `$WORK` (progetto 20147512) | 899,5 GiB | 1 TiB | **124,5 GiB** | 1.010.383 file; il 02/12 alle 15:52 erano 994,5 GiB usati |
| `$FAST` (progetto 22147512) | 975,2 GiB | 1 TiB | 48,8 GiB | 6.069.575 file; quota fissa |
| `$SCRATCH` (utente, tutti i lavori) | 2,235 TiB | nessuna | | 954.724 file |

Dimensioni del perimetro del progetto su `$SCRATCH` (`du -s`, `letture_leonardo_5_20261204.txt` e `letture_leonardo_5b_20261204.txt`):

| Voce | GiB |
|---|---|
| `data/raw` | 1.119,7 |
| `data/processed` | 363,9 |
| `data/external_benchmarks` (SEEDS) | 55,6 |
| `wearusfm_runs` | 374,3 |
| `external` | 0,004 |
| **Totale** | **1.913,6** (1,87 TiB dei 2,235 dell'utente) |

`data/raw`: emg2pose 431,0; emg2qwerty 287,2; ninapro 171,1; hyser 142,8; kaifosh 31,1; camargo2021 22,6; putemg 9,8; grabmyo 9,4;
camargo2021_emg_only 5,9; epn612 5,1; capgmyo 2,7; neurorvq_checkpoint 0,95.
`data/processed`: emg2qwerty 149,0; emg2pose 91,4; hyser 71,2; kaifosh 13,7; emg2pose_pose 12,0; ninapro_db10 8,6; ninapro_db2 4,6;
ninapro_db6 4,2; zhang2026 2,7; ninapro_db7 2,2; ninapro_db8 1,8; ninapro_db3 1,2; ninapro_db4 1,2.
`wearusfm_runs`: `results` 160,1; `runs` 118,4; `diag` 30,2; `pilot_obiettivi_20261024` 20,2; `readout_canale_20261023` 10,1;
`pilot_posa_20261026` 9,7; `temponet_db8` 9,0; `temponet_emg2pose` 6,3; il resto 10,3.

## 5. Che cosa esiste solo su `$SCRATCH` (dal registro e dalla memoria; riletti oggi solo i cinque link del 02/12)

- Cinque cartelle di risultati spostate il 02/12 (`contrastive_targets_20261118`, `contrastive_common_diagnostics_20261118`,
  `contrastive_preflight_20261118_bf16`, `..._mmap`, `finetune15_20261105`): 16,7 GiB, 609 file; su `$WORK` c'è un link per ciascuna
  (riletti oggi). Sono le prime esposte se conta la data di modifica (dal 15/12 per `finetune15_20261105`).
- Feature di sonda di ottobre in `results/passo6`: 18,1 GiB, spostate il 06/11, link da `$WORK` (non riletti oggi).
- Grezzi: copia unica dal 04/10 per sette dataset (252,6 GiB); emg2pose, emg2qwerty e Hyser sono stati scaricati direttamente lì.
  Sono dati pubblici, riscaricabili dal nodo di login o dal datamover (giorni).
- Processato grande e cache: rigenerabili dai grezzi o dai checkpoint, con calcolo.
- Uscite dei job dal 27/11 («le prossime cose salvale su scratch») e cartelle di run: da classificare linea per linea; non l'ho fatto.
- `results/consolidation_long_20261105` (19,6 GiB) ha già una copia verificata su `$WORK` dal 07/11.

## 6. Strade conformi alle regole (proposta, decide Simone)

1. **Sospendere i giri con `touch`** (03/12 e 24/12 della regola D9). Riprenderli solo con un consenso scritto di CINECA.
2. **Riportare su `$WORK` ciò che è unico e non rigenerabile**, finché c'è spazio: le cinque cartelle del 02/12 e le feature di
   `passo6` fanno 34,8 GiB su 124,5 liberi. Job CPU di copia con verifica sha256, come quello del 02/12 in senso inverso; va
   concordato con chi ha cancelli sullo spazio libero di `$WORK` (linea 1: almeno 30 GiB).
3. **Chiedere al supporto CINECA un'estensione motivata della quota di `$WORK`** (la guida dice che può essere presa in
   considerazione), dimensionata su ciò che deve restare per la durata del progetto. La richiesta la manda Simone; il testo con
   le dimensioni lo preparo su richiesta.
4. **Lasciare su `$SCRATCH` solo dati di lavoro rigenerabili o riscaricabili**, sapendo che quelli non letti per 40 giorni possono
   sparire, e tenere scritta la procedura per riottenerli.
5. `$FAST` è permanente e ha 48,8 GiB liberi: utile per poco.

## 7. Preparazione tecnica del giro (conservata, non proposta)

- Script: `scripts/slurm/refresh_scratch.sbatch`, sha256 `5ad03da2fe8c79174840a23012fee0bf6ecd79f491f198841b662f67cf20e750`, uguale a
  `origin/main` e all'invio del 12/11. Non cancella e non scrive contenuti: `find`, `touch -c` e conteggi (`wc`, `sort`, `head`).
  Il commento in testa dice `touch -c -h`, il codice usa `find -L` con `touch -c` (segue i link); oggi sotto i cinque bersagli
  non c'è nessun link.
- Giro del 12/11 (job 64280872): `COMPLETED 0:0`, 32 min 36 s, 2 CPU, 240.476 file, 0 problemi. Giro del 15/10 (60643323): 15 min 9 s.
- Varianti provate a secco con ssh finto e registro temporaneo (`prova_secco/`): A = come il 12/11 con log su `$SCRATCH`; B = A più
  i cinque bersagli espliciti (aggiunge `data/external_benchmarks`, fuori dal perimetro storico).
- `sbatch --test-only` della variante B alle 17:36 (nessun job creato): «sbatch: Job 66202735 to start at 2026-12-05T21:23:46 a using
  2 processors on nodes login08 in partition lrd_all_serial» (testo com'è uscito, riletto nella trascrizione della sessione: non
  c'è un file). Partizione seriale alle 17:44: 60 job in esecuzione, 138 in attesa.
- Interferenze: in coda solo i tre training `CONTRAST-LONG-*-5000-20261203` (in attesa alle 17:48), il cui codice controlla i file per
  contenuto (byte e sha256), non per data. Si fermerebbero invece i job che confrontano le date degli ingressi prima e dopo dentro lo
  stesso job (estrazioni, lettori, preflight: elenco nel rapporto `rapporti_agenti/04_altre_linee.json`, rilievo R-4).

## 8. Verifiche

Workflow `wf_2542e873-eed`: quattro revisori in sola lettura (codice della linea 3, altre linee e registri, script e comando, fonti
CINECA) e una controprova avversaria sull'unico rilievo bloccante, che l'ha confermato. Rapporti in `rapporti_agenti/`.
Ricontrollato da me: le 20 citazioni sulle pagine originali; registri `CLEAN_*`, messaggio del giorno, quote, link e date con letture
mie su Leonardo; assenza di link sotto i bersagli (chiude i rilievi sui link); provenienza dei 110 file con data di modifica vecchia.
Prima del commit un revisore ha riletto la nota e le voci di registro contro le fonti (circa 115 affermazioni): dieci imprecisioni
minori, corrette; nessun numero sbagliato.

## 9. Non verificato

- Quale data usi davvero la procedura (accesso, modifica o cambio di stato) e con quale cadenza passi.
- Date complete di `data/processed` (solo campione).
- Classificazione «unico / rigenerabile» di `wearusfm_runs` oltre alle voci del §5.
- Se CINECA abbia già rilevato i tre giri fatti (01/10, 15/10, 12/11).

## 10. File

- `letture_leonardo_{3,4,5}.sh` e `letture_leonardo_{3,4,5}_20261204.txt`: letture su Leonardo, senza nomi di altri lavori.
- `letture_leonardo_2_data_raw_20261204.txt`: la riga di `data/raw` della lettura delle 17:31, fermata dopo il primo bersaglio.
- `letture_leonardo_5b_20261204.txt`: dimensione di `data/processed/emg2pose` (riletta da sola), cartelle con file modificati
  prima del 12/11 e date dei 110 file di `finetune15_20261105`.
- `citazioni_cineca.json`, `citazioni_cineca_esito_20261204.txt`: citazioni e controllo parola per parola.
- `prova_secco/`: i due comandi remoti della prova a secco.
- `rapporti_agenti/`: i cinque rapporti del workflow.
