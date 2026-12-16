# Decisione 3 dello storage, 16/12/2026: guida ai file

Claude, operatore dello storage. Questa cartella risponde alla richiesta di Simone del 16/12 (punti 1-6). **Nessun job è stato
inviato. Le uniche letture fatte sul cluster sono state in sola lettura e solo sui metadati.** Gli scambi firmati l'11/12 restano
distinti: aspettano la coda di Simone vuota.

## Da leggere per primi

- **`PROPOSTA.md`**: la proposta unica da firmare (punto 3). Contiene A (archivio su `$WORK`), B (array di test su `$FAST`), la
  catena operativa, gli elenchi, gli hash, le risorse, il preventivo e il testo da firmare.
- **`../../../../docs/reviews/claude_review_storage_decisione3_20261216.md`**: la review del parere di GPT (punto 1), con la
  simulazione aggiornata (punto 2).
- **`salvaguardia_ingressi.md`**: il piano di salvaguardia degli ingressi delle linee 2 e 3 fino alla fine del progetto, il
  07/01/2027 (punto 4).
- **`richiesta_cineca_20261216.md`**: la bozza della richiesta a CINECA, non inviata (punto 5).

## Script e comandi

| File | Che cosa |
|---|---|
| `../../../../scripts/slurm/archive_scratch_to_work.sbatch` | A; sha256 `6211dbed57d4c6476d9776b316b5f3e6882608e49323278b6f3dec145ea9fb7e` |
| `../../../../scripts/slurm/archive_stale_arrays_to_fast.sbatch` | B; sha256 `05379c60e389588c8f468b0a227729e02a8ee078c903b9c28a19bce822bdfdfd` |
| `stampa_comandi.sh` | stampa, senza eseguirli, i comandi di A e B dopo aver controllato sha256 e commit dei due script |
| `prova_invio_secco.py` | prova a secco degli invii: esegue i comandi stampati con il submitter vero, un ssh finto e un registro temporaneo, con bash e con zsh. Uscita in `prova_invio_secco_20261216.txt`: 107 controlli riusciti, 0 falliti; registro comune invariato |
| `comandi_stampati_20261216.txt` | i comandi stampati da `stampa_comandi.sh` dopo il commit `e9c1a9dc` dei due script |
| `autotest_mac_A_20261216.txt`, `autotest_mac_B_20261216.txt` | autotest sul Mac con bash 3.2: 270 e 77 controlli riusciti, 0 falliti |
| `dryrun_login_A_20261216.txt`, `dryrun_login_B_20261216.txt` | prove a secco sul nodo di login, in sola lettura (18:25 e 18:33) |

- **B, ultimo ritocco.** Dopo la prova a secco delle 18:33 B è cambiato in un solo punto: dopo la rinomina controlla tipo e byte,
  non più il contenuto, che ha già confrontato prima. L'autotest delle 18:35 è sullo sha256 finale. La prova a secco del passo 5
  della catena si rifà comunque con lo script firmato.
- **`../../../../scripts/slurm/archive_runs_to_work.sbatch`** è una bozza superata, non committata e non usata.

## Elenchi

| File | Che cosa |
|---|---|
| `voci_archivio.md` (da `tabella_voci.py`) | le 39 voci di A, con regola, file, byte e GiB da copiare secondo i gemelli |
| `elenco_file_runs_e_copie.tsv` | file per file le cartelle di `runs/` e le piccole copie (569 righe: 405 scelti, 83 delle piccole copie, 81 `.pt` esclusi) |
| elenco congelato del job 106486 | su `$WORK` (`data/processed_stale_from_scratch_20261216/elenco_congelato.tsv`, sha256 `e389ac1f…a394`): contiene i nomi delle sessioni e non entra nel repo; B lo controlla per sha256, righe e byte |

## Numeri e letture (solo conteggi; le uscite per file restano sul Mac)

| File | Che cosa |
|---|---|
| `simulazione_spazio_20261216.txt` (da `simula_spazio.py`) | spazio su `$WORK` e `$FAST` per scenario, con le quote delle 18:05. Precede B: la soglia di 10 GiB su `$FAST` l'ha fissata dopo lo script B |
| `esposizione_per_data_20261216.txt` | GiB esposti per data, se conta l'ultimo accesso: `emg2pose` per split e tipo; file scelti di `runs/` |
| `split_array_fermi_20261216.txt` | array fermi al 12/11 per dataset e split (6.576 `test` e 100 `benchmark`); array di `emg2pose` letti dopo il 12/11, esposti per data |
| `conta_array_fermi_20261216.txt` | i 24.579 file fermi al 12/11 divisi fra array e contorno, per dataset |
| `riconciliazione_emg2pose_20261216.txt` | sessioni di `emg2pose` per split e insiemi a rischio per data (la riconciliazione chiesta da GPT) |
| `confronto_letture_emg2pose_20261216.txt` | le letture delle 13:04 e delle 18:12 a confronto: 45.360 file riletti il 16/12 |
| `controllo_test_emg_20261216.txt` | array EMG di test di `emg2pose` per data: 5.884 letti il 19/11, 21,164 GiB; con i `metadata.json` 21,260 |
| `censimento_processed_20261216.txt` | `data/processed` per dataset e nome di file (17:19): file, byte, date più vecchie e più recenti |
| `split_per_dataset_20261216.txt` | sessioni del manifest per dataset e split |
| `letture_raw_atime_20261216.txt` | `data/raw` su `$SCRATCH` (18:52-19:00): 12 voci, tutti i file contati con ultimo accesso e modifica al 12/11; tre voci contate in parte |
| `letture_work_dataset_20261216.txt` | i sei dataset del manifest su `$WORK/data/processed` (18:59): cartelle vere, nessun link dentro |
| `../stato_20261216/coda_e_quota_20261216_1802.txt`, `quote_20261216_1805.txt`, `coda_quote_saldo_20261216_1848.txt` | coda, job dalle 17:00, quote e date dell'account, filtrati |
| `rilettura_20261216.json` | la rilettura in sola lettura dei quattro documenti e di questa guida: sei verificatori, 411 affermazioni, 1 rilievo bloccante e 16 minori, corretti prima del commit |

**Gli strumenti.**

- In `strumenti/`: gli script delle letture e dei conti della sera e quelli che hanno copiato qui le prove. Il censimento delle
  17:19 è di `strumenti/letture_definitiva_20261216_c.sh`.
- Nella radice di questa cartella: `tabella_voci.py`, `simula_spazio.py`, `stampa_comandi.sh` e `prova_invio_secco.py`.
- In `../decisione3_20261216/strumenti/`: le letture del mattino (`letture_decisione3_20261216*.sh`, comprese le `_c` e `_d` da
  cui vengono gli array fermi al 12/11 e la `_e` di `emg2pose`, e `letture_processed_atime_20261216.sh`). Le letture e gli
  strumenti del mattino sono della scheda `aa23e24e`.
- Il wrapper ssh `sshl.sh`, con cui sono fatte tutte le letture dal Mac, è in `../attesa_20261212/strumenti/sshl.sh` (stesso
  sha256 della copia locale usata oggi).

## Che cosa non c'è

- Nessun nome di soggetto o di sessione.
- Nessuna lettura di job di altri utenti o di altri progetti; nel `saldo -b` è tolta la riga di un altro account.
- Nessun certificato.
