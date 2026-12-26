# Linea 3 · raccolta in sola lettura su C0-39237 (job 110748)

**26/12/2026, Claude «0- leggi le tabelline», operatore della linea 3.** Risponde ai punti 1 e 2 di «Prima della release e dell'invio»
in `docs/contrastive_49046_recovery_20261226.md` (GPT, `c7440eac`). Via di Simone: «Sì, falla», alla domanda «Faccio ora la raccolta in
sola lettura per il recupero di C0?». Letture su Leonardo dalle 19:43 alle 20:37. Nessun job, nessuna scrittura su Leonardo.

## In breve

1. **Il tentativo fallito è conservato per intero.** I 32 file della ricevuta stanno su WORK con gli stessi SHA-256.
   Altri sei stanno solo su SCRATCH: ne ho una copia identica sul Mac.
2. **L'ultimo record completo è il passo 33.416**, scritto alle 10:00:02. La riga del passo 33.400 era solo l'ultima stampata.
3. **Le attese sui dati prendono il 57% del tempo registrato** (18.096 s su 31.650). Quasi sempre aspetta un rango solo.
   Tolte le attese, il passo dura 0,982 s, come nel tratto fino a 19.618 (0,985 s).
4. **Il blocco finale non è un'attesa sui dati.** I watchdog dei ranghi 1, 2 e 3 (il controllo di NCCL che fa scattare il timeout) hanno
   chiuso il training dopo 643 s invece di 600. La mia lettura: si erano fermati anche loro, per un blocco del driver delle GPU o
   dell'intero nodo. La causa resta ignota, e un'origine comune con le attese sui dati non si può escludere.
5. **SCRATCH: non manca nessun file, per nome.** Gli scambi (firmati l'11/12) e gli archivi (firmati il 17/12) non sono mai partiti. Dal
   29/12 i file di 1.396 registrazioni di posa superano i 40 giorni dall'ultimo accesso: oggi la loro conservazione non è garantita.
6. **Il conto del progetto scade il 07/01/2027.** La proposta di recupero non ne parla.

## 1. Ricevuta, log e impronte

| Oggetto | Byte | SHA-256 |
|---|---:|---|
| `checkpoint.pt` (passo 33.000, 17/12 09:21:29) | 463.152.404 | `28225348fc4af3621bfa5b7678b0137c1536024e5ada8322ad90b6fcc5fa8b95` |
| `metrics.jsonl` (33.416 righe, tutte leggibili) | 501.984.199 | `dcf9404c09a8502537b119b895d154450501ef509eb591e8782287c79d67c863` |
| `phase_receipt.json` (`FAILED_REQUIRES_REVIEW`) | 9.933 | `a3cc268dd52fae5545c07ad9703198dda3b2cffdf8394ef476ac4169552c7cf4` |

- Le impronte di checkpoint, metriche e ricevuta sono uguali su SCRATCH e su WORK
  (`$WORK/wearusfm_runs/archive/contrastive-extension-20261216/C0/39237`).
- In `ricevuta/` ci sono `phase_receipt.json`, `allocation.json`, `input_check.json` (18.972 sessioni, 17.074 di posa, 91 s) e
  `release.json`. In `log/` i due file del job. `torchrun` scrive lì l'uscita di tutti i ranghi: non esistono log separati.
- **Sei file stanno solo su SCRATCH**, perché l'archivio non li prevede: `fixed_eval.jsonl`, `fixed_eval_set.json`,
  `origin_sessions.json`, `pose_panel.jsonl`, `pose_panel_set.json`, `pose_provenance.json`. Ne ho una copia sul Mac, con gli stessi
  SHA-256.
- Slurm: `FAILED 1:0`, 33.174 s, sospensione 00:00:00.

## 2. Tempi

| | Tratto nuovo, 19.619–33.416 | Ultimi 400, 33.017–33.416 |
|---|---:|---:|
| Passi | 13.798 | 400 |
| Somma di `t_step_s` | 31.649,5 s | 2.295,2 s |
| Somma di `t_data_s` (massimo fra i ranghi) | 18.096,2 s (57,2%) | 1.907,3 s (83,1%) |
| Somma di `t_data_s_mean` (media dei ranghi) | 4.789,2 s | 496,6 s |
| `t_step_s`: media, mediana, p95, massimo | 2,294 · 0,988 · 9,951 · 316,206 | 5,738 · 0,976 · 18,512 · 316,206 |
| `t_data_s`: media, mediana, p95, massimo | 1,312 · 0,005 · 9,004 · 315,340 | 4,768 · 0,005 · 17,488 · 315,340 |
| Resto del passo: media, massimo | 0,982 · 5,300 | 0,970 · 2,299 |
| Passi con attesa oltre 1, 10, 60, 300 s | 1.385 · 623 · 10 · 2 | 60 · 35 · 4 · 2 |

- **Le quattro attese più lunghe sono alla fine:** passo 33.350 (304,66 s), 33.361 (165,21 s), 33.369 (315,34 s), 33.376 (246,39 s).
  Insieme fanno 1.031,6 s. Sono le più lunghe di tutto il run e cadono nei 20 minuti prima del blocco (`analisi/a8_attese_lunghe.txt`).
  Dopo la 33.376 il training era ripartito: 40 passi, con attese fino a 22,4 s.
- **Aspetta un rango per volta.** Con quattro ranghi, se ne aspetta uno solo la media è un quarto del massimo. È così in 1.305 delle
  1.385 attese oltre 1 s (rapporto sotto 0,30).
- **Peggiora dalle 04:00** (ora ricostruita): da 1,56–1,68 a 2,54–2,88 s per passo, 4,30 fra le 09 e le 10.
- **Nessun dataset spicca.** I passi con attesa oltre 10 s sono il 4,5%. Fra i passi che contengono un certo dataset la quota va da 3,6%
  a 5,1%. Il controllo è debole, perché i record non dicono quale rango aspettava.
- In quelle ore nessun altro nostro job era in esecuzione.

## 3. Attese registrate e pause senza record

| Tratto | Durata | Che cosa contiene |
|---|---:|---|
| 00:59:06 → circa 01:04:16 | circa 5 min | preparazione, senza record |
| Fra il primo e l'ultimo record | 493–499 s | 27 passi con validazione e salvataggio, circa 18 s l'uno |
| 10:00:02 → 10:10:53 | 651 s | nessun record: 3–8 s fino al lancio delle tre operazioni ferme, poi 643 s di blocco |

Fra il checkpoint a 33.000 e l'ultimo record non ci sono altre pause: 2.313 s di orologio contro 2.310,3 s di record.

## 4. Il blocco finale

**Fatti.**

| Rango | Operazione | SeqNum | Durata al momento dell'errore |
|---|---|---:|---:|
| 1 | ALLGATHER, 16 elementi | 663273 | 642,984 s |
| 3 | ALLGATHER, 16 elementi | 663281 | 642,946 s |
| 2 | ALLREDUCE, 7.099.776 elementi | 663302 | 642,720 s |

- 7.099.776 elementi sono il quarto dei sette gruppi DDP (`analisi/a7_bucket_ddp.txt`). Il rango 2 era quindi nel backward del passo 33.417.
- **A quel punto tutti e quattro i ranghi avevano il loro batch.** Prima del backward ogni rango aspetta un controllo comune, che arriva
  solo quando tutti hanno finito il forward (`run.py:783` e `:700`; il backward è a `:798`).
- Il limite è 600 s e il watchdog controlla ogni secondo. Tutti e tre sono scattati con circa 43 s di ritardo.
- Il watchdog controlla prima il tempo trascorso (riga 1249) e solo dopo se l'operazione è finita (riga 1318). Per saperlo interroga gli
  eventi CUDA, quindi il driver (righe 424–427 e 486–495). L'ho letto nel sorgente con cui CINECA ha compilato questo torch,
  2.2.0a0+git6c8c5ad: `ProcessGroupNCCL.cpp`, SHA-256 `d78b9616e3441cd8141a026c1e308eeb97b152189f3914f69e3530a5a3e062df`. I numeri di riga
  del log coincidono.
- `torchrun` ha trovato i tre processi chiusi alle 10:10:53,6, e li controlla ogni 5 s. Se si sono chiusi subito dopo l'errore, le
  operazioni erano partite fra le 10:00:05 e le 10:00:11. Altrimenti prima.
- **I dati erano lenti fino a pochi secondi prima.** L'attesa del passo 33.413 (19,04 s) è finita alle 09:59:59. Anche il passo 33.417 era
  lento: dall'ultimo record al lancio delle operazioni passano 3–8 s, mentre un passo senza attese dura 0,97 s in tutto.
- Slurm non segna sospensioni del job né eventi del nodo `lrdn0146` il 17/12. Un nodo che non risponde viene segnato dopo 600 s.
- **Storia del nodo dal 01/10.** Il 22/11 alle 22:45 Slurm lo ha tolto dal servizio perché i processi di un job, non nostro, non si
  chiudevano (`Kill task failed`). Fra il 01/10 e il 21/12 è successo a 531 dei 3.248 nodi con GPU, uno su sei. Gli altri eventi cadono in
  guasti o manutenzioni generali: 24–26/11, 11/12 (145 nodi riavviati), 22/12 (1.343 senza risposta), 23/12 (3.065 senza GPU).
- **Altri nodi il 17/12.** Fra le 09:34 e le 09:37 quattro nodi con GPU si sono riavviati da soli. Alla stessa ora degli altri undici
  giorni controllati nessuno, tranne il 16/12 (58). Fra le 09:55 e le 10:15 non c'è nessun evento su nessun nodo con GPU.

**Lettura mia.**

1. **Un rango mancante, da solo, non spiega i fatti.** Con i watchdog attivi gli altri tre avrebbero segnalato la stessa operazione dopo
   600–601 s. Fino all'operazione 663301 c'erano tutti e quattro. Dopo, sul rango 0 non si sa.
2. **Le operazioni segnalate dai ranghi 1 e 3 erano già concluse.** Il rango 2 era avanti di 29 e 21 operazioni, e ognuna richiede tutti
   e quattro.
3. **Si sono fermati anche i watchdog, per tutto il blocco.** Un watchdog attivo avrebbe tolto in un secondo le operazioni concluse dei
   ranghi 1 e 3, e sulle altre sarebbe scattato a 600–601 s. Alla ripresa hanno trovato operazioni «vecchie» di 643 s e hanno chiuso
   il training.
4. **Si è fermato qualcosa di comune almeno ai tre processi:** il driver delle GPU, che il watchdog interroga a ogni giro, oppure l'intero
   nodo. Le GPU ferme da sole non bastano: se il driver risponde, il watchdog gira e scatta a 600 s. Il driver mi sembra un po' più
   probabile, ma l'indizio è debole: un nodo muto per più di 600 s poteva comparire negli eventi di Slurm, con un margine di soli 43 s.

**Che cosa non so.**

- Perché si è fermato. Il registro di sistema del nodo può leggerlo solo CINECA.
- Se il training sarebbe ripartito con un limite più lungo: è possibile, non dimostrato.
- Che cosa faceva il rango 0. Non ha segnalato nulla: `torchrun` lo ha chiuso al massimo 5 s dopo gli altri, oppure era in uno stato
  diverso. L'origine può essere anche lì.
- Se blocco e attese sui dati hanno la stessa origine, nel nodo o nel file system. Non lo posso escludere, come non posso escludere un
  difetto del nodo.
- Torch ha un secondo sorvegliante che controlla il watchdog. In questa versione è spento, e né i nostri script né il modulo lo accendono:
  il suo silenzio non dice nulla.

## 5. SCRATCH, ingressi e archivi

- **Scambi (firmati l'11/12) e archivi (firmati il 17/12):** nessun job `STORAGE-*` dal 17/12. Le nove cartelle sono ancora link verso
  SCRATCH, con il numero di file atteso (275, 129, 76, 19, 110, 201, 37, 23, 41). Accanto ci sono le nove copie su WORK, con gli stessi
  numeri.
- **Le copie firmate il 17/12 non comprendono i file di posa del pretraining** (69,36 GiB, sezione 9 di `PROPOSTA.md` in `6d3bfc20`).
- **`audit.json`**, che la release legge, sta dietro il primo di quei link. SHA-256 uguale a quello della release.
- **I quattro ingressi** (manifest, scale, durate, statistiche di posa) hanno gli SHA-256 della release.
- **Archivi dei genitori su WORK:** C0, CN e CR a 19.618. Le 18 impronte coincidono con le 18 fissate nella ricevuta.
- **Radici del loader:** prima WORK, poi SCRATCH. 373 sessioni si leggono da WORK, 18.599 da SCRATCH, nessuna sta in entrambe.
- **Presenza per nome:** 18.972 sessioni idonee, 17.074 di posa, nessuna mancante. I file processati su SCRATCH sono tanti quanti il 16/12
  (51.082 di `emg2pose`, 75.760 di posa, 6.912 degli altri). Forma, dimensione e leggibilità vanno controllate sul nodo di calcolo.
- **Pulizia automatica:** nessun nuovo registro dal 17/06. Restano al loro posto anche file che hanno passato i 40 giorni: i 200 di
  `kaifosh` (accesso e modifica al 12/11) e cinque nella radice (accesso dal 23/09 all'11/11). Vale fino a oggi e non garantisce i
  prossimi giorni.

**Quando i file di posa superano i 40 giorni dall'ultimo accesso.** Censimento del 16/12 sera, aggiornato con le sessioni lette dal 110748.
Le letture di oggi di DELTA non sono contate.

| Ultimo accesso | Registrazioni | Superano i 40 giorni dal |
|---|---:|---|
| 19/11 | 1.396 | 29/12 |
| 21–22/11 | 432 | 31/12–01/01 |
| 29/11 | 1.131 | 08/01 |
| 02–05/12 | 813 | 11–14/01 |
| 16–17/12 | 13.302 | 25–26/01 |

Se invece la pulizia guarda la data di modifica, i file processati del 12/11 hanno passato i 40 giorni dal 22/12.

**Oggi la conservazione per coda e job non è garantita.** In questo caso il piano del 16/12 chiede di sospendere gli invii e di accordarsi
con chi segue lo storage, cioè la chat «2- new TCN head».

**Spazio, saldo e vincoli** (19:50). WORK: 902,9 GiB su 1 TiB, 121,1 liberi. Saldo: 1.363.276 ore locali su 2.000.000, ne restano 636.724;
dicembre 9.887 su 164.383. Scadenza del conto 07/01/2027. `boost_usr_prod` ammette 24 h, quindi le 19 h 10 proposte ci stanno. Tre
prenotazioni di nodi, nessuna generale. In coda c'è solo `DELTA-train-start-20261217` (421898). Il margine di 360 s per job è confermato:
`OverTimeLimit` 3 min e `KillWait` 180 s.

## 6. Per la release

1. **Timeout NCCL, per il blocco.** La proposta dice «Nessun aumento del timeout NCCL». Suggerisco di riconsiderarlo. Secondo la mia
   lettura, non dimostrata, il limite di 600 s ha chiuso la cella quando i processi erano già ripartiti. E la più lunga attesa sui dati ne
   occupa già più di metà. `scripts/contrastive_run.py:379` non passa un limite, quindi vale quello predefinito. Con 30 minuti, un blocco
   vero costerebbe 2 GPU-ore invece di 0,67.
2. **Coda dei batch, per la lentezza.** `run.py:1559` non imposta `prefetch_factor`: ogni rango ha al massimo 12 batch, fra pronti e in
   preparazione. I batch dipendono da seme, rango e indice, a parità di worker, quindi una coda più lunga non dovrebbe cambiare i dati.
   Stima grezza, con 48 batch e la stessa lentezza: 19.619 passi in 6,3–8,3 ore invece di 12,5 (`analisi/a5_coda.txt`). L'intervallo
   dipende da quanto in fretta si riempie la coda, che ho solo ipotizzato. Prima va provata, memoria compresa: il job ne ha usati al
   massimo 92,8 GiB su 240.
3. **G-1.** Le due modifiche toccano file coperti dall'impronta dei sorgenti (`source_digest`), e la regola firmata chiede gli «stessi
   sorgenti di training». Serve quindi una deroga di Simone, oppure si rinuncia alle due modifiche spiegando perché. La stessa regola
   vuole la causa tecnica documentata prima del nuovo invio. Con le nostre letture si arriva alla sezione 4. Per andare oltre bisogna
   chiedere a CINECA che cosa ha registrato `lrdn0146` il 17/12 fra le 09:40 e le 10:11 (errori Xid delle GPU, file system) e se c'erano
   interventi sui nodi, citando il guasto del 22/11.
4. **Calendario.** C0 (19 h 10, limite proposto), poi CN e CR (10 h 50), poi le tre celle a 49.046 (5 h 30): 35 h 30 di soli job. Con i
   limiti ricalcolati sulla velocità del 17/12 (scenario di GPT, 346 GPU-ore) sono 48 h. Vanno aggiunte le attese in coda. Il conto scade
   il 07/01/2027.
5. **Controllo dell'avanzamento.** La pausa più lunga fra due record è stata di 316 s (passo 33.369), con il training ancora vivo. Una
   soglia d'allarme più bassa sarebbe scattata a vuoto.
6. **Registratore esterno, per la causa.** Un processo sul nodo scrive l'ora ogni 10 s in una cartella locale, senza aspettare niente. Un
   secondo lancia `nvidia-smi`, un terzo legge un piccolo file da SCRATCH, tutti e due con un limite di tempo. La riga che manca dice se
   si è fermato il nodo, il driver o il file system. Alla fine del job il file va copiato. Se lo avvia il controller in
   `scripts/release/`, e non lo script di sbatch, l'impronta dei sorgenti non cambia.

## Limiti della raccolta

- **Che cosa resta del punto 2 di GPT**, da fare sul nodo di calcolo con la nuova release: censimento di tutte le sessioni, forma,
  dimensione e leggibilità degli array, letture cronometrate di un campione.
- Per calcolare le impronte ho letto i file del run fallito, `audit.json` e `pose_stats.json`: la loro data di accesso su SCRATCH è ora il
  26/12. L'elenco dei nomi non apre i file.
- Le metriche non hanno l'ora. Gli orari vengono dalle date dei file e dalle somme dei tempi. Quelli del blocco hanno un'incertezza di 5 s.
- I conti sui tempi sono stati rifatti con un secondo programma (awk), con gli stessi risultati.
- **Versione corretta alle 20:39**, dopo una seconda rilettura indipendente. Nella prima (`4f83df5e`) avevo tolto per errore dalle letture
  cinque righe su `lrdn0146`, compreso il guasto del 22/11.

## Dove stanno le prove

| Sezione | File |
|---|---|
| 1 | `ricevuta/`, `log/`, `letture/r1_albero_e_impronte.txt`, `r3_righe_leggibili.txt`, `r16_controlli_finali.txt`, `sha256_copie_mac.txt` |
| 2 | `analisi/a1_tempi.txt`, `a3_sessioni.txt`, `a4_attese.txt`, `a6_awk.txt`, `a8_attese_lunghe.txt`, `tempi_19619_33416.tsv.gz` |
| 3 | `analisi/a2_orari.txt` |
| 4 | `log/`, `analisi/a2_orari.txt`, `analisi/a7_bucket_ddp.txt`, `letture/r5_watchdog_righe.txt`, `r12_torchrun.txt`, `r16_controlli_finali.txt` |
| 4, nodo | `letture/r13_nodo.txt`, `r14_eventi_nodo.txt`, `r15_sorvegliante_watchdog.txt`, `r17_eventi_17dic.txt`, `r18_frequenza_booster.txt` |
| 5 | `letture/r6_stato.txt`, `r7_spazio.txt`, `r8_conteggi_nomi.txt`, `r10_pulizia.txt`, `analisi/sessioni_e_accessi.json` |
| 6 | `letture/r4_nodo_torch.txt`, `letture/r11_gestione_errore.txt`, `analisi/a5_coda.txt` |

`run.py` e `scripts/contrastive_run.py` sono citati alla versione del job, `a63d9e27`. Dalle uscite dei comandi ho tolto utenti,
conti e numeri di job estranei. Gli script stanno in `strumenti/`.
