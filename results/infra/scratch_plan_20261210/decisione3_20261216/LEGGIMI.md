# Decisione 3 del piano storage: i checkpoint di `runs/` (scheda del 16/12/2026)

Scheda per Simone, scritta da Claude (operatore della campagna `infra_storage_20261210`). Con questa scheda **non ho preparato né
inviato nessun job** e non ho scritto nulla sul cluster. Le letture su Leonardo sono di soli metadati (`lfs quota`, `find -printf`,
`lfs find`, `stat`, `du`, `squeue`, `sacct`, `ls`) e sono del 16/12 fra le 12:21 e le 13:13: nessun file di `$SCRATCH` è stato
aperto, quindi nessuna data di accesso è cambiata per mano mia.

## 1. In breve

1. Su `$WORK` ci sono **130,62 GiB liberi** (86,1 il 14/12; la quota è del progetto e il numero si muove). `runs/` è intatta e
   sta ancora solo su `$SCRATCH`: 486 file, 118,41 GiB; 450 file (92,19 GiB) hanno l'ultimo accesso al 12/11.
2. Tre cose chiedono posto su `$WORK` e non entrano tutte insieme con un margine prudente: i checkpoint di novembre (50,65
   GiB), quelli di ottobre (42,75) e i dati di test e benchmark che nessuno legge dal 12/11 (48,90).
3. **Proposta mia, da decidere:** un job di copia, solo CPU, per i checkpoint dei training veri di novembre e di ottobre (11
   cartelle, 93,41 GiB). I file che su `$WORK` hanno già un gemello non si copiano, se sha256 lo conferma: da copiare fra
   65,18 e 93,41 GiB, restano liberi fra 37,22 e 65,45. Le 11 cartelle di collaudi e prove tecniche (25,00 GiB) non si copiano.
   I dati di test sono una scelta a parte (sezione 5).
4. Dei dati di training, undici dataset sono stati letti per intero il 15/12 nella parte di pretraining. In `emg2pose` no: un
   training legge solo le sessioni che campiona, e 5.837 registrazioni di pretraining hanno l'ultimo accesso fra il 19 e il
   29/11 (sezione 3.5). Fermi al 12/11 restano test, benchmark ed etichette: 24.579 file, 48,90 GiB in tredici dataset.
5. Il `touch`: lo sconsiglio e non lo invio senza un sì scritto di CINECA (sezione 6). La strada che toglie il dubbio sulla
   pulizia è la richiesta a CINECA (decisione 4, bozza pronta dal 10/12).

## 2. Parole di Simone del 16/12 e come le leggo

- «quali sono le decisioon 3 -9 elencamele che le vediamo uan ad una»; poi, alla mia domanda «Da quale decisione partiamo?»:
  «Dalla 3».
- «pioi c'e questa :», seguito dal testo sulla continuazione dei tre bracci della linea 3 fino a 49.046 passi (piano di GPT 3 sul
  ramo `origin/codex/contrastive-target-windows-20261118`, commit `36412bf3853a19ece1e18445baf4c8a7b77abb15`,
  `docs/contrastive_49046_plan_20261216.md`). Dal testo: «Autorizzo la continuazione di tutti e tre i bracci, entro il
  preventivo incrementale proposto di 194,67 GPU-ore richieste e il relativo margine contabile fino a 197,07 GPU-ore.» e
  «Coordina gli invii con la campagna storage già approvata. Rispetta la finestra a coda vuota per gli scambi e verifica che
  gli input necessari siano preservati per tutta la durata del training.»
- «ci sono dei giga nuovi liberi, adesso. per il resto io proverei a zingarare e a fare un altro touch, altrimenti se c'e
  necessita il 22/11 riscarichiamo la roba che perdiamo e che non sta in work, tanto ci volgiono poche ore»

Letture mie (non sono parole di Simone):

- «Dalla 3» apre la discussione sulla decisione 3. Non è il via a preparare o a lanciare un job.
- «22/11» è il 22/12.
- «io proverei … un altro touch» è un'inclinazione, non l'autorizzazione di un giro. La regola D9, punto 9, chiede «ogni giro
  autorizzato da Simone» (`docs/decisioni.md`, righe 8286-8287): qui non c'è un job nominato né un preventivo.
- «riscarichiamo la roba che perdiamo»: Simone è disposto a riscaricare ciò che si perde. Quali perdite accettare è la materia
  della decisione 6, che resta sua e che non scrivo come decisa.
- Il testo sulla linea 3 è scritto per chi opera la linea 3: il piano nomina come operatore «Claude «0- leggi le tabelline»» e
  il testo chiede di coordinarsi con la campagna storage, cioè con me. A me toccano le parti di storage: vincoli 2, 3 e 4 del
  piano (sezione 7). La review del piano, che il piano chiede prima del deploy, non l'ho fatta, e non invio job della linea 3.
  Se Simone vuole da questa chat la review o altro, lo dice lui.

## 3. Che cosa ho letto oggi

File: `letture_runs_20261216.txt`, `letture_work_runs_20261216.txt`, `letture_processed_atime_20261216.txt`,
`letture_pulizia_20261216.txt`, `confronto_esposti_manifest_20261216.txt`, `accessi_per_split_emg2pose_20261216.txt`,
`peso_split_manifest_20261216.txt`, `tabella_decisione3_20261216.txt`, `stati_finali_ottobre_20261216.txt`.

### 3.1 Quote (12:21)

| Area | Usati (kB) | Quota (kB) | Liberi (GiB) |
|---|---:|---:|---:|
| `$WORK` (progetto 20147512) | 936.771.612 | 1.073.741.824 | 130,62 |
| `$FAST` (progetto 22147512) | 1.022.449.196 | 1.073.741.824 | 48,92 |

La quota è del progetto ed è condivisa: i GiB liberi possono cambiare senza che io faccia nulla. Per la guida CINECA `$FAST` è
un'area permanente, non toccata dalla pulizia (`../../scratch_refresh_20261204/LEGGIMI.md`, righe 38-39 e 48); `CLAUDE.md` dice
ancora il contrario.

### 3.2 `runs/` su `$SCRATCH`

486 file, 127.137.136.861 byte (118,41 GiB), 80 cartelle, nessun link: come l'11/12.

| Ultimo accesso | File | GiB | Esposti dal (40 giorni dall'accesso) |
|---|---:|---:|---|
| 12/11 | 450 | 92,19 | 22/12 |
| 22/11 | 11 | 4,39 | 01/01 |
| 29/11 | 20 | 8,76 | 08/01 |
| 02/12 | 5 | 13,07 | 11/01 |

### 3.3 Che cosa c'è già su `$WORK`

- Sette checkpoint archiviati dalle linee hanno gli stessi byte di sette file di `runs/` che per nome del run o del file sono
  lo stesso passo (14,75 GiB): quattro in `results/consolidation_20261104/continuation/checkpoints/` (454.381.728 byte l'uno)
  e tre in `results/scaling_49046_20261118/archive/` (4.673.783.740 byte l'uno). Altri quattro `checkpoint.pt` di fine run
  (13,48 GiB) hanno gli stessi byte dell'ultimo stato con nome dello stesso run. **Che siano identici lo prova solo sha256:**
  qui non l'ho calcolato, perché leggere i file ne cambierebbe la data di accesso. Le coppie sono scritte in
  `strumenti/tabella_decisione3.py`.
- `$WORK/wearusfm_runs/runs` esiste già come cartella vera: tre cartelle di ottobre (`sanity_0310`, `sanity_0310_c3`,
  `step2c_1410`), 41 file, 2.695.804 kB (2,57 GiB). Nessuna ha il nome di una delle 22 cartelle di `runs/` su `$SCRATCH`.

### 3.4 La pulizia

- Il messaggio del giorno di Leonardo dice che la pulizia automatica di `$SCRATCH` è attiva e che ogni giorno rimuove i file
  «older than 40 days». Non dice quale data conta.
- In `$HOME` i registri `CLEAN_*` sono sempre quattro (24/04, 18/05, 29/05 e 17/06/2026) e nessuna loro riga riguarda le cartelle
  del progetto. Dopo il 17/06 nessun registro.
- Alla radice dello `$SCRATCH` dell'utente ci sono ancora, il 16/12 alle 12:33, quattro file che i 40 giorni li hanno passati:
  tre con ultimo accesso al 23/09 (84 giorni; modifica nel 2016, cambio di stato il 23/09) e uno con accesso e modifica al
  04/11 (42 giorni). I tre del 23/09 c'erano anche il 04/12. I nomi non sono nel repo.
- Lettura mia: se la pulizia passasse davvero ogni giorno su tutta l'area, quei file non ci sarebbero più, qualunque data
  guardi. Non so perché ci siano ancora: può darsi che non passi ogni giorno, o che quei file siano esclusi per un altro
  motivo. Il 22/12 può quindi non essere il giorno in cui qualcosa sparisce, ma non posso dire che sia una data di cui non
  preoccuparsi.

### 3.5 Dati di training in `$SCRATCH/data/processed`

Undici dataset letti per intero (12:28-12:37):

| Dataset | Letti il 15/12 (file, GiB) | Fermi al 12/11 (file, GiB) |
|---|---|---|
| `emg2qwerty` | 2.070, 136,11 | 2.484, 12,89 |
| `hyser` | 384, 56,96 | 181, 14,20 |
| `kaifosh` | nessuno | 200, 13,72 |
| `ninapro_db10` | 72, 6,89 | 63, 1,74 |
| `ninapro_db2` | 64, 3,71 | 24, 0,93 |
| `ninapro_db3` | 16, 0,88 | 10, 0,34 |
| `ninapro_db4` | 20, 1,22 | 15, 0,00 |
| `ninapro_db6` | 160, 3,37 | 60, 0,85 |
| `ninapro_db7` | 44, 2,15 | 22, 0,00 |
| `ninapro_db8` | 24, 1,82 | 21, 0,00 |
| `zhang2026` | 196, 2,11 | 662, 0,57 |
| **Somma** | **3.050, 215,22** | **3.742, 45,24** |

In `ninapro_db2`, `db3` e `db6` ci sono anche 120 file piccoli (0,01 GiB in tutto) con accesso al 02/12, quindi esposti
dall'11/01: sono 32, 8 e 80, quante le sessioni di pretraining di quei dataset; di che tipo siano non l'ho guardato.

`emg2pose` e `emg2pose_pose` (51.082 e 75.760 file) li ho letti a parte con `lfs find` e `stat`: prima i soli file fermi al
12/11 (12:50), poi tutti (13:04-13:13, mentre giravano i due job della linea 3: le date di oggi possono essere già cambiate).

Tutti i file fermi al 12/11, confrontati con il manifest dei training (`manifest_v1_1_nested_1.json.gz`, copia sul Mac del
15/10; il confronto è per soggetto e sessione, e nel repo ci sono solo i conteggi):

| Split del manifest | File | GiB | Che cosa sono |
|---|---:|---:|---|
| `test` | 19.719 | 34,72 | i dati (`data_int16.npy`) di tutte le sessioni di test di sette dataset (100 di `emg2qwerty`, 48 di `hyser`, 9 di `ninapro_db10`, 8 di `db2`, 3 di `db3`, 20 di `db6`, 26 di `zhang2026`: 31,08 GiB con i file di contorno); in `emg2pose` 283 registrazioni di test (0,82 GiB); in `emg2pose_pose` le pose di 6.079 sessioni di test (2,81 GiB) |
| `benchmark` | 200 | 13,72 | le 100 sessioni di `kaifosh` |
| `pretraining` | 4.660 | 0,46 | solo file di etichette e di contorno: `keystrokes.json` e `prompts.json` di `emg2qwerty`, `labels.npz`, `label_*.txt`, `sequence_N.csv`, `metadata.pre_qc_revision.json`, e 1.458 `pose_meta.json` |
| **Somma** | **24.579** | **48,90** | 52.510.454.365 byte |

Nessun `data_int16.npy`, nessun `metadata.json` e nessun file di pose (`pose_200hz_f16.npy`, `pose_valid.npy`) di una sessione
di pretraining è fermo al 12/11. Che il pretraining non legga i file di etichette e di contorno è una mia lettura dai nomi,
non verificata sul codice: stanno comunque nei 48,90 GiB.

Quando è stata letta l'ultima volta la parte di pretraining (vale per le date di esposizione solo se la pulizia guarda
l'ultimo accesso: sezione 8):

- **Undici dataset:** tutte le registrazioni e i `metadata.json` di pretraining hanno l'ultimo accesso al 15/12 (40 giorni
  dopo: 24/01/2027). Lo dicono i conti: i file letti il 15/12 sono due per ogni sessione di pretraining del manifest e
  pesano quanto le registrazioni attese. Li ha letti un job: il 14/12 alle 23:55 era in coda la fase C0 a 19.618 della linea
  3, che il testo di Simone dà per conclusa; che sia stata quella non l'ho verificato.
- **`emg2pose`** (17.074 registrazioni di pretraining con peso, 61,65 GiB): 9.528 lette il 15 o il 16/12, 1.709 fra il 2 e
  il 5/12, **5.837 fra il 19 e il 29/11** (1.366 il 19/11, quindi esposte dal 29/12; una il 21/11; 2.061 il 22/11; 2.409 il
  29/11). Un training legge solo le sessioni che campiona: quelle che nessun job campiona per 40 giorni restano esposte
  anche a corpus «in uso».
- **`emg2pose_pose`** (le pose, tre file per sessione): delle stesse 17.074 sessioni di pretraining, 9.430 hanno le pose
  lette il 15 o il 16/12, 1.761 fra il 2 e il 5/12, **5.883 fra il 19 e il 29/11**; 1.396 `pose_meta.json` sono fermi al
  12/11. `pose_stats.json` è stato letto oggi.
- Le date, split per split e giorno per giorno, sono in `accessi_per_split_emg2pose_20261216.txt`.

Le sessioni di test e di benchmark dei dataset che stanno su `$SCRATCH` pesano in tutto 73,69 GiB di registrazioni (conto dal
manifest: `peso_split_manifest_20261216.txt`), di cui 28,95 in `emg2pose`. Di queste ultime 0,82 GiB sono fermi al 12/11
(283 sessioni), 21,26 hanno l'ultimo accesso al 19/11 (5.884 sessioni: 40 giorni dopo è il 29/12) e 7,00 sono stati letti
oggi (1.950 sessioni; da chi non l'ho guardato). Le pose di test: 6.079 sessioni ferme al 12/11, 88 al 16/11, 1.950 lette
oggi. Quindi dal 29/12 i dati di test esposti salgono da 48,90 a circa 70 GiB, se nessuno li rilegge.

## 4. Le 22 cartelle di `runs/`

Classi mie, dai documenti del repo (tre lettori in sola lettura, poi ricerca mia in `docs/decisioni.md` per i nomi brevi).
**Che un checkpoint serva ancora è una scelta scientifica: la conferma spetta a GPT, alle linee e a Simone.**

| Fascia | Cartelle | File | GiB | Di cui gemelli di copie su `$WORK` |
|---|---:|---:|---:|---|
| Novembre, linee in corso | 5 | 128 | 50,65 | 14,75 per nome e byte, più 13,48 di `checkpoint.pt` forse uguali |
| Ottobre, finestra 1 e pilot | 6 | 247 | 42,75 | nessuno |
| Collaudi e prove tecniche | 11 | 111 | 25,00 | nessuno |

**Novembre (da tenere).** `scaling_300m_20261104` 26,17 GiB (300M a 5.000 senza copia; continuazioni fino a 19.618; dentro ci
sono anche il primo tentativo `T100-G-300M-19618-from5000`, 4,35 GiB, e `production_memory_v1`, 4,36 GiB: quest'ultima contiene
`TECHNICAL_ONLY.json` e `pip_freeze_s3.txt` e sembra il checkpoint tecnico del collaudo S3, che il registro dice «non scaricato
né usato» alla riga 5997; se è così può scadere con i collaudi, e lo conferma chi segue la linea 1);
`scaling_49046_20261118` 17,48 (8,71 con un gemello per nome e byte su `$WORK`, altri 8,71 di `checkpoint.pt` forse uguali);
`tokenizer_20261103` 3,94 (T25-L, T100-L, T100-G: solo il T100-G a 19.618 ha un gemello); `consolidation_20261104` 1,76 (1,27
con un gemello per nome e byte, 0,42 forse); `logsquare_20261105` 1,31 (T100-LQ). Nessun documento letto chiama queste
cartelle collaudo o sacrificabili; le loro cache (sezione G di `../elenco_scratch.md`) si rifanno da qui.

**Ottobre (training veri, uso futuro non trovato).** `w1cal` 20,18 GiB (calibrazione del learning rate, 8 run); `pilot_obiettivi`
10,31 (4 tronchi e 4 rami); `w1arm` 6,21 (6 run dei bracci d'obiettivo pianificati a 98.094 passi: 4 completi, i due
JEPA-only fermati, con un file `STOP`); `pilot_posa` 3,87 (R3c e B19618); `step1_ab_0810` 1,71 (i quattro teacher dell'A/B);
`sanity_0410` 0,48 (baseline delle prime sonde). Rifarli costa centinaia di GPU-ore (per esempio 244,2 GPU-ore scritte per tre
run di `w1arm`, 175,6 attese per `pilot_obiettivi`). Nei documenti letti non ho trovato né un lavoro futuro che li chieda né
una frase che li dichiari superati. Un solo stato finale per ognuno dei 31 run pesa 19,37 GiB invece di 42,75
(`stati_finali_ottobre_20261216.txt`): è un conto di peso, quali stati servano lo dice chi ha la responsabilità scientifica.

**Collaudi e prove tecniche (non li copierei).**

| Cartella | GiB | Che cosa era | Dove sta scritto |
|---|---:|---|---|
| `w1gd_1410` | 12,68 | prova GPU/dati `w1_gpu_dati_v1`: attesa sui dati al 30M, s/passo e memoria a 100M e 300M | `docs/decisioni.md`, righe 2909-2919 |
| `w1cat_1510` | 2,54 | collaudo delle catene WSD `w1_catena_v1`, superato; i suoi checkpoint sono stati usati dal collaudo della selezione `w1sel`, lanciato il 16/10 | righe 3239-3241 e 3420 |
| `w1arm_collaudo` | 2,54 | collaudo dei bracci `w1arm-collaudo-v1`, superato | righe 3776-3779 |
| `pilot_obiettivi_collaudo` | 2,54 | collaudi di R2 e R5 (`PILOTC-R2…`, `PILOTC-R5…`), 1.300 passi in debug | righe 4282-4283 (invio) e 4288-4306 (esiti) |
| `pilot_posa_collaudo` | 1,27 | collaudo di R3 in debug (`PILOTC-POSA-R3-30M-s0`, 1.300 passi, non superato) | `results/infra/pilot_posa/collaudo_r3_dbg_62429050.json` |
| `w1pf_1510` | 1,27 | prova del prefetch, superata | righe 3197-3198 |
| `rvq_diag_channel_0410` | 0,47 | diagnostica della testa RVQ per canale | riga 1685 |
| `w1_collaudo_0710` | 0,42 | collaudo della finestra 1 (job 59624004) | righe 2096-2102 |
| `w1_psd_0710` | 0,42 | replica PSD, fra i «collaudi autorizzati» | righe 2147-2157 |
| `step1_smoke_0710` | 0,42 | smoke dello step 1 | righe 2164-2166 |
| `infra1_ddp_1210` | 0,42 | collaudo GPU dell'infrastruttura (job 60150683) | righe 2585-2590 |

Riserva: `../elenco_scratch.md` (riga 158) indica `runs/w1cat_1510` fra le sorgenti della cache `w1sel_1610`. Se qualcuno vuole
poter rifare quel collaudo della selezione, `w1cat_1510` va tenuta.

## 5. Pacchetti e proposta

Tre cose chiedono posto su `$WORK` (130,62 GiB liberi):

| Che cosa | GiB | Se sparisce da `$SCRATCH` |
|---|---:|---|
| Checkpoint di novembre | 50,65 (da copiare 22,42-35,90 se sha256 conferma i gemelli) | training delle linee in corso da ripetere; le loro cache non si rifanno |
| Checkpoint di ottobre | 42,75 (19,37 con un solo stato finale per run) | training da ripetere: centinaia di GPU-ore; uso futuro non trovato nei documenti |
| Dati di test, benchmark ed etichette fermi al 12/11 | 48,90 | si rifanno senza GPU: grezzi da riscaricare, job di ingest e, per sei dataset, un manifest nuovo (sidecar non identici) |
| Collaudi e prove tecniche | 25,00 | secondo i documenti, nulla che serva |

| Pacchetto | Da copiare (GiB): 11 gemelli confermati / solo 7 / nessuno | Liberi su `$WORK` dopo (GiB) |
|---|---|---|
| A. Checkpoint di novembre | 22,42 / 35,90 / 50,65 | 108,20 / 94,72 / 79,97 |
| B. A + dati di test | 71,33 / 84,81 / 99,56 | 59,30 / 45,82 / 31,07 |
| **C. A + checkpoint di ottobre** | 65,18 / 78,66 / 93,41 | 65,45 / 51,97 / 37,22 |
| D. A + dati di test + checkpoint di ottobre | 114,08 / 127,56 / 142,31 | 16,55 / 3,06 / non entra |
| E. A + ottobre ridotto a uno stato per run | 41,79 / 55,27 / 70,02 | 88,84 / 75,36 / 60,60 |
| F. E + dati di test | 90,69 / 104,17 / 118,92 | 39,93 / 26,45 / 11,70 |

Soglie già scritte: il job firmato l'11/12 si ferma se dopo la copia restano meno di 40 GiB liberi; il piano della linea 1 ne
chiede 30 (`../LEGGIMI.md`, sezione 2), quello della linea 3 almeno 15. Su `$FAST` (48,92 GiB liberi, area condivisa) i dati
di test non entrano (ne avanzerebbero 0,01); i soli checkpoint di ottobre sì, lasciando 6,16 GiB.

**Proposta (mia, non decisa): pacchetto C, tutti i checkpoint dei training veri.**

- I checkpoint sono la sola cosa che non si rifà senza budget GPU, e la copia li protegge qualunque data guardi la pulizia
  (sezione 8).
- Segue il criterio detto oggi da Simone: ciò che si riscarica può andare perso. I dati di test si riscaricano e si
  rigenerano, i checkpoint no.
- Soglia proposta: almeno 40 GiB liberi dopo la copia, come nel job firmato. Se sha256 non confermasse nemmeno i sette gemelli
  per nome (37,22 GiB liberi), il job si ferma prima di passare la soglia e torno da Simone.

Come sarebbe il job:

1. Solo CPU su `lrd_all_serial`. Copia in `$WORK/wearusfm_runs/runs/` le 11 cartelle di novembre e di ottobre, con lo stesso
   percorso relativo.
2. Per ognuno degli 11 file con un gemello calcola sha256 dei due lati: se coincidono non lo copia e lo scrive nel manifest
   della copia, altrimenti lo copia. Ogni file copiato è riletto e confrontato per sha256.
3. Si rifiuta se una destinazione esiste già, o se lo spazio libero dopo la copia scenderebbe sotto la soglia.
4. Porta anche le piccole copie uniche della sezione C di `../elenco_scratch.md` (0,16 GiB), fra cui `pose_stats.json`,
   ingresso congelato della linea 3.
5. Nessun link e nessuno scambio: è una copia d'archivio, i percorsi su `$SCRATCH` non cambiano e i collaudi restano dove
   sono. Non serve la coda vuota; finché il job è in coda o in esecuzione blocca gli scambi, come ogni altro job di Simone.

**Costo stimato, da fissare nella voce di firma.** 0 GPU-ore. Il 14/12 il job di copia ha copiato e verificato 34,8 GiB in 10
minuti e 44 secondi: a quel ritmo 65-79 GiB chiedono 20-24 minuti (29 se nessun gemello è confermato), più gli sha256 dei
gemelli sui due lati. Stima: 25-40 minuti di job, più l'attesa in coda. Chiederei 2 CPU e un limite di 2 ore: al massimo 4
core-ore. Secondo la pagina CINECA la partizione seriale non scala il budget del progetto. Il tetto firmato l'11/12 (8 job e
16 core-ore; usati 2 job e 0,380 core-ore) non copre questo job: il suo tetto si scrive nella firma nuova.

**Che cosa serve prima dell'invio.** Lo script è nuovo (quello firmato l'11/12 copia accanto a un link e poi scambia: qui non
c'è uno scambio) e ha quindi un altro sha256: serve una firma nuova di Simone, con script, lista, risorse, soglia e tetto.

**I dati di test e di benchmark (48,90 GiB fermi al 12/11): scelta a parte, di Simone con il parere di GPT.**

- Dal 29/12 ai 48,90 GiB si aggiungono 21,26 GiB di registrazioni di test di `emg2pose` lette l'ultima volta il 19/11
  (sezione 3.5): tutti i dati di test su `$WORK` non entrano comunque.
- Lasciarli a «riscarichiamo». Costo se spariscono: riscaricare i grezzi (stanno anch'essi solo su `$SCRATCH`, tranne Zhang;
  le loro date oggi non le ho lette), rifare l'ingest (misurato: `emg2qwerty` 1 h 33 più 1 h 42, `hyser` 1 h 26, `kaifosh`
  8 minuti: `../elenco_scratch.md`, sezione D) e decidere un manifest nuovo per i dataset con i sidecar non identici.
- Fare posto riducendo ottobre a uno stato finale per run (pacchetto F): restano liberi 39,93 o 26,45 GiB, sotto la soglia di
  40 e, con i soli sette gemelli per nome, sotto i 30 della linea 1.
- Chiedere l'estensione di `$WORK` (decisione 4).

## 6. Il `touch`

- La guida CINECA mette in guardia dall'uso di `touch` «or similar methods» per allungare la conservazione su `$SCRATCH`, dice
  che queste pratiche sono controllate e prevede restrizioni fino al ban; l'avviso di attivazione della pulizia le chiama
  proibite. Citazioni e indirizzi in `../../scratch_refresh_20261204/LEGGIMI.md`, righe 26-51.
- I due giri fatti (15/10 e 12/11) sono precedenti alla lettura di quella regola (04/12). Un terzo sarebbe fatto sapendolo.
- Nella voce dell'11/12 di `docs/decisioni.md`, quella della firma dei job di copia e scambio, ho scritto: «Claude non propone
  ne' invia giri di `touch`; la sospensione della regola e' una proposta di Claude (decisione 5 del piano), non ancora decisa
  da Simone» (righe 8290-8291). È un impegno mio; la regola D9 e la sua sospensione restano decisioni di Simone.
- **Posizione mia:** lo sconsiglio e non lo invio senza un sì scritto di CINECA. La sanzione cadrebbe sull'utente con cui girano
  tutte le linee, compresa la continuazione della linea 3 a 49.046 passi (194,67 GPU-ore nel testo di Simone).
- **Che cosa c'è al suo posto.** I checkpoint entrano su `$WORK` con la copia della sezione 5. Se conta l'ultimo accesso (lo
  scrive la guida; tabella riassuntiva e messaggio del giorno dicono solo «older than 40 days»: sezione 8), i dati restano
  vivi solo dove un job li legge davvero: per undici dataset è così, per `emg2pose` in parte (sezione 3.5). Per il resto
  Simone ha detto «riscarichiamo la roba che perdiamo e che non sta in work»: quali perdite accettare (grezzi, cache, SEEDS,
  dati di test) è la decisione 6, non ancora presa. Due avvertenze sul riscaricare: il piano stima i grezzi pubblici
  (1.119,7 GiB) in alcuni giorni, non in poche ore (`../LEGGIMI.md`, sezione 5), e il corpus rigenerato non è identico.
- **Se contasse la data di modifica**, i dati di training sarebbero esposti tutti dal 22/12 e la copia non basterebbe per loro
  (364 GiB non entrano in `$WORK` né in `$FAST`).
- **La strada conforme che toglie il dubbio** è la richiesta a CINECA (decisione 4, bozza pronta dal 10/12): può chiedere
  quale data conta e che cosa si può fare per un corpus in uso da una campagna in corso.

## 7. Linea 3: finestra degli scambi, ingressi, spazio

Dal piano `36412bf3` (vincoli 2, 3 e 4). Non ho concordato nulla con la linea 3: queste sono le mie letture e le mie domande.

- **Finestra (vincolo 2).** Gli scambi aspettano la coda di Simone vuota, senza prefissi (scelta di Simone del 14/12). Letture
  dell'attesa: il 14/12 alle 23:55 e il 15/12 alle 10:26 in coda c'erano solo job della linea 3; oggi, dalle 11:43 alle
  12:58, i due job della linea 3 (21714 e 21716: in attesa fino alle 12:43, in esecuzione dalle 12:58) più altri job di
  Simone, fra 1 e 3; alle 13:14 solo i due della linea 3. In nessuna lettura la coda era vuota; l'attesa legge solo con un
  certificato ssh valido, quindi non ha letto dalle 05:27 alle 10:26 del 15/12 e dalle 22:28 del 15/12 alle 11:13 del
  16/12. Il piano chiede di lasciare la coda libera anche dal nuovo checkout fino alla chiusura dei due scambi.
  **Domanda a chi opera la linea 3:** fra la fine di 21714 e 21716 e l'invio del checkout della continuazione, in quale
  intervallo potete tenere la coda libera? Servono due job brevi sulla partizione seriale (circa 5 e 4 minuti di lavoro, più
  l'attesa in coda) con le letture fra un passo e l'altro, e la coda libera anche dagli altri job di Simone. La finestra del
  gruppo 2 la scrivo nel registro prima dell'invio.
  Per la sicurezza dei dati gli scambi non hanno fretta: le nove cartelle hanno la copia verificata su `$WORK`. Se la pulizia
  guarda l'ultimo accesso, le sorgenti su `$SCRATCH`, lette dal job di copia il 14/12, non sono esposte prima del 23/01. Se una
  sorgente sparisse prima dello scambio, il link su `$WORK` resterebbe rotto fino allo scambio, che chiederebbe
  `RESTORE_SWAP_SOURCE=ignore`: è fuori dalla firma e serve un sì di Simone. Un job che scrive in una delle quattro
  `contrastive_*` dopo il 14/12 fa fallire il controllo dello scambio.
- **Ingressi (vincolo 3).** La garanzia che il vincolo chiede non la posso dare: dove guarda la pulizia non è verificato
  (sezione 8). Il piano dice che senza garanzia gli invii si sospendono e la conservazione si coordina con chi gestisce lo
  storage: la scelta è di chi opera la linea 3 e di Simone. Quello che posso dare sono le date. Se conta l'ultimo accesso:
  le registrazioni di pretraining di undici dataset sono state lette il 15/12 (40 giorni dopo: 24/01/2027); in `emg2pose`
  5.837 registrazioni di pretraining hanno l'ultimo accesso fra il 19 e il 29/11 (1.366 il 19/11: 40 giorni dopo è il
  29/12; 2.061 il 22/11: 01/01; 2.409 il 29/11: 08/01) e altre 1.709 fra il 2 e il 5/12 (11-14/01); per le pose di
  `emg2pose_pose` i numeri sono 5.883 e 1.761. Restano esposte da quelle date se nessuna fase le campiona prima. Le sessioni
  di test di `emg2pose`: 283 registrazioni ferme al 12/11 e 5.884 al 19/11; pose di 6.079 sessioni ferme al 12/11.
  `pose_stats.json` è una copia unica su `$SCRATCH` (sezione C di `../elenco_scratch.md`) ed è stato letto oggi: lo metterei
  nella copia. Se contasse la data di modifica, tutti gli ingressi sarebbero esposti dal 22/12.
- **Spazio (vincolo 4).** `$WORK`: 130,62 GiB liberi alle 12:21 (quota del progetto, condivisa). Con il pacchetto C ne
  restano fra 37,22 e 65,45: sopra i 15 che la linea 3 chiede di riservare. `$SCRATCH` dell'utente non ha una quota
  configurata (`CLAUDE.md`): per i 20 GiB chiesti lì non c'è nulla da riservare da parte mia.

## 8. Limiti

- **Quale data guarda la pulizia non è verificato.** La guida scrive «not accessed for more than 40 days» e l'avviso di
  attivazione vieta di modificare gli «access times»; la tabella riassuntiva della guida e il messaggio del giorno dicono solo
  «older than 40 days». In `docs/decisioni.md` (voce del 01/10, righe 1037-1039) la data di modifica è riportata come
  «informazione di Simone, non verificata». Se contasse la modifica, dal 22/12 sarebbe esposto tutto il corpus, anche la
  parte che i training leggono, perché il giro del 12/11 ha portato al 12/11 anche le date di modifica (campione del 04/12).
  In quel caso la copia protegge comunque i checkpoint; per i dati di training resterebbero la richiesta a CINECA (decisione
  4) o riscaricare e rigenerare.
- L'identità dei gemelli non è provata: la prova è sha256 nel job.
- Le classi delle cartelle vengono dai documenti, non dalle linee; per sei cartelle di collaudo la prova l'ho trovata io
  cercando i nomi brevi, dopo che i lettori non l'avevano trovata nei passaggi che avevo dato loro.
- Il manifest usato per il confronto è la copia sul Mac del 15/10; non ho confrontato il suo sha256 con quello su `$WORK`.
- Chi abbia letto i dati il 15/12 e fra il 19/11 e il 05/12 non l'ho guardato.
- La lettura completa di `emg2pose` e `emg2pose_pose` è stata fatta mentre giravano 21714 e 21716: è una fotografia in
  movimento, e le date di oggi sono già più recenti di quelle scritte qui.
- I sei dataset piccoli del manifest che non stanno in `$SCRATCH/data/processed` (`camargo2021`, `capgmyo`, `csl_hdemg`,
  `grabmyo`, `ninapro_db5`, `putemg`: 373 sessioni) oggi non li ho letti.
- Le piccole copie uniche della sezione C non sono ancora sul Mac.
- Dopo la rilettura ho cambiato numeri e proposta (sezione 11): le parti nuove non sono state rilette da altri.

## 9. Testo per GPT e per le linee

```text
Storage, decisione 3 (checkpoint di runs/ su SCRATCH, 118,41 GiB, 92,19 non letti dal 12/11). Scheda di Claude:
results/infra/scratch_plan_20261210/decisione3_20261216/LEGGIMI.md, ramo claude/temponet-db8-20261109.
Su WORK ci sono 130,62 GiB liberi. Proposta di Claude, non ancora decisa da Simone: copiare su WORK le 11 cartelle dei training
veri (novembre: scaling_300m_20261104, scaling_49046_20261118, tokenizer_20261103, consolidation_20261104, logsquare_20261105;
ottobre: w1cal, pilot_obiettivi, w1arm, pilot_posa, step1_ab_0810, sanity_0410) e lasciar scadere le 11 di collaudo (w1gd_1410,
w1cat_1510, w1pf_1510, w1arm_collaudo, pilot_obiettivi_collaudo, pilot_posa_collaudo, rvq_diag_channel_0410, w1_collaudo_0710,
w1_psd_0710, step1_smoke_0710, infra1_ddp_1210).
Mi servono quattro risposte, con il nome di chi risponde:
1. C'è una cartella di collaudo che deve sopravvivere? (w1cat_1510 è la sorgente della cache w1sel_1610.)
2. Delle cartelle di ottobre (42,75 GiB, nessun uso futuro trovato nei documenti) servono tutti gli stati o basta lo stato
   finale di ogni run (19,37 GiB)? Ce n'è una che si può lasciar scadere?
3. Dentro scaling_300m_20261104 servono ancora production_memory_v1 (4,36 GiB, sembra il checkpoint tecnico del collaudo S3) e
   T100-G-300M-19618-from5000 (4,35 GiB)?
4. I dati di test e il benchmark del corpus processato fermi al 12/11 (48,90 GiB: test di sette dataset, kaifosh, pose di test di
   emg2pose) rigenerati non sarebbero identici per sei dataset. Per le valutazioni servono identici a quelli del manifest-v1?
   Insieme a tutti i checkpoint non entrano su WORK con un margine di 40 GiB.
Per chi opera la linea 3 (piano 36412bf3, vincoli 2 e 3): in quale intervallo, fra la fine di 21714 e 21716 e l'invio del checkout
della continuazione, potete tenere la coda libera per i due scambi? E sappiate che in emg2pose 5.837 registrazioni di pretraining
hanno l'ultimo accesso fra il 19 e il 29/11: se la pulizia guarda l'accesso sono esposte dal 29/12, salvo che una fase le legga.
```

## 10. File di questa cartella

| File | Che cosa contiene |
|---|---|
| `letture_runs_20261216.txt` | quote, elenco di `runs/` per file, copie su `$WORK`, registri `CLEAN_*`, i due job della linea 3 |
| `letture_work_runs_20261216.txt` | che cosa c'è in `$WORK/wearusfm_runs/runs` |
| `letture_processed_atime_20261216.txt` | per dataset, file e GiB per data di ultimo accesso |
| `letture_pulizia_20261216.txt` | date dei file alla radice dello `$SCRATCH` (senza nomi), messaggio del giorno, registri `CLEAN_*` |
| `confronto_esposti_manifest_20261216.txt` | i file fermi al 12/11 per split del manifest (solo conteggi) |
| `accessi_per_split_emg2pose_20261216.txt` | `emg2pose` e `emg2pose_pose`: file e GiB per split e per data di ultimo accesso |
| `peso_split_manifest_20261216.txt` | peso atteso delle registrazioni per dataset e split, dal manifest |
| `tabella_decisione3_20261216.txt` | pesi, fasce e pacchetti |
| `stati_finali_ottobre_20261216.txt` | peso di un solo stato finale per run di ottobre |
| `classi_cartelle_lettori_20261216.json` | che cosa dicono i documenti di ogni cartella (tre lettori in sola lettura) |
| `rilettura_scheda_20261216.json` | i rilievi dei tre lettori sulla prima stesura |
| `strumenti/` | gli script delle letture e dei conteggi |

## 11. Rilettura

La prima stesura di questa scheda e delle due voci di registro è stata riletta contro le fonti da tre lettori in sola lettura
(numeri, fonti, scettico): 220 affermazioni controllate, 4 rilievi bloccanti (3 distinti) e 26 minori. I bloccanti: le
194,67 GPU-ore scritte come «appena autorizzate» senza la fonte (ora c'è la frase di Simone, sezione 2); «ciò che Simone
stesso dice di poter riscaricare o rifare», più largo delle sue parole; la data del 24/01/2027 data alla linea 3 senza la
condizione sull'ultimo accesso. Li ho corretti tutti, con i minori (soglie, intervalli con il caso peggiore, righe citate,
gemelli per cartella, messaggio del giorno, costo). Due minori chiedevano solo una nota sugli arrotondamenti: le somme per
cartella possono differire di 0,01 GiB dai totali, che vengono dai byte.

Dopo la rilettura sono arrivati i conteggi completi di `emg2pose` e `emg2pose_pose` e ho rifatto i pacchetti: sezioni 3.5, 5 e
7 e i punti 2-4 della sezione 1 sono in parte nuovi e li ho controllati solo io, contro i file elencati nella sezione 10.
