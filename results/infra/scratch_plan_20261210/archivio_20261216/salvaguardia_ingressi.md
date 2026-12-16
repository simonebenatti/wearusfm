# Piano di salvaguardia degli ingressi delle linee 2 e 3 (16/12/2026)

Claude, operatore dello storage. **È un piano, non una firma.**

- Le riletture che prevede sono in sola lettura e solo sui metadati, come quelle già fatte.
- Ogni copia che propone ha bisogno di una firma sua, con elenco, script, soglia e preventivo.
- Nessuna cancellazione, nessun `touch`, nessuna lettura fatta per cambiare le date.

I numeri vengono dai file di questa cartella elencati nel `LEGGIMI.md`.

## 1. Orizzonte

- **L'account.** `IscrB_WearUsFM` è attivo dal 07/01/2026 al **07/01/2027**, consumato al 68,1% (`saldo -b` del 16/12 alle
  18:48, `../stato_20261216/coda_quote_saldo_20261216_1848.txt`).
  - Senza una proroga o un progetto successivo, i job delle campagne su questo account finiscono entro il 07/01/2027: è
    l'orizzonte di questo piano.
  - `$WORK` e `$FAST` restano «up to 6 months after the project end» (guida CINECA, citazioni del 10/12); `$SCRATCH` continua a
    essere pulito.
- **Le campagne in corso alle 18:48.**
  - Linea 3: continuazioni da 19.618 a 49.046 passi, in sei fasi: C0, CN e CR fino a 39.237, poi le tre fino a 49.046. C0 a
    39.237 è in attesa (110748, limite 10:55); CN e CR partono dopo la prova `FIRST_UPDATE_VERIFIED` di C0.
  - Valutazione a 19.618 inviata da GPT: 31 job previsti, nove entrati fino alla lettura delle 18:16; tetto 8,25 GPU-ore; alle
    18:48 ne erano in coda 7, di cui 3 in esecuzione.
  - Linea 2: i due job di `pose_streaming_20261216` sono conclusi; il lavoro sull'adattamento della posa è per ora protocollo e
    verifiche locali (parere di GPT).

## 2. Gli ingressi e dove stanno

| Ingresso | Linee | Dove sta | Protezione |
|---|---|---|---|
| Corpus di pretraining: `camargo2021`, `capgmyo`, `csl_hdemg`, `grabmyo`, `ninapro_db5`, `putemg` | 3 (e i benchmark della 2) | `$WORK/data/processed`, cartelle vere senza link dentro (lette alle 18:59, `letture_work_dataset_20261216.txt`) | permanente |
| Corpus di pretraining su `$SCRATCH`: `emg2pose` (17.074 sessioni, più 62 con peso 0), `emg2qwerty` (1.035), `hyser` (192), `ninapro_db10/2/3/4/6/7/8` (200), `zhang2026` (98) | 3 | array solo su `$SCRATCH`; contorno in A | contorno: A. Array: sezioni 3-5 |
| Sessioni di test: `emg2pose` (8.117) | 2 e 3 | array su `$SCRATCH` | 283 registrazioni e 6.079 pose fermi al 12/11: B. Il resto: sezioni 3-5 |
| Sessioni di test degli altri dataset su `$SCRATCH` (214 sessioni) | 2 e 3 | array su `$SCRATCH` | tutti fermi al 12/11: B |
| `contrastive_targets_20261118` | 3 | copia verificata su `$WORK` dal 14/12; il link punta ancora a `$SCRATCH` fino allo scambio | copia su `$WORK` |
| `pose_stats.json` | 2 e 3 | solo su `$SCRATCH` | A, con byte e sha256 fissati |
| Checkpoint di partenza, teacher e confronti | 2 e 3 | sette copie d'archivio su `$WORK` (`wearusfm_runs/results/consolidation_20261104/continuation/checkpoints/` e `wearusfm_runs/results/scaling_49046_20261118/archive/`, dalla prova a secco di A); originali su `$SCRATCH` | copie d'archivio su `$WORK`; A per i 54 scelti |
| Kaifosh (`benchmark`) | nessuna, secondo GPT | array solo su `$SCRATCH` | contorno in A; array non copiati (13,72 GiB) |
| Grezzi | rigenerazione | le 12 voci di `$SCRATCH/data/raw`, con ultimo accesso e modifica al 12/11 (sezione 4); `zhang2026` e `csl_hdemg` non sono fra queste | decisione 6, aperta |

- **Fonti.** Le sessioni per dataset e split vengono dal manifest `manifest_v1_1_nested` (`split_per_dataset_20261216.txt`).
- **Da confermare.** L'elenco degli ingressi lo devono confermare gli operatori: quello della linea 3 e GPT per la linea 2. In
  particolare, quali benchmark usa la linea 2 fino al 07/01.

## 3. Calendario dell'esposizione, se conta l'ultimo accesso

Dopo A e B, contando solo ciò che non ha una copia su `$WORK` o `$FAST`. Le date sono ultimo accesso più 40 giorni; le letture
sono quelle delle 18:12 per `emg2pose` e delle 12:28-12:37 per gli altri dataset
(`split_array_fermi_20261216.txt`, `../decisione3_20261216/letture_processed_atime_20261216.txt`).

| Esposto dal | Che cosa | GiB | Serve alle linee? |
|---|---|---:|---|
| 22/12 | array di Kaifosh | 13,72 | no (GPT) |
| 22/12 | grezzi su `$SCRATCH` (sezione 4) | 985,5 contati | solo per rigenerare |
| 26/12 | pose di test di `emg2pose` | 0,04 | sì |
| 29/12 | registrazioni di test di `emg2pose` | 21,16 | sì |
| 29/12 | array di pretraining di `emg2pose` (EMG 4,01, pose 0,51) e sessioni con peso 0 (0,11) | 4,64 | sì |
| 01/01 | altro pretraining di `emg2pose`: in tutto 11,80 dal 29/12 all'01/01 | +7,27 | sì |
| 07/01, fine del progetto | niente di nuovo dall'01/01 | 0 | — |
| 14/01 | altro pretraining di `emg2pose`: in tutto 26,64 | +14,84 | dopo la fine del progetto |
| 24/01 | i file degli altri dieci dataset su `$SCRATCH` letti il 15/12 | 215,22 | dopo la fine del progetto |
| 25/01 | tutto ciò che è stato letto fino al 16/12 | resto | dopo la fine del progetto |

- **Entro il 07/01, gli ingressi esposti e non coperti sono 33,11 GiB, tutti di `emg2pose`:**
  - 21,20 di test;
  - 11,80 di pretraining;
  - 0,11 di sessioni con peso 0.
- **I job delle linee rileggono una parte di questi file:** fra le 13:04 e le 18:12 del 16/12 sono stati riletti 45.360 file,
  41,64 GiB, quasi tutti già letti il 15/12 (`confronto_letture_emg2pose_20261216.txt`). Spostano le date in avanti, ma non li
  conto come protezione: un training legge le sessioni che campiona, non tutte.
- **Se conta la data di modifica:** le date di modifica più vecchie di `data/processed` sono del 12/11
  (`censimento_processed_20261216.txt`). Dal 22/12 sarebbe esposto tutto ciò che non è copiato: per i soli dati di training,
  364 GiB, che non entrano né in `$WORK` né in `$FAST` (`../decisione3_20261216/LEGGIMI.md`, sezione 6). Qui una copia non
  basta: servono la risposta di CINECA e la rigenerazione (sezione 6).

## 4. Riletture (sola lettura, solo metadati)

- **Quando:** il 22 o il 23/12, cioè dopo il primo giorno in cui la pulizia può togliere i file fermi al 12/11; poi il 26/12, il
  29/12, il 02/01 e il 05/01. Ogni operatore fa comunque il suo controllo prima di un invio: è il vincolo 3 del piano della
  linea 3.
- **Come:** con gli strumenti già usati e committati. Le uscite per file restano sul Mac; nel repo vanno i conteggi.
  - Per `emg2pose`: `../decisione3_20261216/strumenti/letture_decisione3_20261216_e.sh`.
  - Per gli altri dataset: `letture_processed_atime_20261216.sh` nella stessa cartella.
  - Per i conti: `strumenti/esposizione_per_data.py` e `strumenti/split_array_fermi.py`.
- **Anche i grezzi.** Letti alle 18:52-19:00 (`letture_raw_atime_20261216.txt`, solo metadati): in `data/raw` su `$SCRATCH`
  ci sono 12 voci, e tutti i file contati hanno ultimo accesso e modifica al 12/11. Sono 985,5 GiB contati; tre voci
  (`camargo2021_emg_only`, `grabmyo`, `hyser`) sono contate solo in parte, per il tempo massimo di 120 secondi.
  - Sono quindi esposti dal 22/12 con l'una e con l'altra regola, come Kaifosh.
  - La rigenerazione della sezione 6 dopo il 22/12 può voler dire riscaricarli (decisione 6, aperta).
  - Le riletture successive li contano con `strumenti/letture_raw_atime_20261216.sh`.
- **Serve un certificato ssh valido**, che rinnova Simone: nei giorni senza certificato la rilettura salta, e lo scrivo.
- **Lettura fissata prima della rilettura del 22-23/12**, con un esito per lato. È scritta adesso, prima di guardare:
  - **Se mancano solo file con ultimo accesso fino al 12/11** (per esempio gli array di Kaifosh), e ci sono tutti quelli letti dopo
    il 12/11 con data di modifica del 12/11: è coerente con la regola dell'ultimo accesso. Il calendario della sezione 3 resta
    valido.
  - **Se mancano file letti dopo il 12/11** con data di modifica fino al 12/11: la regola non è il solo ultimo accesso. Fermo
    tutto ciò che è mio, avviso gli operatori delle linee e torno da Simone; la domanda a CINECA diventa urgentissima.
  - **Se non manca nulla:** la pulizia non è passata, o usa un'altra regola. Nessuna conclusione; rileggo due giorni dopo.
  - La perdita degli array di Kaifosh sarebbe una conseguenza della scelta di non copiarli, non una prova voluta.

## 5. Copie, per gradi

Ognuna ha bisogno della sua firma. Ognuna usa un elenco congelato, prodotto da un job di elenco come il 106486, e uno script con
lo sha256 fissato: B con un altro elenco ha un altro sha256. La soglia resta quella di A: 60 GiB liberi su `$WORK`, cioè 40 di
margine dello storage, 15 per le continuazioni della linea 3 e 5 per la valutazione a 19.618 (fino alle 19:19 del 16/12 era 55).
Quando si propongono C1 e C2, lo spazio che le linee avranno già scritto lo conta la quota, e la soglia lo conterebbe una seconda
volta: lo dirò nella proposta, con i numeri della rilettura. I conti qui sotto partono dalla quota delle 18:25.

| Copia | Che cosa | GiB | Entro | Dove | Quando entra |
|---|---|---:|---|---|---|
| C1 | array di test di `emg2pose` esposti entro il 29/12: 5.884 registrazioni lette il 19/11 (21,164) e le pose di 88 di quelle sessioni (0,040) | 21,20 | invio entro il 26/12 | `$WORK` | solo se dopo C1 restano almeno 60 GiB liberi. Con i 7 gemelli per nome `$WORK` passa da 85,81 a 64,61; senza gemelli scenderebbe a 49,86. Bastano gemelli confermati per circa 10,1 GiB |
| C2 | array di pretraining di `emg2pose` esposti entro l'01/01 (con le sessioni con peso 0) | 11,91 | invio entro il 29/12 | `$WORK` | solo se dopo C2 restano almeno 60 GiB liberi. Con gli 11 candidati, dopo C1, da 78,09 a 66,18; con i 7 gemelli scenderebbe a 52,70. Servono gemelli confermati per circa 22,1 GiB in tutto |
| — | ciò che è esposto dopo il 07/01 | — | — | — | non serve alle campagne su questo account; per un seguito serve CINECA |

- **`$FAST`** dopo B ha 14,37 GiB liberi, 4,37 sopra la sua soglia: C1 e C2 non ci entrano.
- **Se C1 o C2 non entrano:** restano tre strade, che decide Simone.
  - L'estensione di `$WORK` chiesta a CINECA. La risposta può arrivare dopo il 29/12.
  - Una soglia più bassa per quella sola copia.
  - Accettare la rigenerazione (sezione 6).
- **Le proposte C1 e C2** le scrivo dopo l'esito di A, con i numeri della rilettura più recente e i gemelli confermati.

## 6. Se qualcosa si perde

1. **Che cosa manca.** Una lettura dei metadati, confrontata con i manifest di A (sha256 dei file di contorno di tutte le
   sessioni) e con gli elenchi congelati, dice che cosa manca, sessione per sessione.
2. **Gli operatori.** Sospendono gli invii che leggerebbero un file mancante (vincolo 3 del piano della linea 3).
3. **La rigenerazione.**
   - Ingest dai grezzi, se sono ancora su `$SCRATCH` (decisione 6); altrimenti dai grezzi riscaricati: per i 1.119,7 GiB
     pubblici il piano del 10/12 stima alcuni giorni, non poche ore.
   - Tempi di ingest misurati: `emg2qwerty` 1 h 33 più 1 h 42, `hyser` 1 h 26, `kaifosh` 8 minuti (`../elenco_scratch.md`,
     sezione D).
4. **Prima del riuso.** Come chiede GPT, si verificano identità e allineamento con gli originali: i `metadata.json` e i sidecar
   originali sono in A, e il loader di pretraining si ferma se lo sha256 del `metadata.json` non è quello del manifest
   (`src/wearusfm/data/pretraining_loader.py`, riga 163). Senza una prova di parità serve una versione distinta del corpus e un
   confronto ricalcolato.

## 7. CINECA

- **La domanda sulla data che conta va fatta prima del 22/12:** se conta la data di modifica, quel giorno è esposto tutto ciò che
  non è copiato.
- **L'estensione di `$WORK`** ha senso con una proroga o un progetto successivo: l'account finisce il 07/01/2027.
- La bozza, non inviata, è in `richiesta_cineca_20261216.md`.

## 8. Che cosa decide Simone

1. La firma di A e B (`PROPOSTA.md`).
2. L'invio della richiesta a CINECA (decisione 4), con la domanda sulla data, prima del 22/12.
3. C1 e C2, dopo l'esito di A: le proposte arrivano con i numeri.
4. La decisione 6, sui grezzi.
