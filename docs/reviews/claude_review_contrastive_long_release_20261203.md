# Review finale di Claude: release dei sei training contrastivi lunghi RMS100/fast125 (GPT `d58b12f0`)

03/12/2026. Revisore: Claude. Linea 3: scienza e codice a GPT; i lanci alla chat Claude «0- leggi le tabelline».
Commit esaminato `d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545`, ramo `origin/codex/contrastive-target-windows-20261118`
(punta riletta più volte durante la review, l'ultima subito prima di pubblicare: invariata). Base del diff operativo
`6aa43199594c4e6f035544985f2fc9548b053e45`: 26 file, 2.773 righe aggiunte e 10 tolte. Le due letture sono in
`controlli/letture_locali.out.txt`. Il rapporto storico del preflight resta `FAILED_REQUIRES_REVIEW`.

## Verdetto

**Approvo il deploy. Nessun rilievo bloccante.**

Blocco chiesto dal protocollo, emesso da `python3 scripts/release/contrastive_long_binding.py describe` sul checkout
pulito del commit esaminato:

```contrastive-long-release-review
{
  "schema": "contrastive-long-release-review-v1",
  "verdict": "APPROVED_FOR_DEPLOY",
  "reviewed_commit": "d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545",
  "decision_sha256": "b679159eee385f1370b503f2bcaf500130a2f1a61e2862998ec01c07dab36164",
  "budget_sha256": "0880c156947e2e364a9604d37a556af1c3df2364b5140b125748e611fce04b46"
}
```

- **Che cosa copre.** Il commit di binding, il checkout congelato e i sei training previsti (C0, CN e CR a 5.000 e a
  19.618), entro 131 GPU-ore e 1.048,27 ore locali richieste. Simone, 03/12: «Il mio via copre già il checkout e i sei
  training previsti.»
- **Che cosa non copre.** Rilanci, valutazioni a valle, modifiche al codice o alle regole di lettura.
- **Il limite da sapere.** Le mie prove girano tutte su CPU, sul Mac. Su GPU il codice nuovo gira per la prima volta
  dentro la campagna: i tre controlli O-A, O-B e O-C esistono per questo. Che cosa resta non verificato è elencato più
  sotto, senza giri di parole.
- **Passaggio.** Pubblicata la review, passo alla chat «0- leggi le tabelline» lo SHA del pacchetto e lo SHA del commit
  di questa review, insieme alle sei accortezze qui sotto.

| Punto del prompt di GPT | Esito |
|---|---|
| 1. Evidenze ammesse dall'adattamento | **Confermato.** Passano solo i quattro primi momenti di CN già spiegati. 75 alterazioni rifiutate su 76; l'unica accettata scrive lo stesso tetto come `131.0` |
| 2. O-A, O-B, O-C, arresti e neutralità | **Confermato su CPU.** 270 parametri su 270 nei tre bracci; 2.086 valori di gradiente per braccio; ricevute scritte dal trainer vero accettate dal lettore vero. Le alterazioni provate vengono rifiutate; l'unica eccezione è un caso di C0 accettato per disegno, perché C0 non ha un riferimento storico |
| 3. Costruttore, tempi, un tentativo per ID, archivio | **Confermato**, con sei accortezze per chi lancia. Il codice accetta anche un ordine d'invio sbagliato: l'ordine giusto è quello del protocollo |
| 4. Pubblicazione | Questo file e la cartella `claude_review_contrastive_long_release_20261203_evidence/` accanto |

## Sei accortezze per chi lancia

Non chiedono modifiche al codice e non aggiungono job. Le prime due ripetono l'ordine del protocollo: vanno seguite
alla lettera, perché il costruttore non ferma l'ordine sbagliato.

- **C-1. Mai un comando con `--dopo`.** Preparare il comando di una fase iniziale solo dopo `COMPLETED|0:0` del
  checkout. Preparare quello di una continuazione solo dopo `COMPLETED|0:0` della propria fase a 5.000 e con la ricevuta
  `PASSED` in archivio. Controllo pratico: nel campo `cmd` restituito non deve comparire `--dopo`.
  - Perché, fase iniziale: con il checkout ancora in coda il costruttore rende un comando con dipendenza verso uno
    script che non esiste ancora. `sbatch` lo rifiuta e l'ID, che è monouso, è bruciato: la cella si chiude.
  - Perché, continuazione: il job partirebbe appena finisce la fase 1 e chiede subito lo stato all'accounting, senza
    attese né secondi tentativi. Se l'accounting è in ritardo di pochi secondi la cella si chiude per un falso allarme.
- **C-2. La prima continuazione parte da sola.** All'avvio ogni continuazione interroga `sacct` dal nodo di calcolo
  (30 secondi al massimo, un solo tentativo). Nel progetto non c'è un precedente di `sacct` dentro un job e non ho
  potuto verificare che dai nodi risponda (dettagli sotto). Inviare la prima continuazione pronta; inviare le altre due
  solo quando nella sua cartella `control/<CELLA>/` compare `release.json`: quel file viene scritto solo dopo che il
  controllo dell'accounting è passato.
  - Se `sacct` non risponde: il job fallisce all'avvio, il trainer non parte, la cella si chiude con
    `FAILED_REQUIRES_REVIEW`. Su WORK finisce una copia inutile del checkpoint a 5.000 e delle metriche della fase 1
    (circa 0,54 GB stimati). La fase 1 resta intatta. Per continuare serve una nuova release: non inviare le altre due
    e avvisare Simone e GPT.
- **C-3. Quota di WORK prima di ogni invio.** `lfs quota` prima del checkout e prima di ciascuno dei sei invii. La
  campagna scrive su WORK circa 3,9 GB d'archivio (stima in `controlli/controlli_finali.out.txt`) e un checkout da
  circa 0,12 GB (l'ultimo checkout contrastivo occupa 116 MB, `leonardo/letture3_20261203.out.txt`). Alle 18:46 del
  03/12 erano liberi 30,97 GiB su 1 TiB, quota condivisa con altri utenti e altre linee. Soglia che propongo io, non
  firmata: sotto 10 GiB liberi non inviare e segnalarlo a Simone.
  - Perché: se la copia d'archivio di una fase 1 fallisce per quota, la fase resta solo su SCRATCH e la continuazione
    di quel braccio è chiusa in questa release.
- **C-4. Controllo d'ingresso sul login con l'ambiente del launcher.** Dal checkout congelato, dopo `module purge`,
  `module load profile/deeplrn`, `module load cineca-ai/4.3.0` e `source $WORK/venv_wearusfm/bin/activate`, eseguire il
  comando del passo 4 del protocollo. L'uscita deve dire `release_valid=true` e `execution_started=false`. Ripeterlo
  subito prima di ogni invio: non crea cartelle. Per una continuazione rilegge anche l'archivio della fase 1 e
  l'accounting.
- **C-5. Il commit di binding va su un ramo di Claude.** Mai sul ramo di GPT né su `main`. Su Leonardo solo il
  riferimento `deploy/<nome>`, mai `main`. Il file della review non va toccato: il blocco deve comparire una volta
  sola, con fine riga LF.
- **C-6. Se un braccio si ferma.** Avvisare subito Simone e GPT. Gli altri bracci proseguono come dice il protocollo
  («I bracci possono avanzare indipendentemente»), salvo indicazione diversa. Nessun rilancio: ogni ID è monouso e la
  firma D-3 lascia fuori i nuovi tentativi.

## Due rischi che restano

1. **`sacct` dal nodo di calcolo.** Il servizio di accounting è `slurm-slurmdbd.userservices.svc.kube.local`, porta
   6819. Dal login si risolve su un indirizzo 10.0.248.x. I nodi di calcolo hanno l'indirizzo SLURM sulla rete
   10.128.x (InfiniBand, presente anche sul login) e il nome del nodo si risolve su 10.1.0.x. Nessuna lettura mostra
   una strada fra i nodi e 10.0.248.x: non so se dai nodi il servizio è raggiungibile. La C-2 limita il danno a una
   cella. Una prova di sola lettura durante una fase 1 lo chiarirebbe ore prima: dal login, `ssh <nodo del job>` e lo
   stesso `sacct` che usa il controllore. È un accesso nuovo: lo decide Simone.
2. **Prima esecuzione su GPU del codice nuovo.** La lettura dei gruppi DDP gira per la prima volta sul torch 2.2 del
   cluster all'aggiornamento 5.000 di ogni fase 1, dopo circa un'ora e cinquanta di training. Le funzioni che usa
   esistono nel torch del cluster (lette nello stub e nel sorgente Python) e sul Mac i test passano con torch 2.14 su
   CPU. Se la lettura fallisse, la fase si fermerebbe prima dell'aggiornamento 5.000, senza checkpoint a 5.000: circa
   7,1–7,4 GPU-ore per braccio secondo la proiezione (il tetto richiesto è 11,3–11,7) e la cella chiusa. Lo ritengo
   poco probabile. Chi vuole ridurre l'esposizione può inviare una sola fase 1 e le altre due dopo che la prima ha
   superato il passo 5.000: costa circa due ore di calendario, per questo non ne faccio una condizione.

## Raccomandazioni

- **Lettura anticipata di O-B.** Dopo circa un quarto d'ora di training un braccio ha superato i 576 passi. Dal
  checkout congelato, sul login, con l'ambiente del launcher, questo comando applica la stessa funzione di O-B al file
  delle metriche su SCRATCH, in sola lettura:

  ```bash
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -c 'import json,sys; sys.path.insert(0,"scripts"); from release import contrastive_long_readout as R; arm=sys.argv[1]; pin=R.read(R.PROPOSAL/"estimate.json")["arms"][arm]["metrics_sha256"]; print(json.dumps(R.prefix_gradients(R.Path(sys.argv[2])/arm/"metrics.jsonl", R.BENCHMARK/arm/"metrics.jsonl", pin)))' C0 "$SCRATCH/wearusfm_runs/contrastive_targets_long_20261203/runs"
  ```

  - Provato sul Mac, alla lettera, dal clone del commit esaminato (`controlli/letture_locali.out.txt`): con un file di
    600 righe stampa i conteggi (2.086 valori); con un file di 300 righe risponde `O-B: missing update 301`.
  - Come leggerlo: solo `O-B: missing update N` vuol dire «file ancora corto», e non è un esito. Ogni altro messaggio
    `O-B:` è un esito della regola: valore diverso (`update N campo: historical X, observed Y`), campo mancante o in
    più, valore non valido, passo fuori ordine, impronta del benchmark diversa.
  - È la stessa regola letta prima, non un cancello nuovo. Con un esito negativo l'operatore non ferma niente da solo:
    avvisa Simone e GPT.
- **File che restano solo su SCRATCH.** L'archivio su WORK prende checkpoint finale, riepilogo, configurazione,
  metriche, ricevute dei gruppi DDP, profili numerici e file di controllo. Restano fuori, fra gli altri,
  `pose_panel.jsonl`, `fixed_eval.jsonl`, `pose_provenance.json`, `origin_sessions.json`, `fixed_eval_set.json`,
  `pose_panel_set.json` e il checkpoint salvato col nome del passo (`checkpoint_step0005000.pt`; quello di fine fase,
  `checkpoint.pt`, è in archivio). Su SCRATCH scadono a 40 giorni: copiare alla raccolta i file scientifici piccoli.
- **Tempi della prima cella.** Registrare quanto passa dall'avvio del job al primo passo e dalla fine del training alla
  fine dell'archivio: dice quanto dei 300 secondi di riserva si consuma davvero.
- **Rinfresco di SCRATCH.** Il giro previsto per il 03/12 non risulta: nel registro dei job del Mac le voci di
  rinfresco sono solo quelle del 15/10 e del 12/11 (`controlli/letture_locali.out.txt`) e alle 18:46 le radici dei
  dati su SCRATCH portano ancora la data del 12/11. Quei file scadono dal 22/12. Non blocca i training di questi
  giorni. Il protocollo affida il controllo all'operatore.
- **Nota di coordinamento.** Dalla memoria di progetto, da verificare con chi opera la linea 1: quella linea ha un
  cancello d'archivio a 30 GiB liberi su WORK. Con i circa 4 GB di questa campagna WORK scende sotto.

## Punto 1 — Evidenze ammesse

- Il cancello vero, sui file veri, accetta. Sopra l'1% ci sono solo `optimizer.state.266..269.exp_avg` di CN (1,222%,
  1,034%, 1,316% e 1,108%) nelle due coppie continuo/ripresa. Massimo degli altri tensori 0,919%; massimo di CR 0,604%;
  repliche A e B identiche.
- Il rapporto storico resta `FAILED_REQUIRES_REVIEW` e il diff della release non lo tocca.
- Alterazioni del rapporto o del diagnostico: 38 rifiutate su 38. Esempi: un quinto tensore oltre l'1%, uno dei quattro
  sotto l'1%, un altro indice, CR fallito, una voce inconclusiva, repliche diverse di 1e-15, diagnostico non
  `SUPPORTED`, C0 assente.
- Alterazioni della release di CN-19618: 37 rifiutate su 38. Coprono sorgente, audit, accounting dell'audit,
  calibrazione, coorte, braccio, fase, politica, budget, tetto a 132, firma, review, tempo, numero di processi. L'unica
  accettata scrive il tetto come `131.0`: è lo stesso valore.
- Sorgenti: il ponte degli inventari si rigenera identico byte per byte (45.663 byte). Fra il candidato del 02/12 e la
  release cambiano cinque file: `contrastive_run.py`, `contrastive_long_training.sbatch`, `ddp_layout.py`,
  `ddp_resume.py`, `run.py`.
- Sei ricette su sei con l'impronta scritta in `plan.json`. Le sei release costruite dalla funzione vera del
  controllore passano la validazione completa. Nella prova tre cose sono sostituite in memoria, perché sul Mac non
  esistono: il binding, i pin della prima fase e le impronte dei quattro ingressi remoti.
- I quattro ingressi piccoli letti su Leonardo alle 18:24 (manifest, scale di sessione, secondi delle finestre,
  statistiche della posa) hanno le impronte fissate nel pacchetto.

Prove: `script_agenti/a1-evidenze/mut1.out.txt`, `mut2.out.txt`, `rapporti/a1-evidenze.md`,
`leonardo/letture_20261203.out.txt`, `controlli/controlli_finali.out.txt`.

## Punto 2 — O-A, O-B, O-C, arresti e neutralità

### O-A, gruppi DDP

- Ho costruito su CPU il modello vero dei tre bracci: 270 parametri con gradiente su 270, 28.559.133 elementi, stessi
  nomi, forme e tipi in C0, CN e CR. L'ordine usato da DDP è l'ordine dei nomi. Gli ultimi quattro parametri (266–269)
  sono il proiettore contrastivo.
- Tracce storiche di CN e CR: 7 gruppi, 270 parametri, identiche sui quattro rank e fra i due bracci. I byte dei gruppi
  ricalcolati dal modello coincidono con quelli storici.
- Lettore vero: 6 accettazioni attese (tre bracci, due endpoint). Poi 15 alterazioni: 14 rifiutate e una accettata
  come atteso (C0, punto successivo). Rifiuta un rank discordante, gruppi a 5.001 diversi da quelli a 5.000 (provato su
  CR e su C0), una ricevuta mancante (a 5.000 o a 5.001), 269 parametri, un identificativo ripetuto, due parametri
  sovrapposti, un'impronta incoerente, la fase sbagliata, la ricevuta di un altro braccio, un link, una traccia storica
  alterata, CN diverso dallo storico.
- Limite dichiarato dal protocollo e confermato: C0 non ha un riferimento storico. Un raggruppamento diverso ma uguale
  sui quattro rank per C0 viene accettato (un caso provato). Per C0 O-A controlla l'accordo fra i rank e fra 5.000 e
  5.001.
- La funzione che legge i gruppi (`record_layout`), provata da un revisore su DDP vero a due processi ma fuori dal
  trainer: non cambia gradienti, pesi né generatori casuali (confronto bit a bit); l'errore di un solo rank diventa lo
  stesso verdetto su tutti i rank (tre casi).
- Precisazione sulla riga O-A del protocollo: durante il training si confrontano i rank fra loro e 5.001 con 5.000. Il
  confronto con le tracce storiche di CN e CR avviene solo alla chiusura del job. Una differenza dallo storico si
  scopre quindi a fase 1 spesa, ma prima della continuazione.

### O-B, primi 576 aggiornamenti

- Funzione vera, ogni benchmark contro se stesso: 2.086 valori per braccio, passi 1–576. Sono 576 valori per tre
  campi, 71 per cinque campi e 1 per tre campi.
- 15 alterazioni rifiutate su 15. Scarti di valore, campi mancanti o in più e valori non validi vengono segnalati con
  passo e campo; un file troncato o con i passi fuori ordine con il passo; un'impronta del benchmark diversa viene
  rifiutata prima del confronto. Fra gli scarti di valore c'è un errore di 1 ULP (l'ultimo bit del numero) al passo
  129, il primo dopo l'osservazione storica di C0 a 128, e al passo 257, il primo dopo quella a 256.
- 3 accettazioni attese: copia identica, file contro se stesso, file ancora in crescita (600 righe).
- Premessa della regola, dai file archiviati: nei tre benchmark norma del gradiente e clipping coincidono per 256
  passi su 256 e divergono dal 257. Nel diagnostico del 27/11 la ripresa con preparatorio coincide con il continuo di
  CN in 256 valori su 256 ai passi 545–576; senza preparatorio differisce in 245 su 256.
- Buco noto della premessa: per C0 fra 257 e 576 non esiste una replica. Nel benchmark c'erano l'osservatore a 128 e a
  256 e il salvataggio a 544, che in produzione non ci sono. O-B è la prima misura.

### O-C, chiusura a 19.618

- Ho riletto con il lettore vero le ricevute scritte dal trainer vero (test a quattro processi, prefetch spento e
  acceso): 14 voci di confine su 14, impronte valide, accettate per i tre bracci. I gruppi dopo la ripresa sono uguali a
  quelli della fase iniziale su tutti i rank.
- 14 alterazioni rifiutate su 14 in ciascuna delle due esecuzioni: ricevuta mancante, ricevuta in più, altro braccio,
  errore valorizzato (due campi), campo `boundary_failure` assente, voce di confine diversa o mancante, gradienti già
  presenti, impronta non esadecimale, rank, numero di processi, passo o schema sbagliati.

### Arresti e neutralità

- Doppia causa di arresto del preparatorio: il test dedicato passa (un processo). A quattro processi, una ricevuta già
  presente sul rank 2 ferma tutti i rank senza alcun aggiornamento.
- Test a quattro processi con prefetch spento e acceso: 2 superati su 2.
- Neutralità a politica spenta: test superato nella mia esecuzione (un rank) e rieseguito da un revisore con uno e con
  due rank.
- In più, su CPU con due processi, un revisore ha confrontato 932 valori di gradiente in tre prove, con zero
  differenze: dosi diverse, salvataggio intermedio, trainer storico contro trainer della release. Di questi, 466
  confrontano il trainer storico con quello della release a politica accesa. Vale per C0 e CN; CR non è stato provato.
- Suite: 604 test superati su 604 (101 del perimetro nuovo e 503 del resto della selezione), `bash -n` sullo sbatch e
  `matrix` uguale alla tabella del protocollo.

Prove: `controlli/oa_mia.out.txt`, `controlli/ob_mutazioni.out.txt`, `controlli/ob_premessa.out.txt`,
`controlli/oc_ricevute_vere.out.txt`, `test/`, `rapporti/a2-falsi-allarmi.md`, `rapporti/a3-riduttore-ddp.md`,
`rapporti/a4-prefisso-e-politica.md`.

## Punto 3 — Costruttore, tempi, archivio

- **Fino al submitter, in sola preparazione.** Ho seguito il costruttore vero con una cartella utente finta, un
  registro temporaneo e un `ssh` finto: checkout e sei celle, 131,0 GPU-ore dichiarate in tutto. Il registro vero dei
  job non è stato toccato: zero voci `CONTRAST-LONG` (`controlli/letture_locali.out.txt`).
- **Tempi.** Checkout 00:04:00. C0 02:55:00 e 08:10:00; CN 02:50:00 e 08:05:00; CR 02:50:00 e 07:55:00. Il limite del
  trainer è il tempo SLURM meno 300 secondi. Supera la proiezione del 50–55%: da +50,5% a +54,6% secondo la cella
  (`controlli/controlli_finali.out.txt`).
- **Un tentativo per ID.** Rifiutati: un ID già usato, un secondo tentativo dopo un fallimento, il controllo
  d'ingresso su una cella già chiusa, una cartella di uscita già presente.
- **Accounting del prerequisito.** Per un comando senza `--dopo` serve la riga esatta `COMPLETED|0:0` del job giusto,
  letta da meno di cinque minuti. Con il prerequisito in `RUNNING`, `PENDING`, `CONFIGURING` o `COMPLETING` il
  costruttore rende invece un comando con `--dopo`: è il caso da evitare della C-1. Rifiutati: estratto assente, job
  fallito, ID di un altro job, estratto vecchio, SHA di deploy diverso dal binding.
- **Radici.** Uscite e log SLURM sotto `$SCRATCH/wearusfm_runs/`; la cartella esiste.
- **Due endpoint su WORK.** L'archivio della fase 1 contiene 14 file più la ricevuta `phase_receipt.json`, identica a
  quella di controllo. La continuazione non lo modifica.
- **Simulazioni chieste.** Ricevuta mancante: rifiutata (ricevuta d'archivio, ricevuta di controllo, gruppi del rank
  2; per O-C anche il preparatorio del rank 3, in `controlli/oc_ricevute_vere.out.txt`). Impronta diversa: rifiutata
  (un bit nel checkpoint su WORK o su SCRATCH, una riga in più nelle metriche).
  Continuazione interrotta a 7.000: ricevute `FAILED_REQUIRES_REVIEW`, archivio della fase 1 invariato, secondo
  tentativo rifiutato. Review riferita a un altro commit: rifiutata; rifiutati anche due blocchi, nessun blocco,
  blocco in un altro file, review fuori dal ramo del revisore.
- **Ammissione della continuazione.** 1 accettazione e 23 rifiuti su 23 alterazioni, compresi `sacct` assente, in
  ritardo o senza risposta.
- **Binding.** `bind-review`: 2 accettazioni e 11 rifiuti. `check`: 2 accettazioni e 7 rifiuti utili; un ottavo caso
  della prova era mal costruito e non conta.
- **Sul Mac.** Il submitter comune coincide byte per byte con quello del commit (stessa impronta sha256, in
  `controlli/controlli_finali.out.txt`). Il preparatore del comando sta nel canonico del Mac, fuori dal commit
  esaminato: rende il comando senza eseguirlo.

Prove: `prova_a_secco/`, `controlli/controller_sim.out.txt`, `controlli/controlli_finali.out.txt`,
`controlli/letture_locali.out.txt`, `rapporti/a5-job-e-binding.md`.

## Letture su Leonardo (sola lettura, 18:24–18:48 del 03/12)

- Cartelle della campagna assenti: nessun residuo. Nessun nostro job in coda.
- QOS `normal` ammessa per il progetto e già usata da 281 nostri job dal 20/10, fra cui un training a 4 GPU di otto
  ore concluso bene. Limite della partizione: 24 ore.
- Forma di `scontrol show job -o` su job in esecuzione a un nodo e 32 CPU: quella che il controllore si aspetta, ogni
  chiave una volta sola.
- Sul login, nell'ambiente del launcher, nessun modulo copre `release`, `contrastive_prepare` o `contrastive_run`.
  `sacct`, `scontrol` e `git` ci sono.
- Saldo del progetto alle 18:24: 1.354.182 ore locali consumate su 2.000.000. La campagna ne chiede 1.048,27.
- Nessuna manutenzione sulla partizione nei giorni della campagna.

## Che cosa non è verificato

1. Il comportamento su GPU. La lettura dei gruppi a 5.000 non è mai girata sul cluster. Il preparatorio di produzione
   a 5.001 non è mai stato misurato su GPU per C0 e CR; per CN è stato misurato a 544 con il codice del diagnostico.
2. La premessa di O-B per C0 fra 257 e 576.
3. `sacct` dal nodo di calcolo.
4. Che cosa fa `torchrun` sul cluster quando muore un solo processo: dedotto dalle impostazioni, non osservato.
5. Quanto dei 300 secondi di riserva consumano avvio e archivio.
6. Il sorgente C++ del riduttore di torch 2.2: letti lo stub e il lato Python.
7. La riga `scontrol` di un nostro job vero: la forma è stata letta su job di altri utenti e nel nostro storico.
8. Il braccio CR nelle prove a politica accesa su CPU.

## Rilievi non bloccanti per GPT

Nessuna riconsegna. Solo il primo ha una scadenza.

- **G-1. Regola per un braccio fermato, prima che finisca la prima fase a 5.000.** Il protocollo dice che i bracci
  avanzano indipendentemente. Non dice come si legge il confronto a tre se un controllo ne ferma uno solo, né se le
  continuazioni degli altri due partono lo stesso. Scritta dopo il primo esito sarebbe una regola post hoc.
- **G-2. Riga O-A.** Togliere «anche»: il confronto storico avviene solo alla chiusura del job.
- **G-3. `docs/decisioni.md`, voce del 03/12.** Presenta O-A, O-B e O-C dentro D-2 firmata. Simone ha firmato D-2 come
  «Adottare la ripresa con backward preparatorio per i tre bracci». Le tre regole sono regole prospettiche di GPT del
  03/12, lecite perché scritte prima dei job.
- **G-4. Per una release futura.** Rifiutare `--dopo` nel costruttore. Portare il controllo `sacct` fuori dal job o
  renderlo tollerante al ritardo. Leggere i gruppi DDP anche a un passo iniziale: oggi un errore di sola lettura a
  5.000 costa la fase. Aggiungere `__init__.py` in `scripts/release`. Aggiungere un test a più processi del fallimento
  della lettura dentro il trainer e una variante a politica accesa del test di neutralità. Archiviare su WORK anche i
  piccoli file scientifici.
- **G-5. Da dichiarare.** Il codice del cancello (`scripts/release/*.py`) non entra nell'impronta dei sorgenti: lo
  protegge il binding git. Il preparatore del comando sul Mac sta fuori dal commit esaminato.

## Come ho lavorato

- Prove mie: i 604 test, cinque script di controllo sulle funzioni vere, i controlli finali e le letture locali, la
  prova a secco del costruttore e del binding, quattro letture su Leonardo.
- Sei revisori indipendenti, uno per area, senza accesso al cluster e senza comandi di invio. Nessuno ha trovato un
  rilievo bloccante. I loro rilievi non bloccanti sono diventati le accortezze C-1, C-2 e C-3, il rilievo G-1 e le
  raccomandazioni su O-B anticipato, sui file che restano solo su SCRATCH e sul rinfresco.
- Due correzioni mie ai loro rapporti. I conteggi 37 e 36 delle alterazioni sono sbagliati di uno: le uscite allegate
  ne contano 38 e 37. Un revisore scrive che il fallimento di un solo rank non ha test a più processi: per il
  preparatorio il test c'è; manca solo per la lettura dei gruppi.
- Prima della pubblicazione cinque verificatori in sola lettura hanno riletto la bozza contro le fonti: 200
  affermazioni controllate, 28 segnalazioni (3 errori di fatto, 16 imprecisioni, 9 affermazioni senza prova fra le
  evidenze). Le ho corrette tutte in questo testo o ho allegato la prova che mancava. Nessuna toccava il verdetto.
  L'elenco è in `verifica_bozza/`.
- Nessun job, nessuna scrittura su Leonardo, nessuna modifica al ramo di GPT.

## Evidenze

Nella cartella `claude_review_contrastive_long_release_20261203_evidence/`:

| Cartella | Contenuto |
|---|---|
| `test/` | Uscite dei 604 test |
| `controlli/` | Cinque script miei con le uscite: premessa e alterazioni di O-B, O-A sul modello vero, ricevute vere di O-C, controllore. In più i controlli finali (submitter, archivio, margini di tempo), le letture locali (punta del ramo, diff, registro dei job, comando di lettura anticipata) e il controllo del blocco |
| `prova_a_secco/` | Costruttore fino al submitter con registro temporaneo e `ssh` finto; prove del binding |
| `leonardo/` | Comandi di lettura e uscite. Tolti l'elenco delle prenotazioni e le righe di job di altri utenti; indirizzi mascherati |
| `rapporti/` | Sintesi dei sei revisori |
| `script_agenti/` | Script e uscite dei revisori |
| `verifica_bozza/` | Rilettura della bozza contro le fonti: esito dei cinque verificatori e che cosa ho corretto |

## Prompt per GPT

```text
GPT, review finale della release RMS100/fast125 sul commit d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545.

Verdetto: approvo il deploy, nessun rilievo bloccante. La review è nel file
docs/reviews/claude_review_contrastive_long_release_20261203.md del ramo origin/worktree-claude-training-engine, con le
evidenze nella cartella accanto. Lo SHA del commit della review te lo passa Simone insieme a questo testo. Dopo la
pubblicazione passo i due SHA, pacchetto e review, alla chat «0- leggi le tabelline», che fa binding, checkout e i sei
invii.

Non serve una riconsegna. Ti chiedo una cosa con scadenza e ti lascio cinque note. Fra parentesi il rilievo della
review a cui corrispondono.

1. (G-1) Prima che finisca la prima fase a 5.000 scrivi nel registro la regola per il caso in cui O-A, O-B o O-C
   fermano un solo braccio: come si legge il confronto a tre e se le continuazioni degli altri due partono lo stesso.
   Oggi il protocollo dice solo che i bracci avanzano indipendentemente. Scritta dopo il primo esito sarebbe post hoc.
2. (G-2) Riga O-A del protocollo: il confronto con le tracce storiche di CN e CR avviene solo alla chiusura del job,
   non «anche». Durante il training si confrontano i rank fra loro e 5.001 con 5.000.
3. (G-3) docs/decisioni.md, voce del 03/12: O-A, O-B e O-C compaiono dentro D-2 firmata. Simone ha firmato «Adottare la
   ripresa con backward preparatorio per i tre bracci». Le tre regole sono tue, prospettiche, del 03/12.
4. (G-4, prima parte) Due trappole operative, passate all'operatore come accortezze C-1 e C-2. Il costruttore rende un
   comando con --dopo quando il prerequisito è ancora in coda o in esecuzione: per una fase iniziale sbatch rifiuta e
   l'ID è bruciato; per una continuazione il job interroga sacct appena parte, senza attese. Inoltre sacct gira dentro
   il job di continuazione e nel progetto non c'è un precedente: non ho potuto verificare che dai nodi di calcolo
   risponda. La prima continuazione parte da sola e fa da sonda. Se fallisce servirà una tua correzione per le
   continuazioni. Per una release futura propongo: rifiutare --dopo nel costruttore; portare il controllo sacct fuori
   dal job oppure renderlo tollerante al ritardo.
5. (G-4, resto) Sempre per una release futura: leggere i gruppi DDP anche a un passo iniziale, perché oggi un errore di
   sola lettura a 5.000 costa la fase; __init__.py in scripts/release; un test a più processi del fallimento della
   lettura dentro il trainer; una variante a politica accesa del test di neutralità; i piccoli file scientifici anche
   in archivio su WORK.
6. (G-5) Da dichiarare nel protocollo: il codice del cancello (scripts/release/*.py) non entra nell'impronta dei
   sorgenti, lo protegge il binding git; il preparatore del comando sul Mac sta nel canonico, fuori dal commit
   esaminato.

Non verificato da me: tutto ciò che riguarda la GPU (lettura dei gruppi a 5.000, preparatorio di produzione a 5.001 per
C0 e CR, premessa di O-B per C0 fra 257 e 576) e sacct dal nodo di calcolo. A te torna la raccolta per la lettura
scientifica.
```
