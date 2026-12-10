# Richiesta a CINECA: estensione della quota di `$WORK` (bozza, la manda Simone)

Claude, 10/12/2026. **Bozza: non è stata inviata e non la invio io.** Le parti fra parentesi quadre sono da scegliere o confermare.
Le frasi di CINECA fra caporali sono state ritrovate parola per parola sulle pagine (`citazioni_cineca.json`, esito in
`citazioni_cineca_esito_20261210.txt`: 61 voci su 61; il controllo si rifà con `controlla_citazioni.py`).

## A chi e come

- **Indirizzo:** `superc@cineca.it`, l'Help Desk (https://www.hpc.cineca.it/user-support/help-desk/: «Please send requests by e-mail
  to» seguito dall'indirizzo, che sulla pagina è offuscato e si legge decodificando l'attributo `data-cfemail`).
- **Le pagine CINECA non indicano una strada sola.** Dicono tre cose:
  1. La guida dello storage, su `$WORK`: «The default quota is 1 TB per project, but extensions can be considered by the Help Desk
     if motivated.» Una richiesta motivata all'Help Desk è quindi prevista.
  2. Le linee guida ISCRA, nella parte che vale per i progetti di classe B («6. Requested Resources Only for class B projects.»),
     dicono invece: «ISCRA applicants MUST apply for disk space trough the CLASSD ISCRA Projects». Un Class D offre «up to 50 TB of
     data storage on File System and/or 100 TB of Archive.», dura al massimo 36 mesi e ogni utente può averne uno solo attivo.
  3. La frase che invita a mandare una richiesta esplicita dopo l'avvio del progetto («If special storage requirements are
     necessary please mention only request for SCRATCH and/or WORK area. If available, the resources will be allocated after the
     project starts and only if you will send explicit request to» [stesso indirizzo]) sta nella sezione 3.6, che vale **solo per
     i progetti ISCRA C** («3.6 HPC Requirements Only for ISCRA C projects.»). Non la uso come regola per noi.

  Quindi l'Help Desk può accogliere la richiesta oppure rispondere che per un ISCRA B serve un Class D. Il testo qui sotto lo
  chiede apertamente, così la risposta dice comunque la strada (scelta 1).
- **Un argomento a favore:** l'avviso CINECA del 10/11/2026 sull'occupazione di scratch (quota temporanea di 20 TB per utente,
  tolta il 12/11) invitava a liberare spazio anche «moving data to more appropriate storage areas, such as WORK or DRES.»
- **Che cosa chiede l'Help Desk in una richiesta:** «the system where the problem occurred», «the username/account», «a detailed
  description of the problem», «any error message that might have been occurred». Nel testo ci sono sistema, account e
  descrizione; messaggi d'errore non ce ne sono.
- **`$DRES`** (area di archivio): la guida dello storage dice «You need to explicitly ask for this kind of resource»; le linee
  guida ISCRA, nella sezione per i progetti C, dicono «DRES or TAPE resources MUST be requested trough an ISCRA ClassD project».
  In ogni caso «compute nodes cannot access to data in $DRES.»: per i dati che i training leggono serve `$WORK`.
- **Chi scrive.** Se non scrive il PI conviene metterlo in copia: è una mia prudenza, nelle pagine lette non c'è scritto.

## Numeri usati (GiB binari, letture del 04/12/2026; da rileggere prima dell'invio se Leonardo ha riaperto)

| Che cosa c'è oggi su `$SCRATCH` per il progetto | GiB |
|---|---|
| Corpus di addestramento già processato | 363,9 |
| Risultati, checkpoint dei training e cache di feature | 374,3 |
| Benchmark esterno SEEDS | 55,6 |
| **Da portare su un'area permanente (somma delle tre righe)** | **793,9** |
| Dataset grezzi pubblici (riscaricabili) | 1.119,7 |
| **Totale** | **1.913,6** |

Le somme sono fatte sui MiB di `du` (812.934 e 1.959.513 MiB) e poi divise per 1.024.

`$WORK` del progetto il 04/12: 899,5 GiB usati su 1.024 (il limite «1T» di `lfs quota -h`), 124,5 liberi. `$FAST`: 975,2 GiB usati
su 1.024, e per `$FAST` la guida esclude estensioni.

**I 793,9 GiB non sono tutti «insostituibili».** Dalle classi di `elenco_scratch.md` (cifre arrotondate):

| Tipo | GiB | Sezioni dell'elenco |
|---|---|---|
| Copie quasi tutte uniche, che non si riottengono senza ripetere training ed esperimenti | 153,4 | A 34,8 + B 118,4 + C 0,16 |
| Corpus processato: si rifà solo riscaricando i grezzi, e non identico | 363,9 | D |
| Cache di feature e diagnostiche: si ricalcolano dai checkpoint | 201,3 | G 171,1 + `diag` 30,2 |
| Già copiato su `$WORK` (su scratch c'è un doppione) | 19,6 | H |
| SEEDS: si riscarica in alcune ore | 55,6 | F |

Il minimo indispensabile sono le prime due righe (517,3 GiB). La richiesta di 2 TB comprende anche cache e SEEDS per non rifare
calcolo e scaricamenti: per le cache i costi scritti nei nostri registri sommano a circa 26 GPU-ore, e per alcune voci il costo
non è scritto. Nel testo lo dico apertamente.

## Cinque scelte tue prima di mandarla

1. **La strada.** (a) Mandare all'Help Desk la richiesta di estensione, chiedendo nella stessa mail se serve un Class D: è il
   testo qui sotto, ed è quello che farei. (b) Aprire subito anche un progetto ISCRA Class D, che è la strada scritta nelle linee
   guida per i progetti B: più lenta, ma può dare molto più spazio e una durata fino a 36 mesi.
2. **Quanto chiedere.** Proposta: **da 1 TB a 2 TB** (2.048 GiB): 899,5 + 793,9 = 1.693,4 GiB, restano circa 355 GiB.
   Variante minima, 1,5 TB (1.536 GiB): solo le copie uniche e il corpus processato, 899,5 + 517,3 = 1.416,8 GiB, restano circa
   119 GiB. Variante larga, 3 TB (3.072 GiB): anche i grezzi, 2.813,1 GiB, restano circa 259 GiB; nel testo è una domanda.
3. **Il paragrafo sulle date aggiornate** (fra parentesi quadre nel testo). A favore: spiega perché scriviamo adesso ed è detto
   da noi prima che lo trovino loro (la guida dice che quest'uso «will be monitored»). Contro: segnala da soli un comportamento
   che la guida sanziona. Io lo metterei. Se lo metti deve essere completo, e i nostri registri dicono questo: a fine settembre
   il job di verifica delle copie ha aggiornato le date dei sette dataset copiati (`scripts/slurm/verify_touch_scratch_raw.sbatch`);
   il 1° ottobre 37 file aggiornati a mano dal nodo di login e poi il job 59105021 su tutte le cartelle del progetto; il 4
   ottobre il job 59303661 sui sette dataset; il 15 ottobre il job 60643323; il 12 novembre il job 64280872 (`docs/decisioni.md`,
   righe 1045-1046, 1609-1614 e 3282; `../scratch_refresh_20261204/LEGGIMI.md`, riga 147). Il giro del 3 dicembre era stato
   preparato e non è mai partito.
4. **Fine del progetto.** `saldo -b` del 15/10 dava l'account `IscrB_WearUsFM` attivo dal 07/01/2026 al **07/01/2027**
   (`../saldo_20261015.txt`; non riletto oggi, login chiuso). Se è così mancano quattro settimane, e una richiesta «per tutta la
   durata del progetto» convince poco: nel testo va lasciata **una sola** delle due varianti, dopo aver riletto la data. Conta
   anche per noi: i file su `$WORK` restano «up to 6 months after the project end», quelli su scratch no.
5. **Chi firma.** Tu come PI, oppure un collaboratore con il PI in copia (frase fra parentesi quadre).

## Testo in italiano

**Oggetto:** Leonardo, progetto IscrB_WearUsFM: richiesta di estensione della quota di $WORK

Buongiorno,

scrivo come [PI / collaboratore] del progetto ISCRA B `IscrB_WearUsFM` su Leonardo (username `sbenatti`). [Solo se non scrive il
PI: Il PI del progetto, [nome], è in copia e approva la richiesta.]

Il progetto addestra un modello fondazionale per segnali elettromiografici di superficie. La quota di `$WORK` del progetto è quasi
piena: il 4 dicembre erano occupati 899,5 GiB su 1.024 (unità binarie, come le mostra `lfs quota -h`). Per questo da fine settembre
teniamo sulla mia area `$SCRATCH` (`/leonardo_scratch/large/userexternal/sbenatti`) buona parte dei dati del progetto, circa
1.914 GiB.

Rileggendo la guida «File Systems and Data Management» ci siamo resi conto che scratch non è il posto giusto per dati che devono
durare: i file non letti da più di 40 giorni vengono cancellati e non vanno tenuti in vita artificialmente. [Per trasparenza: non
avendo letto l'avvertenza della guida contro l'uso di `touch`, fra fine settembre e il 12 novembre abbiamo aggiornato più volte le
date dei file del progetto su scratch: subito dopo le copie da `$WORK` (fine settembre e 4 ottobre), a mano su 37 file il 1°
ottobre, e con un job periodico il 1° e il 15 ottobre e il 12 novembre. Il 4 dicembre, appena letta la guida, abbiamo smesso: non
lo faremo più.] Vorremmo quindi portare su un'area permanente ciò che serve al progetto, come suggeriva anche il vostro avviso del
10 novembre sull'occupazione di scratch.

Oggi su scratch abbiamo:

- il corpus di addestramento già processato: 363,9 GiB. Per rigenerarlo bisogna prima riscaricare i dati grezzi (alcuni giorni) e
  poi rifare circa 15 ore di job; inoltre cambiano gli identificativi con cui i nostri esperimenti fissano i dati;
- i risultati degli esperimenti: 374,3 GiB. Circa 153 GiB sono checkpoint e risultati che per la gran parte esistono solo lì e non
  si riottengono senza ripetere i training; circa 200 GiB sono cache che si possono ricalcolare dai checkpoint, ma con decine di
  ore di GPU; circa 20 GiB hanno già una copia su `$WORK`;
- un benchmark esterno (SEEDS): 55,6 GiB, riscaricabile in alcune ore;
- dataset grezzi pubblici: 1.119,7 GiB, riscaricabili dalle fonti originali.

Chiediamo:

1. l'estensione della quota di `$WORK` del progetto `IscrB_WearUsFM` **da 1 TB a 2 TB** (2.048 GiB, cioè il limite «2T» di
   `lfs quota -h`). Ci permette di spostare su `$WORK` le prime tre voci (793,9 GiB) e di lasciare su scratch solo dati temporanei.
   La cifra comprende anche le cache e il benchmark, per non ripetere calcolo e scaricamenti: senza di essi basterebbero 1,5 TB.
   Se per un progetto ISCRA B la strada corretta è invece un progetto ISCRA Class D, ce lo indicate?
2. un consiglio per i dati grezzi (1.119,7 GiB): se è possibile un'estensione ulteriore li spostiamo su `$WORK`; altrimenti li
   consideriamo temporanei e li riscarichiamo quando servono;
3. un chiarimento, per pianificare gli spostamenti: la pulizia di scratch guarda la data di ultimo accesso («not accessed for more
   than 40 days», nel testo della guida) o l'età del file («files older than 40 days are deleted», nella tabella delle aree)?

[Variante A, se non c'è una proroga: Il progetto termina il 7 gennaio 2027: l'estensione ci serve fino a quella data e per il
periodo in cui i dati restano su `$WORK` dopo la fine del progetto.]
[Variante B, se c'è una proroga o una prosecuzione: Il progetto termina il 7 gennaio 2027; abbiamo chiesto una proroga fino al
[data] / il lavoro prosegue nel progetto [nome].]

Grazie per l'aiuto,
[firma]

## English version

**Subject:** Leonardo, project IscrB_WearUsFM: request for a $WORK quota extension

Good morning,

I am writing as [PI / a member] of the ISCRA B project `IscrB_WearUsFM` on Leonardo (username `sbenatti`). [Only if the sender is
not the PI: The project PI, [name], is in copy and supports this request.]

The project trains a foundation model for surface electromyography signals. The project's `$WORK` quota is almost full: on
4 December 899.5 GiB out of 1,024 were in use (binary units, as reported by `lfs quota -h`). For this reason, since late September
we have kept a large part of the project data, about 1,914 GiB, in my `$SCRATCH` area
(`/leonardo_scratch/large/userexternal/sbenatti`).

Re-reading the «File Systems and Data Management» guide, we realised that scratch is not the right place for data that must
last: files not accessed for more than 40 days are deleted and must not be kept alive artificially. [For transparency: not having
read the guide's warning against using `touch`, between late September and 12 November we updated the timestamps of the project
files on scratch several times: right after copying them from `$WORK` (late September and 4 October), by hand on 37 files on
1 October, and with a periodic job on 1 and 15 October and 12 November. On 4 December, as soon as we read the guide, we stopped,
and we will not do it again.] We would therefore like to move what the project needs to a permanent area, as your notice of
10 November on scratch occupancy also suggested.

Today on scratch we have:

- the processed training corpus: 363.9 GiB. To regenerate it we would first have to download the raw data again (several days)
  and then re-run about 15 hours of jobs; this would also change the identifiers our experiments use to pin the data;
- experiment results: 374.3 GiB. About 153 GiB are checkpoints and results that mostly exist only there and cannot be obtained
  again without repeating the training runs; about 200 GiB are caches that can be recomputed from the checkpoints, at the cost of
  tens of GPU hours; about 20 GiB already have a copy on `$WORK`;
- an external benchmark (SEEDS): 55.6 GiB, which can be downloaded again in a few hours;
- public raw datasets: 1,119.7 GiB, which can be downloaded again from the original sources.

We ask for:

1. an extension of the `$WORK` quota of project `IscrB_WearUsFM` **from 1 TB to 2 TB** (2,048 GiB, i.e. the "2T" limit reported
   by `lfs quota -h`). It would let us move the first three items (793.9 GiB) to `$WORK` and leave only temporary data on scratch.
   The figure also covers the caches and the benchmark, to avoid repeating computation and downloads: without them 1.5 TB would
   be enough. If for an ISCRA B project the correct route is an ISCRA Class D project instead, please tell us;
2. your advice on the raw data (1,119.7 GiB): if a further extension is possible we will move them to `$WORK`; otherwise we will
   treat them as temporary and download them again when needed;
3. one clarification, to plan the moves: does the scratch cleaning procedure look at the last access time («not accessed for more
   than 40 days», in the text of the guide) or at the age of the file («files older than 40 days are deleted», in the table of
   the areas)?

[Variant A, if there is no extension of the project: The project ends on 7 January 2027: we need the extension until that date
and for the period in which data remain on `$WORK` after the end of the project.]
[Variant B, if there is an extension or a follow-up: The project ends on 7 January 2027; we have asked for an extension until
[date] / the work continues in project [name].]

Thank you for your help,
[signature]
