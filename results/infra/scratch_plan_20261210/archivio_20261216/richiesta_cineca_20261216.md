# Richiesta a CINECA, aggiornata al 16/12/2026 (bozza: la manda Simone, non io)

Claude, 16/12/2026. **Bozza: non è stata inviata e non la invio io.** Le parti fra parentesi quadre sono da scegliere.

Aggiorna `../richiesta_cineca.md` del 10/12; restano validi da lì:

- l'indirizzo dell'Help Desk e come l'ho ricavato;
- le tre indicazioni delle pagine CINECA sulla strada da seguire (Help Desk o progetto Class D);
- l'inventario del 04/12;
- le citazioni verificate parola per parola (`../citazioni_cineca_esito_20261210.txt`).

## Che cosa è cambiato dal 10/12

- **La domanda sulla data che conta è diventata la prima.**
  - Le date di modifica più vecchie di `data/processed` su scratch sono del 12/11 (`censimento_processed_20261216.txt`).
  - Se la pulizia guarda l'età del file, quei file sono cancellabili dal 22/12, compresi i dati che i training in corso leggono
    (l'accesso più recente è del 16/12).
  - I grezzi su scratch (12 voci, 985,5 GiB contati, tre voci in parte) hanno ultimo accesso e modifica al 12/11
    (`letture_raw_atime_20261216.txt`): sono cancellabili dal 22/12 con l'una e con l'altra regola. Sono pubblici e si
    riscaricano (decisione 6); la domanda a CINECA non li riguarda.
  - Se guarda l'ultimo accesso, il calendario è quello di `salvaguardia_ingressi.md`.
  - Serve una risposta prima del 22/12.
- **La fine del progetto è confermata.** `saldo -b` del 16/12 alle 18:48 dà `IscrB_WearUsFM` attivo dal 07/01/2026 al **07/01/2027**,
  consumato al 68,1%.
  - Un'estensione di `$WORK` serve fino a quella data e, soprattutto, dopo: `$WORK` si conserva fino a sei mesi dopo la fine del
    progetto («up to 6 months after the project end»).
  - Nel testo resta una sola delle due varianti, A o B.
- **Che cosa abbiamo già fatto.**
  - Il 14/12 nove cartelle (34,8 GiB) sono state copiate e verificate su `$WORK`.
  - Proposti alla firma: fino a 56,95 GiB di checkpoint e metadati su `$WORK` e 34,55 GiB di dati di test su `$FAST` (`PROPOSTA.md`).
  - Dopo queste copie `$WORK` resta fra 71 e 99 GiB liberi: il corpus di addestramento (circa 364 GiB) non ci entra comunque.
- **Quote del 16/12.**
  - `$WORK`: 939.512.084 kB usati su 1.073.741.824, cioè 896,0 GiB su 1.024 e 128,0 liberi (`lfs quota -p` alle 18:48).
  - `$FAST`: 975,1 GiB usati, 48,9 liberi; la guida esclude estensioni di `$FAST`.

## Le scelte di Simone prima di mandarla

1. **La strada:** Help Desk con la domanda sul Class D (come il 10/12), oppure anche un progetto Class D.
2. **Quanto chiedere:** da 1 TB a 2 TB, come il 10/12 (896,0 + 793,9 = 1.689,9 GiB, restano circa 358 GiB), oppure la variante
   minima di 1,5 TB (896,0 + 517,3 = 1.413,3 GiB, restano circa 123 GiB). L'inventario di scratch è quello del 04/12: non l'ho
   riletto per intero, e da allora sono state fatte o proposte solo copie, non cancellazioni.
   - Le somme sono prudenti, perché contano due volte una parte dello spazio. I 34,8 GiB delle nove cartelle (sezione A
     dell'inventario) sono già copiati su `$WORK` dal 14/12, quindi stanno già nei 896,0 usati. I 793,9 comprendono anche i
     19,6 GiB della sezione H, che hanno un doppione su `$WORK` dal 07/11.
   - Senza questi doppi conteggi: 1.635,5 GiB con 2 TB (restano 412,5) e 1.378,5 con 1,5 TB (restano 157,5).
   - Dopo A, anche la parte di `runs/` che A copia (sezione B) sarebbe contata due volte.
3. **Il paragrafo sulle date aggiornate** (fra parentesi quadre): stesse ragioni del 10/12. Se resta, deve dire anche che le date
   di modifica del 12/11 vengono dall'ultimo di quei giri. È il job 64280872, `refresh_scratch_20261112`: lo script
   `scripts/slurm/refresh_scratch.sbatch` fa `touch -c` di tutti i file, che «aggiorna accesso e modifica» (riga 13).
4. **Variante A o B** per la fine del progetto.
5. **Chi firma:** il PI, oppure un collaboratore con il PI in copia.

## Testo in italiano

**Oggetto:** Leonardo, progetto IscrB_WearUsFM: pulizia di scratch e richiesta di estensione della quota di $WORK

Buongiorno,

scrivo come [PI / collaboratore] del progetto ISCRA B `IscrB_WearUsFM` su Leonardo (username `sbenatti`). [Solo se non scrive il
PI: Il PI del progetto, [nome], è in copia e approva la richiesta.]

Il progetto addestra un modello fondazionale per segnali elettromiografici di superficie. La quota di `$WORK` del progetto è quasi
piena (il 16 dicembre 896 GiB su 1.024, unità binarie come in `lfs quota -h`), e per questo una parte grande dei dati del progetto
sta sulla mia area `$SCRATCH` (`/leonardo_scratch/large/userexternal/sbenatti`).

Vi scrivo per due cose.

1. **Un chiarimento urgente.** La guida «File Systems and Data Management» dice che su scratch i file «not accessed for more than
   40 days» vengono cancellati, mentre la tabella delle aree dice «files older than 40 days are deleted». La pulizia guarda la data
   di ultimo accesso o l'età del file (data di modifica)? Per noi cambia molto: le date di modifica più vecchie dei file del
   corpus di addestramento sono del 12 novembre, e i training in corso li leggono (l'accesso più recente è del 16 dicembre). Se
   conta l'età, quei file sarebbero cancellabili dal 22 dicembre. Vi saremmo grati di una risposta prima di quella data.
   [Per trasparenza: non avendo letto l'avvertenza della guida contro l'uso di `touch`, fra fine settembre e il 12 novembre abbiamo
   aggiornato più volte le date dei file del progetto su scratch: subito dopo le copie da `$WORK` (fine settembre e 4 ottobre), a
   mano su 37 file il 1° ottobre, e con un job periodico il 1° e il 15 ottobre e il 12 novembre. Le date di modifica del 12
   novembre vengono dall'ultimo di questi giri. Il 4 dicembre, appena letta la guida, abbiamo smesso e non lo faremo più.]

2. **L'estensione della quota di `$WORK`.** Stiamo portando su aree permanenti ciò che serve: il 14 dicembre abbiamo copiato su
   `$WORK` 34,8 GiB di risultati, e copieremo a breve fino a 57 GiB di checkpoint e metadati su `$WORK` e 35 GiB di dati di test su
   `$FAST`. Resta solo su scratch il corpus di addestramento già processato, circa 364 GiB: rigenerarlo vuol dire riscaricare i
   dati grezzi (alcuni giorni) e rifare circa 15 ore di job, e gli identificativi con cui i nostri esperimenti fissano i dati
   cambierebbero. Restano anche circa 200 GiB di cache, ricalcolabili con decine di ore di GPU. Chiediamo quindi l'estensione
   della quota di `$WORK` del progetto **da 1 TB a [2 TB / 1,5 TB]**. Se per un progetto ISCRA B la strada corretta è invece un
   progetto ISCRA Class D, ce lo indicate?

[Variante A, se non c'è una proroga: Il progetto termina il 7 gennaio 2027: l'estensione ci serve fino a quella data e per il
periodo, fino a sei mesi, in cui i dati restano su `$WORK` dopo la fine del progetto.]
[Variante B, se c'è una proroga o una prosecuzione: Il progetto termina il 7 gennaio 2027; abbiamo chiesto una proroga fino al
[data] / il lavoro prosegue nel progetto [nome].]

Grazie per l'aiuto,
[firma]

## English version

**Subject:** Leonardo, project IscrB_WearUsFM: scratch cleaning and request for a $WORK quota extension

Good morning,

I am writing as [PI / a member] of the ISCRA B project `IscrB_WearUsFM` on Leonardo (username `sbenatti`). [Only if the sender is
not the PI: The project PI, [name], is in copy and supports this request.]

The project trains a foundation model for surface electromyography signals. The project's `$WORK` quota is almost full (on
16 December, 896 GiB out of 1,024, binary units as reported by `lfs quota -h`), so a large part of the project data is in my
`$SCRATCH` area (`/leonardo_scratch/large/userexternal/sbenatti`).

I am writing about two things.

1. **An urgent clarification.** The «File Systems and Data Management» guide says that files on scratch «not accessed for more
   than 40 days» are deleted, while the table of the areas says «files older than 40 days are deleted». Does the cleaning look at
   the last access time or at the age of the file (modification time)? This matters a lot to us: the oldest modification times
   of our training corpus files are from 12 November, and the training runs in progress read them (the most recent access is
   from 16 December). If age counts, those files could be deleted from 22 December. We would be grateful for an answer before
   that date.
   [For transparency: not having read the guide's warning against using `touch`, between late September and 12 November we updated
   the timestamps of the project files on scratch several times: right after copying them from `$WORK` (late September and
   4 October), by hand on 37 files on 1 October, and with a periodic job on 1 and 15 October and 12 November. The 12 November
   modification times come from the last of these rounds. On 4 December, as soon as we read the guide, we stopped, and we will
   not do it again.]

2. **A `$WORK` quota extension.** We are moving what the project needs to permanent areas: on 14 December we copied 34.8 GiB of
   results to `$WORK`, and we will shortly copy up to 57 GiB of checkpoints and metadata to `$WORK` and 35 GiB of test data to
   `$FAST`. What remains only on scratch is the processed training corpus, about 364 GiB: regenerating it means downloading the raw
   data again (several days) and re-running about 15 hours of jobs, and the identifiers our experiments use to pin the data would
   change. About 200 GiB of caches also remain, which can be recomputed at the cost of tens of GPU hours. We therefore ask for an
   extension of the `$WORK` quota of the project **from 1 TB to [2 TB / 1.5 TB]**. If for an ISCRA B project the correct route is
   an ISCRA Class D project instead, please tell us.

[Variant A, if there is no extension of the project: The project ends on 7 January 2027: we need the extension until that date and
for the period, up to six months, in which data remain on `$WORK` after the end of the project.]
[Variant B, if there is an extension or a follow-up: The project ends on 7 January 2027; we have asked for an extension until
[date] / the work continues in project [name].]

Thank you for your help,
[signature]
