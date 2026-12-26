# Proposta C1/C2: copia su `$WORK` degli array di `emg2pose` esposti prima della fine del progetto (26/12/2026, sera)

Claude, chat «2- new TCN head», operatore dello storage. **È una proposta: nessun invio senza la firma di Simone.**

- **La richiesta.** Secondo l'operatore della linea 3 (messaggio del 26/12 sera), Simone aspetta una proposta, senza invii,
  per gli array di `emg2pose` che A e B non coprono. Sono C1 e C2 del piano di salvaguardia
  (`../archivio_20261216/salvaguardia_ingressi.md`, sezione 5).
- **I numeri** vengono da una lettura nuova, in sola lettura e solo sui metadati, con lo strumento del 16/12: alle 21:54:56 del
  26/12, su login07. Le uscite per file restano sul Mac, perché contengono i nomi di soggetti e sessioni. Qui ci sono solo i
  conteggi.

## 1. In breve

- **Che cosa.** Gli array di `emg2pose`: EMG (`data_int16.npy`) e posa (`pose_200hz_f16.npy`), di tutti gli split, letti
  l'ultima volta fra il 13/11 e il 27/11.
  - Sono 9.644 file, 29.099.547.976 byte (27,10 GiB).
  - Se conta l'ultimo accesso, 25,84 GiB sono esposti entro il 29/12 e tutti i 27,10 GiB entro l'01/01. La fine del progetto
    è il 07/01/2027.
  - C1, il test: 21,20 GiB. C2, il pretraining con le sessioni a peso 0: ora 5,90 GiB; il 16/12 erano 11,91.
- **Dove.** In `$WORK/data/processed_exposed_from_scratch_20261226/`, accanto all'elenco congelato del 16/12.
- **Con che cosa.** Con lo script di conservazione della linea 3, senza codice nuovo.
  - Lo script è `preserve_stale_processed.sbatch` del commit `64b17d0c`, sha256
    `328f32b4203f6efb6fd694a9661a4672812a8b790defea071ddbad3e232bd8c4`.
  - Ha scritto l'elenco congelato che B copia (job 106486).
  - Per ciascuna delle due cartelle, `emg2pose` ed `emg2pose_pose`, girano due job:
    - un job di elenco congela l'elenco su `$WORK`, in sola lettura su `$SCRATCH`;
    - un job di copia copia i file, li confronta byte per byte con gli originali e scrive gli sha256 delle copie.
- **Che cosa elenca lo script.** Ogni file della radice con ultimo accesso fino al 28/11 alle 00:00, senza un limite inferiore
  e senza filtro sul tipo.
  - Alla lettura delle 21:54 avrebbe elencato anche 17.950 file di contorno (0,22 GiB) e i 6.362 array fermi al 12/11
    (`file_prima_soglia_20261226.txt`).
  - A rilegge tutti i file di contorno di queste due cartelle; B rilegge i loro array fermi al 12/11. Così ne rinnovano la data
    di accesso, e quei file escono dall'elenco.
  - Il risultato atteso sono quindi i soli array letti fra il 13/11 e il 27/11.
  - Lo controllo al passo 3: una riga fuori dall'elenco previsto ferma tutto.
- **Quando.** Dopo A e B riusciti, tutti e due con codice 0.
  - Un elenco fatto prima di B conterrebbe anche i 6.362 array fermi al 12/11.
  - Se A non finisce, per esempio al limite di tempo, C aspetta la decisione di Simone sul resto di A. Il resto di A e C
    userebbero lo stesso spazio di `$WORK`.
- **Soglia.** Ogni copia deve lasciare almeno 60 GiB liberi su `$WORK`; se non li lascia, quel job non copia nulla ed esce
  con 3.
  - 60 GiB = 40 di margine + 10 per la linea 3 + 10 per DELTA.
  - I 10 per la linea 3 vengono dalla sua indicazione del 26/12: «Per C1 e C2 puoi contare per la linea 3 una riserva di 10
    GiB invece di 15».
  - I 10 per DELTA vengono dal piano di GPT, `docs/backbone_delta_execution_20261217.md`: «riservare 10 GiB su WORK e 15 GiB
    su SCRATCH per questo piano». La frase c'è dal commit `f45f89fd` del 17/12 ed è uguale nel `b7a47720` del 26/12, ramo
    `codex/backbone-delta-20261217`.
  - Rispetto alla soglia di A (40 + 15 + 5), non conto i 5 GiB della valutazione a 19.618 (CE19).
    - Nelle letture delle 21:05 (`../riapertura_20261226/letture_20261226_2105.txt`), i job CE19 in `sacct` sono finiti il
      16/12 fra le 19:08 e le 19:12, uno (CE19-CN-pose) in TIMEOUT.
    - Lettura mia: quella valutazione è ferma. Se GPT ne ha ancora bisogno, la soglia diventa 65.
  - **Doppio conteggio.** Le riserve sono per scritture future. Quello che una linea ha già scritto lo conta la quota, e la
    soglia lo conterebbe una seconda volta (salvaguardia, sezione 5).
    - La linea 3 ha già scritto il primo archivio vero, 0,90 GiB, compreso nei suoi «9,8 GiB in tutto» previsti.
    - DELTA-train-start (421898) era in attesa alle 21:33.
    - Lettura mia: oggi il doppio conteggio è al più 0,90 GiB, se quell'archivio è su `$WORK`. Lo rileggo prima della copia.
  - Con questa soglia, la copia intera entra solo se dopo A restano almeno 87,10 GiB liberi (sezione 3).
- **Risorse.**
  - Quattro job su `lrd_all_serial`, ciascuno con 2 CPU, 4G e limite di 2 ore.
  - Al più 16 core-ore, 0 GPU-ore. Stima mia: 1-3 core-ore.

## 2. I numeri

Lettura nuova delle 21:54:56. GiB per split e tipo di array:

- «12/11» sono gli array fermi al 12/11, che copia B.
- «dopo» sono gli array letti dopo il 12/11.
- Esposti entro la data: ultimo accesso più 40 giorni, se conta l'ultimo accesso.

| Split | Tipo | Totale | 12/11 (B) | Dopo | Esposti entro 29/12 | entro 01/01 | entro 07/01 | Scelti (13/11-27/11) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| test | EMG | 28,950 | 0,818 | 28,132 | 21,164 | 21,164 | 21,164 | 5.884 file, 21,164 |
| test | posa | 3,620 | 2,708 | 0,911 | 0,040 | 0,040 | 0,040 | 88 file, 0,040 |
| pretraining | EMG | 61,650 | 0 | 61,650 | 4,013 | 5,107 | 5,107 | 1.722 file, 5,107 |
| pretraining | posa | 7,708 | 0 | 7,708 | 0,513 | 0,679 | 0,679 | 1.827 file, 0,679 |
| peso 0 | EMG | 0,100 | 0 | 0,100 | 0,098 | 0,098 | 0,098 | 61 file, 0,098 |
| peso 0 | posa | 0,013 | 0 | 0,013 | 0,013 | 0,013 | 0,013 | 62 file, 0,013 |
| **totale** | | | | | **25,841** | **27,101** | **27,101** | **9.644 file, 27,101** |

- **Per cartella.**
  - `emg2pose`: 7.667 file, 28.314.352.960 byte.
  - `emg2pose_pose`: 1.977 file, 785.195.016 byte.
- **Rispetto al 16/12 alle 18:12.**
  - Il test non è cambiato.
  - Il pretraining esposto entro l'01/01, senza le sessioni a peso 0, è sceso da 11,80 a 5,79 GiB.
  - Fra le due letture è cambiata la data di accesso di 18.797 array (`cambi_data_accesso_20261226.txt`):
    - ora 17.455 sono al 17/12 (38,6 GiB), 1.339 al 26/12 (3,63 GiB) e 3 al 16/12, letti dopo le 18:12 (0,01 GiB);
    - prima erano 3.490 al 22/11, 2.357 al 29/11, 6 al 02/12, 1.909 al 05/12 e 11.035 al 16/12.
  - Lettura mia: quelli del 17/12 li ha letti il job 110748 della linea 3. In `sacct` è girato quel giorno dalle 00:59 alle
    10:12 (letture delle 21:05).
  - Se conta l'ultimo accesso, i file riletti sono protetti per ora. Non li conto come copia: un training legge le sessioni che
    campiona, non tutte.
- **Che cosa c'è ancora.**
  - Nessun file sparito: 51.082 file in `emg2pose` e 75.760 in `emg2pose_pose`, come il 16/12 alle 18:12. Nessuno nuovo,
    nessuno con byte diversi.
  - Ci sono anche i 6.362 array fermi al 12/11, cioè da 44 giorni.
  - La lettura fissata il 16/12 (salvaguardia, sezione 4) dice, se non manca nulla: «Nessuna conclusione; rileggo due giorni
    dopo». Rileggo il 28/12.
  - Anche l'operatore della linea 3 ha trovato il 26/12 i 200 file di `kaifosh` fermi al 12/11.

## 3. Spazio

- **Prima di A.** `$WORK` aveva 126.925.892 kB liberi (121,05 GiB). È la riga della quota nella prova a secco delle
  21:23-21:33.
- **Dopo A.** Se nessun altro scrive su `$WORK`, resterebbero almeno 64,09 GiB. A garantisce da sé solo i 60 della sua
  soglia.
  - Con tutti i candidati gemelli confermati (28,23 GiB), resterebbero 92,32 GiB.
  - I doppi possono aggiungere altro.
  - A è in corsa mentre scrivo. La quota dopo A la leggo all'esito di A e la riferisco a Simone prima del primo job di elenco.
- **La copia C** chiede 27,10 GiB (29.099.547.976 byte).
  - Lo script conta i kB per difetto: 27.650.735 per `emg2pose` e 766.791 per `emg2pose_pose`, 28.417.526 in tutto.
  - Con la soglia di 60 GiB (62.914.560 kB), la copia intera entra se dopo A restano almeno 91.332.086 kB liberi (87,10 GiB).
    A questo si aggiungono pochi MB per i blocchi delle copie e per gli elenchi.
  - Vuol dire gemelli e doppi per almeno 23,0 GiB, se nel frattempo nessun altro scrive su `$WORK`.
- **Il controllo è per cartella.** Ogni job di copia guarda solo il proprio elenco.
  - Se dopo A ci sono fra 90.565.295 e 91.332.085 kB liberi, la copia di `emg2pose` passa e quella delle pose esce con 3.
  - In quel caso C resta parziale: copiati gli EMG, non le pose (0,73 GiB).
- **Se non entra.** Restano le strade del piano, che decide Simone:
  - una soglia più bassa per questa sola copia;
  - l'estensione di `$WORK` chiesta a CINECA (decisione 4);
  - accettare la rigenerazione (salvaguardia, sezione 6).
- **`$FAST`.** Con le letture delle 21:05, dopo B resterebbero 14,37 GiB, 4,37 sopra la sua soglia: non basta.

## 4. Passo per passo

Per `emg2pose` e poi per `emg2pose_pose`:

1. **Stato.**
   - Rileggo coda e quota, e lo sha256 dello script (`328f32b4…`). Lo script non controlla il proprio sha256.
   - Prima del primo job di elenco controllo che `$WORK/data` sia una cartella vera e che
     `processed_exposed_from_scratch_20261226` non esista ancora.
   - Prima degli altri invii controllo che la destinazione sia una cartella vera, non un link, con il solo contenuto atteso.
   - Se la finestra degli scambi (coda vuota e accordo della linea 3) si apre prima, gli scambi hanno la precedenza, come per A
     e B.
2. **Elenco.** `MODE=list`, con:
   - `ROOT=$SCRATCH/data/processed/<cartella>`, passato come percorso assoluto. Contiene il nome utente, che nel repo non
     scrivo;
   - `DEST=$WORK/data/processed_exposed_from_scratch_20261226/<cartella>`;
   - `CUTOFF='2026-11-28 00:00:00'`;
   - `MIN_FREE_GIB=60`.
   - Il job scrive `elenco_congelato.tsv` e ne stampa righe, totali e sha256.
   - Stampa anche una riga per ogni cartella di primo livello, cioè per soggetto. Il log resta su `$WORK` e sul Mac; nel repo
     vanno solo il totale e lo sha256.
   - Fa da prova a secco della copia: su `$SCRATCH` legge solo i metadati, senza aprire i file, e scrive solo l'elenco su
     `$WORK`.
   - L'elenco non si riscrive: un secondo job di elenco nella stessa cartella esce con 1.
   - Lo invio con il submitter comune, come il job 106486: script su stdin, `--no-requeue` e i parametri in `--export`.
3. **Controllo dell'elenco**, sul Mac e in sola lettura.
   - Ogni riga deve essere nell'elenco previsto dalla lettura delle 21:54, con gli stessi byte.
   - Gli elenchi coincidono esattamente a tre condizioni:
     - B ha riletto tutti i suoi array;
     - A ha riletto tutti i file di contorno;
     - nessun job ha riletto gli array scelti.
   - In quel caso gli sha256 sono quelli previsti: `aaf606810df949df12439e9fcc14787556f8ec37cf882d329417b3a87dcaa9a0` per
     `emg2pose` e `c07430c06053b12942a3acb31fc9b356ad6b8aadb5c36da05e1a5f1fa04be71e` per `emg2pose_pose`.
   - Se un job rilegge alcuni array scelti, l'elenco è più corto, e va bene lo stesso.
   - Per ogni riga prevista che manca, rileggo i metadati con lo strumento delle 21:54. Il file deve esserci ancora, con accesso
     dal 28/11 in poi. Un file sparito, o assente dalla lettura, ferma tutto: per esempio tolto dalla pulizia, o un link.
   - Una riga fuori dall'elenco previsto ferma tutto: per esempio un array di B o un file di contorno non riletti. Un elenco
     scartato non si rifà nella stessa cartella: serve una destinazione nuova, e la decide Simone.
4. **Copia.** `MODE=copy` con gli stessi parametri e con `EXPECTED_LIST_SHA256`, lo sha256 stampato dal job di elenco.
5. **Esito atteso.**
   - Le righe «COPIATI n GIA_PRESENTI 0 PROBLEMI 0 SU n» e «ESITO: COPIA VERIFICATA».
   - La ricevuta `sha256_copie.txt`, con n righe.
   - Poi leggo la quota.

- **Codici.**
  - Qualunque codice diverso da 0 ferma tutto, e torno da Simone.
  - Copia, codice 3: spazio insufficiente, nulla copiato in quel job.
  - Copia, codice 2: file mancanti o diversi.
  - Copia, codice 1: elenco assente, o sha256 dell'elenco diverso dall'atteso. Un comando fallito dà il suo codice.
  - Elenco, codice 1: elenco già presente, oppure un comando fallito, che dà il suo codice. Se fallisce solo la lettura
    finale della quota, l'elenco è già scritto ma lo sha256 non è stampato.
  - Un'interruzione: un nuovo giro rifarebbe il confronto con `cmp` e salterebbe le copie uguali.
  - Un nuovo giro ricontrolla lo spazio per l'intero elenco, comprese le copie già fatte: può uscire con 3 anche quando il resto
    ci starebbe.
  - Nessun tentativo nuovo senza Simone.
- **Identificativi**, tutti con `--no-requeue`:
  - `STORAGE-C12-LIST-EMG-20261226-a1`;
  - `STORAGE-C12-LIST-POSE-20261226-a1`;
  - `STORAGE-C12-COPY-EMG-20261226-a1`;
  - `STORAGE-C12-COPY-POSE-20261226-a1`.
- **Alla fine:** consuntivo in `docs/decisioni.md`, voce di registro, commit e push.

## 5. Limiti dello script, e come li copro

Lo script è più semplice di A e di B.

- **Autotest e sha256.** Non ha un autotest e non controlla il proprio sha256. Lo sha256 lo controllo io prima di ogni invio
  (passo 1).
- **Destinazione.** Non controlla che la destinazione sia una cartella vera di `$WORK`. Lo controllo io (passo 1).
- **Selezione.** Elenca ogni file con accesso fino alla soglia, senza limite inferiore né filtro sul tipo. Il controllo del
  passo 3 trova le righe in più.
  - `find -type f` esclude link e file speciali senza dirlo.
  - Un array previsto che manca dall'elenco lo controllo al passo 3, sui metadati.
- **Spazio.** Guarda lo spazio solo all'inizio di ogni copia, e una lettura della quota fallita fa uscire il job. Se altri
  scrivono durante la copia, il margine scende. Stima mia: ogni copia dura meno di un'ora.
- **Altri job.** Non guarda se girano altri job dello storage. L'operatore sono solo io, e rileggo la coda prima di ogni invio.
- **Interruzioni.** Una copia interrotta lascia file `.__in_copia`, che occupano spazio fino al giro dopo.
- **Date.** La copia legge gli originali, e così ne rinnova la data di accesso su `$SCRATCH`. È un effetto inevitabile, come
  per A e B, non lo scopo. Le copie non conservano le date degli originali, e non serve.
- **Intestazione.** Descrive l'uso del 16/12 per la linea 3 (punto P-1). I parametri cambiano la radice, la destinazione, la
  data e la soglia di spazio; il codice è lo stesso.

## 6. Che cosa resta fuori

- **Gli array esposti dopo il 07/01.** Per esempio i 2.324 letti il 29/11, esposti dall'08/01. Vengono dopo la fine del
  progetto: per un seguito serve CINECA.
- **Decisioni che restano aperte e di Simone:**
  - gli array di Kaifosh (13,72 GiB; secondo GPT non servono);
  - i grezzi (decisione 6);
  - la richiesta a CINECA (decisione 4);
  - il data mover (decisione 7).
- **Se conta la data di modifica**, una copia non basta, come già nel piano.

## 7. Testo da firmare

> Firmo C1/C2 come nelle sezioni 1-5 di `c1c2_20261226/PROPOSTA_C1C2.md`.
>
> - Sono due elenchi congelati e due copie verificate su `$WORK`, con `preserve_stale_processed.sbatch` (sha256 `328f32b4…`).
> - Lo script elenca i file con ultimo accesso prima del 28/11.
> - Parte dopo A e B riusciti, tutti e due con codice 0.
> - Si attendono i soli array di `emg2pose` letti fra il 13/11 e il 27/11: 9.644 file, 27,10 GiB alla lettura delle 21:54 del
>   26/12.
> - Ogni copia deve lasciare 60 GiB liberi.
> - La copia parte con lo sha256 stampato dal job di elenco, se il controllo del passo 3 torna.
> - Con qualunque altro esito Claude si ferma e torna da Simone.
