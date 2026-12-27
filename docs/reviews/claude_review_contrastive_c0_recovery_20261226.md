# Review indipendente del recupero C0 da 19.618 a 39.237 (GPT `4ef65e40`, prima `fc113746`)

Claude «3- log quadro e contrastive», 27/12/2026. Candidato: `4ef65e40bed8e9edf4e8c453d82892a9fae5e28a`, ramo
`codex/contrastive-target-windows-20261118`. È un solo commit sopra `fc113746285f7b144efbf3c8622aa859063733c7`, che avevo rivisto in
questo stesso file al commit `4cc90718`. Nota di consegna: `docs/contrastive_c0_recovery_release_20261226.md`. Io rivedo soltanto:
da qui nessun binding, deploy o invio.

**A che cosa serve.** Dice se il pacchetto con le scadenze spostate al 05/01/2027 può andare su Leonardo.

## Verdetto: APPROVATO PER IL DEPLOY

- **Il candidato nuovo cambia solo le scadenze di coda e la nota.** Genitore, ricetta, sorgenti di training, risorse, durata, ID,
  preventivo e tetto sono quelli già rivisti. I tre comandi rifatti passano: 218 test su 218.
- **Le scadenze nuove reggono.** Il training deve partire entro le 04:20 del 05/01/2027. La stima dello scheduler cade circa 71
  ore prima; il primo ingresso arriva a 40 giorni 52 ore dopo la scadenza; il progetto finisce almeno un giorno dopo.
- **Il blocco in fondo vale solo per `4ef65e40`.** Il candidato `fc113746` è superato e non va inviato: il suo blocco resta
  soltanto nella storia di questo file, al commit `4cc90718`.
- **Da chiarire prima del binding: chi invia.** Il pacchetto e la firma registrata indicano GPT. La chat di lancio ha registrato
  che Simone ha affidato l'invio a lei. Deve inviare uno solo, e l'altro deve saperlo. Il blocco approva il pacchetto, non
  sceglie l'operatore.

## Aggiornamento della sera del 27/12: il candidato `4ef65e40`

**Che cosa cambia rispetto a `fc113746`.** Quattro file, 18 righe aggiunte e 17 tolte.

- `scripts/release/c0_recovery.py`: solo `DEADLINE` e il commento sopra. Checkout `2027-01-05T03:45:00`, training
  `2027-01-05T23:30:00`.
- `tests/cpu/test_contrastive_c0_recovery.py`: solo le due date attese.
- `inventory.json`: solo byte e SHA di `c0_recovery.py`, 2 voci su 194. Li ho ricalcolati: 13.923 byte, `cd5a75db…`.
- La nota: date, censimento, stato dello storage, e le mie osservazioni operative.
- `docs/decisioni.md` ed `estimate.json` sono identici nei due candidati: firma, preventivo e tetto di 76,67 GPU-ore non cambiano.
- Nel blocco cambiano solo `reviewed_commit` e `inventory_sha256`.

**I tre comandi, rifatti sul candidato nuovo** da un clone pulito e staccato.

- `pytest`: 218 superati su 218 in 39,68 s, con la ripresa Gloo su quattro processi.
- `bash -n scripts/slurm/c0_recovery.sbatch`: nessun errore.
- `c0_review.py describe`: uscita 0. Il blocco in fondo è quello.

**Le date nuove.**

- Checkout da iniziare entro le 03:41 e training entro le 04:20 del 05/01/2027. Fine del training entro le 23:30.
- Il codice usa un fuso fisso di +01:00, giusto per gennaio. Il test si aspetta le 02:41 e le 03:20 UTC: tornano.
- Stima dello scheduler alle 19:29, con la scadenza nuova (`sbatch --test-only`, nessun job creato): partenza il 02/01/2027 alle
  05:17, circa 71 ore prima del limite. Alle 17:34 era 05:09. Resta una stima.
- Primo ingresso a 40 giorni dall'ultimo accesso: 08/01/2027 alle 03:47:19, cioè 52 h 17 min dopo la scadenza del training. Vale
  se la pulizia guarda l'ultimo accesso.
- Fine del progetto il 07/01/2027: almeno 24 h 30 min dopo la scadenza.
- Nel codice e nei test non restano date vecchie. Nella nota il 28/12 compare solo come «limite precedente».

**Stato alle 19:29.** Nessun ID `CONTRAST-REC-*` nel ledger. Su Leonardo nessun job con quel nome, nessuna cartella di campagna,
nessun ref di deploy, nessuno dei due candidati nel repo. Dei nostri job c'è solo DELTA (421898), in esecuzione. WORK: 67,8 GiB
liberi. Saldo 636.724 ore locali. Nessuna prenotazione generale su Booster.

**La nota: che cosa ha recepito, e due cambi che non sono date.**

- Recepite le mie osservazioni sull'ordine (comando GPU solo dopo la validazione sul login), sull'avvio (45 minuti senza
  `input_check.json`), sulla raccolta a mano dei sette file e, in parte, sulla relazione finale. Il dettaglio è nella sezione 3.
- La scansione che rilegge tutti gli ingressi ora è dichiarata (sezione 4). Al suo posto è sparita la frase «Nessuna scrittura o
  rinnovo artificiale dei dati»: la regola resta, vedi le condizioni qui sotto.
- È nuova una regola operativa: chiedere a Simone di valutare l'arresto se la preparazione resta bloccata, o se in training
  mancano progressi per almeno 15 minuti dopo due riscontri a 5 minuti. È coerente con la firma (monitor «senza arresti
  automatici»), perché decide Simone.

**Chi invia: da chiarire prima del binding.**

- Il pacchetto dice GPT. Nella nota: «Per impedire invii doppi, Claude e 3-launcher non inviano questi due ID». Nella firma
  registrata il 26/12: «Questo incarico esplicito affida a GPT i due invii per questa sola fase. […] Nessun secondo operatore per i
  due ID.» Nel codice `OPERATOR = "gpt"`. Lo diceva anche la richiesta che Simone ha dato a me.
- Alle 19:26 la chat di lancio ha registrato sul suo ramo (`dc6bc1d3`, `docs/decisioni.md` e registro) che Simone, verso le
  19:22, le ha scritto «si ma non puoi farlo parrire subito ? metti pure l'8 gennaio come termine ma fallo partire». Lei lo legge
  come incarico di inviare i due ID e lo marca come lettura sua. Quelle parole io non le ho ricevute: le riporto dal suo registro.
- Il verdetto non cambia: `operator` nel blocco è una costante del pacchetto e non controlla chi esegue i comandi.
- Che cosa protegge il codice. Lo stesso ID non si prenota due volte nel ledger comune (`c0_recovery.py`, righe 70-71). Un
  secondo training trova le cartelle e si ferma (righe 201-203 e 216). Il checkout rifiuta una cartella di campagna già esistente.
- Che cosa non protegge. Due operatori possono fare due binding, cioè due commit di deploy diversi. Se uno pubblica il suo e
  l'altro invia il checkout con il proprio, il job esce con errore e l'ID è consumato: servirebbero nuovi ID, un'altra release e
  un'altra review.

**Condizioni per l'invio.**

1. Un solo operatore, confermato da Simone. L'altro non fa binding, push del ref di deploy o invii.
2. `fc113746` non va inviato. Resta vincolabile con la review vecchia fino alle sue scadenze del 28/12, e userebbe gli stessi ID
   e le stesse cartelle. Prima dell'invio `c0_review.py check` deve dare `reviewed_commit` `4ef65e40…`, e le due righe di `sbatch`
   devono avere `--deadline=2027-01-05T03:45:00` e `--deadline=2027-01-05T23:30:00`.
3. Un solo binding e un solo ref di deploy. Prima del checkout: `ls-remote` del ref su origin e su Leonardo, uguale allo SHA del
   comando. Push senza forzare.
4. Nel comando resta `--agente gpt`, anche se invia la chat di lancio: cambiarlo blocca la fase GPU (righe 85-87). Chi ha inviato
   davvero lo dice il registro.
5. Nessun `touch` e nessuna lettura fatta apposta per rinnovare le date dei file.
6. Rileggere ledger, coda e ref subito prima del binding: le mie letture sono delle 19:29.

**Per Simone: i tempi.** Con la stima di oggi C0 finirebbe fra il 02 e il 03/01. Al limite finirebbe il 05/01 alle 23:30. Gli
scambi dello storage restano fermi finché il job è in coda o in esecuzione, quindi anche per nove giorni. CN, CR e il tratto fino
a 49.046 difficilmente entrano prima del 07/01: restano sospesi e fuori da questa approvazione. Suggerimento: fissare una data, per
esempio il 03/01, per rivalutare se il job è ancora in attesa.

**Verifica indipendente del diff.** Tre lettori in sola lettura, su codice e test, nota, e una lettura avversaria: 58 controlli
superati e 16 rilievi, nessuno bloccante, 6 minori e 10 note. I minori riguardano l'operatore, i due binding possibili, il candidato
vecchio ancora vincolabile, il blocco unico nel file e i due cambi della nota. Operatore, binding, candidato vecchio e divieto di
rinnovo sono nelle condizioni qui sopra; la regola d'arresto è nel paragrafo sulla nota; il blocco unico è risolto, perché nel
file resta solo quello nuovo.

**Rilettura della bozza dell'aggiornamento.** Due verificatori contro le fonti: 108 affermazioni controllate, 6 imprecisioni
segnalate e corrette, nessun errore di sostanza.

## 1. Perché le finestre del 28/12 non reggevano (candidato precedente)

Questa sezione è la review di `fc113746`, lasciata com'era: spiega perché le date sono state spostate. La raccomandazione è stata
recepita in `4ef65e40`.

**Che cosa imponeva il pacchetto.** Checkout da iniziare entro le 03:41 e training entro le 04:20 del 28/12
(`scripts/release/c0_recovery.py`, righe 33-43). Le applicano il comando sul Mac e `--deadline` di SLURM; quella del training
anche il controller sul nodo.

**Perché non reggevano: la coda.**

- Stima dello scheduler alle 17:34 del 27/12 (`sbatch --test-only`, nessun job creato): partenza il **02/01/2027 alle 05:09**. È
  la stessa con la scadenza del pacchetto, con una più larga e senza scadenza. È una stima e non una garanzia; resta lontana dalle
  04:20 del 28/12.
- I nostri otto job a 4 GPU dal 01/12, escluso un collaudo da un'ora, hanno aspettato 31 h 40, 44 h 55, 44 h 56, 12 h 25, 26 h 33,
  26 h 33, 6 h 39 e 20 h 18. Uno solo meno di dieci ore. Questo job chiede 19 h 10, più di tutti loro.
- La chat di lancio ha letto alle 16:56 la coda di tutti gli utenti: dei 13 job confrontabili partiti nelle ultime 24 ore e ancora
  in esecuzione, 5 avevano aspettato meno di 10 ore, mediana 19,5 ore (dato suo: `1f94807d`, `attese_in_coda.txt`).
- Alle 17:34 mancavano 10 h 46 min alle 04:20, ancora da ridurre per binding, deploy, checkout e controllo sul login.

**Perché non servivano più: i dati.** La nota ricavava il limite dal primo ingresso che arriva a 40 giorni dall'ultimo accesso, il
29/12 alle 00:02:28 (censimento di GPT del 26/12 alle 16:57). Ho rifatto il censimento alle 17:29 del 27/12, con il solo `stat`, su
tutti i 72.092 file delle 18.972 sessioni che C0 legge. Nessun file mancante.

| File letti da C0 su SCRATCH | Quanti | Ultimo accesso più vecchio | Arriva a 40 giorni |
|---|---:|---|---|
| EMG (`data_int16.npy`) | 18.599 | 29/11 alle 03:47:19 | 08/01/2027 alle 03:47:19 |
| Angoli di posa (`pose_200hz_f16.npy`) | 17.074 | 29/11 alle 03:47:42 | 08/01/2027 alle 03:47:42 |
| Maschere di posa (`pose_valid.npy`) | 17.074 | 26/12 alle 22:53:42 | 04/02/2027 |
| Metadati (`metadata.json`) | 18.599 | 26/12 alle 23:24:52 | 04/02/2027 |

- Le altre 373 sessioni (746 file) stanno su WORK.
- Il primo ingresso arriva quindi a 40 giorni l'**08/01/2027**: dieci giorni dopo la data usata dal pacchetto, e un giorno dopo la
  fine del progetto (07/01/2027).
- La data si è spostata perché fra il 26 e il 27/12 i file più vecchi sono stati riletti. Il censimento dà le date, non chi ha
  letto: in quelle ore hanno girato le copie dello storage, tutte concluse, e DELTA. Restano fermi al 29/11 1.194 array EMG e
  1.130 di posa.
- Tre letture indipendenti coincidono su `emg2pose`: la mia, quella della chat dello storage delle 17:21 (dà il giorno, non
  l'ora) e quella della chat di lancio, fatta fra le 17:08 e le 17:14.
- Limite: vale se la pulizia di SCRATCH guarda l'ultimo accesso. Quale data guardi non è verificato.

**Che cosa succede alla scadenza.** Se all'ora limite il training non è partito, SLURM lo toglie dalla coda: lo dice il manuale di
`sbatch` su Leonardo, qui non è stato provato. Costo zero in GPU. Ma i due ID e la cartella di campagna sono consumati: servono
un'altra release, con nomi nuovi, e un'altra review. Vale anche per le scadenze nuove.

**La modifica che avevo raccomandato**, e che `4ef65e40` ha fatto.

- Cambiare solo `DEADLINE` e il commento sopra (`scripts/release/c0_recovery.py`, righe 31-33), le due date attese in
  `tests/cpu/test_contrastive_c0_recovery.py` (righe 175-176), `inventory.json` rigenerato, e date e censimento nella nota.
- Le mie letture coprono una scadenza del training fino al **05/01/2027 alle 23:30**, cioè una partenza entro le 04:20 del 05/01.
  Sono due giorni prima del primo ingresso a 40 giorni e almeno un giorno prima della fine del progetto. Il 02/01, dato come esempio
  dalla chat di lancio, resterebbe 49 minuti sotto la stima dello scheduler.
- ID, risorse, durata e tetto restano uguali: nel ledger i due ID non ci sono ancora.
- La proposta approvata da Simone (`c7440eac`) non aveva una data limite. La scadenza gli va detta prima dell'invio.

Un dettaglio che conta solo vicino al limite: il controller confronta con l'ora limite l'ora in cui arriva al controllo, non l'ora
di partenza. Un job partito nell'ultimo minuto si rifiuta da solo, senza ricevuta, e consuma l'ID.

## 2. Che cosa ho verificato

Le verifiche di questa sezione sono state fatte su `fc113746`. Valgono per `4ef65e40`, perché fra i due cambiano solo le date, una
voce dell'inventario e la nota. Sul candidato nuovo ho rifatto i tre comandi e le letture di stato (sezione «Aggiornamento»).

**I tre comandi della nota**, da un clone pulito e staccato del candidato.

- `pytest`: 218 superati su 218 in 40,58 s, nessuno saltato. Dentro c'è la ripresa vera su quattro processi Gloo
  (`tests/cpu/test_contrastive_extension_boundary.py`).
- `bash -n scripts/slurm/c0_recovery.sbatch`: nessun errore.
- `c0_review.py describe`: uscita 0.

**1. Checkpoint di partenza, stati, ricetta.**

- Sull'archivio WORK del genitore ho ricalcolato i sei SHA: coincidono con i pin del blocco. Ricevuta `PASSED` del job 67014911,
  `sacct COMPLETED 0:0`.
- Il training riprende solo da lì. Il file a 33.000 del tentativo fallito ha un altro SHA (`28225348…`), e di quell'archivio il
  pacchetto legge soltanto la ricevuta del fallimento. Le cartelle di uscita, di controllo e d'archivio devono non esistere.
- Lo SHA del checkpoint è imposto in cinque punti: archivio, copia su SCRATCH, release, prova a secco, ogni rank prima dell'avvio.
- Alla ripresa si controllano studente, teacher, AdamW, generatori casuali dei quattro rank, coda, dose, firma dei dati e
  statistiche di posa.
- Sorgenti di training invariati (`3227df87…`). La release del recupero aggiunge tre campi e ne sovrascrive tre (tempo,
  preparazione, preventivo). Il trainer invariato la accetta: catena riletta riga per riga.

**2. Fallimento precedente, ingressi, tempi, errori distribuiti.**

- `sacct` di 110748 e l'archivio del tentativo coincidono con `incident.json`: `FAILED 1:0`, 33.174 s, ricevuta `a3cc268d…`,
  cinque file uguali per byte e SHA.
- I numeri della nota (57,2%, 83,1%, passo 33.416, 32 file) sono quelli della raccolta del 26/12. La causa a monte resta
  incerta, e la nota lo dice.
- **Il pacchetto arrivava senza una prova della scansione nuova su dati veri.** La chat di lancio ne ha provato le funzioni alle
  17:15 su 51 sessioni, solo metadati e intestazioni. Io l'ho eseguita alle 17:29 sul campione che il pacchetto stesso sceglie,
  con le letture dei segnali: 51 sessioni accettate su 51, tre per ciascuno dei 17 dataset, in 5,3 s. Tornano i conteggi che il
  pacchetto pretende (18.972 sessioni, 17.074 di posa, 53.120 array). I quattro ingressi hanno gli SHA fissati. Import, ricetta e
  lettura del manifest non stampano nulla su stdout (0 byte): non sporcano il JSON atteso dal controller.
- Durata attesa della scansione intera: pochi minuti, contro un limite di 30. È una stima dal campione, non una misura sul nodo.
- Timeout NCCL e prefetch restano invariati: cambiarli toccherebbe i sorgenti coperti da G-1. Il monitor avvisa e non ferma i rank.

**3. Preventivo e arresti.**

- Conti rifatti a mano: 32.040 s per 13.781 passi fanno 2,3249 s per passo; per 19.619 passi, minimo 45.613 s; durata chiesta
  69.000 s; 76,6667 GPU-ore e 613,60 ore locali; inviluppo 77,0667 e 617,20. Coincidono con `estimate.json`, nota e `decisioni.md`.
- Il margine di 1,5 regge un ritmo medio fino a circa 3,50 s per passo. Copre un tratto tutto a 2,88 s, il valore più alto del job
  fallito fra le 04:00 e l'ultima ora (2,54-2,88). Non copre un tratto tutto a 4,30 s, quello della sua ultima ora. È un rischio
  dichiarato, non un errore.
- Arresti coerenti fra loro: scadenza SLURM, finestra nel controller, 1.800 s per la scansione, rifiuto sotto 45.614 s utili,
  limite del trainer, `--no-requeue`.

**4. Storage, DELTA, conservazione.**

- C1/C2 conclusa alle 17:09:48, quattro job `COMPLETED 0:0`: lo riferisce la chat dello storage. Le copie hanno scritto in una
  cartella nuova su WORK (`data/processed_exposed_from_scratch_20261226/`), non in quelle degli ingressi.
- Scambi fermi finché il job del recupero è in coda o in esecuzione: confermato dalla stessa chat.
- DELTA (421898) gira dalle 15:57 del 27/12 e finisce al più tardi all'01:12 del 28/12. Legge gli stessi dati: nel censimento
  ogni dataset su SCRATCH ha accessi nel minuto stesso della lettura, prima che il mio script aprisse un file.
- WORK: 68,5 GiB liberi alle 17:17, 67,8 alle 19:29. L'archivio del recupero ne chiede circa 1,4.
- Nessuna prenotazione generale su Booster. Saldo 636.724 ore locali.

**5. Launcher, inventario, ricevute, binding, invii doppi.**

- Nel ledger non c'è nessun ID `CONTRAST-REC-*`. Lo stato del tentativo fallito è quello che il comando pretende. Il submitter
  condiviso è identico a quello del candidato. Su Leonardo destinazioni e ref di deploy sono liberi. Riletto alle 19:29: uguale.
- `sbatch` accetta risorse, `--no-requeue`, `--signal` e `--deadline` dei due invii (prova con `--test-only`). `--deadline` non
  era mai stata usata nel ledger.
- Un ID già nel ledger non viene più reso. Un secondo job troverebbe le cartelle e si fermerebbe prima del training.
- Il binding accetta un solo blocco, pubblicato su uno dei due rami di Claude. Il commit di deploy può aggiungere solo
  `release_binding.json`. La review nuova non può vincolare il candidato vecchio, né la vecchia il nuovo.

**Riletture indipendenti.** Cinque lettori in sola lettura, ciascuno seguito da un verificatore che provava a smentirlo: 37 rilievi,
di cui 22 note. Dei 15 passati al verificatore, 12 confermati, 3 incerti, nessuno smentito. 14 sono minori. Uno era classificato
bloccante: la durata della scansione, mai misurata. Il verificatore l'ha lasciato incerto e la prova a campione lo riduce a minore.

**Rilettura della bozza.** Prima della prima pubblicazione tre verificatori hanno confrontato il testo con le fonti: 186
affermazioni controllate, 9 imprecisioni corrette, nessun errore di sostanza.

## 3. Per l'operatore

Le otto note della prima review, con quello che la nota nuova ne ha fatto.

1. **Ordine.** Checkout `COMPLETED`, poi validazione sul login, poi invio GPU. Recepita: il comando GPU si prepara solo dopo la
   validazione. Il codice continua a non chiederne la prova.
2. **Rifiuto o timeout di `sbatch`.** Il ledger passa a `rifiutato` anche per un timeout del socket, dopo il quale il job può
   esistere. Prima di qualunque altra mossa: `sacct` e `squeue`. Nessun `--dopo-rifiuto` senza quel controllo. Era già nella nota.
3. **Avvio.** Un errore prima della cartella di controllo (`sacct` che non risponde in 30 s, finestra oraria) non lascia ricevuta:
   si legge il log `.err`. Se 45 minuti dopo l'avvio manca `input_check.json`, guardare il job: il limite di 30 minuti non chiude
   una lettura bloccata nel filesystem. Recepita.
4. **Blocco senza watchdog.** Nessun componente ferma i rank. Decidere prima quando chiedere a Simone l'arresto. L'allarme
   `no_progress_180s` può scattare anche all'avvio. Recepita, con la regola dei 15 minuti.
5. **Fine.** Al limite del trainer restano meno di 5 minuti per controlli e archivio: meno di un singolo passo già visto (316 s,
   di cui 315 di attesa sui dati). Con `eta_over_budget` nelle ultime ore, preparare la raccolta da SCRATCH. Non recepita: resta
   valida.
6. **Raccolta.** L'archivio automatico non prende `fixed_eval.jsonl`, `fixed_eval_set.json`, `origin_sessions.json`,
   `pose_panel.jsonl`, `pose_panel_set.json`, `pose_provenance.json` e `progress.jsonl`. Vanno copiati a mano, con log e
   contabilità. Recepita.
7. **Prima del binding.** `git fetch` del mio ramo; file di contabilità fuori dal checkout di rilascio, che deve restare pulito.
   Recepita in parte: mancano il `fetch` esplicito e il posto del file. Un file nel posto sbagliato ferma il comando.
8. **Relazione finale.** Dire l'ordine dei fatti: posa a 19.618 registrata il 17/12, scelta di rifare C0 il 26/12; genitore, ricetta
   e dose erano già fissati. Se il job tocca il limite, il consuntivo può arrivare a 77,07 GPU-ore. Recepita in parte: c'è
   l'ordine dei fatti; manca che genitore, ricetta e dose erano già fissati; l'inviluppo di 77,07 GPU-ore è nella nota, ma non è
   richiamato per la relazione finale.

Da non toccare ora, per un prossimo pacchetto: `progress.json` ha un nome che l'archivio copia, e in una finestra molto stretta la
telemetria potrebbe far fallire la copia; la ricevuta di una scansione fallita non dice quale sessione; il monitor non registra
l'ora assoluta; la scansione non controlla `pose_meta.json`; il test delle scadenze non confronta la data con i 40 giorni, che
stanno solo nel commento e nella nota.

## 4. Per Simone: la scansione rilegge tutti gli ingressi

- Il controllo nuovo apre tutti i 72.092 file per leggerne metadati e intestazioni. Quello vecchio faceva solo `stat`.
- È una lettura necessaria al controllo, e il training rilegge comunque quasi tutto: 17.405 dei 18.599 EMG su SCRATCH risultano
  letti dal 16/12 in poi. Ha però un effetto collaterale atteso: l'ultimo accesso di tutti gli ingressi diventa il giorno
  dell'avvio.
- La nota di `fc113746` scriveva «Nessuna scrittura o rinnovo artificiale dei dati» e non dichiarava questo effetto. La nota nuova
  lo dichiara: il filesystem può aggiornare l'ultimo accesso, e le stime di conservazione si rifanno con lo storage dopo l'avvio,
  «senza fare affidamento su questo effetto».
- Il 16/12 Simone aveva chiesto «si allora se  li leggi tutti con uno script allunghiamo i tempi di permanenza? se si fallo
  adesso»; la risposta annotata dalla chat dello storage era no, perché è un metodo simile a `touch`. Qui lo scopo è un altro:
  l'integrità prima di un job a pagamento. Lettura mia: è legittimo, ma è giusto che Simone lo sappia.

## 5. Che cosa non ho verificato

- La scansione intera e la sua durata su un nodo di calcolo; il comportamento di Lustre con una lettura bloccata.
- Lo stato che SLURM registra alla scadenza e l'istante esatto: `--test-only` prova solo che le opzioni sono accettate. Il manuale
  parla di job rimosso e di stato `DEADLINE`.
- `run --validate-only` sul login: richiede il checkout di campagna, quindi è il passo 3 dell'operatore.
- Quale data guarda la pulizia di SCRATCH, e se l'ultimo giorno del progetto è compreso.
- L'ultimo accesso dopo la mia prova a campione: ha letto i file di 51 sessioni, tre delle quali di `emg2pose`, e non l'ho
  rimisurato.
- Sul candidato nuovo non ho rifatto il censimento degli accessi né la prova a campione: il modulo della scansione è identico, e
  le date degli accessi possono solo avanzare.
- Le parole di Simone alla chat di lancio sull'invio: le conosco solo dal suo registro.
- Se nei prossimi giorni verrà annunciata una manutenzione: alle 19:29 non ce n'era una generale su Booster.

## Blocco di approvazione

Vale solo per il candidato `4ef65e40bed8e9edf4e8c453d82892a9fae5e28a`.

```contrastive-c0-recovery-review
{
  "schema": "contrastive-c0-recovery-v1",
  "campaign": "contrastive-c0-recovery-20261226",
  "operator": "gpt",
  "verdict": "APPROVED_FOR_DEPLOY",
  "reviewed_commit": "4ef65e40bed8e9edf4e8c453d82892a9fae5e28a",
  "cell": "C0-39237",
  "parent_job": "67014911",
  "parent_pins": {
    "receipt": "e35c56eb7a41b1d6fea973fe6f733aede2dccb1a12e9c76b477fc7b2e88a5168",
    "checkpoint.pt": "19d8ed21cd147fb2a116c6417e033b1a7399d189e34a8509d0a194409a99cd58",
    "summary.json": "59e7f58b95db3df3d2c4b0fd6d42b3eb404ea7a1976708cea3e16ebad4dba627",
    "release.json": "8753617a2c85f0fcb96cf796b97bec7ad0baad090832ea3d0e0db75ad2056688",
    "metrics.jsonl": "70b6b4a1fb9eb609e538de800ebabc2be8158595683129bf7dfdb873e85b47ba",
    "config.json": "be8a2320dbd153f6308d408b99626440c8db202e6fef0d31d753fee322e83a13"
  },
  "failed_job": "110748",
  "failed_receipt_sha256": "a3cc268dd52fae5545c07ad9703198dda3b2cffdf8394ef476ac4169552c7cf4",
  "training_sha256": "3227df877ac9028b27822985e0bc2d713ec4c0656377d07bf35cdfbcfff55151",
  "decision_sha256": "d788b8c39fc5d487d142ed2202a4d82b4d449caab47c988991829a833186e320",
  "budget_sha256": "e4e54c0cb5b29e3ece2fde18bc9021c14c191a0a6c438a303db636da29aa10c6",
  "inventory_sha256": "d6a344123506d0432a5fe63032077810704fcbab4ab8ed24522a5a96f6bce245"
}
```

## Prove

In `docs/reviews/claude_review_contrastive_c0_recovery_20261226_evidence/`:

- `candidato_4ef65e40/`: il secondo giro. Script e uscite dei tre comandi, confronto dei due candidati con il diff, lettura su
  Leonardo delle 19:29 (`letture05`), ledger della sera, rilievi dei tre lettori del diff, rilettura della bozza.
- `comandi_del_documento/`: il primo giro su `fc113746`. Lo script dei tre comandi (`esegui_controlli_documento.sh`),
  intestazione, uscita di `pytest`, uscita di `bash -n`, impronta dell'uscita di `describe`.
- `leonardo/`: quattro script di sola lettura con le loro uscite. `letture01`: coda, contabilità, archivi con gli SHA, quota,
  saldo, prenotazioni, attese in coda. `letture02`: censimento degli ultimi accessi e prova a campione della scansione.
  `letture03`: `sbatch --test-only`. `letture04`: manuale di SLURM sulla scadenza e coda prima della pubblicazione.
- `mac/`: ledger comune e submitter condiviso.
- `conti/`: preventivo rifatto a mano, attese in coda, altri conti citati qui.
- `lettori/`: i 37 rilievi dei lettori con i verdetti dei verificatori, l'indice, e la rilettura della bozza.
- `storage/`: le due risposte della chat dello storage, per intero.

Verifiche parallele della chat di lancio «0- leggi le tabelline», favorevoli e senza blocco: commit `1f94807d`, ramo
`claude/scaling-49046-ops-20261123`, `docs/reviews/claude_verifiche_c0_recovery_20261227.md`. Sul candidato nuovo: `dc6bc1d3`.
