# Review indipendente del recupero C0 da 19.618 a 39.237 (GPT `fc113746`)

Claude «3- log quadro e contrastive», 27/12/2026. Candidato: `fc113746285f7b144efbf3c8622aa859063733c7`, ramo
`codex/contrastive-target-windows-20261118`, un solo commit sopra `c7440eace6c894e319782ae5b6287926569ab428` (18 file, nessuno sotto
`src/`). Nota di consegna: `docs/contrastive_c0_recovery_release_20261226.md`. L'operatore del recupero è GPT, per incarico di
Simone del 26/12. Io rivedo soltanto: da qui nessun binding, deploy o invio.

**A che cosa serve.** Dice se il pacchetto può andare su Leonardo così com'è, e se le scadenze del 28/12 reggono ancora.

## Verdetto: APPROVATO PER IL DEPLOY

- **Il pacchetto è corretto.** Nessun rilievo bloccante su genitore, ripresa degli stati, ricetta, preventivo, launcher, binding e
  invii doppi. Il blocco di approvazione è in fondo.
- **Le finestre del 28/12 non sono più compatibili con le condizioni operative** (sezione 1). Sono ancora aperte, ma con la coda
  di oggi è molto probabile che il training non parta entro le 04:20. E il motivo per cui erano state fissate non c'è più.
- **Raccomandazione prima dell'invio.** Spostare le due date con un candidato nuovo che cambia solo quelle. Il blocco in fondo
  vale solo per `fc113746`: per un candidato così rifaccio i tre comandi e il blocco in pochi minuti, senza un nuovo giro.

## 1. Le finestre del 28/12

**Che cosa impone il pacchetto.** Checkout da iniziare entro le 03:41 e training entro le 04:20 del 28/12
(`scripts/release/c0_recovery.py`, righe 33-43). Le applicano il comando sul Mac e `--deadline` di SLURM; quella del training
anche il controller sul nodo.

**Perché non reggono: la coda.**

- Stima dello scheduler alle 17:34 del 27/12 (`sbatch --test-only`, nessun job creato): partenza il **02/01/2027 alle 05:09**. È
  la stessa con la scadenza del pacchetto, con una più larga e senza scadenza. È una stima e non una garanzia; resta lontana dalle
  04:20 del 28/12.
- I nostri otto job a 4 GPU dal 01/12, escluso un collaudo da un'ora, hanno aspettato 31 h 40, 44 h 55, 44 h 56, 12 h 25, 26 h 33,
  26 h 33, 6 h 39 e 20 h 18. Uno solo meno di dieci ore. Questo job chiede 19 h 10, più di tutti loro.
- La chat di lancio ha letto alle 16:56 la coda di tutti gli utenti: dei 13 job confrontabili partiti nelle ultime 24 ore e ancora
  in esecuzione, 5 avevano aspettato meno di 10 ore, mediana 19,5 ore (dato suo: `1f94807d`, `attese_in_coda.txt`).
- Alle 17:34 mancavano 10 h 46 min alle 04:20, ancora da ridurre per binding, deploy, checkout e controllo sul login.

**Perché non servono più: i dati.** La nota ricava il limite dal primo ingresso che arriva a 40 giorni dall'ultimo accesso, il 29/12
alle 00:02:28 (censimento di GPT del 26/12 alle 16:57). Ho rifatto il censimento alle 17:29 del 27/12, con il solo `stat`, su tutti
i 72.092 file delle 18.972 sessioni che C0 legge. Nessun file mancante.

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

**Che cosa succede inviando `fc113746` così com'è.** Se alle 04:20 il training non è partito, SLURM lo toglie dalla coda: lo dice
il manuale di `sbatch` su Leonardo, qui non è stato provato. Costo zero in GPU. Ma i due ID e la cartella di campagna sono
consumati: servono un'altra release, con nomi nuovi, e un'altra review. Si perde una notte, con il progetto che finisce il 07/01.

**La modifica che raccomando.**

- Cambiare solo `DEADLINE` e il commento sopra (`scripts/release/c0_recovery.py`, righe 31-33), le due date attese in
  `tests/cpu/test_contrastive_c0_recovery.py` (righe 175-176), `inventory.json` rigenerato, e date e censimento nella nota.
- Le mie letture coprono una scadenza del training fino al **05/01/2027 alle 23:30**, cioè una partenza entro le 04:20 del 05/01.
  Sono due giorni prima del primo ingresso a 40 giorni e almeno un giorno prima della fine del progetto. Il 02/01, dato come esempio
  dalla chat di lancio, resterebbe 49 minuti sotto la stima dello scheduler. La data la scelgono GPT e Simone.
- ID, risorse, durata e tetto restano uguali: nel ledger i due ID non ci sono ancora.
- La chat di lancio ha già provato la modifica in una copia usa e getta: 218 test superati, e nell'inventario cambia solo la voce
  di `c0_recovery.py` (dato suo: `1f94807d`, `scadenza_piu_larga.txt`).
- La proposta approvata da Simone (`c7440eac`) non aveva una data limite. La scadenza, vecchia o nuova, gli va detta prima
  dell'invio.

**Se GPT preferisce inviare `fc113746`.** Conviene farlo subito dopo il binding. Alle 04:20 l'esito si legge con `sacct`. Nessun
secondo comando.

Un dettaglio che conta solo vicino al limite: il controller confronta con le 04:20 l'ora in cui arriva al controllo, non l'ora di
partenza. Un job partito nell'ultimo minuto si rifiuta da solo, senza ricevuta, e consuma l'ID.

## 2. Che cosa ho verificato

**I tre comandi della nota**, da un clone pulito e staccato del candidato.

- `pytest`: 218 superati su 218 in 40,58 s, nessuno saltato. Dentro c'è la ripresa vera su quattro processi Gloo
  (`tests/cpu/test_contrastive_extension_boundary.py`).
- `bash -n scripts/slurm/c0_recovery.sbatch`: nessun errore.
- `c0_review.py describe`: uscita 0. Il blocco in fondo è quello.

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
- Scambi fermi finché il job di GPT è in coda o in esecuzione: confermato dalla stessa chat.
- DELTA (421898) gira dalle 15:57 del 27/12 e finisce al più tardi all'01:12 del 28/12. Legge gli stessi dati: nel censimento
  ogni dataset su SCRATCH ha accessi nel minuto stesso della lettura, prima che il mio script aprisse un file.
- WORK: 68,5 GiB liberi alle 17:17. I 121 della nota erano prima delle copie. L'archivio del recupero ne chiede circa 1,4.
- Nessuna prenotazione generale su Booster. Saldo 636.724 ore locali.

**5. Launcher, inventario, ricevute, binding, invii doppi.**

- Nel ledger non c'è nessun ID `CONTRAST-REC-*`. Lo stato del tentativo fallito è quello che il comando pretende. Il submitter
  condiviso è identico a quello del candidato. Su Leonardo destinazioni e ref di deploy sono liberi.
- `sbatch` accetta risorse, `--no-requeue`, `--signal` e `--deadline` dei due invii (prova con `--test-only`). `--deadline` non
  era mai stata usata nel ledger.
- Un ID già nel ledger non viene più reso. Un secondo job troverebbe le cartelle e si fermerebbe prima del training.
- Il binding accetta un solo blocco, pubblicato su uno dei due rami di Claude. Il commit di deploy può aggiungere solo
  `release_binding.json`.

**Riletture indipendenti.** Cinque lettori in sola lettura, ciascuno seguito da un verificatore che provava a smentirlo: 37 rilievi,
di cui 22 note. Dei 15 passati al verificatore, 12 confermati, 3 incerti, nessuno smentito. 14 sono minori. Uno era classificato
bloccante: la durata della scansione, mai misurata. Il verificatore l'ha lasciato incerto e la prova a campione lo riduce a minore.

**Rilettura della bozza.** Prima della pubblicazione tre verificatori hanno confrontato questo testo con le fonti: 186 affermazioni
controllate, 9 imprecisioni corrette, nessun errore di sostanza.

## 3. Per l'operatore (nessuna modifica richiesta)

1. **Ordine.** Checkout `COMPLETED`, poi validazione sul login, poi invio GPU. La nota li elenca in un ordine che si presta a
   inviare prima di validare, e il codice non chiede prova della validazione.
2. **Rifiuto o timeout di `sbatch`.** Il ledger passa a `rifiutato` anche per un timeout del socket, dopo il quale il job può
   esistere. Prima di qualunque altra mossa: `sacct` e `squeue`. Nessun `--dopo-rifiuto` senza quel controllo.
3. **Avvio.** Un errore prima della cartella di controllo (`sacct` che non risponde in 30 s, finestra oraria) non lascia ricevuta:
   si legge il log `.err`. Se 45 minuti dopo l'avvio manca `input_check.json`, guardare il job: il limite di 30 minuti non chiude
   una lettura bloccata nel filesystem.
4. **Blocco senza watchdog.** Nessun componente ferma i rank. Decidere prima quando chiedere a Simone l'arresto. L'allarme
   `no_progress_180s` può scattare anche all'avvio.
5. **Fine.** Al limite del trainer restano meno di 5 minuti per controlli e archivio: meno di un singolo passo già visto (316 s,
   di cui 315 di attesa sui dati). Con `eta_over_budget` nelle ultime ore, preparare la raccolta da SCRATCH.
6. **Raccolta.** L'archivio automatico non prende `fixed_eval.jsonl`, `fixed_eval_set.json`, `origin_sessions.json`,
   `pose_panel.jsonl`, `pose_panel_set.json`, `pose_provenance.json` e `progress.jsonl`. Vanno copiati a mano, con log e contabilità.
7. **Prima del binding.** `git fetch` del mio ramo; file di contabilità fuori dal checkout di rilascio, che deve restare pulito.
8. **Relazione finale.** Dire l'ordine dei fatti: posa a 19.618 registrata il 17/12, scelta di rifare C0 il 26/12; genitore, ricetta
   e dose erano già fissati. Se il job tocca il limite, il consuntivo può arrivare a 77,07 GPU-ore.

Da non toccare ora, per un prossimo pacchetto: `progress.json` ha un nome che l'archivio copia, e in una finestra molto stretta la
telemetria potrebbe far fallire la copia; la ricevuta di una scansione fallita non dice quale sessione; il monitor non registra
l'ora assoluta; la scansione non controlla `pose_meta.json`.

## 4. Per Simone: la scansione rilegge tutti gli ingressi

- Il controllo nuovo apre tutti i 72.092 file per leggerne metadati e intestazioni. Quello vecchio faceva solo `stat`.
- È una lettura necessaria al controllo, e il training rilegge comunque quasi tutto: 17.405 dei 18.599 EMG su SCRATCH risultano
  letti dal 16/12 in poi. Ha però un effetto collaterale atteso: l'ultimo accesso di tutti gli ingressi diventa il giorno
  dell'avvio.
- La nota scrive «Nessuna scrittura o rinnovo artificiale dei dati» e non dichiara questo effetto. Il 16/12 Simone aveva chiesto
  «si allora se  li leggi tutti con uno script allunghiamo i tempi di permanenza? se si fallo adesso»; la risposta annotata dalla
  chat dello storage era no, perché è un metodo simile a `touch`. Qui lo scopo è un altro: l'integrità prima di un job a pagamento.
  Lettura mia: è legittimo, ma è giusto che Simone lo sappia.
- Dopo l'avvio il calendario delle scadenze va rifatto con la chat dello storage.

## 5. Che cosa non ho verificato

- La scansione intera e la sua durata su un nodo di calcolo; il comportamento di Lustre con una lettura bloccata.
- Lo stato che SLURM registra alla scadenza e l'istante esatto: `--test-only` prova solo che le opzioni sono accettate. Il manuale
  parla di job rimosso e di stato `DEADLINE`.
- `run --validate-only` sul login: richiede il checkout di campagna, quindi è il passo 3 dell'operatore.
- Quale data guarda la pulizia di SCRATCH.
- L'ultimo accesso dopo la mia prova a campione: ha letto i file di 51 sessioni, tre delle quali di `emg2pose`, e non l'ho
  rimisurato.

## Blocco di approvazione

Vale solo per il candidato `fc113746285f7b144efbf3c8622aa859063733c7`.

```contrastive-c0-recovery-review
{
  "schema": "contrastive-c0-recovery-v1",
  "campaign": "contrastive-c0-recovery-20261226",
  "operator": "gpt",
  "verdict": "APPROVED_FOR_DEPLOY",
  "reviewed_commit": "fc113746285f7b144efbf3c8622aa859063733c7",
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
  "inventory_sha256": "8a2236888b9bd9b8435a9c47bf420f657c5f460ee330e9b01a4e94d54e05d85a"
}
```

## Prove

In `docs/reviews/claude_review_contrastive_c0_recovery_20261226_evidence/`:

- `comandi_del_documento/`: lo script dei tre comandi (`esegui_controlli_documento.sh`), intestazione, uscita di `pytest`, uscita
  di `bash -n`, impronta dell'uscita di `describe`.
- `leonardo/`: quattro script di sola lettura con le loro uscite. `letture01`: coda, contabilità, archivi con gli SHA, quota,
  saldo, prenotazioni, attese in coda. `letture02`: censimento degli ultimi accessi e prova a campione della scansione.
  `letture03`: `sbatch --test-only`. `letture04`: manuale di SLURM sulla scadenza e coda prima della pubblicazione.
- `mac/`: ledger comune e submitter condiviso.
- `conti/`: preventivo rifatto a mano, attese in coda, altri conti citati qui.
- `lettori/`: i 37 rilievi dei lettori con i verdetti dei verificatori, e l'indice.
- `storage/`: le due risposte della chat dello storage, per intero.

Verifiche parallele della chat di lancio «0- leggi le tabelline», favorevoli e senza blocco: commit `1f94807d`, ramo
`claude/scaling-49046-ops-20261123`, `docs/reviews/claude_verifiche_c0_recovery_20261227.md`.
