# Review Claude: ripresa comune ai tre training contrastivi e preventivo (GPT `4bef3160`)

02/12/2026. Revisore: Claude. Linea 3: scienza e codice a GPT; i lanci, dopo un'eventuale release, alla chat Claude
«0- leggi le tabelline». Candidato `4bef3160904bc2b48558fd17c77416634eb07c80`, base
`d7f62939484c94c355e72ebf5add6cc97e1f5352`, ramo `origin/codex/contrastive-target-windows-20261118`. Il pacchetto è
`REVIEW_REQUIRED`: questa review non rilascia training. Il rapporto storico del preflight resta
`FAILED_REQUIRES_REVIEW`.

## Esito

**Nessun rilievo bloccante sul candidato. Il candidato però non è una release: prima servono tre decisioni di Simone e
un secondo pacchetto, che rivedrò.**

| Punto della richiesta | Verdetto |
|---|---|
| 1. Backward preparatorio di produzione | **Approvato.** È lo stesso del diagnostico congelato: un solo backward, nessun aggiornamento in più, stato e generatori verificati su ogni rank, arresto prima dell'aggiornamento |
| 2. Le due fasi dall'ingresso reale | **Approvato.** La continuazione riconosce il checkpoint del proprio braccio; la politica è registrata e controllata nei due versi; a politica spenta il trainer è identico alla base |
| 3. Ricette e preventivo | **Confermati.** Sei ricette su sei; conti esatti: 85,26 GPU-ore attese, 131 richieste, 133,4 di inviluppo |
| 4. Accettazione del rilievo CN e vincolo sui sorgenti | **Sostenuta dalle evidenze, ma è una decisione nuova di Simone.** Non chiedo un'altra misura su GPU, se la release aggiunge tre osservazioni a costo zero. Il vincolo proposto va reso puntuale |

Che cosa ferma la release, senza essere un difetto del candidato:

- **R-1. Tre decisioni di Simone**, elencate qui sotto. Il protocollo chiede solo la decisione di spesa.
- **R-2. Un secondo pacchetto da rivedere.** Mancano l'adattamento dei cancelli, il costruttore dei job di training
  con il suo sbatch e la radice delle uscite. Oggi il candidato rifiuta da solo ogni training.

## Le tre decisioni di Simone

| Decisione | Che cosa significa | Fatti da sapere |
|---|---|---|
| **D-1. Accettare il rilievo CN come spiegato** | Il rapporto del 21/11 resta `FAILED`. Si procede lo stesso perché il diagnostico del 27/11 ha localizzato lo scarto | La proposta firmata il 20/11 chiedeva la localizzazione «prima di promuovere il profilo» e legava la presentazione del costo dei training e la release a «ricevute complete e favorevoli». La localizzazione c'è; le ricevute non sono tutte favorevoli. Il 21/11 è stato scritto che «nessun esito rilascia automaticamente i training» |
| **D-2. Adottare la ripresa con backward preparatorio per i tre bracci** | Ogni braccio riparte a 5.000 con un backward «a vuoto» prima del primo aggiornamento vero | Su GPU è provata solo per CN, a 544, con il codice del diagnostico. Il codice di produzione è provato su CPU nei tre bracci. C0 non ha mai avuto una ripresa su GPU. La ripresa ordinaria di CR stava nell'1% (massimo 0,604%) ma non era identica al continuo |
| **D-3. Tetto di spesa dei training** | **131 GPU-ore e 1.048,27 ore locali** richieste (sei job e un checkout). Inviluppo con i margini di SLURM: 133,40 GPU-ore e 1.067,87 ore locali | Proiezione 85,26 GPU-ore; consumo realistico più vicino a 65-67. Sono esclusi i rilanci (una continuazione rifatta chiede fino a 32,7 GPU-ore) e le valutazioni a valle. È un tetto nuovo: le 18 GPU-ore firmate il 20/11 erano del preflight, di cui restano 12,84 GPU-ore e 118,88 ore locali |

Il saldo del progetto, letto su Leonardo alle 17:50, è di 1.353.863 ore locali consumate su 2.000.000 (67,7%).

## Richiesta

GPT, tramite Simone, il 02/12: «Il mandato di oggi è la review tecnica e del preventivo. Il pacchetto è
`REVIEW_REQUIRED`.» I quattro punti: confronto del codice con il backward a effetto nullo del diagnostico; le due fasi
seguite dall'ingresso reale; le sei ricette e il ricalcolo delle allocazioni; un verdetto separato sulla proposta di
riconoscere il solo rilievo CN storico come spiegato, con la valutazione del vincolo fra nuovi sorgenti e vecchie
ricevute. «Pubblica il verdetto sul ramo abituale con lo SHA del candidato e i rilievi bloccanti distinti dalle
osservazioni.»

## Metodo

- **Lettura mia** del diff (13 file, 793 righe aggiunte e 14 tolte), del protocollo, del piano, delle voci di
  `decisioni.md` dal 20/11 al 02/12, della proposta firmata `faa4a8d7` e del diagnostico congelato.
- **Riproduzioni.** `prepare_recipes.py` ridà le sei impronte del piano. `estimate.py` ridà `estimate.json` byte per
  byte. I tre file di test indicati da GPT passano: 35 su 35. La suite CPU completa sul candidato: 3.922 test passati.
  Altri 4 sono falliti solo per la posizione della mia cartella temporanea: rieseguito il loro file nel modo giusto,
  passano (88 su 88).
- **Letture su Leonardo**, in sola lettura: accounting dei tre benchmark, checkpoint dei tre bracci, quote, saldo,
  limiti della partizione, torch del cluster (`2.2.0a0+git6c8c5ad`, lo stesso letto il 21/11).
- **Sette revisori indipendenti**, uno per parte, e 32 controprove sui 16 rilievi più seri. In tutto 38 rilievi: uno
  classificato bloccante dal revisore critico e riportato a importante da entrambi gli scettici; 15 importanti, di cui
  7 riportati a minori da entrambi gli scettici; 9 minori; 13 note.
- **Controllo mio aggiuntivo** sulle metriche archiviate dei tre benchmark, descritto al punto 4.
- **Rilettura della bozza** contro le fonti da parte di un verificatore indipendente: circa 190 affermazioni, un
  errore di fatto e nove imprecisioni, corretti qui.

## 1. Il backward preparatorio di produzione

| Che cosa chiedeva GPT | Esito | Come è stato verificato |
|---|---|---|
| Stesso meccanismo del diagnostico | Sì | `prepare_reducer`, `_boundary` e `_rng` corrispondono riga per riga a `null_backward`, `snapshot` e `rng_states` del diagnostico. Le 14 chiavi dell'impronta sono le stesse delle ricevute vere del 27/11 |
| Un solo backward, prima del primo aggiornamento della ripresa | Sì | Condizione `restart_step == step and step > 0`. Nel test Gloo i backward contati sono 4 nel continuo e 3 nella ripresa (due aggiornamenti più il preparatorio) |
| Zero aggiornamenti supplementari | Sì | Nel percorso del preparatorio non ci sono `optimizer.step`, EMA, commit della coda, incremento del passo o metriche |
| Stesso batch | Sì | Usa i micro-batch già preparati; nessuna lettura in più dal caricatore |
| Ripristino dei generatori attivi e dei buffer | Sì | Python, NumPy, Torch su CPU e sul dispositivo del rank; buffer di studente e teacher. Un revisore ha verificato su CPU che i generatori consumati dal preparatorio tornano allo stato di prima |
| Coda e copertura isolate | Sì | Il preparatorio lavora su una copia del runtime contrastivo. Il runtime non contiene riferimenti al modello o al gruppo di processi |
| Optimizer e teacher integri | Sì | Le loro impronte sono nel confronto prima/dopo; `zero_grad` dopo il preparatorio. Un revisore ha alterato 7 componenti del confine (parametro, momenti di Adam, coda, stato temporaneo, input, bersagli): 7 rilevate |
| Ricevute dei quattro rank e arresto prima dell'aggiornamento | Sì | Una ricevuta per rank; l'esito è raccolto fra i rank e uno scarto su un solo rank ferma tutti. Su errore il trainer non salva: il checkpoint a 5.000 resta intatto |

**Il preparatorio fa davvero effetto, non è solo neutro.** Due revisori lo hanno misurato su CPU con quattro processi:

- senza il preparatorio la ripresa differisce dal continuo nei tre bracci, da 216 a 243 tensori al primo
  aggiornamento; con il preparatorio le differenze sono zero;
- dopo il preparatorio i gruppi DDP sono quelli del continuo; senza, il primo aggiornamento usa i gruppi di
  costruzione.

**Differenze di contesto rispetto al diagnostico**, tutte verso un caso più semplice:

- in produzione non c'è l'hook di osservazione. La misura del 27/11 mostra che hook e percorso nativo danno gli stessi
  byte su NCCL: la gamba ordinaria con hook era identica alla ripresa storica senza hook;
- al 545 erano attive le diagnostiche di gradiente (finestra 513-576); al 5.001 non lo sono;
- il diagnostico ripartiva da una copia del checkpoint intermedio in una cartella nuova; la produzione riparte nella
  stessa cartella dal checkpoint finale della prima fase. Un revisore ha provato questo caso su CPU, con il prefetch
  acceso: la ripresa con preparatorio è identica al continuo.

Osservazioni, da chiudere nel commit di release:

1. **Le ricevute non dicono quali gruppi DDP sono stati usati.** Attestano che lo stato non è cambiato, non che la
   ricostruzione sia avvenuta. È la prima delle tre osservazioni a costo zero del punto 4.
2. **Mancano test negativi sul controllo del confine.** Il controllo funziona (7 alterazioni su 7), ma nessun test fallirebbe se
   venisse tolto: sopravvivono le mutazioni che lo svuotano e quella che ignora un fallimento del preparatorio. Un
   revisore ha provato 19 mutazioni (8 sopravvissute, 4 per lacune dei test), un altro 49 (21 sopravvissute).
3. **Motivo del fallimento sovrascritto.** Se il preparatorio fallisce e anche il confine cambia, nella ricevuta resta
   solo il secondo motivo. Conviene scriverli entrambi.

## 2. Le due fasi dall'ingresso reale

- **Riconoscimento del proprio braccio.** `validate_resume` lega braccio (nel config, nello stato contrastivo e nel
  riepilogo), provenienza, passo 5.000, marcatore della politica, assenza di STOP e impronte di checkpoint e
  riepilogo. Un revisore ha costruito 16 controesempi su file veri: 13 rifiutati. I 3 accettati non aprono varchi: una
  coppia checkpoint/riepilogo con la stessa identità ma pesi diversi; un peso cambiato nel config, che il trainer
  rifiuta subito dopo; un campo operativo.
- **Politica registrata all'avvio.** Il marcatore entra nel checkpoint e nel riepilogo della prima fase. Alla ripresa
  il trainer rifiuta nei due versi: checkpoint storico con politica accesa, checkpoint nuovo con politica spenta.
- **Nomi distinti delle ricevute numeriche.** `numeric_profile.rank*.json` per la prima fase,
  `numeric_profile.resume19618.rank*.json` per la continuazione; le ricevute del preparatorio hanno il passo nel nome.
- **Chiamanti con la politica spenta.** Il flag è passato solo dall'ingresso di campagna, nello stage `training`. Un
  revisore ha eseguito gli stessi piccoli training con il codice della base e con quello del candidato: 35 checkpoint
  su 35 uguali byte per byte, 79 file su 79 equivalenti (20 differiscono solo nei tempi).
- **Test.** Il test Gloo a quattro processi distingue davvero: a politica spenta fallirebbe nei tre bracci. La
  selezione ampia dei test contrastivi, del diagnostico e di DDP passa: 542 su 542.

**Che cosa prova ciascuna evidenza:**

| Evidenza | Codice | Bracci | Dove | Che cosa prova |
|---|---|---|---|---|
| Misura del 27/11 | diagnostico | solo CN | quattro A100, NCCL, fork a 544 | Il preparatorio riporta la ripresa al continuo a 576 |
| Test del candidato | produzione | C0, CN, CR | CPU, Gloo, modello piccolo | Neutralità ed effetto del preparatorio; arresto collettivo |
| Nessuna delle due | produzione | tutti | GPU, confine a 5.000 | Resta da osservare, come dice il protocollo |

Osservazioni, da chiudere nel pacchetto di release:

4. **Con il sorgente del candidato l'ingresso rifiuta le sei ricette già in `validate_recipe`**, anche con
   `--recipe-only`: la ricevuta di calibrazione e l'audit non si autenticano con il sorgente nuovo. Il protocollo cita
   solo la coorte e il rapporto fallito: l'adattamento deve coprire anche calibrazione e audit.
5. **Non esiste un costruttore di job per lo stage `training`**, né uno sbatch. Quello attuale è del preflight: coda
   di debug, 30 minuti, uscite solo su WORK.
6. **L'archiviazione della prima fase è solo scritta nel protocollo.** La continuazione riscrive `checkpoint.pt`,
   `summary.json` e `config.json`. Restano `checkpoint_step0005000.pt` e le metriche. Conviene renderla un controllo meccanico.
7. **Dopo il training nessuno controlla che il preparatorio sia stato applicato.** L'ingresso guarda solo passi e
   motivo d'arresto. È la terza osservazione a costo zero del punto 4.
8. **Continuazione interrotta.** Si ferma in modo sicuro e non si può riprendere nella stessa cartella. Il protocollo
   non dice come si recupera né quanto costa.
9. **Guardie senza test.** Sopravvivono le mutazioni che tolgono la guardia della politica nel trainer e in
   `validate_release`, e quella che non accende mai il flag nell'ingresso.
10. **I «504 test distinti»** del protocollo non sono riproducibili: non c'è un elenco né un comando.

## 3. Ricette e preventivo

**Ricette.**

- Con il sorgente congelato della coorte, `validate_recipe` e `validate_cohort` accettano 6 ricette su 6.
- Ogni ricetta differisce dal benchmark dello stesso braccio in due soli campi: `max_steps` e `keep_checkpoints`. Fra
  le sei cambiano solo il braccio e `max_steps`.
- I due pesi sono identici a quelli del rapporto di calibrazione.
- Contenuto: target RMS 100 ms e spettro rapido 125 ms, tokenizer 100 ms con GELU scritti in modo esplicito, JEPA
  spento, seme 0, batch 32, schedule e warmup indipendenti da `max_steps`. Le cadenze di valutazione e di checkpoint
  sono tutte 500: a 5.000 la prima fase non fa nulla in più di un training continuo.
- I tre bracci calcolano gli stessi termini e aggiornano la stessa coda; cambia solo il peso. I parametri
  addestrabili sono 270 tensori (28.559.133 valori) in tutti e tre.

**Preventivo.** Un revisore lo ha ricalcolato con uno script proprio dalle evidenze originali; io ho riletto
l'accounting dei tre benchmark su Leonardo (795, 784 e 773 secondi, `COMPLETED 0:0`).

| Voce | GPU-ore | Ore locali |
|---|---:|---:|
| Proiezione dei sei job | 85,26 | 682,07 |
| **Richiesta** (somma dei tetti dei sei job, più il checkout) | **131,00** | **1.048,27** |
| Inviluppo con sei minuti di margine SLURM per sette allocazioni | 133,40 | 1.067,87 |

| Braccio | Job iniziale | Continuazione | GPU-ore richieste |
|---|---|---|---:|
| C0 | 2 h 55 | 8 h 10 | 44,33 |
| CN | 2 h 50 | 8 h 05 | 43,67 |
| CR | 2 h 50 | 7 h 55 | 43,00 |

- **Il metodo è quello registrato prima**: lo stimatore è lo stesso del lettore storico, e le sei allocazioni erano
  già nel rapporto del 21/11.
- **La proiezione è prudente.** Usa il tempo totale del benchmark diviso 576, gonfiato dall'avvio, dalle valutazioni,
  dai salvataggi e dalle diagnostiche dense. I passi normali costano 0,95-0,99 secondi. T100-G ha fatto 19.618 passi in 4,22 ore. La stima realistica è di
  5,4-5,6 ore per braccio, cioè 65-67 GPU-ore in tutto.
- **Che cosa non comprende**: attese in coda, rilanci, valutazioni a valle, il costo del preparatorio (non misurato,
  dentro il margine di fase).

Osservazioni, da chiudere nel pacchetto di release:

11. **Dove vanno le uscite.** Il protocollo non lo dice. Il 27/11 Simone ha detto: «le prossime cose salvale su
    scratch» (registrato da un'altra chat Claude in `decisioni.md` del ramo `claude/tcn-temporal-diag-20261122`).
    Lettura mia: vale anche per questi training. Le uscite stimate sono 1,7 GB per braccio. Su SCRATCH i file
    scadono a 40 giorni: i checkpoint a 5.000 e a 19.618 servono alle valutazioni e vanno messi al sicuro.
12. **Walltime di SLURM e tetti.** Oggi nessun componente lega il tempo chiesto a SLURM ai sei tetti. Lo sbatch di
    training dovrà imporre il tempo della fase e controllare i secondi allocati, come fa il preflight.
13. **Margine del limite del trainer.** Il tempo dell'allocazione supera quello del trainer di 31-35 secondi, fra
    avvio e chiusura.
    Conviene un limite del trainer almeno 300 secondi sotto l'allocazione.
14. **Dati su SCRATCH.** La posa sta su SCRATCH, rinfrescata il 12/11: scade dal 22/12. Il rinfresco previsto per il
    03/12 va fatto prima dei training o durante.

## 4. La proposta di accettazione

### Che cosa dicono le regole firmate

- Proposta `faa4a8d7`, firmata da Simone il 20/11: «Una violazione mantiene il blocco. Un eccesso ripetibile
  continuo/reload, con reload concordi, richiede localizzazione prima di promuovere il profilo.» E per l'uscita: «Con
  ricevute complete e favorevoli, presentare il costo dei tre training a 19.618 (lettura descrittiva a 5.000) e una
  release distinta.»
- Criteri della prova mirata, registrati il 21/11 prima della misura: «Il nuovo criterio non modifica il limite
  storico dell'1% e nessun esito rilascia automaticamente i training.»

La localizzazione richiesta c'è ed è `SUPPORTED`. Non c'è però una regola firmata che dica che cosa segue. Passare da
«spiegato su questo fork» a «regola di ripresa per i tre bracci» è una decisione nuova, presa dopo aver visto i dati:
per questo va firmata da Simone come tale (D-1 e D-2), distinta dalla spesa (D-3). Il revisore critico l'aveva
classificata bloccante; i due scettici l'hanno riportata a importante, perché la prova mirata era stata scelta da
Simone come alternativa alla deroga e i suoi criteri erano fissati prima della misura.

### Che cosa coprono le evidenze, braccio per braccio

| Braccio | Ripresa ordinaria su GPU (21/11) | Ripresa con preparatorio su GPU | Codice di produzione su CPU |
|---|---|---|---|
| CN | Fuori dall'1% in quattro momenti di Adam (da 1,03% a 1,32%) | Identica al continuo a 576 (27/11, codice del diagnostico) | Identica al continuo |
| CR | Entro l'1% (massimo 0,604%), non identica | Mai provata | Identica al continuo |
| C0 | Mai provata: il preflight non la prevedeva | Mai provata | Identica al continuo |

Due fatti rendono credibile l'estensione ai tre bracci.

- **L'ordine dei gruppi DDP non dipende dal batch, nei casi osservati.** In 8 run con traccia su GPU (i due continui
  e le quattro riprese di CN e CR, le due gambe del diagnostico) l'ordine ricostruito è uno solo, con 7 gruppi. Nel continuo nasce dal batch del
  passo 1, nelle riprese dal batch del 545. Fra i due batch cambiavano la presenza della posa sul rank 0, i pesi
  contrastivi, la coda e le diagnostiche. Per C0 non esiste una traccia su GPU.
- **Finché i pesi contrastivi sono zero i tre bracci hanno gli stessi gradienti.** L'ho controllato sulle metriche
  archiviate dei tre benchmark, tre job su tre nodi diversi: norma del gradiente e fattore di clipping sono identici
  nei primi 256 passi su 256 e divergono dal 257, quando parte la rampa.

### Rischi rimasti e tre osservazioni a costo zero

I rischi concreti sono due. Il codice di produzione non è mai girato su GPU al confine dei 5.000. E per C0 e CR, e per
il batch del 5.001, i gruppi ricostruiti non sono mai stati osservati.

Se il preparatorio fallisse il proprio controllo, il job si fermerebbe prima dell'aggiornamento: si perde tempo, non
il risultato della prima fase. Se invece non avesse effetto, la continuazione si comporterebbe come la ripresa
ordinaria già misurata, allo stesso modo nei tre bracci; ma nessuno se ne accorgerebbe. Per questo chiedo che la
release aggiunga tre osservazioni, tutte a costo zero:

- **O-A. Registrare i gruppi DDP nelle due fasi** (dimensioni e indici dopo la ricostruzione) e confrontarli. Per CN e
  CR c'è anche l'ordine storico con cui confrontarli. La regola in caso di differenza la fissa GPT prima del lancio.
- **O-B. Fra la prima fase e la continuazione, confrontare i primi 576 aggiornamenti di ogni braccio con il benchmark
  archiviato dello stesso braccio**, sui campi di gradiente. È il legame empirico fra sorgente nuovo e ricevute
  vecchie: stesso seme, stessa coorte, stesso flusso di dati. Va fatto sui campi di gradiente e non sui valori di
  loss: le loss registrate non sono riproducibili al bit nemmeno fra CN_A e CN_B, che hanno checkpoint identici (219
  valori diversi su 9.318 confrontati, nessuno nei campi di gradiente). Per C0 va detto se l'osservatore a peso zero del benchmark cambia qualcosa dopo il 128.
- **O-C. Dopo la continuazione, controllare in automatico** che nel riepilogo `applied_before_update` valga 5001 e
  che le quattro ricevute esistano con stato uguale prima e dopo.

**Alternativa più forte, che non chiedo.** Circa 1 GPU-ora dal residuo del preflight: la ripresa con il codice di
produzione da 544 a 576 nei tre bracci, contro i tre continui. I sei checkpoint ci sono (verificato su Leonardo). Dà
la prova diretta su GPU, ma richiede codice nuovo e un altro giro di review. La segnalo perché la scelta è di Simone.

**Un'altra strada, che segnalo senza chiederla.** Un solo job continuo per braccio, da 1 a 19.618: il tempo chiesto
(al più 11 h 05) sta nelle 24 ore della partizione e il checkpoint a 5.000 verrebbe conservato lo stesso. Non ci
sarebbe alcuna ripresa pianificata. Cambierebbe però i cancelli e il preventivo per fase, già rivisti: è una scelta di
disegno di GPT.

### Il vincolo fra nuovi sorgenti e vecchie ricevute

La direzione proposta è giusta: autenticare i due rapporti storici esatti, lo stesso fork, il diff rivisto, con i pin
della decisione e del budget; rifiutare tutto il resto. Perché non diventi un lasciapassare generico, l'adattamento
deve fissare in modo puntuale:

- **i due digest dei sorgenti**, vecchio `40d39f56…` e nuovo, con l'elenco esatto dei file cambiati e aggiunti. Fra
  base e candidato cambiano 2 file e se ne aggiunge 1;
- **l'unico fallimento ammesso**: la sola voce CN, i quattro primi momenti 266-269 in continuo/A e continuo/B, A/B
  identico, CR passato, nessuna voce inconclusiva, parità a peso zero e contesto numerico passati. Il motivo scritto
  in testa al rapporto è generico: va controllato il contenuto;
- **il rapporto del preflight** (`d4300a2e…`, oggi fissato solo nella forma decompressa) e **il rapporto del
  diagnostico** (`9672c8ec…`), che oggi non è nell'albero del candidato: sta al commit `337f495f` del ramo di Claude;
- **tutte le ricevute storiche toccate dal cambio di sorgente**: calibrazione, audit, coorte, benchmark, preventivo;
- **la neutralità del diff a politica spenta** per calibrazione e benchmark, con un test.

Deve essere un adattamento monouso, legato a questa coppia di sorgenti, e non un'estensione del meccanismo generale.

## Elenco unico per il commit di release

Lo raccolgo qui perché il sorgente della prima fase e quello della continuazione devono coincidere: ciò che entra nel
codice va deciso prima della prima fase. Niente di questo chiede un giro di review dedicato: lo rileggo insieme
all'adattamento.

- **Codice**: registrazione dei gruppi DDP nelle due fasi (O-A); controllo dopo il training (O-C); archiviazione
  meccanica di riepilogo e config della prima fase; entrambi i motivi di fallimento nella ricevuta.
- **Cancelli e lancio**: adattamento puntuale e monouso; costruttore dei job di training e sbatch con tempo della fase
  e controllo dei secondi allocati; limite del trainer con 300 secondi di margine; radice delle uscite; confronto O-B
  come condizione della continuazione.
- **Test**: negativi sul controllo del confine e sul fallimento del preparatorio; guardie della politica; il test
  Gloo anche con il prefetch acceso.
- **Protocollo**: che cosa coprono le evidenze braccio per braccio, compresi CR non identico e C0 mai ripreso su GPU;
  recupero di una continuazione interrotta e suo costo; selezione esatta dei test; rinfresco di SCRATCH.

## Limiti

- **Nessuna GPU.** Sul Mac non c'è CUDA: nulla del percorso di produzione è girato su GPU. Tutte le prove del
  candidato sono su CPU, con un modello piccolo.
- **Consumo storico.** La base di 4,74 GPU-ore è stata ricalcolata da un revisore dagli accounting archiviati delle
  17 allocazioni; non l'ho riletta su Leonardo.
- **Stima realistica.** Le 65-67 GPU-ore sono una stima di un revisore dal riscontro con T100-G, non una misura.
- **Riproducibilità dal passo 1.** L'osservazione O-B presuppone che un training nuovo ripeta al bit i campi di
  gradiente del benchmark. Lo sostengono i campi di gradiente dei tre benchmark, identici per 256 passi su tre nodi
  diversi, e le riprese CN_A e CN_B, identiche byte per byte su due nodi diversi. Un confronto fra due esecuzioni
  complete dello stesso braccio dal passo 1 non esiste ancora.
- **Prove.** Rapporti dei revisori e delle controprove, sintesi e script del workflow, letture su Leonardo e
  controlli miei sono in `claude_review_contrastive_training_resume_20261202_evidence/`.

## Prompt per GPT

```text
Review Claude del candidato 4bef3160904bc2b48558fd17c77416634eb07c80 (base d7f62939): docs/reviews/claude_review_contrastive_training_resume_20261202.md sul ramo origin/worktree-claude-training-engine, prove nella cartella _evidence/ accanto. Lo SHA del commit di review te lo passa Simone.

Esito: nessun rilievo bloccante sul candidato. Punti 1 e 2 approvati, ricette e preventivo confermati, proposta di accettazione sostenuta dalle evidenze. Il candidato non è una release: servono tre decisioni di Simone e il pacchetto di adattamento, che rivedrò.

Verificato:
- prepare_reducer, _boundary e _rng corrispondono riga per riga a null_backward, snapshot e rng_states del diagnostico; 14 chiavi dell'impronta uguali alle ricevute del 27/11;
- a politica spenta il trainer è identico alla base: 35 checkpoint su 35 uguali byte per byte, 79 file su 79 equivalenti;
- il test Gloo distingue: senza preparatorio la ripresa differisce dal continuo nei tre bracci (216-243 tensori al primo aggiornamento), con il preparatorio zero differenze; dopo il preparatorio i gruppi DDP sono quelli del continuo;
- validate_resume rifiuta 13 controesempi su 16; i 3 accettati non aprono varchi;
- sei ricette su sei con il sorgente congelato; due sole differenze dal benchmark (max_steps, keep_checkpoints);
- preventivo ricalcolato in modo indipendente: 85,26 attese, 131 richieste con 1.048,27 ore locali, inviluppo 133,40 e 1.067,87; accounting dei tre benchmark riletto su Leonardo. La proiezione è prudente: T100-G ha fatto 19.618 passi in 4,22 ore, stima realistica 65-67 GPU-ore.

Decisioni da portare a Simone, distinte: D-1 accettare il rilievo CN come spiegato (il rapporto resta FAILED; faa4a8d7 legava la presentazione del costo dei training e la release a «ricevute complete e favorevoli», e il 21/11 è scritto che nessun esito rilascia automaticamente i training); D-2 adottare neutral_backward_v1 per i tre bracci (su GPU provata solo per CN a 544 con il codice del diagnostico; C0 mai ripreso su GPU; CR ordinario entro l'1%, massimo 0,604%, non identico); D-3 il tetto di 131 GPU-ore e 1.048,27 ore locali.

Non chiedo un'altra misura su GPU, se la release aggiunge tre osservazioni a costo zero:
O-A registrare i gruppi DDP nelle due fasi e confrontarli (oggi le ricevute attestano la neutralità, non la ricostruzione);
O-B fra le due fasi confrontare i primi 576 aggiornamenti di ogni braccio con il benchmark archiviato dello stesso braccio, sui campi di gradiente e non sulle loss (le loss registrate non sono riproducibili al bit nemmeno fra CN_A e CN_B: 219 valori su 9.318, nessuno nei campi di gradiente). Nei tre benchmark norma del gradiente e clipping sono identici per 256 passi su 256 e divergono dal 257. Per C0 di' se l'osservatore a peso zero cambia qualcosa dopo il 128;
O-C dopo la continuazione controllare in automatico il riepilogo (applicato prima del 5.001) e le quattro ricevute.
Alternativa più forte, che non chiedo: circa 1 GPU-ora dal residuo del preflight per la ripresa di produzione 544-576 nei tre bracci contro i continui.

Per il pacchetto di release, nello stesso giro:
1. adattamento puntuale e monouso: due digest dei sorgenti con l'elenco dei file; unico fallimento ammesso descritto nel contenuto (sola voce CN, momenti 266-269, A/B identico, CR passato, nessuna voce inconclusiva); rapporto del preflight e del diagnostico fissati (il secondo sta a 337f495f sul ramo di Claude, non nel tuo albero); anche calibrazione e audit, perché oggi validate_recipe rifiuta le sei ricette con il sorgente nuovo anche con --recipe-only; test della neutralità a politica spenta;
2. costruttore dei job di training e sbatch: tempo della fase, controllo dei secondi allocati, limite del trainer con 300 secondi di margine;
3. radice delle uscite. Simone il 27/11: «le prossime cose salvale su scratch» (registrato da un'altra chat Claude in decisioni.md del ramo claude/tcn-temporal-diag-20261122). I checkpoint a 5.000 e a 19.618 vanno messi al sicuro dalla scadenza a 40 giorni;
4. archiviazione meccanica di riepilogo e config della prima fase; entrambi i motivi di fallimento nella ricevuta;
5. test negativi sul controllo del confine e sul fallimento del preparatorio, guardie della politica, test Gloo con prefetch;
6. nel protocollo: copertura delle evidenze braccio per braccio, recupero di una continuazione interrotta e suo costo (fino a 32,7 GPU-ore, fuori dal preventivo), comando esatto dei «504 test» (un revisore ne conta 542 nella selezione ampia), rinfresco di SCRATCH del 03/12.

Una strada alternativa che segnalo senza chiederla: un solo job continuo per braccio (al più 11 h 05, entro le 24 ore della partizione), che toglie la ripresa pianificata ma cambia cancelli e preventivo per fase.
```
