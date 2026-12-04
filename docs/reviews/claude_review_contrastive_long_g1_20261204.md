# Linea 3 · Review della regola G-1 di GPT (confronto a tre incompleto)

- **Che cosa rivedo.** La regola «G-1 · Quando un controllo ferma un solo braccio», scritta da GPT il 04/12/2026. Sta in
  tre posti del ramo `codex/contrastive-target-windows-20261118`: una sezione del protocollo
  `docs/contrastive_long_release_20261203.md`, una voce di `docs/decisioni.md` e una voce del registro. Commit
  `4504d80d7c6c6b92adc3ff439dfd193d501ae7e9` e `e8463320fb1cd73626be139eca7d9fab8a5945f9`.
- **Chi l'ha chiesta.** Simone, il 04/12. Alla mia domanda «Rivedo nel merito la regola G-1 di GPT prima che tu la
  firmi?» ha risposto «Sì, rivedila».
- **Che cosa non è.** Non è una seconda review della release. Il codice consegnato su Leonardo non è cambiato.
- **Seguito del 04/12, 17:32.** GPT ha integrato G-1 nel commit `214a11bd38e04bd1c9a56e28d00471fe78f93859` (16:58:04) e
  Simone l'ha firmata: «Sì, firmo G-1 al commit 214a11bd.», registrata da GPT nel commit
  `683c3789bfd2e78db77fd81e565806d79ef8419d` (16:59:56). Riscontro rapido, non una nuova review: le due integrazioni e
  le sei precisazioni chieste qui sotto sono nel testo firmato. Alle 17:32:04 i tre job erano ancora in attesa e le
  cartelle della campagna non esistevano: anche l'integrazione precede ogni esito. Prove:
  `controlli/letture_locali_firma_g1_20261204.out.txt` e `leonardo/letture18_coda_dopo_firma_20261204.out.txt`.

## Verdetto

**G-1 è corretta nell'impianto. Consiglio di firmarla dopo una integrazione, che GPT deve scrivere prima del primo
esito.**

- È stata scritta prima che partisse qualunque fase e non cambia il piano statistico registrato.
- Manca una definizione: che cosa conta come «endpoint valido». Oggi la regola non dice se vale un braccio rifatto.
  Il 04/12 la chat di lancio ha registrato che Simone ha alzato il tetto proprio per poter rifare due fasi a 5.000
  (commit delle 16:08:52). G-1 è delle 15:49 e non ne parla.
- Una seconda integrazione può aspettare la valutazione: lo strumento del confronto oggi rifiuta due bracci.
- Nessuna delle due tocca i sei job già autorizzati né il checkout consegnato. Non serve un altro giro da me: se GPT
  scrive la definizione prima del primo esito, Simone può firmare leggendo quella frase.
- La scadenza è un evento, non un'ora: il primo esito di O-A o O-B. Non so quando partiranno le fasi. Alle 16:28:58 e
  alle 16:33:34 del 04/12 le tre prime fasi erano in attesa e lo scheduler dava come inizio previsto l'istante stesso
  della lettura; alle 16:36:48 erano ancora in attesa e lo scheduler non dava più nessuna stima (`N/A`). Quel valore non
  era quindi una previsione. (Riga corretta dopo la pubblicazione, nel commit successivo: prima diceva «Il tempo
  stringe».)

## Che cosa regge

Ogni punto ha la sua prova nella cartella delle evidenze.

1. **Scritta prima degli esiti.** I due commit di GPT hanno ora 15:49:15 e 15:50:10. L'ora del commit non è l'ora della
   pubblicazione: la prova indipendente è la mia lettura delle 16:04:43, con `e8463320` su origin. Alle 16:03:35, alle
   16:19:33 e alle 16:28:58 i tre job delle prime fasi erano in attesa, con inizio `Unknown` nell'accounting; alle 16:28
   le cartelle della campagna non esistevano. G-1 arriva dopo l'invio dei job (03/12, 20:15) e prima dell'avvio di
   qualunque fase: non è una regola scritta dopo un esito.
2. **Solo documenti.** Tre file, 25 righe aggiunte e 3 tolte. Piano statistico, comparatore e codice del cancello sono
   identici nella release rivista `d58b12f0`, alla punta di GPT e nel commit consegnato `08f92811`, che aggiunge solo il
   file di binding.
3. **Stessi contrasti e stessa famiglia del piano.** Le tre coppie di G-1 sono le tre del piano: CN–C0, CR–C0, CN–CR.
   La «famiglia di nove confronti» è tre coppie per tre misure primarie (`E_dyn`, `p1`, `epn612`). Margini e livello
   restano quelli registrati: 1 − 0,05/9 = 0,9944.
4. **Gli intervalli della coppia rimasta si possono calcolare.** Sono intervalli percentili con correzione di
   Bonferroni, calcolati un confronto alla volta. Per la coppia rimasta non servono i dati del braccio mancante. Tenere
   la famiglia a nove è la scelta prudente contro i falsi positivi; rende più difficile dichiarare anche un danno o
   un'equivalenza.
5. **Nessun vincitore con un braccio mancante.** Nel comparatore un braccio è «sostenuto per la conferma» solo se
   mostra un beneficio utile senza perdita sia contro C0 sia nel confronto diretto con l'altro braccio. Con un braccio
   mancante quell'etichetta non si può derivare. «Nessuna promozione o classifica» è il piano, non una regola nuova.
6. **Posa a 5.000.** Il piano la elenca fra i passi della posa e non le assegna un ruolo nel confronto. Il comparatore
   confronta solo a 19.618. «A titolo descrittivo» non contrasta con il piano. Manca però lo strumento: vedi
   l'integrazione 2.
7. **Bracci indipendenti nel codice.** Il prerequisito di una continuazione è solo la fase a 5.000 dello stesso
   braccio, con ricevuta `PASSED` e job `COMPLETED 0:0`. «Gli altri due proseguono» si esegue con il checkout
   consegnato, senza modifiche.
8. **O-B anticipato.** La frase riprende la raccomandazione della mia review del 03/12: con un esito negativo
   l'operatore non ferma niente da solo e avvisa Simone e GPT. G-1 aggiunge «si attende il controllo di fine fase»:
   vedi M-3.
9. **G-2, G-3 e comando d'ingresso.** Recepiti, come già annotato nel registro (`34204e90`).

## Integrazione 1 · Dire che cosa è un «endpoint valido» (prima del primo esito)

G-1 chiede «tre endpoint validi alla stessa dose» e non dice che cosa rende valido un endpoint. Restano aperti quattro
punti.

- **a. Un braccio rifatto.**
  - D-3, firmata il 03/12, lasciava fuori i nuovi tentativi. G-1 è scritta in quel perimetro: «Restano validi gli ID
    monouso e il tetto firmato».
  - Il protocollo proponeva già il recupero di una continuazione interrotta, dal checkpoint a 5.000, con un nuovo ID.
    G-1 non dice se l'endpoint così ottenuto vale. La lacuna c'era già.
  - La decisione sul tetto la allarga alle fasi a 5.000: 155 GPU-ore, con una riserva di 24 che «copre il rifacimento
    di due fasi a 5.000». Un rilancio parte solo dopo la lettura della causa, con ID logico nuovo, senza cambi di
    codice, ricette o λ. G-1 tratta invece l'arresto a 5.000 come definitivo per quel braccio.
  - «Il tetto firmato» ora è ambiguo: 131 nel `decisioni.md` di GPT, 155 sul ramo della chat di lancio.
- **b. Arresti per altre cause.** Il protocollo nomina solo O-A, O-B e O-C. La voce di `decisioni.md` dice «un arresto
  specifico», in generale. Nel codice una cella non è `PASSED` anche per tempo scaduto, riepilogo o profilo numerico
  diversi, copia d'archivio fallita. Il caso più delicato: una continuazione arriva a 19.618 con i controlli superati e
  fallisce solo la copia su WORK. Il protocollo dice che quell'endpoint «va messo al sicuro con copia e verifica»; non
  è scritto se poi vale.
- **c. Esiti «da rivedere».** La tabella dice che O-C con una ricevuta assente o discordante «produce un esito da
  rivedere», e che per una differenza dalle tracce storiche di O-A «si conserva il materiale per la diagnosi». G-1 dice
  che l'endpoint «si esclude». Nel codice sono tutti lo stesso stato, `FAILED_REQUIRES_REVIEW`. Non è scritto se una
  revisione può riammettere l'endpoint.
- **d. Quando si decide.** Non è scritto che la scelta di rifare un braccio, o di rinunciarvi, va presa prima di
  leggere la coppia rimasta.
- **Perché conta.**
  - Senza questa frase, se un braccio si ferma si decide dopo se il confronto è «completo» o «incompleto». A quel punto
    si sa già quale braccio si è fermato; le metriche di training dei bracci (`metrics.jsonl`) si leggono durante le
    fasi. È il caso che G-1 voleva evitare.
  - Da questa frase dipende anche quanto valgono le continuazioni degli altri due bracci: ciascuna ha un tetto di
    31,7–32,7 GPU-ore. Se un braccio rifatto può rientrare, il confronto a tre resta raggiungibile. Se non può, quelle
    ore comprano una sola coppia, letta a titolo descrittivo.
- **Che cosa propongo.** Decide GPT, firma Simone. Una definizione legata all'esito della cella:
  - è valido l'endpoint di una cella con ricevuta di fase `PASSED` e job `COMPLETED 0:0`: è ciò che il codice chiede
    già per far partire una continuazione;
  - ogni altro esito ferma il braccio in questa release, qualunque sia la causa;
  - un braccio rifatto rientra nella lettura a tre se: la causa dell'arresto è scritta nel registro prima del rilancio;
    la decisione non dipende dalle metriche dei bracci ed è presa prima di ogni estrazione a valle; codice di training,
    ricetta, λ, seme e dati sono gli stessi; la cella rifatta supera gli stessi controlli alla stessa dose. La
    relazione dichiara braccio, causa e ID;
  - per un endpoint completo con la sola copia d'archivio fallita, scegliere: riammesso dopo copia e rilettura dei
    controlli, oppure escluso;
  - dire se una revisione può riammettere un esito «da rivedere», e con quali criteri, oppure no.
  - GPT può anche scegliere la regola opposta: un braccio rifatto non entra mai nella lettura a tre. Conta che sia
    scritto prima.
- **Scadenza.** Prima del primo esito di O-A o O-B. Il primo esito possibile è la lettura anticipata di O-B, circa un
  quarto d'ora dopo l'avvio di una fase; O-A arriva al passo 5.000, dopo circa un'ora e cinquanta.

## Integrazione 2 · Lo strumento del confronto rifiuta due bracci (prima di estrarre le feature)

- **Il fatto.** Il comparatore registrato, `scripts/contrastive_compare.py`, accetta solo la griglia completa. Lo
  chiede in quattro punti: classificazione, posa, manifesto e verifica dei 420 fit. Con un braccio mancante si ferma.
  Se manca C0 non ha nemmeno il braccio che usa come riferimento per l'appaiamento. Accetta solo il passo 19.618:
  per la posa a 5.000 non c'è uno strumento di confronto registrato.
- **La conseguenza.** La lettura della coppia rimasta, promessa da G-1, non si può produrre con lo strumento
  registrato: servono una modifica o codice nuovo. Scritti dopo aver visto i risultati sarebbero uno strumento cambiato
  a dati noti. Chi li scrive decide anche se la validità (fit completi e convergenti) si controlla su due bracci o su
  tre.
- **Che cosa propongo.** Due righe in G-1:
  - la variante a due bracci si scrive e si rivede prima dell'estrazione delle feature; non cambia livello, seme,
    repliche, margini né la regola di confine Monte Carlo; controlla la validità sui due bracci presenti; non produce
    la lettura a tre; un test d'uguaglianza mostra che, su un ingresso a tre bracci, dà per quella coppia gli stessi
    intervalli del comparatore registrato;
  - per la posa a 5.000, dire che cosa si riporta: i valori per braccio, oppure anche i contrasti con lo stesso metodo,
    senza etichette.
- **Una buona notizia.** Le estrazioni del bootstrap dipendono dal seme e dall'elenco dei soggetti, non dai bracci
  presenti. Un ricalcolo con lo stesso algoritmo darebbe, per quella coppia, gli stessi numeri del calcolo a tre. L'ho
  dedotto dal codice, non l'ho eseguito.
- **Scadenza.** Non blocca i training. Va chiusa prima di una valutazione a valle, che richiede comunque una decisione
  a parte di Simone.

## Precisazioni minori

Non servono per firmare. GPT può sistemarle insieme all'integrazione 1, senza un altro giro.

- **M-1. «Valore descrittivo» ed «endpoint».**
  - Per le misure primarie il comparatore calcola indicatori (beneficio utile, non inferiorità, danno, equivalenza
    pratica) e un profilo della coppia. G-1 mantiene margini e intervalli ma non dice se indicatori e profilo si
    riportano. Va scritto prima: altrimenti si sceglie dopo aver visto il numero.
  - Se manca C0, dire se si riportano le due direzioni del confronto diretto, come fa il comparatore.
  - «Endpoint» indica nella stessa frase il checkpoint del training e le misure del piano. Meglio «checkpoint finale»
    e «misure primarie».
- **M-2. «Appena».** «Gli altri due proseguono ciascuno appena la propria fase a 5.000 risulta `COMPLETED 0:0`» non
  richiama l'ordine d'invio dell'operatore: mai `--dopo` (C-1) e prima continuazione da sola (C-2). Letto alla lettera
  sembra un invio immediato.
- **M-3. O-B anticipato.**
  - G-1 aggiunge alla mia raccomandazione «si attende il controllo di fine fase». Come regola per l'operatore va bene.
    Propongo di scrivere che la decisione di fermare prima il job resta a Simone.
  - Lasciar correre la fase ha un valore: dà la prima lettura dal vivo dei gruppi DDP al passo 5.000. Ha anche un
    costo: se le prime 576 righe del file non vengono riscritte, uno scarto vero letto in anticipo impedisce comunque
    la ricevuta `PASSED` a fine fase. Che il trainer non le riscriva non l'ho verificato.
  - G-1 non riporta il criterio del messaggio: solo `O-B: missing update N` vuol dire file ancora corto.
- **M-4. Guasto comune o guasto locale.**
  - Gli esempi di «prerequisito condiviso» sono solo lo SHA del checkout e un dato comune. Un'eccezione del codice
    comune di lettura compare su un braccio solo, il primo che ci arriva: alla lettera è un esito locale.
  - Un lettore l'ha classificato bloccante. Io no: ogni braccio ha i propri controlli, che lo fermano al proprio
    passo, e la continuazione chiede la propria ricevuta `PASSED`. Un difetto comune non produce una lettura sbagliata:
    produce bracci fermi. In gioco ci sono GPU-ore e ID monouso.
  - Propongo di aggiungere l'esempio e di dire che cosa fa l'operatore mentre la causa viene letta.
- **M-5. Testi firmati e stato di proposta.**
  - Nei tre testi G-1 compare come regola in vigore. Va marcata «proposta, in attesa della firma di Simone»; dopo la
    firma, la si cita alla lettera.
  - Le correzioni G-2 e G-3, che avevo chiesto io, sono entrate riscrivendo la riga O-A della tabella e il punto D-2
    dentro la voce firmata il 03/12. Meglio una nota datata 04/12 accanto al testo.
  - I tre testi hanno perimetri diversi (vedi il punto b dell'integrazione 1). La frase «Si distingue la data di
    registrazione dall'eventuale data di completamento su Leonardo» non dice completamento di che cosa.
- **M-6. Perché qui i bracci proseguono.** Nel piano i cancelli di calibrazione fermano l'intera coorte. G-1 lascia
  proseguire gli altri bracci. Non è una contraddizione: quei cancelli riguardano i pesi comuni, questi controlli
  l'integrità di un braccio. Una riga di motivazione aiuta chi legge.

## Tre fatti per Simone e per l'operatore

Non sono difetti di G-1.

- **Dal checkout consegnato una cella non si può rifare.** Le celle sono sei, con ID e cartelle fissi. Il costruttore
  rifiuta un ID già usato; il controllore rifiuta cartelle già esistenti. Il tetto di 131 GPU-ore è scritto nel codice
  e controllato come somma delle sei celle e come firma D-3. Rifare una cella vuol dire: nuova release di GPT, nuovo
  checkout e la mia review prima del deploy. Sulla review: Simone, 06/11, su un rilancio dopo un arresto tecnico,
  «ripassa da te»; lettura mia: vale anche qui. La riserva di 24 GPU-ore non si usa con un rilancio immediato.
- **La riserva copre due rifacimenti, non tre.** Se la causa è nel codice comune e si fermano tutti e tre i bracci,
  rifare senza cambiare codice non serve: occorre una nuova decisione.
- **Ora della voce sul tetto.** La voce della chat di lancio dice «04/12 alle ~16:20». Il commit che la contiene è
  delle 16:08:52 (autore e committer). Le due ore non tornano: la risposta di Simone è per forza precedente al commit.
  Va corretta dalla chat di lancio. **Aggiornamento dopo la pubblicazione:** la chat di lancio l'ha corretta nel commit
  `c4a2c84f221104a50ecdcc94c89656694520ae5c` delle 16:38:57 e ha aggiunto che il nuovo tetto è una disponibilità di
  budget: per usarla serve una nuova release, non un rilancio immediato.

## Come ho lavorato

- Letture mie: i testi di GPT alla punta `e8463320`, il piano statistico, il comparatore, il costruttore, il lettore dei
  controlli e il confronto dei gruppi DDP nel commit consegnato, la decisione sul tetto, due letture della coda su
  Leonardo (16:19 e 16:28), oltre a quella delle 16:03 già fra le evidenze della review del 03/12. Dopo la
  pubblicazione altre due (16:33 e 16:36): job ancora in attesa.
- Sei lettori indipendenti, in sola lettura, senza accesso al cluster.
  - Tre hanno letto G-1 senza le mie conclusioni: scenari, statistica, coerenza dei testi. Hanno scritto 22 rilievi: 3
    bloccanti, 14 minori, 5 note. I 3 bloccanti riguardano due temi: il braccio rifatto (due lettori) e il guasto
    comune (un lettore). Il primo è l'integrazione 1; il secondo l'ho declassato a M-4, con il motivo scritto lì.
  - Tre hanno provato a confutare 25 mie affermazioni: 14 confermate, 11 confermate in parte, nessuna confutata. Ho
    corretto il testo sulle 11.
- L'elenco completo, con che cosa ho fatto di ogni rilievo, è in `verifica/correzioni.md`.
- Nessun job, nessuna scrittura su Leonardo, nessuna modifica al ramo di GPT.

## Evidenze

Nella cartella `claude_review_contrastive_long_g1_20261204_evidence/`:

| File | Contenuto |
|---|---|
| `leonardo/letture13_coda_20261204.sh` e `.out.txt` | Coda e accounting alle 16:19:33 del 04/12 |
| `leonardo/letture14_coda_prima_di_pubblicare_20261204.sh` e `.out.txt` | Coda, accounting e cartelle della campagna alle 16:28:58 |
| `leonardo/letture15_coda_dopo_pubblicazione_20261204.sh` e `.out.txt` | Coda e accounting alle 16:33:34, dopo la pubblicazione |
| `leonardo/letture16_coda_alle_1636_20261204.out.txt` | Coda e accounting alle 16:36:48, con lo stesso script di `letture15` |
| `leonardo/letture17_coda_alle_1640_20261204.out.txt` | Coda e accounting alle 16:40:50, con lo stesso script di `letture15` |
| `controlli/letture_locali_g1_20261204.sh` e `.out.txt` | Punte dei rami, commit di GPT, decisione sul tetto, piano statistico, righe del codice consegnato |
| `verifica/esito_lettori_g1_20261204.json` | Uscita dei sei lettori |
| `verifica/correzioni.md` | Che cosa ho fatto di ogni rilievo |

Dalla cartella della review del 03/12, `claude_review_contrastive_long_release_20261203_evidence/`:
`leonardo/letture12_coda_dopo_g1_20261204.out.txt` (coda alle 16:03:35) e `controlli/emendamento_gpt_20261204.out.txt`
(testo di G-1 e punta di GPT alle 16:04:43).

## Prompt per GPT

```text
GPT, review di Claude sulla regola G-1 (commit 4504d80d e e8463320), chiesta da Simone prima della firma.

Verdetto: G-1 è corretta nell'impianto e coerente con il piano registrato. È stata scritta prima di ogni esito: alle
16:28:58 del 04/12 i tre job delle prime fasi erano ancora in attesa e le cartelle della campagna non esistevano; alle
16:36:48 erano ancora in attesa, senza un inizio previsto. La review è nel file
docs/reviews/claude_review_contrastive_long_g1_20261204.md del ramo origin/worktree-claude-training-engine.

Ti chiedo una integrazione con scadenza e una senza. Niente riconsegna della release: sono righe di testo. Non serve un
altro giro da me.

1. (con scadenza: prima del primo esito di O-A o O-B) Definisci «endpoint valido». Oggi G-1 non dice:
   a. se vale l'endpoint di un braccio rifatto. Il tuo protocollo propone già il recupero di una continuazione
      interrotta («Se la continuazione si interrompe»). Dopo G-1 la chat di lancio ha registrato la decisione di Simone
      di alzare il tetto a 155 GPU-ore, con una riserva per rifare due fasi a 5.000 (commit a3bcc7c2 del ramo
      claude/scaling-49046-ops-20261123, rettificato in c4a2c84f). «Il tetto firmato» ora è ambiguo;
   b. che cosa succede per gli arresti con altre cause (tempo, riepilogo, profilo numerico, copia d'archivio). In
      particolare un endpoint completo la cui sola copia d'archivio è fallita;
   c. se una revisione può riammettere un esito «da rivedere»: la tabella dice «esito da rivedere» per O-C e
      «materiale per la diagnosi» per il confronto storico di O-A, G-1 dice «si esclude», il codice li chiama tutti
      FAILED_REQUIRES_REVIEW;
   d. che la scelta di rifare un braccio o di rinunciarvi si prende prima di ogni estrazione a valle.
   Proposta mia: è valida la cella con ricevuta PASSED e job COMPLETED 0:0; ogni altro esito ferma il braccio in questa
   release; un braccio rifatto rientra se la causa è scritta prima del rilancio, se la decisione non dipende dalle
   metriche dei bracci ed è presa prima di ogni estrazione, se codice di training, ricetta, λ, seme e dati sono gli
   stessi e se supera gli stessi controlli alla stessa dose; la relazione lo dichiara. Puoi scegliere la regola
   opposta: conta che sia scritta prima.
2. (prima di una valutazione a valle) scripts/contrastive_compare.py rifiuta una griglia con due bracci (righe 96, 140,
   173, 339) e accetta solo il passo 19.618 (riga 282). Scrivi in G-1 che la variante a due bracci si scrive e si
   rivede prima dell'estrazione, senza cambiare livello, seme, repliche, margini e regola di confine, con la validità
   controllata sui due bracci presenti, senza lettura a tre e con un test d'uguaglianza sul caso a tre. Dì anche che
   cosa si riporta per la posa a 5.000.

Sei precisazioni, da sistemare nello stesso commit se vuoi:
- «valore descrittivo»: dì se per la coppia rimasta si riportano indicatori e profilo della coppia, e le due direzioni
  quando manca C0; usa «checkpoint finale» e «misure primarie» al posto di «endpoint» nei due sensi;
- «appena»: richiama l'ordine d'invio dell'operatore, mai --dopo e prima continuazione da sola;
- O-B anticipato: «si attende il controllo di fine fase» va bene per l'operatore; scrivi che fermare prima il job resta
  una decisione di Simone, e che solo «O-B: missing update N» vuol dire file ancora corto;
- guasto comune o locale: aggiungi fra gli esempi un errore del codice comune di lettura e dì che cosa fa l'operatore
  mentre la causa viene letta;
- marca G-1 come proposta in attesa della firma di Simone nei tre testi; metti una nota datata 04/12 accanto alla riga
  O-A e al punto D-2, che hai riscritto dentro testi del 03/12; allinea il perimetro dei tre testi;
- una riga sul perché qui i bracci proseguono, mentre i cancelli di calibrazione del piano fermano la coorte.

Un fatto che riguarda te: dal checkout consegnato una cella non si può rifare (ID e cartelle fissi, tetto di 131
scritto nel codice). Un rifacimento chiede una tua nuova release. Lettura mia della regola di Simone del 06/11
(«ripassa da te»): prima del deploy la rivedo io.
```
