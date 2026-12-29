# Review del candidato SPATIAL di GPT (Claude, 29/12/2026)

Oggetto: ramo `origin/codex/spatial-mixing-20261227`, commit `46f85e29163379c28ca14527ae01037c5ff2f8d9` (27/12 alle 19:38), base
`505a893ab550c30ed64b9d54cd64af8df9c0bd77`. Comprende il documento `docs/spatial_mixing_20261227.md`, il modulo
`src/wearusfm/model/spatial_mixing.py` (40 righe), le modifiche a `fm.py`, `patch_tokens.py`, `run.py`, `channel_readout.py`,
`checkpoint_config.py` e `train_jepa.py`, due file di test e la cartella `results/infra/spatial_mixing_20261227/`.
Punta del ramo riletta il 29/12 alle 12:52: è ancora `46f85e29`.

Richiesta di Simone: «Ti chiedo una review indipendente del nuovo candidato SPATIAL di WearUsFM, preparato da GPT», in otto punti.
Limiti dati da Simone: «Questa review riguarda il prototipo scientifico e il codice del modello. Il pacchetto operativo, il
preventivo e il collaudo GPU saranno preparati successivamente da GPT» e «Nessun lancio su Leonardo, nessuna modifica al ramo di
GPT e nessuna interferenza con DELTA o C0».

Tutto il lavoro è stato fatto sul Mac, su CPU, con segnali sintetici, con i montaggi costruiti dal codice di ingest e con
metriche e risultati già pubblicati nel repository. Non ho letto Leonardo, non ho usato dati EMG reali e non ho lanciato nulla.
Le prove stanno in `docs/reviews/claude_review_spatial_mixing_20261229_prove/` (sotto: `prove/`); il suo `LEGGIMI.md` dice che
cosa contiene ogni cartella.

## Verdetto

**APPROVATO, con tre condizioni da chiudere prima del training.**

- **Il codice è corretto.** Fa quello che il documento di GPT dichiara. Non ho trovato difetti e non chiedo modifiche al codice
  del modello: su di esso non serve un secondo giro di review.
- **L'esperimento è un primo passo stretto.** Con un solo coefficiente per tipo di montaggio il filtro può accentuare o smussare
  il contrasto fra elettrodi vicini, in modo uguale in tutte le direzioni; con un coefficiente molto negativo (`t` sotto −0,5) i
  modi più contrastati cambiano segno. Un esito positivo sarebbe leggibile. Un esito nullo chiuderebbe solo questo filtro, non
  l'idea di una combinazione spaziale appresa prima della GELU.
- **Che cosa copre il verdetto.** Il prototipo scientifico e il codice del modello. Non approva un pacchetto operativo, che non
  esiste ancora, e non autorizza alcun lancio.
- **Le tre condizioni** non sono difetti del candidato (sezione 9): una regola da firmare, un riferimento da produrre e una
  misura. Le prime due il documento di GPT le prevede già, ma non sono ancora chiuse; la terza è nuova:
  1. criteri e regola degli esiti scritti e firmati prima del training: oggi le soglie non sono scritte;
  2. C0 a 49.046 passi: oggi è a 39.237. Alle 12:06 del 29/12 GPT ha pubblicato il pacchetto della continuazione (`79077c9f`),
     che attende la sua review e non risulta lanciato. Prima del training di SPATIAL serve che quel pacchetto abbia superato la
     sua review e un calendario comune. Il punto di C0 serve prima della lettura del confronto, non prima dell'invio;
  3. prima della spesa, una misura che possa dire se il training userà il filtro, oppure la decisione esplicita di Simone di
     lanciare senza. Il controllo previsto nel collaudo non può dirlo.

### Risposte brevi alle domande dirette

| Domanda | Risposta |
|---|---|
| Il filtro è abbastanza espressivo per verificare l'ipotesi? | Per la domanda stretta scritta da GPT sì, se l'esito è positivo. Per l'ipotesi generale (una combinazione spaziale appresa) no |
| Due coefficienti sono un primo esperimento ragionevole o rischiamo un nullo poco informativo? | Tutte e due le cose. È il primo passo più economico e più pulito, ma il rischio di un nullo che dice poco è reale. Si riduce con le condizioni 1 e 3 |
| Qualche passaggio annulla o attenua il filtro? | Nessuno lo annulla. Fino alla proiezione non si attenua. All'inizializzazione, con canali correlati a 0,6 e `t` = 0,3, la variazione relativa scende poi da 0,238 a 0,133 sommando l'identità del canale e a 0,053 nei latenti |
| Sottogriglie a passo 2 invariate e pesi diversi ai bordi: scelta corretta? | Sì, tutte e due. Non vanno modificate prima del training; vanno dichiarate nel protocollo |
| Il filtro recupera campioni nascosti dai canali vicini? | No: gradiente esattamente zero sui campioni nascosti |
| La parità con C0 regge? | Sì, bit per bit a coefficiente zero. Restano da fare su Leonardo le verifiche che richiedono GPU |
| MAE macro come primario con vincolo su E_dyn? | Sì. Soglie proposte in sezione 7 |

## 1. Validità scientifica

**Che cosa fa il filtro.** Per ogni canale calcola la differenza media con i vicini usati e la somma al segnale:
`y = x + t · (x − media dei vicini)`, con `t = tanh(a)` fra −1 e +1. Ci sono due coefficienti `a`, uno per gli anelli e uno per le
griglie, tutti e due a zero all'inizio.

**Che cosa può diventare** (misurato sul modulo vero, `prove/claude/verifica_claude.out.txt`, punti 1 e 2):

- Sull'anello da 16 di emg2pose la matrice misurata con impulsi coincide con `I + t(I − A)`, dove `A` è la media dei vicini: scarto
  0 per sei valori di `a`. Ogni riga somma a 1.
- Il segnale comune a tutti i canali passa sempre con guadagno 1. Il modo più contrastato (canali alternati) passa con guadagno
  `1 + 2t`: al massimo 3, zero a `t = −0,5`.
- Il peso dei vicini rispetto al peso proprio vale `−t/(1+t)`, quindi sta fra −1/2 e +infinito. La differenza pura fra un canale
  e i suoi vicini vorrebbe −1: **non è raggiungibile**. Al massimo il filtro arriva a `2x − media dei vicini`.
- Il coefficiente è lo stesso per tutti i 64 filtri temporali e per tutti gli anelli, dal passo di 22,5° a quello di 90°.
- Il filtro cambia anche l'ampiezza: con canali correlati a 0,6 e `t = 0,5` la varianza cresce di 1,55 volte
  (`prove/revisori/ordine/s6_famiglia.out.txt`). Contrasto e ampiezza non sono separati.

**Perché un esito nullo direbbe poco.**

1. La famiglia è stretta: un solo profilo, uguale in tutte le direzioni e per tutte le bande.
2. Su emg2pose, l'unico dataset con la posa, i canali sono già differenziali. Il filtro aggiunge una seconda differenza lungo la
   circonferenza; non è il passaggio da monopolare a differenziale (`src/wearusfm/ingest/emg2pose.py:119`).
3. La differenza con segno resta in buona parte leggibile dopo la GELU. Su segnali sintetici e con il tokenizer appena
   inizializzato, una regressione lineare ricostruisce il contrasto dalle feature del canale e dei suoi due vicini con R² fra
   0,62 e 0,89 (0,68-0,90 nella ripetizione del verificatore). L'encoder locale riceve già quei vicini. DEDUZIONE: il filtro è
   soprattutto un aiuto, non informazione nuova. Non è misurato sul modello addestrato né su EMG reale
   (`prove/revisori/scienza/s2_gain_espressivita.out.txt`, sezione e; `prove/revisori/verifica_esperimento/v1_indipendente.out.txt`,
   punto 6).
4. Il coefficiente degli anelli è condiviso da molti dataset e da passi diversi: il suo valore finale è un compromesso. Il
   coefficiente delle griglie non riceve gradiente dalla posa, perché la posa esiste solo su emg2pose, che è un anello: gradiente
   misurato esattamente 0 (`prove/revisori/maschere/d_griglia_posa.out.txt`).
5. Il weight decay tira il coefficiente verso zero (fattore 0,81 su 49.046 passi senza gradiente). Il solo rumore
   dell'ottimizzatore lo sposta fino a circa 0,05 (99° percentile, se il rumore è indipendente fra i passi) e fino a circa 0,20
   se il rumore è molto correlato (sezione 8).
6. C'è un solo seme.

**Perché resta un primo passo ragionevole.** A coefficiente zero il modello è C0 bit per bit, i parametri in più sono 2, il costo
è trascurabile e non c'è un'altra modifica insieme: una differenza, se compare, ha una sola modifica candidata, oltre alla
variabilità della traiettoria con un solo seme (sezioni 5 e 7).

**Che cosa aspettarsi** (contesto, non prove contro SPATIAL):

- TEMPONet combina i 16 canali nel primo strato con pesi liberi con segno e sullo stesso pannello fa 15,78° contro i 14,16° del
  FM. Sono sistemi diversi per molte altre cose.
- Il ramo log-quadratico del tokenizer, anch'esso aggiunto a zero, non ha migliorato la posa a 19.618: ΔE_dyn +0,0007
  [−0,0012; +0,0027], contro il tokenizer lineare e non contro la GELU.
- L'errore da ridurre è soprattutto di livello: 14,16° scende a 6,44° correggendo a posteriori il livello per finestra e
  giunto. Che un contrasto locale aiuti proprio il livello non è noto.

**Alternative** (le tre che Simone nomina, più le altre emerse):

| Variante | Parametri | Uguale a C0 a zero | Che cosa aggiunge | Limiti | Giudizio |
|---|---:|---|---|---|---|
| Candidato: un coefficiente per anelli e uno per griglie | 2 | sì | il primo passo | famiglia stretta | da provare per primo, con le condizioni |
| Un coefficiente per passo dell'anello | circa 5 | sì | toglie il compromesso fra bracciali da 22,5° e fasce da 45°-90° | nessuno di rilievo | il ritocco più economico |
| Un coefficiente per filtro temporale, sulle 64 uscite del banco prima della GELU | 128 | sì | ogni banda sceglie il suo contrasto, anche di segno opposto | sotto maschera non coincide con il filtro sul segnale (2-13%) | il passo successivo naturale |
| Filtri direzionali (peso diverso per il vicino da un lato e dall'altro) | 6, o 384 per filtro | sì | una derivata con verso lungo la circonferenza | serve il verso dei canali e una convenzione destra/sinistra: oggi non sono fatti firmati | dopo aver firmato quei fatti |
| Seconda vista: `token + W · GELU(banco(contrasto))`, con `W` a zero | 24.576 | sì | il contrasto entra come feature in più e non sostituisce il segnale | costo non misurato; il precedente log-quadratico non ha mostrato un miglioramento (contro il tokenizer lineare) | la variante il cui nullo sarebbe più informativo |
| Matrice libera per montaggio | canali² | sì | la massima libertà | non si trasferisce fra montaggi | sconsigliata |
| Differenze bipolari fisse come canali virtuali | 0 | no | nessun parametro | rompe la parità con C0 e può raddoppiare i token locali; i canali del bracciale Meta sono già bipolari | sconsigliata |

## 2. Posizione nel modello

**Ordine delle operazioni.** Dalla maschera all'encoder locale l'ordine è misurato con agganci sul modello vero
(`prove/revisori/ordine/s1_ordine.out.txt`). Sono letti nel codice il punto 1, il guadagno del frontend
(`src/wearusfm/model/patch_tokens.py:79`), il Perceiver e il backbone.

1. nel caricatore: montaggio virtuale, passa-banda e notch, un solo scalare per sessione; sempre nel caricatore si calcolano i
   bersagli delle ancore, sul segnale già pre-elaborato e prima della maschera e del filtro spaziale
   (`src/wearusfm/data/pretraining_loader.py:641`);
2. maschera a campioni, solo per lo studente: i campioni nascosti diventano zero;
3. **filtro spaziale**, in float32, fino all'ultima patch intera;
4. banco temporale lineare con la finestra anti-alias (float64, finestra di Hann da 100 ms, 137,5 ms per lato);
5. guadagno del frontend, **GELU**, proiezione, identità del canale;
6. encoder locale, Perceiver, backbone.

Il teacher fa lo stesso percorso senza il punto 2.

**Niente annulla il filtro.** Con canali correlati a 0,6 e `t = 0,3` la variazione relativa è 0,234 sul segnale, 0,235 dopo il
banco, 0,241 dopo la GELU, 0,238 dopo la proiezione, 0,133 sui token con l'identità e 0,053 sui latenti, all'inizializzazione
(`prove/revisori/ordine/s3_attenuazione.out.txt`). In particolare:

- **Normalizzazione:** c'è un solo scalare per sessione, non uno per canale: non rinormalizza l'effetto.
- **Banco e anti-alias:** sono lineari e lavorano canale per canale. Senza maschera, filtrare prima o dopo il banco dà lo stesso
  risultato (scarto circa 3e-8). Con la maschera i token visibili differiscono del 2-13%
  (`prove/revisori/ordine/s2_linearita.out.txt`).
- **Clip del gradiente:** nel benchmark di C0 del 21/11 il clip agisce in 576 passi su 576 (norma mediana 6,48), ma è un fattore
  comune a tutti i parametri. DEDUZIONE: AdamW lo assorbe quasi del tutto; non del tutto, perché il fattore cambia da passo a
  passo (norma da 3,07 a 32,46; `prove/revisori/ordine/s8_gradnorm_c0.out.txt`).
- **Coda finale:** in 104.916 finestre costruite come nel training non resta mai una coda fuori dal filtro
  (`prove/revisori/ordine/s4_resto.out.txt`).
- **Precisione mista:** il filtro resta in float32 anche con autocast bf16. Provato su CPU, non su GPU.
- **Costo:** su CPU circa +0,5% in avanti e +2% all'indietro. Memoria in più dedotta: circa 0,4 GB per GPU. Da misurare nel
  collaudo.

**Tre cose da sapere, non difetti:**

- **I bersagli delle ancore restano sul segnale senza filtro spaziale.** Il filtro cambia l'ingresso ma non ciò che le ancore
  chiedono di predire.
- **GRABMyo:** l'ingest salva i codici interi senza applicare i guadagni per canale dell'intestazione WFDB
  (`src/wearusfm/ingest/grabmyo.py:126-136`). IPOTESI: se i guadagni veri cambiano fra canali vicini, la differenza non è fisica.
  Con guadagni distribuiti entro un fattore 1,5, come lo scarto documentato per Hyser, l'errore sarebbe circa 0,03-0,13 della
  varianza del contrasto, e fino a 0,43 se i guadagni prendono solo i due valori estremi
  (`prove/revisori/verifica_segnale/v3_guadagni.out.txt`). Il livello di base non conta: lo toglie il passa-banda. GRABMyo è il
  5,43% delle finestre. Conviene leggere un campione di intestazioni `.hea` prima del lancio.
- **Studente e valutazione vedono operatori diversi** (sezione 4).

## 3. Geometria

**I vicini sono giusti.** Su 26 varianti di montaggio dei 17 dataset i vicini usati dal filtro coincidono con due calcoli
indipendenti. Le varianti sono costruite dal codice di ingest, non dai file reali
(`prove/revisori/geometria/01_copertura.out.txt`, `prove/revisori/verifica_struttura/v1_geometria.out.txt`).

**Quanto lavora il filtro** (quote di finestre; DB8 e DB10 ripartiti per numero di soggetti, quindi approssimate):

| Tipo di montaggio | Quota delle finestre | Filtro |
|---|---:|---|
| Solo anelli da 16 a 22,5° (emg2pose, emg2qwerty) | 48,35% | attivo |
| Solo anelli da 8 a 45° | 7,57% | attivo |
| Anelli da 8 più canali sparsi | 13,33% | attivo solo sull'anello |
| Anelli a 45° e a 60° (GRABMyo) | 5,43% | attivo |
| Anelli a 45° e a 90° (DB10) | 6,21% | attivo |
| Griglie | 7,70% | attivo sul 6,82% |
| Nessuna geometria | 11,41% | spento |

**Sottogriglie virtuali a passo 2: scelta corretta, da non modificare.**

- Sono sempre spente: 68 posizioni enumerate, nessuna con un vicino usato. Sono il 6,25% delle finestre di Hyser e il 25% di
  quelle di CSL-hdemg, cioè lo 0,88% di tutte le finestre (0,324% + 0,557%; `prove/revisori/geometria/03_virtuali.out.txt`).
- È coerente con il foglio firmato dei montaggi virtuali, punto 7: «coordinate della griglia d'origine: una sottogriglia ogni 2
  passi ha i vicini a 2 passi, come sono» (`docs/foglio_d6a_montaggi_virtuali.md:20`).
- Trattare come vicini gli elettrodi a 2 passi metterebbe due scale fisiche diverse sotto lo stesso coefficiente.

**Pesi diversi ai bordi: scelta corretta, da non modificare.**

- Dipendono dalla media sui vicini disponibili. Così ogni riga somma a 1 e il segnale comune passa esatto: sulla griglia da 128
  canali di CapgMyo, con 2, 3 e 4 vicini su 4, 40 e 84 canali, lo scarto è 4,4e-16 (`prove/claude/verifica_claude.out.txt`,
  punto 2).
- L'alternativa con il denominatore fisso lascia identica la valutazione e riduce lo scarto fra ingresso mascherato e completo
  solo dello 0,1-7,1% sui token dopo la GELU. La misura è su segnali sintetici e sull'anello di emg2pose; sulle griglie non è
  stata fatta (`prove/revisori/verifica_segnale/v1_indip.out.txt`, parte C). Non giustifica un cambio.
- La variante «solo con tutti i vicini» è peggiore.

**Da dichiarare nel protocollo, senza cambiare il codice:**

- **Anelli e griglie seguono due convenzioni.** Negli anelli la distanza è divisa per il passo minimo del gruppo: in un anello
  uniforme due elettrodi adiacenti stanno a distanza 1, a 22,5° come a 90°. Dove manca un elettrodo (una variante di DB10) i due
  ai lati del varco stanno a distanza 2 e non sono vicini. Nelle griglie conta il passo della griglia d'origine. Quindi un anello
  da 4 elettrodi viene filtrato, una griglia sottocampionata no. È la stessa convenzione dell'encoder locale
  (`src/wearusfm/model/channel_codes.py:259-260`): va tenuta.
- **Un solo coefficiente per anelli molto diversi.** A parità di coefficiente, sull'armonica più bassa il contrasto vale 0,076 a
  22,5°, 0,293 a 45°, 0,5 a 60° e 1 a 90°: 13 volte fra gli estremi (`prove/revisori/geometria/06_risposta_spaziale.out.txt`).
  Quale anello decida il valore finale non si ricava dalle quote di finestre.
- **Bracciale Meta: fra i canali 15 e 0 c'è un varco.** Il codice dà al canale `i` l'angolo `360·i/16`, cioè un anello chiuso e
  uniforme. Le fonti raccolte oggi indicano che indici contigui sono elettrodi contigui sul dispositivo; per le colonne dei file
  è una deduzione, nessuna fonte lo scrive. Indicano anche un varco di ampiezza variabile fra 15 e 0, sul lato dell'ulna. Il
  filtro fa la differenza fra 15 e 0 come se fossero a passo regolare. Stato del fatto: **raccolto, non firmato**
  (`prove/claude/factcheck_bracciale_meta.md`). Anche l'encoder locale di C0 usa l'anello chiuso, ma con pesi appresi.
- **Canali quasi muti ma validi entrano nella media.** Il registro riporta un canale sospetto in 18 dei 45 soggetti di DB10
  (`docs/dataset_access.md:145`). Con `tanh(a) = ±0,5` i due canali adiacenti a un canale al 5% degli altri ricevono il segnale
  comune moltiplicato per 1,2375 o 0,7625. Quanti di quei soggetti siano nel pretraining con l'anello non è verificato.

**Il resto regge:**

- **Canali scartati dal controllo di qualità:** non sono né destinazione né vicino.
- **Gruppi muscolari distinti:** i vicini si cercano solo dentro lo stesso gruppo di elettrodi. Due anelli dello stesso montaggio
  non si mescolano.
- **Montaggi diversi nello stesso batch:** nessun vicino passa da un montaggio all'altro; 400 batch casuali confrontati con un
  calcolo indipendente (`prove/revisori/geometria/04_pesi_e_fuzz.out.txt`).
- **Canali sparsi:** restano intatti.
- **Padding:** le posizioni di riempimento degli elenchi dei vicini e gli indici fuori montaggio non danno alcun contributo (399
  batch casuali, stesso file, parte C). Con segnali di lunghezza e frequenza diverse nello stesso batch, l'uscita di ogni
  campione è uguale bit per bit a quella del campione da solo (60 batch, parte D).

## 4. Maschere e fughe di informazione

**Nessuna fuga.**

- Con coefficienti a +0,7 e a −0,7 il gradiente sui campioni nascosti è esattamente zero, su 1.017.940 e 186.039 campioni
  nascosti in 40 e 12 batch misti (anello da 16 e griglia 4×4). Le uscite restano identiche bit per bit mettendo rumore mille
  volte più grande o NaN nei campioni nascosti (`prove/revisori/maschere/b_fuga.out.txt`, `b2_controlli.out.txt`).
- Il controllo positivo, con il filtro applicato prima della maschera, fallisce come deve: gradiente 2,188 sui nascosti.
- Mia prova indipendente con coefficienti +0,7 e −0,6: 8.425 campioni nascosti, gradiente massimo 0
  (`prove/claude/verifica_claude.out.txt`, punto 3).
- Il motivo: prima si azzerano i campioni nascosti, poi un vicino nascosto è tolto dalla media. Non entra come uno zero misurato.
- Il contesto nel tempo non cambia: per costruzione un token guarda fino a 137,5 ms oltre la patch per lato, con o senza filtro
  (`src/wearusfm/model/frontend.py:186`). Nel token di prova, sotto maschera, la dipendenza misurata va da 137 ms prima della
  patch a 125 ms dopo, uguale nei due casi (`prove/revisori/maschere/b2_controlli.out.txt`). Di nuovo c'è solo il vicino
  visibile.

**Studente mascherato e teacher completo.** Una precisazione: con `jepa_weight` a 0 il teacher non entra nel gradiente. Il teacher
è la media mobile dello studente, e la valutazione la legge su ingresso completo. Il punto vero è quindi: **il modello si allena
con la maschera e si valuta senza**. Questo divario c'è già in C0; il filtro lo allarga.

- Con la maschera della ricetta e **senza** maschere a blocchi, sui token visibili di emg2pose i vicini disponibili sono 0, 1 o
  2 nel 6,3%, 39,7% e 54,0% dei casi; per un anello da 8 con canali sparsi (NinaPro DB2) la quota con tutti i vicini è il 31,0%
  (`prove/revisori/maschere/a_vicini.out.txt`). In valutazione i vicini ci sono sempre tutti, se superano il controllo di
  qualità.
- **Con** le maschere a blocchi, che è il caso atteso per emg2pose, i token visibili senza alcun vicino sono il 4,1-4,8% e i
  vicini disponibili sono in media 1,55-1,56 su 2 (`prove/revisori/geometria/05_maschera.out.txt`). Le maschere a blocchi
  dipendono dal campo `rvq` del manifest, non da `model.rvq_codes`. Che per emg2pose il campo sia attivo risulta dalla lista
  `RVQ_ON` del codice (`src/wearusfm/data/pretraining_manifest.py:27`); il manifest del training non l'ho letto.
- In una prova sintetica lo scarto relativo dei token visibili fra ingresso mascherato e completo vale 0,190 senza filtro, 0,215
  a `t = +0,5` e 0,232 a `t = −0,5` (`prove/revisori/verifica_esperimento/v1_indipendente.out.txt`, punto 5).
- Lo scarto è maggiore se il coefficiente diventa negativo: sui campioni visibili 0,069-0,118 a `t = +0,3` e 0,082-0,177 a
  `t = −0,3` (`prove/revisori/maschere/c_scarto.out.txt`).

Non è un motivo per fermare il lancio. Due conseguenze pratiche:

- Il pannello della posa stampato durante il training legge lo studente mascherato (`src/wearusfm/training/run.py:1103`). Le
  valutazioni a 19.618 e lunga leggono il teacher su ingresso completo; `scripts/pose_slot_extract.py` legge lo studente, sempre
  su ingresso completo. Il pannello è solo descrittivo; il primario va fissato sul teacher.
- Lo scarto va misurato sui checkpoint veri, per i due segni (sezione 8).

**Un coefficiente diverso da zero non prova che il filtro serva alla posa.** In un modello giocattolo con 3 semi le sole ancore
portano `tanh(a)` dell'anello a 0,30-0,34, e cresce anche una pura scala d'ampiezza messa al posto del contrasto (0,13-0,25). Con
i pesi delle perdite della ricetta il contrasto cresce più della scala (0,38-0,62 contro 0,22-0,24), senza un vantaggio
distinguibile sulla posa (`prove/revisori/maschere/d_ancore.out.txt`, `d_scala.out.txt`, `d_ricetta.out.txt`). Il giocattolo usa
650 passi e un learning rate del coefficiente di 5e-3 senza weight decay: questi valori non prevedono quelli del training vero.

## 5. Parità con C0

Prove su CPU con segnali sintetici (`prove/revisori/parita/`). Dove il controllo è la lettura o il confronto del codice, la riga
lo dice.

| Voce | Esito |
|---|---|
| Ricetta | Cambia solo `model.spatial_mixing`. I due file JSON di GPT si riproducono byte per byte. 101 ricette del repo si serializzano uguali su base e candidato |
| Inizializzazione e generatore casuale | Uguali: il coefficiente è creato a zero senza estrazioni casuali |
| Parametri | I tensori allenabili passano da 270 a 271. Il coefficiente è il numero 0 e sposta di uno tutti gli indici |
| Primo passo (modello 30M) | Perdita e 270 gradienti condivisi su 270 uguali bit per bit. Dopo AdamW 7 tensori differiscono, al massimo di 5,6e-17 |
| Passi successivi | Al secondo passo perdita totale e log-RMS divergono, come atteso; la perdita di posa è ancora uguale. Il confronto si ferma al secondo passo |
| Ottimizzatore | Un solo gruppo, weight decay 0,05 anche sul coefficiente |
| EMA | Il coefficiente del teacher segue quello dello studente come ogni altro parametro (`src/wearusfm/training/jepa.py:122-126`) |
| DDP con un processo di soli canali sparsi | Riesce con 2 processi sul Mac (gloo). Dopo la riduzione i due processi hanno lo stesso gradiente del coefficiente, diverso da zero e uguale a quello di un processo singolo sullo stesso batch entro l'arrotondamento; i pesi restano uguali bit per bit fra i processi. Con soli canali sparsi su tutti e due i processi il gradiente è presente e vale zero. Il controllo negativo si interrompe come deve (`prove/revisori/parita/e_ddp.out.txt`) |
| Checkpoint | Ogni incrocio C0/SPATIAL (ripresa, ramo, `init_from`, encoder congelato) è rifiutato con un errore esplicito |
| Ripresa | Il test di ripresa esatta passa: un processo, solo emg2pose |
| Lettori | I lettori comuni applicano il filtro. Provato per `fm_features`, `channel_readout` e il classificatore di finetuning: le uscite cambiano portando il coefficiente da 0 a 0,7. `random_encoder` ricostruisce il filtro a coefficiente zero. Per il pannello della posa e `pose_eval` è letto nel codice: chiamano `encode()` |
| Dati e perdita | Confronto del codice con `git diff`: nessuna differenza fra i checkout di deploy di C0 e il candidato in dati, `jepa.py`, maschere, ancore e moduli contrastivi (`prove/revisori/parita/h_codice_c0.out.txt`) |
| C0 sul codice nuovo | Inizializzazione, uscite complete e mascherate e 218 gradienti hanno la stessa impronta sul codice di deploy `a18fe524`, sulla base e sul candidato (`prove/revisori/verifica_esperimento/v2_c0_fra_checkout.out.txt`) |

**Da portare nel pacchetto operativo** (consigliati, sezione 10): i controlli con il numero di tensori fisso a 270 o 272
rifiutano SPATIAL e vanno riscritti con 271 e con il confronto per nome; gli strumenti di valutazione con bracci o ricette fisse
vanno estesi, e l'estensione serve anche a C0 a 49.046. DEDUZIONE dal codice del generatore: i batch restano appaiati a quelli di
C0 solo con 4 processi, 6 worker, segmento 1200 e batch 32; l'uguaglianza dei batch è provata solo in piccolo, con un processo.

**Che cosa non resta appaiato:** la traiettoria dopo il primo aggiornamento e, se cambiano, i punti di riavvio. La differenza
finale contiene l'effetto del filtro più la variabilità di un solo seme, che il bootstrap sugli utenti non misura.

**DDP, il caso chiesto da Simone.** Se un processo riceve solo montaggi su cui il filtro è spento, il coefficiente resta nel
grafo grazie a `torch.where` (`spatial_mixing.py:37-40`): il contributo locale di quel processo è zero ma presente, e dopo la
riduzione il processo riceve lo stesso gradiente degli altri. DDP non si ferma. Provato con 2 processi sul Mac; con 4 GPU e NCCL
resta da provare nel collaudo.

## 6. Test

**Riesecuzione.**

- **Suite mirata di GPT:** 375 casi superati in 153,20 s (`prove/suite/suite_mirata_gpt.out.txt`). Il documento di GPT ne dichiara
  372. DEDUZIONE: i 3 in più sono i casi sulle sottogriglie aggiunti dall'ultimo commit.
- **Suite completa sul candidato:** 4.353 casi in tre parti, 4.352 superati e 1 fallito
  (`prove/suite/suite_completa_parte0.out.txt`, `parte1`, `parte2`). Il caso fallito controlla i tempi di arresto di processi
  figli e non tocca il filtro. Rilanciata da sola, la funzione di test (tre varianti, compresa quella fallita) passa sul candidato
  e sulla base: 3 casi superati su ciascuno (`prove/suite/rilancio_test_fallito.out.txt`). DEDUZIONE: è fallito per il carico
  della macchina, perché le tre parti della suite giravano insieme ai revisori; nessuna uscita misura il carico.

**Regressioni sui modelli precedenti: nessuna.**

- I casi raccolti passano da 4.338 a 4.353: 15 aggiunti, nessuno tolto (`prove/revisori/test/conteggi_claude.out.txt`).
- 132 impronte di modelli senza filtro, su 6 configurazioni, sono identiche fra base e candidato.
- La funzione che azzera i campioni nascosti dà uscite identiche in 72 casi.

**Verifiche indipendenti aggiunte.**

- **42 versioni alterate del codice** contro i due file di test nuovi: 30 scoperte dai test, 12 no. Di queste 12, due sono
  equivalenti al codice originale (`prove/revisori/test/campagna_mutanti.out.txt`).
- **13 casi di test proposti** (`prove/revisori/test/test_lacune_spatial.py`): passano sul candidato e scoprono 10 delle 12
  alterazioni sopravvissute.
- **Mio controllo** su matrice del filtro, sottogriglie, parità, fuga e soli sparsi: `prove/claude/verifica_claude.py`.

**Lacune dei test di GPT** (il codice attuale è corretto in tutti questi casi):

1. Nessun test verifica lo spostamento delle righe per ogni campione dentro `encode()`. Con lo spostamento fisso a 0 i 15 casi
   SPATIAL passano comunque.
2. Il `+1e-9` nel conteggio delle patch non è coperto. Senza, l'ultima patch resterebbe fuori dal filtro in 39 durate su 121 a
   200, 1000, 2000 e 5120 Hz.
3. Con il coefficiente attivo, `encode()` è verificato nei valori solo su un anello da 8 canali. Griglie, batch misti e canali
   scartati non passano mai da `encode()` con coefficiente diverso da zero.
4. La ripresa copre un solo processo, solo emg2pose e solo il coefficiente dell'anello.

## 7. Criteri scientifici

**MAE macro come primario: sì.** L'obiettivo è la postura assoluta, e l'errore di livello domina. E_dyn è centrato sulla finestra
e non vede un miglioramento del livello: è giusto usarlo come vincolo e non come primario. DELTA usa invece E_dyn come primario,
contro lo stesso C0: le due regole vanno tenute distinte.

**Regola proposta.** Riprende la sezione P4 delle regole di GPT del 21/12 (`b684ed12`). Quella voce si definisce «da sottoporre a
review e firma» e riguarda un altro confronto: per SPATIAL va scritta una regola propria, da firmare. Il commit `b684ed12` sta
sui rami della posa (`codex/pose-mae-20261221`, `codex/pose-memory-20261227`, `codex/pose-p4-20261227`), non su `main` né nel
ramo del candidato: va citato per commit.

- **Che cosa si confronta:** SPATIAL contro C0, tutti e due a 49.046 passi, seme 0, teacher EMA, testa di posa nativa, ingresso
  completo, sul pannello dei 15 utenti di validazione di P1 (16.647 finestre con bersaglio). La testa nativa va scritta: fra testa
  nativa e ridge lo stesso modello cambia di 0,154°.
- **Primario:** Δ = MAE macro di SPATIAL − MAE macro di C0, in gradi.
- **Vincolo:** G = 100 × (1 − E_dyn di SPATIAL / E_dyn di C0), con la definizione di `b684ed12`.
- **Intervalli:** bootstrap appaiato sugli utenti, 10.000 ricampionamenti, NumPy PCG64, seme 20261221, percentili 2,5 e 97,5.

Come in P4, i due giudizi restano separati e non si compensano.

| Giudizio sul MAE | Condizione |
|---|---|
| Beneficio pratico stimato | Δ ≤ −0,30° e limite superiore dell'intervallo < 0 |
| Danno pratico stimato | Δ ≥ +0,30° e limite inferiore dell'intervallo > 0 |
| Piccolo, con direzione risolta | \|Δ\| < 0,30° e intervallo tutto da un lato di zero |
| Inconclusivo | tutti gli altri casi |

| Giudizio sul movimento | Condizione |
|---|---|
| Non inferiore | limite inferiore dell'intervallo di G > −2% |
| Peggioramento oltre la tolleranza | limite superiore dell'intervallo di G < −2% |
| Non inferiorità non dimostrata | tutti gli altri casi |

- **Esito favorevole** solo con beneficio pratico stimato **e** non inferiorità: in P4 è la condizione per promuovere il
  candidato.
- Si dichiara a parte se anche l'intero intervallo di Δ sostiene il margine di 0,30°.
- Se in una replica il denominatore di G è nullo, o se il supporto dei due bracci non è identico, il confronto non è valutabile.

**Perché 0,30° e −2%.**

- 0,30° è il 2,12% di 14,16° ed è già la soglia di `b684ed12`.
- Fra bracci quasi uguali a 19.618 il MAE macro differisce di 0,02-0,07°, con semi-intervalli sugli utenti di 0,04-0,09°
  (`prove/revisori/scienza/s1_rumore_posa.out.txt`). Sono differenze fra bracci, quindi danno solo l'ordine di grandezza.
- Effetti noti per confronto: la finestra del tokenizer vale 0,157°, il lettore 0,154°, la dose da 19.618 a 49.046 vale 0,854°.
- **Il rumore fra semi del FM non è noto.** 0,30° è una soglia di rilevanza pratica, non un limite dimostrato sopra il rumore: con
  una deviazione di 0,15° per braccio, due deviazioni della differenza varrebbero 0,42°.
- Rispetto all'obiettivo dei 10°, 0,30° è circa il 7% dei 4,16° che mancano.

**Controllo dell'intervento, da scrivere prima.** Serve a distinguere «filtro usato ma inutile» da «filtro mai entrato in azione».
Le soglie di questo controllo sono proposte mie, da fissare con GPT e Simone.

- Si riportano `tanh(a)` dei due coefficienti a 49.046, con il segno, e la loro traiettoria se è registrata (sezione 8, punto D).
- **Ablazione:** si rivaluta lo stesso checkpoint SPATIAL con i due coefficienti forzati a zero. Δ_abl = MAE con coefficienti a
  zero − MAE di SPATIAL, con l'intervallo dello stesso bootstrap. Δ_abl ≥ +0,05° vuol dire che togliere il filtro peggiora la
  posa; `|Δ_abl|` < 0,05° che non la cambia.
- **Prima si controlla se il filtro è in uso.** Se `|tanh(a)|` dell'anello è sotto 0,05 e `|Δ_abl|` è sotto 0,05°, a fine
  training il filtro non risulta in uso. In questo caso, qualunque sia il giudizio sul MAE, il confronto con C0 si riporta come
  «non valutabile per l'ipotesi»: non è un nullo. Se anche le traiettorie registrate di tutti e due i coefficienti restano
  sempre sotto 0,05 in valore assoluto, l'intervento non è stato erogato in misura distinguibile dal rumore dell'ottimizzatore,
  e la differenza da C0 si legge come variabilità fra due traiettorie. La soglia 0,05 sul coefficiente è poco sopra il 99°
  percentile del solo rumore dell'ottimizzatore (0,046, se il rumore è indipendente fra i passi).
- **Se il filtro è in uso**, cioè in tutti gli altri casi, vale la tabella. La prima riga che si applica decide la lettura.

| Giudizio sul MAE contro C0 | Ablazione | Lettura |
|---|---|---|
| Danno pratico stimato | qualunque | danno con il filtro in uso, per un seme |
| qualunque altro | Δ_abl ≤ −0,05° | il modello addestrato fa meglio senza il filtro: si riporta a parte, senza lettura a favore |
| Beneficio pratico stimato | Δ_abl ≥ +0,05° | beneficio sul MAE con il filtro in uso, per un seme |
| Beneficio pratico stimato | \|Δ_abl\| < 0,05° | beneficio non attribuibile al filtro in uso a fine training |
| Inconclusivo o piccolo | Δ_abl ≥ +0,05° | il modello usa il filtro, ma un beneficio pratico rispetto a C0 non è dimostrato |
| Inconclusivo o piccolo | \|Δ_abl\| < 0,05° | filtro attivo senza effetto misurabile dell'ablazione sulla posa; beneficio pratico non dimostrato |

- «Piccolo» è il giudizio «Piccolo, con direzione risolta» della prima tabella: si riporta con il suo segno.
- Nelle ultime due righe si parla di **nullo informativo, per questa famiglia**, solo se il limite inferiore dell'intervallo di
  Δ è sopra −0,30°, cioè se l'intervallo esclude un beneficio pratico. Altrimenti la lettura è «inconclusivo, con il filtro in
  uso».
- La tabella legge solo il MAE. Propongo che l'esito sia **favorevole all'ipotesi** solo con la lettura «beneficio sul MAE con
  il filtro in uso» e con il giudizio «Non inferiore» sul movimento. Negli altri casi di beneficio pratico (filtro non in uso,
  ablazione senza effetto o a favore del modello senza filtro) i due giudizi si riportano, ma non come prova a favore
  dell'ipotesi: se promuovere comunque il candidato va deciso e scritto prima.
- DEDUZIONE: l'ablazione dice quanto il modello addestrato dipende dal filtro; da sola non dimostra che un beneficio rispetto a
  C0 venga dal filtro.

**Diagnostiche separate, senza soglie.** Per i due bracci, sullo stesso pannello:

- **Livello:** MAE con il livello corretto a posteriori per finestra e giunto (6,44° sul teacher storico) e MAE con movimento
  perfetto e livello invariato (11,62°). Le definizioni esistono già in `b684ed12`. È la diagnostica che dice se un beneficio
  viene dalla postura, come vuole l'ipotesi.
- **Avvii, ampiezza e oscillazioni in quiete:** le definizioni esistono già nella diagnostica delle traiettorie della linea 2,
  `docs/trajectory_pose_protocol_20261216.md` (commit `e3fec1c1` del 16/12, fra gli altri sul ramo `codex/pose-mae-20261221`):
  avvii cinematici abbinati entro ±10 patch, escursione su blocchi di 36 patch, quiete su blocchi di 10 patch con escursione
  vera fino a 2°. Il file non è nel ramo del candidato né su `main`; il protocollo DELTA richiama quelle definizioni
  (`docs/backbone_delta_20261217.md:31`). Il protocollo di SPATIAL le deve citare con file e commit prima dei risultati, senza
  riscriverle. Per le oscillazioni in quiete c'è un motivo specifico: un filtro che accentua il contrasto amplifica anche il
  rumore non correlato fra canali.
- **User e User-Stage separati** (13,34° e 17,98° sul teacher storico), solo descrittivi.
- **Un utente alla volta escluso:** un utente ha lo 0,29% degli angoli ma pesa 1/15 nel macro; in un confronto fra bracci simili
  toglierlo porta la differenza da +0,054° a +0,019°.

**Lettura a 19.618: solo descrittiva**, come già propone GPT. Una regola di arresto anticipato farebbe risparmiare circa 32
GPU-ore, ma vale solo se scritta prima: è una scelta di Simone, non una mia richiesta.

**Limiti da scrivere nel protocollo:** un solo seme non stabilisce un effetto dell'architettura; un esito «non distinguibile» non
dimostra l'equivalenza; un nullo riguarda questo filtro e non l'ipotesi generale; il coefficiente delle griglie non è valutato dal
primario; DELTA e SPATIAL condividono lo stesso C0.

## 8. Diagnostica prima del training

Tutte le misure si fanno **sul train**, senza guardare i 15 utenti di validazione.

**Che cosa prevede già il documento di GPT.** Sui dati di training, la quota di campioni con zero, uno o più vicini per topologia
e dataset, con e senza maschera. Nel collaudo: i due guadagni, il rapporto RMS della modifica rispetto all'ingresso, le
discontinuità ai bordi di maschera, i gradienti distribuiti con un processo di soli montaggi sparsi, la parità alla ripresa,
memoria e secondi per passo. Qui sotto dico che cosa cambiare e che cosa aggiungere.

**Che cosa non funziona nel piano attuale.** Il documento di GPT prevede di «osservare i due guadagni» nel collaudo. In un collaudo
di 544-576 passi il coefficiente non può muoversi: il learning rate è ancora in salita e l'escursione possibile è dell'ordine di
0,01 (0,008 con gradiente costante, fino a circa 0,017 con gradiente crescente). Un valore vicino a zero non direbbe nulla. Nel
collaudo va letto il **gradiente** del coefficiente, non il valore.

**A. Senza GPU, sui dati di train**

| Misura | Che cosa verifica | Atteso dalle prove sintetiche |
|---|---|---|
| Vicini disponibili sui token visibili, per dataset e per tipo di montaggio, con le maschere e il controllo di qualità veri | copertura effettiva | emg2pose con le maschere a blocchi: senza vicini 4,1-4,8%, in media 1,55-1,56 vicini su 2 (senza blocchi: 6,3 / 39,7 / 54,0% con 0, 1, 2 vicini) |
| Quote di finestre per passo dell'anello, griglie fisiche e virtuali a passo 1 e 2 | dove il filtro è spento | 0,88% a passo 2; 11,41% senza geometria |
| Correlazione fra i 16 canali in funzione della distanza sull'anello, con la coppia 15-0 a parte | che indici contigui siano elettrodi contigui, e quanto pesa il varco | nessun valore atteso |
| RMS del contrasto diviso RMS dell'ingresso, per dataset e per passo dell'anello | quanto segnale sposta il filtro a parità di coefficiente | nessun valore atteso |
| Un campione di intestazioni `.hea` di GRABMyo: rapporto fra i guadagni di canali vicini | che la differenza sia fisica | nessun valore atteso |

**B. Sui checkpoint congelati di C0 (5.000, 19.618 e 39.237), senza aggiornare i pesi.** È la misura della condizione 3.

- Si costruisce il modello SPATIAL con i pesi di C0 e i coefficienti a zero: per costruzione è C0.
- Su qualche centinaio di batch di train, con le maschere vere, si calcola per ogni batch il gradiente della perdita rispetto ai
  due coefficienti, separato per posa e ancore e per dataset o passo dell'anello.
- Si riportano media, deviazione e autocorrelazione fra batch consecutivi.
- **Come si legge.** Il rapporto fra media e deviazione dice dove arriverebbe il coefficiente
  (`prove/claude/deriva_gain.out.txt`):

| Media / deviazione del gradiente | `tanh(a)` atteso a 19.618 | `tanh(a)` atteso a 49.046 |
|---:|---:|---:|
| 0 (solo rumore), 99° percentile | 0,034 | 0,046 |
| 0,01 | 0,018 | 0,038 |
| 0,02 | 0,035 | 0,077 |
| 0,03 | 0,053 | 0,115 |
| 0,05 | 0,088 | 0,191 |
| 0,1 | 0,175 | 0,368 |
| 0,2 | 0,335 | 0,641 |

  Se il rumore è correlato fra passi la banda del solo rumore si allarga: 0,079 a 49.046 con autocorrelazione 0,5 e 0,197 con 0,9.
- **Limite della misura.** La tabella tiene fisso il gradiente lungo il training, mentre nel training vero il gradiente cambia
  con il coefficiente e con gli altri pesi. È una previsione dell'ordine di grandezza. DEDUZIONE: un gradiente medio nullo,
  anche separato per termine della perdita e per dataset, dice che al primo ordine e a pesi fermi il filtro non riduce la
  perdita di quel C0; non esclude un effetto in un training che parte da zero.
- **Non è un'inizializzazione da C0**, che il documento di GPT esclude («Mai inizializzare dal C0 già addestrato»): i pesi non
  si aggiornano e il training di SPATIAL parte comunque da zero.
- **Che cosa decidere prima di guardarla:** sotto quale rapporto non conviene spendere circa 54 GPU-ore su questa versione. La
  soglia spetta a GPT e a Simone. Dalla tabella, a 49.046: con rapporto 0,01 il coefficiente atteso (0,038) resta dentro la banda
  del solo rumore indipendente (0,046); con 0,02 (0,077) e 0,03 (0,115) la supera. Se il rumore è correlato fra passi restano
  dentro la banda anche 0,02 con autocorrelazione 0,5 (banda 0,079) e 0,05 con autocorrelazione 0,9 (0,189 contro 0,197): per
  questo va misurata anche l'autocorrelazione.
- **Sugli stessi checkpoint**, sensibilità alle maschere: scarto dei token e della posa stimata fra ingresso mascherato e completo
  a `tanh(a)` −0,3, 0 e +0,3, separando i token con 0, 1 e 2 vicini visibili.

**C. Nel collaudo GPU: solo la meccanica.** Tempi per passo, memoria, DDP su 4 GPU con un processo che riceve solo montaggi
spenti, ripresa esatta, impronta iniziale nell'ambiente di produzione. Nessuna lettura sull'efficacia.

**D. Durante il training.** Oggi il training non registra i due coefficienti né i loro gradienti (`run.py` cambia solo alle righe
312-313), e la norma registrata ogni 500 passi mette insieme tutti i parametri condivisi. Senza registrazione resterebbero solo i
valori nei checkpoint conservati, e la traiettoria non si recupera dopo. Vanno registrati `tanh(a)` dei due coefficienti e i due
gradienti prima del clip, come campi separati, per posa e per ancore.

## 9. Bloccanti: tre condizioni prima del training

Nessuna riguarda il codice del modello.

**B-1. Criteri e regola degli esiti congelati e firmati prima del training.** Il documento di GPT lo prevede («Fissare prima del
training una metrica primaria e i vincoli sul movimento») e propone il MAE macro con la non inferiorità su E_dyn. Non contiene
ancora soglie, scelta del lettore, bootstrap, regola degli esiti né uso del coefficiente. Vale la regola del progetto: le soglie
si scrivono in `docs/decisioni.md` e si committano prima di lanciare. Proposta in sezione 7, compresi il controllo
dell'intervento e la portata di un nullo.

**B-2. C0 a 49.046 passi.** Senza quel punto il confronto primario non si può leggere. Il documento di GPT lo riconosce: «Il
successo dipende da un C0 verificato a dose uguale».

- **Stato alle 10:49 del 29/12.** Il registro (`b2ffbd70`) dice che C0 ha superato il controllo a 39.237 e che «CN, CR e 39.237
  → 49.046 restano sospesi: serve una decisione di Simone, su proposta di GPT».
- **Stato alle 12:06.** Sul ramo `codex/contrastive-target-windows-20261118` GPT ha pubblicato il pacchetto delle cinque
  continuazioni a 49.046, fra cui C0 da 39.237 (commit `79077c9f`). L'ho letto durante questa review per lo stato, senza
  rivederlo. In `docs/decisioni.md` di quel commit GPT registra il mandato di Simone: «ok allora fai preparare alla chat 3 le
  continuazioni di C0, CN e CR a 49k con relativo preventivo e lanciala». Il pacchetto è in stato `REVIEW_REQUIRED`: si esegue
  dopo una review indipendente, e i suoi documenti non riportano invii. Per C0 prevede 9.809 aggiornamenti, 11,395 GPU-ore
  stimate sui tempi effettivi e 22 richieste, con avvio prima del 05/01/2027 alle 18:00.
- **Che cosa resta per SPATIAL.** L'impegno a produrre il riferimento c'è; il riferimento non ancora. Prima del training serve
  che quel pacchetto abbia superato la sua review e che il calendario di SPATIAL sia scritto insieme al suo. Il punto di C0 serve
  prima della lettura del confronto, non prima dell'invio di SPATIAL. Se C0 non arriva in fondo il confronto primario non si
  legge: il primo tentativo oltre 19.618 era fallito (job 110748) ed è servito un recupero.
- Mancano 9.809 passi. La mia stima era circa 2,7 ore di calcolo e 10,8 GPU-ore a 0,990 s per passo su 4 GPU; quella del
  pacchetto di GPT comprende i costi fissi.
- Lo stesso punto serve anche al confronto DELTA.
- **Calendario.** Il registro `b2ffbd70` dice che il conto del progetto scade il 07/01/2027 e che C0 ha aspettato in coda
  23 h 33. SPATIAL a 49.046 richiede circa 13,5 ore di calcolo e 54 GPU-ore, e prima servono il pacchetto operativo, il collaudo
  e le condizioni 1 e 3. Nella decisione di lancio serve l'ultima data utile, con la precedenza a C0. Se il tempo non basta,
  meglio non avviare SPATIAL che lasciarlo a metà. Eventuali proroghe del conto non le ho verificate.

**B-3. Una misura che dica se il training userà il filtro, prima della spesa.** È la misura B della sezione 8, al posto
dell'osservazione dei coefficienti nel collaudo. Costa poco rispetto alle 54 GPU-ore del training (stima mia, senza un calcolo:
meno di una GPU-ora; il preventivo spetta a GPT) e ha due esiti utili:

- gradiente coerente: il training ha senso e si ha un ordine di grandezza del coefficiente atteso;
- gradiente indistinguibile dal rumore: DEDUZIONE, è probabile che questa versione del filtro resti spenta, e conviene valutare
  una variante più espressiva prima di spendere il training.

Se Simone preferisce lanciare senza questa misura, la conseguenza è nota: resta possibile l'esito «filtro non in uso»
(sezione 7), che non permette conclusioni. In quel caso diventa indispensabile anche la registrazione dei coefficienti;
l'ablazione serve comunque (sezione 7).

## 10. Miglioramenti consigliati

Non richiedono un nuovo giro di review del codice del modello, salvo il caso descritto al punto 3.

**Prima del training** (il punto 1 dopo non si recupera; i punti 2 e 3 possono cambiare la decisione):

1. **Registrare i due coefficienti e i loro gradienti** (sezione 8, punto D). Tocca `run.py`: va fatta in una modifica separata,
   verificando che le metriche dei modelli senza filtro restino identiche.
2. **Aggiungere i test proposti** (`prove/revisori/test/test_lacune_spatial.py`), a partire da quello sull'ultima patch intera e
   da quello sullo spostamento delle righe dentro `encode()`.
3. **Misure A della sezione 8**, in particolare la correlazione fra canali con la coppia 15-0 e le intestazioni di GRABMyo. Se la
   coppia 15-0 si comporta in modo diverso dalle altre coppie contigue, decidere prima del training se aprire l'anello per il
   filtro. Aprirlo cambierebbe il codice del filtro o la geometria del montaggio: sarebbe un candidato diverso, e quella modifica
   andrebbe verificata di nuovo.

**Nel protocollo, come limiti dichiarati:**

4. Si prova un'accentuazione limitata del contrasto, non la differenza pura fra elettrodi.
5. Un solo coefficiente per anelli da 22,5° a 90° e per tutti i dataset; il suo valore finale non si legge come prova a favore o
   contro su emg2pose.
6. Il coefficiente delle griglie non riceve gradiente dalla posa: la parte griglia è descrittiva.
7. Sottogriglie a passo 2 spente (0,88% delle finestre); convenzione diversa fra anelli e griglie; media sui vicini disponibili.
8. Canali di emg2pose già differenziali; varco fra i canali 15 e 0; canali quasi muti di DB10; guadagni di GRABMyo.
9. Operatore diverso fra training mascherato e valutazione completa; segno del coefficiente da riportare.

**Nel pacchetto operativo di GPT:**

10. Controllo SPATIAL con 271 tensori e confronto per nome. Oggi i numeri fissi stanno, fra gli altri, in
    `ddp_layout.py:116,157`, `backbone_delta_gate.py:32,163`, `backbone_delta_jobs.py:43,72`, `backbone_delta_train.py:149`,
    `contrastive_extension_jobs.py:134` e `contrastive_long_evidence.py:113`.
11. Un caricatore unico per C0 e SPATIAL a 49.046 che tolga il proiettore contrastivo e verifichi bandiera, coefficienti e
    impronta. Gli strumenti attuali accettano solo altri bracci, altre ricette o altre dosi: `eval19618_extract` accetta C0 ma
    solo a 19.618, `pose_slot_extract` solo i modelli B e R3c, `consolidation_long_common` solo la ricetta T100-G.
12. Stessa disposizione dei dati di C0: 4 processi, 6 worker, segmento 1200, batch 32; se possibile gli stessi punti di riavvio
    (5.000, 19.618, 39.237). Confronto della sequenza degli esempi fra C0 e SPATIAL a quei punti.
13. Impronta di inizializzazione verificata su Leonardo: GPT segnala che quella del Mac non coincide con la coorte storica.
14. Nel collaudo, DDP su 4 GPU con un processo di soli montaggi spenti, ripresa esatta, memoria e tempi.

**Nel documento di GPT:** aggiornare il conteggio dei casi superati da 372 a 375.

## 11. Ipotesi future

Non servono per questo confronto. Le voci 6 e 7 e «un coefficiente per dataset» vengono dai rilievi dei revisori
(`prove/revisori/esiti_workflow_leggibili.txt`) e non sono discusse nelle sezioni precedenti.

1. **Un coefficiente per passo dell'anello.** Toglie il compromesso fra bracciali e fasce. Da considerare subito se la misura B
   mostra gradienti di segno diverso fra passi.
2. **Un coefficiente per filtro temporale**, sulle 64 uscite del banco prima della GELU (128 parametri). Da considerare se la
   misura B, ripetuta per filtro, mostra segni diversi fra bande.
3. **Seconda vista con proiezione a zero** (24.576 parametri): è la variante il cui nullo sarebbe molto più informativo
   sull'ipotesi generale. Il costo va misurato.
4. **Filtri direzionali:** solo dopo aver firmato verso e orientamento dei canali del bracciale Meta e la convenzione fra polso
   destro e sinistro.
5. **Denominatore fisso** nella media dei vicini: guadagno piccolo (0,1-7,1% sui token dopo la GELU, misurato sull'anello di
   emg2pose).
6. **Tolleranza più larga sulla distanza** (oggi 1e-5): serve solo per montaggi futuri con angoli misurati o arrotondati. Nessuno
   dei 17 dataset è in questo caso.
7. **Sonda su C0 congelato:** verificare su utenti di train tenuti fuori se il contrasto prima della GELU riduce il residuo della
   posa oltre ai token esistenti. Facoltativa.
8. **Un secondo seme per i due bracci,** prima di adottare un eventuale beneficio: circa 54 GPU-ore per braccio.

Sconsigliate: matrice libera per montaggio, canali bipolari virtuali fissi, un coefficiente per dataset (codifica l'identità del
dataset).

## 12. Che cosa non ho verificato

- GPU, CUDA, bf16 su GPU, DDP con NCCL a 4 processi.
- Dati EMG reali, file reali dei montaggi, intestazioni reali di GRABMyo, campo `rvq` del manifest del training.
- Comportamento su pesi addestrati: tutte le misure sono all'inizializzazione o su modelli giocattolo.
- Effetto sul MAE della posa.
- Stato di Leonardo e di C0 oltre il registro del 29/12 alle 10:49 e il pacchetto di GPT delle 12:06 (`79077c9f`), che ho letto
  senza rivederlo; eventuali proroghe del conto.
- Le fonti sul bracciale Meta sono raccolte e non firmate.
- Le definizioni di avvii, ampiezza e quiete della linea 2 (`e3fec1c1`): le ho lette, non ho verificato il codice che le calcola.
- Pacchetto operativo, preventivo e collaudo: non esistono ancora e non sono oggetto di questa review.

## 13. Come è stata fatta la review

- **Sei revisori automatici**, uno per area (ordine delle operazioni, maschere, geometria, test, parità, scienza), e **tre
  verificatori** con il compito di confutarne i rilievi: 73 rilievi, di cui 54 confermati, 19 confermati in parte e 0 confutati,
  più 7 rilievi nuovi dei verificatori. Le correzioni dei verificatori sono già nel testo sopra. Elenco completo in
  `prove/revisori/esiti_workflow_leggibili.txt`.
- **Miei controlli diretti:** suite mirata e suite completa; matrice del filtro, sottogriglie, parità, fuga e soli sparsi
  (`prove/claude/verifica_claude.py`); simulazione del coefficiente (`prove/claude/deriva_gain.py`); rilettura delle righe di
  codice citate.
- **Fonti sul bracciale Meta** raccolte da un agente di sola lettura (`prove/claude/factcheck_bracciale_meta.md`).
- **Rilettura** di questo documento contro le prove, prima della pubblicazione, da parte di lettori indipendenti in sola
  lettura. Primo giro: 566 affermazioni controllate, 41 rilievi di cui 6 bloccanti, tutti trattati. Secondo giro, sul testo
  corretto: 772 affermazioni controllate e 20 rilievi nuovi, di cui 1 bloccante (la regola di lettura dell'ablazione, riscritta
  nella sezione 7), tutti trattati. Delle 45 verifiche del secondo giro sul trattamento dei rilievi del primo, 41 dicono
  «risolto», 1 «risolto con un nuovo problema», poi trattato, e 3 riguardano l'ora della rilettura della punta del ramo,
  scritta all'ultimo controllo. Controllo finale, mirato alle parti riscritte dopo il secondo giro: 394 affermazioni
  controllate e 6 rilievi minori, nessuno bloccante, tutti trattati; le 24 combinazioni della regola di lettura dell'ablazione
  hanno una sola lettura. L'aggiornamento su C0 delle 12:06 è entrato dopo questo controllo: l'ho verificato io sul commit
  `79077c9f`. Esiti in `prove/rilettura/`.
