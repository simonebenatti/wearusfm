# SPATIAL: validità scientifica, criteri, diagnostiche (domande 1, 7, 8)

Candidato 46f85e29, base 505a893a. Etichette: FATTO (con prova), DEDUZIONE, IPOTESI. Script e uscite in questa cartella:
`s1_rumore_posa` (metriche pubblicate) e `s2_gain_espressivita` (segnali sintetici).

## Giudizio
L'intervento è pulito e un esito **positivo** sarebbe leggibile. Un esito **nullo** direbbe poco sull'ipotesi generale «servono differenze
con segno prima di GELU»: limiterebbe solo questo filtro a due numeri. Prima del training vanno fissati i criteri (bloccante).
La scelta della variante è una decisione consigliata: il costo è circa lo stesso per 2 o 24.576 parametri.

## 1. Espressività
- FATTO. y=(1+t)x−t·m. Sull'anello il modo k ha guadagno H(k)=1+t(1−cos(2πk/n)): il modo comune resta 1, il modo alternato arriva al massimo a 3.
  Il modello non può quindi produrre una derivazione che cancella il modo comune. A t=+0,5 su 16 elettrodi il modo k=1 cambia del 3,8%,
  su 8 del 14,6%, su 4 del 50%: lo stesso gain è un filtro diverso su anelli diversi (s2, b).
- FATTO. Senza maschera il filtro commuta col frontend lineare (errore relativo 3,7e-8; s2, c). Si può quindi agire sulle 64 feature prima di GELU,
  con un gain per filtro, a costo simile. Con la maschera i cambi di disponibilità dentro la finestra di 100 ms rompono l'uguaglianza.
- FATTO su segnali sintetici, tokenizer all'inizializzazione. Una ridge legge il contrasto con segno DOPO GELU, da canale e due vicini,
  con R² 0,62–0,89 nello stesso istante (s2, e). GELU quindi non cancella l'informazione. L'encoder locale riceve proprio quei vicini.
  DEDUZIONE: il filtro è soprattutto un aiuto induttivo, non informazione nuova. Non è una misura sul modello addestrato né su EMG reale.
- FATTO. I canali di emg2pose ed emg2qwerty sono già differenziali (`ingest/emg2pose.py:119`, `emg2qwerty.py:109`, `fatti_da_verificare.md` riga 20).
  Il filtro è quindi una seconda differenza, lungo la circonferenza. L'argomento «passare da monopolare a differenziale» non vale per la posa.
  Numerazione e orientamento dei canali sul polso risultano «Non trovato» nella stessa riga.
- FATTO. La posa esiste solo su emg2pose, un anello (`emg2pose.py:127`): il gain di griglia non riceve gradiente diretto dalla posa.
  Le griglie (hyser, csl_hdemg, capgmyo) sono il 7,7% delle quote in config.

### Che cosa concludere
| Esito | Lettura ammessa | Lettura non ammessa |
|---|---|---|
| gain circa 0, MAE invariato | questo contrasto isotropo non è richiesto dalla loss lungo questa traiettoria | «la geometria non serve» |
| gain chiaramente ≠ 0, MAE invariato | la loss lo usa (forse per le ancore o per emg2qwerty), ma la posa non ne trae beneficio misurabile | «il filtro è inutile per ogni compito» |
| MAE migliore oltre soglia, gain ≠ 0 e ablazione che peggiora | candidato da confermare con un secondo seme | «effetto stabile fra semi» |
| MAE migliore, gain circa 0 | sospetto di sola divergenza della traiettoria | attribuzione al filtro |

### Alternative (parametri calcolati dalle dimensioni: 64 filtri, dim 384)
| Variante | Parametri | Parità a zero | Costo | Rischio |
|---|---:|---|---|---|
| attuale | 2 | sì | minimo | nullo poco informativo |
| (i) orientata: 2 vicini anello + 4 griglia | 6 | sì | minimo | IPOTESI: il verso si specchia fra braccio destro e sinistro; orientamento del bracciale non trovato |
| (ii) isotropa per filtro | 128 | sì | minimo | bordi di maschera da definire |
| (ii-bis) orientata per filtro | 384 | sì | minimo | come (i) |
| **(iii) seconda vista: token + W·GELU(contrasto), W=0** | **24.576** (49.152 con W separati) | **sì**, schema già usato da `logsquare_weight` | piccolo | più capacità generica; serve il controllo |
| (iv) bipolari fissi come canali virtuali | 0 | no | fino al doppio dei token locali | cambia identità, maschere, Perceiver; emg2pose è già bipolare |
| (v) alfa·x+beta·contrasto | 4 | sì con alfa=1+delta | minimo | alfa cambia anche la scala in GELU; col decay 0,05 un alfa nudo tende a 0 (fattore 0,81 a fine corsa) |
| (vi) gain per passo | pochi | sì | minimo | utile. Per dataset invece no: codifica l'identità e non si trasferisce |

Variante minima consigliata: **(iii)**. Conserva la vista originale, aggiunge la differenza con segno, lascia pesi diversi per filtro.
Un nullo con W diverso da zero e contrasto usato sarebbe una prova molto più forte contro l'ipotesi. Se si vuole restare vicini al codice attuale: (ii).
Avvertenza interna: il ramo log-quadratico, anch'esso 64→384 a zero, non ha mosso la posa (E_dyn +0,0007 [−0,0012; +0,0027], `decisioni.md:7755-7758`).

### TEMPONet
FATTO. Il primo strato è `Conv1d(16 canali, 16, kernel 3)` con pesi con segno liberi (`model/temponet.py`, repository). Sullo stesso pannello:
15,78° (grezza) e 15,54° (EMA) contro 14,16° del FM; E_dyn 0,948 e 0,877 contro 0,779; FM migliore in 15 utenti su 15.
Sul test ufficiale: 14,55 / 17,67 / 17,60°. DEDUZIONE: il mescolamento precoce non basta. Non lo confuta: TEMPONet ha 71.412 parametri, 128 ms
di contesto e nessun pretraining. È evidenza debole, leggermente sfavorevole all'aspettativa di un effetto grande.

## 2. Rumore e criteri
Bootstrap come b684ed12 (10.000, PCG64, seme 20261221). MAE macro, ridge, 15 utenti, tutte le finestre (s1).

| Coppia | ΔMAE (°) | IC95% utenti | G su E_dyn |
|---|---:|---:|---:|
| CN−C0, 19.618 | +0,074 | [−0,008; +0,145] | +0,27% |
| CR−C0, 19.618 | +0,020 | [−0,022; +0,066] | +0,22% |
| CN−CR, 19.618 | +0,054 | [−0,039; +0,140] | +0,05% |
| C0−T100-G storico, 19.618 | +0,054 | [−0,019; +0,143] | −0,43% |
| T25-L−T100-L, 19.618 | +0,157 | [+0,090; +0,227] | −1,02% |
| 300M−30M, 49.046 | −0,042 | [−0,115; +0,047] | +1,11% |
| dose 49.046−19.618 | −0,854 | [−1,049; −0,661] | +6,32% |

- FATTO. Fra i quattro contrasti C0/CN/CR/storico: RMS 0,054°, massimo 0,074°. Allargando a tokenizer e 300M: RMS 0,071°, massimo 0,157°.
  Semi-IC95 sugli utenti: 0,04–0,10°. Questi valori mescolano effetto dei bracci e divergenza: sono un ordine di grandezza, non una deviazione fra semi.
- FATTO. Unici semi multipli trovati sulla posa: TEMPONet, L1 14,57 ± 0,02° (User, 3 semi); deviazione dei Δ 0,033–0,037°. Non si trasferisce al FM.
- FATTO. Il recupero di C0 riproduce la corsa fallita nei 13.798 passi comuni (429 grandezze su 437 identiche; b2ffbd70). A pari seme il rumore
  di calcolo è quasi nullo, ma ogni perturbazione cambia la traiettoria: resta il rumore fra semi, ignoto.
- FATTO. Un utente ha lo 0,29% degli angoli e il 6,67% del peso nel macro: serve l'esclusione di un utente alla volta come sensibilità.

### Regola proposta (allineata a b684ed12, `decisioni.md:7107-7109` del ramo pose-mae)
Testa di posa nativa, teacher EMA, 49.046 contro C0 a 49.046, pannello P1 (16.647 finestre, [6,154)). Δ=SPATIAL−C0, G=100(1−E_dyn/E_dyn C0).
1. **Migliore**: Δ ≤ −0,30° (2,1% di 14,16°), limite superiore IC95 < 0, limite inferiore di G > −2%.
2. **Peggiore**: Δ ≥ +0,30° con limite inferiore > 0, oppure limite superiore di G < −2%.
3. **Non distinguibile**: tutto il resto. Se l'IC sta da un lato di zero ma |Δ|<0,30°, scrivere «piccolo con direzione», senza promuovere:
   sotto circa 0,15° è dentro lo scarto già visto fra bracci quasi uguali. Se Δ passa ma G no: «compromesso», nessuna promozione.
4. Il 2% resta anche come soglia storica di beneficio su E_dyn (`decisioni.md:6964`), qui solo secondaria.
5. **19.618**: nessuna decisione su efficacia. Ammesse solo regole tecniche scritte prima. Opzione di arresto per futilità: entrambi |a|<0,05
   e ablazione t=0 con |ΔMAE|<0,05°. Risparmio circa 32 GPU-ore (29.428 passi × 0,99 s × 4 GPU). È una scelta di Simone/GPT.
6. **Gain**: non cambia l'esito, ne qualifica l'attribuzione. Per attribuire il guadagno al filtro servono |a_anello| ≥ 0,05 e peggioramento con t=0.
7. Un «migliore» porta a un secondo seme per entrambi i bracci (circa 2 × 54 GPU-ore), non all'adozione.
8. DELTA e SPATIAL condividono lo stesso C0: i due esiti sono correlati e i confronti sono multipli. DELTA ha primario E_dyn, SPATIAL il MAE: dichiararlo.

**Con un solo seme non si può concludere** che l'effetto sia dell'architettura in generale, che valga per altri semi, che un nullo sia equivalenza,
né che valga sul test ufficiale. L'IC sugli utenti è condizionato ai due checkpoint.

## 3. Diagnostiche prima del training
Le soglie numeriche di questa sezione (20%, 0,1, 2 volte, 0,5%, +5%) sono proposte mie, da fissare prima di misurare.
Zero GPU:
1. Copertura 0/1/2+ vicini per dataset, topologia, passo, derivazione, con e senza maschera. Già ottenuto col generatore vero sull'anello da 16:
   6,1 / 40,0 / 53,9% dei token visibili; 10,8% delle coppie contigue cambia numero di vicini (s2, d). In inferenza è 100% a 2: studente e teacher
   vedono filtri diversi. Cambia decisione se su un dataset di griglia la copertura con almeno un vicino è sotto il 20%: gain di griglia non interpretabile.
2. Correlazione fra vicini r1, r2 e RMS(contrasto)/RMS(x) per dataset, sul train. Con due vicini il rapporto è √(1+(1+r2)/2−2r1), con uno √(2−2r1):
   a r1=0,8 e r2=0,6 vale 0,45 e 0,63. Sotto circa 0,1 su emg2pose anche t=0,5 sposta l'ingresso di meno del 5%: scegliere un'altra variante.
3. Sensibilità alla maschera: feature del contrasto mascherato contro completo, a t=±0,5, separando bordi e interno. Se ai bordi l'errore supera
   quello di C0 di oltre 2 volte, richiedere due vicini o normalizzare.
4. Sonda a costo basso sul C0 congelato: il contrasto pre-GELU aggiunto ai token predice il residuo della posa su utenti di train tenuti fuori? Se il guadagno
   è sotto lo 0,5% di MSE in tutte le configurazioni, il training completo parte con attesa bassa. Le feature si estraggono su CPU o con poca GPU.

Collaudo GPU:
5. Gradiente del solo gain, anello e griglia, separato per posa, ancore e dataset: media/deviazione su almeno 200 batch. Oggi le norme condivise
   appiattiscono tutto il tokenizer (`training/run.py:717-731`) e nessuna metrica registra il gain.
   Con AdamW vero e gradiente di puro rumore |a| ha deviazione 0,013 a 19.618 e 0,018 a 49.046; con media/sd=0,03 arriva a 0,12, con 0,1 a 0,39.
   Sotto media/sd 0,01 il gain finale resta entro circa 2 deviazioni: nullo prevedibile.
6. Evoluzione del gain. ATTENZIONE: nei 576 passi del benchmark la somma dei LR è 0,0085, quindi |a| non può superare circa 0,01.
   Un gain vicino a zero nel collaudo è garantito e non dice nulla. Si guarda il gradiente, non il valore.
7. Costo per passo e memoria contro C0 (0,990 s per passo nel recupero): fermarsi a oltre +5% di tempo; ripresa bit-identica e DDP.
Nel training: registrare i due gain e i loro gradienti a ogni riga (oggi resterebbero solo i checkpoint conservati).
In valutazione: t reale, t=0, t dimezzato, sullo stesso checkpoint. Con co-adattamento l'ablazione misura l'uso, non il beneficio causale di averlo allenato.

## Prerequisito
C0 a 49.046 non esiste ancora nelle fonti lette: il 29/12 è chiusa la fase a 39.237 (b2ffbd70). Senza C0 a pari dose non c'è confronto.

## Non verificato
Vedi l'oggetto strutturato. In particolare: nessun dato EMG reale, nessuna misura del rumore fra semi del FM sulla posa.
