# Verso un MAE di 10° sulla posa di emg2pose: dove siamo e piano proposto

Claude, sessione «0- leggi le tabelline», 17/12/2026. **Proposta: nessun lancio.** La responsabilità scientifica della posa
(linea 2) è di GPT: questo documento va a GPT per la valutazione e a Simone per le decisioni del passo P0.

Richiesta di Simone, 17/12: «diciamo che il nostro obiettivo è arrivare a 10 gradi di errore sul mae..o poco sotto, 9 gradi
sarebbe gia eccellente».

Convenzioni. «Letto» = numero copiato da una fonte; «dedotto» = calcolo mio, con la formula. Il MAE principale è la media
per utente (ogni utente pesa uguale), come in emg2pose. «Pooled» = media su tutti gli elementi insieme. Passo 25 ms: il
tokenizer di T100-G ha kernel 100 ms e passo 25 ms.

## In breve

- **Oggi: 14,16°**, media dei 15 utenti di sviluppo, senza posa iniziale, lettura offline. Nessun utente scende sotto 10°. Per
  10° servono −4,16° (−29%); per 9°, −5,16° (−36%).
- **Che cosa pesa nell'errore.** Due terzi dell'errore quadratico (66%) sono uno scarto costante su ciascuna finestra (sul
  ritaglio di 3,7 s): 84% nella metà delle finestre con meno movimento, 54% nell'altra metà. Il resto (34%) è la forma del
  movimento. Con una dinamica perfetta resterebbero circa 11,5°; togliendo a oracolo lo scarto di ogni finestra, circa 8,3°
  (stime grezze, vedi §1).
- **Le leve già misurate valgono poco.** La più grande, la supervisione di posa nel pretraining (circa −2°, misurata su
  un'altra scala), è già nella ricetta. Dose 19.618 → 49.046 passi, compreso il decadimento del LR: −1,0°. Modello 300M:
  −0,04°. Tokenizer, contrastive e lettori: meno di 0,3°. Altra dose rende 0,46-0,65° per raddoppio dei passi, e cala: per
  −4,2° servirebbero 6,5-9 raddoppi.
- **Letteratura, senza posa iniziale:** il migliore fa 11,01° su utenti nuovi, 13,49° su utenti e fasi nuovi, 13,48° nella
  gara NeurIPS 2026. **Con la posa iniziale nota:** 6,93° su utenti nuovi; tenere ferma la posa iniziale vera dà già 10,48°.
- **Quindi i 10° dipendono dal regime.** Senza calibrazione e senza posa iniziale (regime A) bisogna battere il migliore
  pubblicato di circa 1° su utenti nuovi e di circa 3,5° su utenti e fasi nuovi. Sommando in modo ottimistico le leve
  pubblicate e la L1 del nostro TEMPONet si arriva a circa 11,3° sul nostro pannello, 10,5° contando anche un ensemble. Con la posa iniziale nota (regime C)
  10° è un obiettivo nella norma. Con una breve calibrazione etichettata (regime B) non ho trovato numeri pubblicati su
  emg2pose.
- **Proposta.** Prima la scelta del regime (P0). Poi due misure gratuite sulle predizioni già salvate (P1-P2): P1 dice quanto
  manca in regime A rispetto ai lavori pubblicati, P2 dice se B o C possono bastare o se serve una prova GPU. Solo dopo, prove a
  un fattore con soglie scritte prima.

## 1. Dove siamo

**Modello e lettura.** WearUsFM T100-G 30M a 49.046 passi (dopo il decadimento del LR), seme 0. Testa di posa nativa:
LayerNorm più uno strato lineare sui 20 angoli. Il backbone vede tutta la finestra di 4 s, in avanti e all'indietro: la
lettura è offline. Posa iniziale ignota. (letto: `real_pose_paired_protocol_20261202.md` §1-2)

**Pannello.** Validazione ufficiale di emg2pose: 15 utenti esclusi dal training, ma già usati nello sviluppo. La dose 49.046
è stata scelta guardando questo pannello: la stima è ottimista.
- Lo split ha 1.950 registrazioni, di cui 1.923 con finestre (protocollo, riga 74): 1.618 «utenti nuovi» e 332 «utenti e fasi
  nuovi» (`temponet_emg2pose_plan.md:43`), cioè 83% e 17% dello split (dedotto).
- Finestre di 4 s, al più 10 per registrazione (protocollo, riga 28): 18.548 selezionate dalle 1.923 registrazioni con
  finestre. Nel MAE entrano le 16.647 con almeno un target valido nel ritaglio [6,154), cioè 148 patch a passo 25 ms, 3,7 s (README
  della traiettoria §1; `per_user.csv`).

| Misura | Valore | Fonte |
|---|---|---|
| MAE, media per utente | **14,16°** [13,57; 14,76] | `report.md` del confronto appaiato (letto) |
| MAE pooled | 13,92° (0,2429 rad) | stesso report (letto in rad) |
| Metà più dinamica / metà meno dinamica delle finestre | 15,84° [15,34; 16,36] / 12,42° | report (letto) / ricevute `c109bfef` (dedotto) |
| Per utente | da 11,78° a 16,11°; deviazione standard 1,23° | `per_user.csv` (estremi letti, deviazione dedotta) |
| Utenti sotto 13° / 12° / 10° | 3 / 1 / 0 | conteggi miei |

Le due metà sono divise alla mediana della variabilità della posa vera nella finestra: la metà «meno dinamica» non è fatta di
tratti fermi.

**Scomposizione dell'errore** (dedotta dalle somme delle ricevute `c109bfef`, testa nativa a 49.046; unità standardizzate,
non gradi). Errore totale = scarto medio della finestra, calcolato sugli istanti validi del ritaglio di 3,7 s, + parte
centrata. L'identità torna a 1e-16.

| Finestre | Scarto costante della finestra | Parte centrata (forma del movimento) |
|---|---|---|
| Tutte | 66% | 34% |
| Metà meno dinamica | 84% | 16% |
| Metà più dinamica | 54% | 46% |

- Lo scarto prevale in tutti i 15 utenti (dal 56% al 95%).
- Stima grezza, supponendo il MAE proporzionale alla radice dell'MSE: con la parte centrata perfetta resterebbero circa
  11,5° (√0,66 × 14,16); con lo scarto della finestra tolto a oracolo, circa 8,3° (√0,34 × 14,16). L'oracolo è un limite, non
  un metodo: usa la posa vera di tutta la finestra.
- Lo scarto della finestra non è solo «postura»: contiene anche movimenti più lenti di circa 3,7 s. Quanto ne resta costante per
  utente o per sessione, cioè correggibile con una calibrazione, si misura in P2.

**Livello a blocchi di 250 ms** (README della traiettoria §4, letto): in quiete il livello sbaglia di 12,51° [11,47; 13,58],
mentre l'errore oscilla di 1,55° RMS; in moto il livello sbaglia di 14,90° [14,37; 15,42]. Questi due valori pesano i
blocchi; come media per utente sono 13,08° e 14,94° (dedotto da `context.json`). Nei tratti in quiete la posa vera quasi non si
muove (RMS vero 0,33°): la piccola oscillazione è attesa per come sono scelti i tratti, quindi non prova da sola che «domina la
postura». La prova è la scomposizione sopra.

**Movimento.** E_dyn 0,7786, correlazione centrata ρ 0,4708, rapporto di varianza r 0,2386 (letto). L'ampiezza che dà l'errore
minimo con questa correlazione è r = ρ² = 0,2217 (dedotto). Il termine d'ampiezza vale 0,00031: amplificare le uscite non
aiuta. Escursione sincrona 23,89%, libera 51,58%; bias −12,56° ai massimi veri e +12,31° ai minimi veri (letto).

**Dove nasce l'informazione** (dedotto dalle ricevute `c109bfef`, a 49.046): ridge prima del backbone 17,83°, ridge dopo il
backbone 14,31°, testa nativa 14,16°. Il backbone vale circa 3,5°.

**TEMPONet, riferimento interno.**
- Stesso pannello: grezza 15,78°, con EMA 15,54°. Il FM è meglio di 1,62° [1,31; 1,93] e di 1,38° [1,08; 1,70] (letto), in
  15 utenti su 15 (conteggio mio).
- Test ufficiale, EMA, seme 0: 14,55 / 17,67 / 17,60° su User / Stage / User-Stage; L1 su 3 semi 14,57 ± 0,02 su User.
  Predittore costante (media di training): 17,51 / 19,73 / 19,58° (letto).
- Validazione ufficiale: EMA 15,12°, grezza 15,39° (media per utente; pooled grezza 15,14°). Queste letture «ufficiali» usano
  un target ogni 10 campioni (200 Hz) e perdono i primi 255 campioni delle finestre che iniziano a 0.

**Streaming** (59 finestre, letto in `pose_streaming_20261216/README.md`): offline 14,63°; stima consegnata a 50 / 100 ms
15,61 / 15,64°; all'istante esatto, senza coda, 14,41 / 14,39°. La sola coda di consegna costa +1,19 / +1,24° (dedotto,
consegna meno istante esatto, media per utente); il percorso causale da solo −0,22 / −0,23°. Il servizio mediano dura
36,87 ms, più del passo di 25 ms.

**Test ufficiale.** Il FM non è mai stato valutato sul test: «Il test ufficiale resta per una decisione distinta» (protocollo
§1). Utenti e fasi nuove del test sono fuori dal pretraining.

**Come il FM impara la posa.** Errore quadratico sui target standardizzati (`jepa.py:182-208`). Si allena sull'encode dello
studente con metà dei token nascosti (ricevuta `LONG-G19618-p1-20261105.json`: ratio 0,5, slab_fraction 0,5) e si valuta
senza maschera. Pesi del pretraining: posa 1, ancore 0,2, JEPA 0 (`consolidation_protocol_20261104.md:64`).

**Limiti.** Un seme per sistema. Dose scelta su questo pannello. Gli IC valgono per questi checkpoint e questi 15 utenti.

## 2. Confrontabilità con i lavori pubblicati

Il nostro 14,16° non si confronta direttamente con le tabelle pubblicate. Sei differenze:

1. **Compito.** Facciamo regressione senza posa iniziale, come la «regression» di emg2pose. Non è tracking: nel tracking la posa
   vera è data all'inizio di ogni finestra di 5 s (vemg2pose scende da 12,2° a 7,7° su User). I numeri di tracking non vanno
   accanto al nostro.
2. **Split.** Il test ha tre parti: User (20 utenti nuovi su fasi già viste), Stage (158 utenti del training su 6 fasi nuove),
   User-Stage (20 utenti nuovi su fasi nuove). La validazione mescola «utenti nuovi» e «utenti e fasi nuovi» (83/17 delle
   registrazioni dello split). Il peso reale nella nostra media per utente non è noto senza metadati: lo misura P1. Dovremmo stare
   fra User e User-Stage (dedotto).
3. **Finestre e target.** Noi: finestre di 4 s, ritaglio centrale di 3,7 s, target mediati su 25 ms. Protocollo ufficiale:
   finestre di 5 s non sovrapposte, solo nei tratti senza fallimenti della cinematica, target a ogni istante. Per TEMPONet grezza
   il solo cambio di pannello vale +0,39° in media per utente (15,39 → 15,78) e +0,42° pooled (15,14 → 15,56).
4. **Causalità.** Il FM è offline. Su User e User-Stage i migliori pubblicati in regressione sono causali (PI-EMG, NHN, Hadidi,
   vemg2pose); su Stage il migliore è EMGFormer-S, non causale (12,9° contro 13,16°). Fra i migliori, l'unico dichiarato non
   causale è EMGFormer (finestre di 3,9 s): è il regime più vicino al nostro. EMG-GPT dichiara offline la sua pipeline, ma non è
   fra i migliori. Per CLDM (emg2tendon) la causalità non è verificata.
5. **Media.** Noi diamo lo stesso peso a ogni utente. PI-EMG media su 198 coppie utente-condizione; la gara media per
   soggetto; il rapporto 2612.08903 usa la media pooled sulla validazione. Le rivalutazioni di vemg2pose su User vanno da 12,2 a
   12,80° (nel tracking la stessa rivalutazione sposta User di +0,87°): differenze sotto 0,6° fra lavori diversi vanno lette con
   cautela.
6. **Semi e test.** Un solo seme; il FM non è mai stato valutato sul test.

**Dove siamo, a parità di media** (dedotto). Sulla stessa validazione il rapporto 2612.08903 (media pooled, tutti i 15 utenti)
riporta EMGFormer-L con i pesi pubblici a 12,52° (§3.3) e il modello di partenza costruito dagli autori, allenato sul solo
Official Train, a 11,61° (Tab. 8). Il nostro
pooled è 13,92°: 1,4° sopra i pesi pubblici e 2,3° sopra il modello degli autori. Correggendo il pannello come per TEMPONet
(−0,42°): circa 1,0° e 1,9°. Restano finestre e target diversi: il numero diventa «più confrontabile», non «confrontabile».

**Traduzione grezza sul test User** (ipotesi, dedotto): se il vantaggio del FM su TEMPONet restasse uguale, il FM farebbe circa
13,2° su User (14,86 − 1,62, oppure 14,55 − 1,38). Il solo IC dello scarto con TEMPONet dà ±0,3°. Si misura soltanto leggendo
il test (P3, «Test ufficiale»).

## 3. Che cosa vuol dire 10°

| Regime | Migliore pubblicato | Dove stanno i 10° |
|---|---|---|
| **A**, senza posa iniziale, utenti nuovi (User) | 11,01° PI-EMG-US (causale); EMGFormer-L 11,2° (non causale) | circa 1° sotto il migliore (−9%); 9° circa 2° sotto |
| **A**, Stage | 13,16° causale; 12,9° EMGFormer-S non causale | circa 3° sotto |
| **A**, utenti e fasi nuovi (User-Stage) | 13,49° PI-EMG-U | 3,5° sotto |
| **A**, gara NeurIPS 2026, Track 04 (coorte nuova, utenti e fasi nuovi) | 1° posto 13,48° (classifica provvisoria) | 3,5° sotto |
| **A**, nostro pannello misto, pooled (2612.08903) | modello di partenza degli autori 11,61°; EMGFormer-L pubblico 12,52° | 1,6° e 2,5° sotto |
| **B**, breve calibrazione con posa etichettata | non trovato su emg2pose (ricerca fermata a 30 operazioni) | ignoto: lo stima P2 |
| **C**, posa iniziale nota (tracking) | 6,93° User, 9,59° Stage, 9,42° User-Stage (PI-EMG-US) | dentro lo stato dell'arte |

- Per EMGFormer la modalità di regressione non è scritta in modo esplicito; per la gara l'assenza della posa iniziale la scrive
  solo il rapporto di un partecipante (2612.08903). Entrambe le collocazioni in regime A sono plausibili, non verificate.
- In regime A non ho trovato lavori sotto 10° su User. Il 9,10° di un ensemble (2612.08903) è su una validazione in cui 14
  utenti su 15 erano già stati visti.
- In regime C, fra i lavori raccolti, il tracking su User va da 6,93° (PI-EMG-US) a 11,33° (il modello emg2pose di Salter et
  al., rivalutato da Hadidi); vemg2pose fa 7,7°. Tenere ferma la posa iniziale vera, senza modello, dà già 10,48° su User
  (Hadidi, Tab. 1): anche con la posa iniziale nota non tutti i modelli scendono sotto 10°.
- L'unica calibrazione pubblicata trovata non usa etichette di posa (REACT, al massimo 45 s): −0,2 / −0,6 / −0,5° su vemg2pose.
  Non isola la calibrazione: nella seconda fase anche encoder e decoder vengono riaddestrati per 2 epoche.

## 4. Leve già misurate da noi

Pannello di sviluppo, un seme, salvo dove indicato. **\* = MAE pooled o sull'encoder dello studente, non media per utente:**
queste differenze si confrontano fra loro, non sulla scala del 14,16°.

| Leva | Effetto | Nota |
|---|---|---|
| Supervisione di posa nel pretraining (B contro R3c, 19.618, ricetta storica) | −2,03° tutte*, −2,25° dinamiche* | la più grande; già nella ricetta |
| Dose 19.618 → 49.046, testa nativa, **compreso il decadimento del LR** | −1,02° (14/15); metà più dinamica −1,23° (15/15) | E_dyn ridotto del 6,52% [5,92; 7,15] |
| — per tratti | 19.618 → 39.237: −0,64°; 39.237 → 49.046 (tutto il decadimento): −0,39° | |
| Dose 5.000 → 19.618, ridge | 30M −1,27°, 300M −1,48° (15/15) | |
| Dose per raddoppio dei passi, a LR costante | 0,46-0,65°, in calo | −4,2° = 6,5-9 raddoppi: non pratico |
| Scala 300M contro 30M | +0,25° a 5.000, +0,05° a 19.618, −0,04° a 49.046 | E_dyn −1,11%, sotto il 2% pratico |
| Tokenizer 25 ms lineare → 100 ms + GELU (19.618) | −0,15° tutte*, −0,24° dinamiche* | la sola GELU circa 0 |
| Ramo log-quadratico del tokenizer | 0,00° | |
| Contrastive CN / CR contro C0 (19.618) | +0,09° / +0,03° dinamiche* (peggio) | E_dyn: IC simultanei che includono zero |
| Finestre dei target (C0 contro T100-G storico) | +0,02° dinamiche* | più fattori insieme |
| Lettori sul FM congelato (temporale ±100 ms, slot, proiezione) | da −0,001° a +0,27°* | nessuno aiuta |
| Testa nativa contro ridge dopo il backbone (49.046) | testa meglio di 0,15° | cambiano dati, regolarizzazione e lettore: non isola la maschera |
| Testa TCN sui latenti congelati | controlli sintetici non ammessi (21,7% e 39,6%, soglia 50%) | nessuna misura sulla posa reale |
| Guadagno globale ideale | nessun effetto (−0,04% del rapporto) | |
| FM contro TEMPONet, stesso pannello | −1,62° / −1,38°, 15/15 | non isola un fattore |
| TEMPONet, test ufficiale: MSE contro L1 | MSE peggiore di +0,44 / +0,42 / +0,50° (semi 1-2) | L1 migliore, confermato con 3 semi |
| TEMPONet, test ufficiale, seme 0: MSE + 0,1 × velocità | +1,09 / +0,85 / +0,85° rispetto alla L1 | l'idea Kaggle resta parcheggiata |
| TEMPONet, test ufficiale, seme 0: EMA causale sull'uscita | −0,31 / −0,38 / −0,37° | −0,24° sul pannello appaiato, −0,27° sulla validazione ufficiale; utile solo per un'uscita causale rumorosa |
| Bordi della finestra, dentro il ritaglio | circa 0,02° | |

Fonti: ricevute `c109bfef` (dose e lettori a 49.046); report di scaling su `origin/claude/scaling-49046-ops-20261123`; review
di GPT `b19618_results_20261029.md`, `tokenizer_pose_19618_results_20261104.md`, `pose_temporal_results_20261102.md`,
`pose_slots_results_20261102.md`; `cn_cpu_recovery_20261217/report.md`; `docs/decisioni.md` 8153-8169 e 8209-8215 sul ramo
di TEMPONet. Dettaglio, con i controlli dei verificatori, in `~/wearusfm_local/posa_10gradi_20261217/`.

## 5. Leve dalla letteratura, non misurate su di noi

| Leva | Stima | Evidenza | Costo e rischio |
|---|---|---|---|
| Posa iniziale nota (tracking, regime C) | −4,5° vemg2pose, −4,1° PI-EMG su User | verificata | cambia il compito; in tracking l'errore cresce lungo la finestra |
| Breve calibrazione con posa etichettata (regime B) | ignota su emg2pose; indicazione 13,0-11,8° (dedotto: 14,16 × √(1 − q), q = 0,16 o 0,30) | 2612.08903: offset fra posizionamenti circa 16% dell'MSE (dedotto: 28,13 su 175,43 deg²), 30% con l'attenuazione d'ampiezza (dedotto) | stima da un ensemble su utenti quasi tutti già visti, MSE pooled; per utenti mai visti la quota può essere più grande; P2 la misura sui nostri dati |
| Calibrazione senza etichette (REACT) | −0,2 / −0,6 / −0,5° | verificata; lavoro svolto nell'ambito di APS360 (Università di Toronto) | non isola la calibrazione (backbone riaddestrato 2 epoche); piccola rispetto allo scarto |
| Loss L1 nel termine di posa del FM | circa −0,4 / −0,5°, per analogia con il nostro TEMPONet | quasi tutti i lavori su emg2pose citati usano L1 (non scritto per NHN e CLDM); MyoBench usa MSE | trasferimento incerto da una TCN di 71 mila parametri |
| Fine-tuning del FM intero sulla posa, senza maschera | ignoto | lo scarto sonda/fine-tuning di 2612.08903 (−2,4 / −3,0°) mescola fine-tuning e utenti già visti: non è una stima | sovradattamento; il FM diventa un modello di posa |
| Multi-task con la posa iniziale solo in training | −0,65 / −0,94 / −0,89°; sull'angolo 5,3-6,3% (circa −0,75 / −0,89° sul 14,16) | Hadidi Tab. 2; PI-EMG riporta gli stessi valori (stessi autori): una sola misura | serve una testa con ingresso di posa nel ramo di tracking |
| Distillazione da un insegnante | −0,68° su Val-User pulito (11,628 → 10,952) | 2612.08903, verificata; esperimenti guidati da agenti LLM | serve un insegnante o un ensemble |
| Condizionamento da metadati (McLayers) | sull'angolo in regressione 1,3-5,6% (circa −0,2 / −0,8°) | PI-EMG, verificata | metadati nel training |
| Ensemble | ENS12 contro il suo miglior membro: −0,77° pooled | 2612.08903, Tab. 8; 14 utenti su 15 già visti, 12 reti diverse | errori correlati: stesso livello sbagliato |
| Contesto più lungo o stato fra finestre | ignoto | indiretta | il protocollo ufficiale usa finestre indipendenti |
| Ramo temporale di GPT (TemporalDelta) | ignoto | review `da5dc074` | lavora soprattutto sulla parte centrata (34%, 46% nella metà più dinamica); in moto può spostare anche il livello; da solo non basta (≈ 11,5° con dinamica perfetta) |
| Combinazione spaziale | ignoto | solo prove indirette | sospesa: per ora si valuta solo il ramo temporale |

**Somma ottimistica in regime A** (dedotto; effetti misurati su altri modelli e non additivi): L1 0,50 (dal nostro TEMPONet) +
multi-task 0,89 + distillazione 0,68 + McLayers 0,79 = 2,86° → circa 11,3° sul nostro pannello. Aggiungendo l'ensemble (0,77°,
misurato su utenti già visti e in parte sovrapposto alla distillazione, che imita un ensemble) si arriva a circa 10,5°. In
entrambi i casi i 10° restano fuori, di 0,5-1,3°.

Non ricontrollati sulle fonti: in MyoBench, il congelato peggiore del fine-tuning (citato in P5). Ricontrollati nella rilettura
finale: i numeri di 2612.08903 su distillazione, pretraining, sonde ed ensemble; la MSE di MyoBench; il riaddestramento in REACT.

## 6. Piano proposto

Tutto il piano è una proposta. Le soglie sono proposte mie: GPT le fissa in `docs/decisioni.md` prima di guardare, Simone firma.

### P0 — Decisioni di Simone (costo 0)

Scegliere il regime dei 10°: **(A)** utente nuovo senza calibrazione e senza posa iniziale; **(B)** breve calibrazione con posa
etichettata (quanti secondi? a ogni indossamento o una volta per utente?); **(C)** posa iniziale nota. Poi il pannello, offline o
streaming, l'uso del test, la priorità rispetto al ramo di GPT (domande in §8).

### P1 — Misure gratuite: il 14,16° per condizione e le baseline statiche (0 GPU-ore)

Sulle predizioni già salvate di FM e TEMPONet (grezza e con EMA):
- (a) MAE per «utenti nuovi» e per «utenti e fasi nuovi», e per fase: media per utente e pooled, con IC bootstrap sugli utenti;
- (b) predittore costante con la **mediana** e con la media di training per giunto, e posa vera della prima patch valida tenuta
  ferma. Orizzonte dichiarato: al più 3,7 s, contro i 5 s di Hadidi (16,86° e 10,48° su User), quindi solo indicativo;
- (c) MAE per giunto;
- (d) media FM / TEMPONet a peso 0,5, solo descrittiva.

P1 è descrittiva: nessuna soglia. Il contributo atteso della parte «utenti e fasi nuovi» è 0,46-0,53° (dedotto), quindi una
soglia su quel valore non discriminerebbe. Lettura per il regime A: la MAE pooled sugli «utenti nuovi», corretta per il
pannello, si confronta con i valori pooled di 2612.08903 su Val-User: 10,70° (migliore con il solo Official Train), 10,95°
(distillazione), 11,09° (modello di partenza). La differenza è quanto deve recuperare il regime A.

Primo limite già disponibile senza copiare nulla: togliendo a oracolo lo scarto della finestra resta il 34% dell'errore
quadratico (§1).

Costo: pochi minuti di CPU sul Mac dopo una copia di circa 5,5 GB (`val.npz` 4,59 GB, `raw_rad.npy` ed `ema_rad.npy` 0,44 GB
ciascuno, letti in `trajectory_pose_20261216/audit.json#inputs`, più il CSV dei metadati con la colonna della condizione),
oppure un job CPU su `lrd_all_serial` sotto 1 core-ora (stima mia). Il disco del Mac è stretto: da controllare prima.

### P2 — Misure gratuite: calibrazioni simulate (0 GPU-ore, stessi file)

MAE, con IC bootstrap sugli utenti, dopo cinque correzioni:
- (i) offset per utente × giunto stimato su k = 1, 2, 4, 8 finestre e applicato alle altre, con finestre della stessa sessione
  e di altre sessioni (k = 4 sono circa 14,8 s di posa etichettata nel ritaglio);
- (ii) lo stesso per sessione;
- (iii) offset dai primi 250 ms veri di ogni finestra, valutando solo le patch successive: proxy della posa iniziale nota;
- (iv) offset dell'intera finestra a oracolo: limite;
- (v) guadagno per giunto stimato in calibrazione.

Esiti proposti. Decide il limite dell'IC; per B conta la calibrazione su un'altra sessione, perché la stessa sessione è ottimista.
- **B**, con (i) e k ≤ 4: se il limite superiore è ≤ 10,5°, B può bastare quasi da sola e si prepara una prova reale di
  calibrazione; se il limite inferiore supera 12°, B rende meno di circa 2° e non è prioritaria; altrimenti B è un componente da
  unire a P4.
- **C**, con (iii): se il limite superiore è ≤ 10°, il modello attuale più l'offset della posa iniziale basta già e P5 serve solo
  a migliorare; se il limite inferiore supera 11°, serve un modello di tracking addestrato (P5 necessaria); altrimenti P5 decide
  quanto si guadagna.

### P3 — Lettura sul protocollo ufficiale (GPU piccola, da preventivare)

Valutare il FM sulle finestre ufficiali di 5 s della validazione. Prima di misurare si fissano: come coprire 5 s con finestre di
4 s, come passare dalle patch a passo 25 ms ai target istantanei, la maschera dei fallimenti della cinematica, e il riporto di
media per utente e pooled. Il valore misurato si confronta con valori di validazione, tutti pooled, di 2612.08903: su Val-User
10,70° (migliore con il solo Official Train) e 11,09° (modello di partenza); su Val-UserStage 13,78° e su Val-All 11,61°
(modello di partenza). La distanza dai migliori sul test (11,01° e 13,49°) resta una stima finché non si legge il test.

**Test ufficiale.** Va deciso prima di P4: o il test si legge una sola volta, alla fine, sulla ricetta scelta (conferma su dati
intatti), oppure si separa un gruppo di selezione (per esempio utenti di train tenuti fuori). Leggere il test prima delle prove
lascerebbe la leva scelta senza una lettura su dati intatti.

### P4 — Prova a un fattore: fine-tuning e loss (regimi A e B)

Fine-tuning breve del FM intero sulla posa di emg2pose, ingresso senza maschera, due bracci a pari passi: errore quadratico
(isola il fine-tuning, ma cambia insieme maschera, passi in più e obiettivo solo di posa) e L1 (isola la loss).
- LR, passi e arresto si scelgono su utenti di train tenuti fuori, non sui 15 di sviluppo. Numero di semi dichiarato.
- Esiti con la struttura del protocollo appaiato e una soglia proposta di 0,3° sul MAE: **beneficio pratico** se il MAE cala di almeno 0,3° con l'IC appaiato tutto sotto zero;
  **danno pratico** se cresce di almeno 0,3° con l'IC tutto sopra zero; **piccola con direzione risolta** se l'IC sta da un lato
  ma la stima è sotto 0,3° in valore assoluto; **inconclusivo** se l'IC include zero.
- E_dyn come non inferiorità, con un margine numerico scritto prima in `decisioni.md`. Proposta: 2%, la soglia pratica già
  registrata per la posa; non inferiore se il limite sfavorevole dell'IC della riduzione relativa non va oltre −2%.
- Con un seme l'IC sugli utenti non contiene la variabilità fra semi: dichiararlo.
- Costo: da preventivare; limite superiore orientativo un pretraining 30M completo (circa 56,7 GPU-ore).

### P5 — Solo regime C: testa di tracking

Testa leggera sui latenti congelati che riceve la posa vera dei primi 250 ms, allenata sul train di emg2pose. Prove contrarie
da tenere presenti: il controllo della testa TCN sui latenti congelati non è stato ammesso; in MyoBench (non ricontrollato) il
congelato è peggiore del fine-tuning.

Esiti, con Δ = testa meno posa iniziale ferma di P1, appaiata per utente; 10° sulla stima puntuale, salvo diversa scelta in P0:
- **successo**: IC di Δ tutto sotto zero, Δ ≤ −1° e testa ≤ 10°;
- **utile ma insufficiente**: IC di Δ tutto sotto zero, ma Δ > −1° oppure testa > 10°;
- **nessun vantaggio**: IC di Δ che include zero;
- **peggiore**: IC di Δ tutto sopra zero.

### P6 — Solo regime A, dopo P4: leve pubblicate, una per braccio

Multi-task con la posa iniziale solo in training, distillazione, condizionamento da metadati, ciascuna con gli esiti di P4.
Richiede di accettare in modo esplicito che i 10° in regime A stanno oltre lo stato dell'arte (somma ottimistica ≈ 11,3°,
10,5° con un ensemble).

### P7 — Ramo temporale di GPT (pianificato); combinazione spaziale (sospesa)

Non sono la via principale verso 10°. Per il ramo temporale vale la condizione C-1 della mia review (`da5dc074`): margini
numerici di non inferiorità per MAE, errore di livello, oscillazione in quiete e avvii senza coppia, scritti prima del training.
La combinazione spaziale è per ora un elenco di fattori candidati: Simone ha chiesto di valutare solo la residuale temporale.

## 7. Calendario e vincoli

- Il progetto finisce il **07/01/2027**: restano tre settimane.
- Il login di Leonardo è sospeso da CINECA dal 16/12 sera (avviso delle 20:18). Alle 17:44 del 17/12 il server accettava il
  certificato e poi chiudeva la sessione: ancora sospeso.
- P1-P2 possono partire dopo P0, con le soglie registrate e il via, quando le predizioni su WORK sono leggibili.
- Saldo letto il 16/12 alle 18:13 (`saldo -b`): 637.973 ore residue su 2.000.000, 155.745 nel mese.
- Un 30M a 49.046 passi vale circa 14 ore su 4 GPU più la coda (stima di GPT).
- Ramo temporale di GPT: preparato e approvato oggi per checkout, collaudo e training (review `da5dc074`), nessun job inviato.
  I suoi 56,7 GPU-ore riguardano il solo training: esclusi il costo in più della Conv1D, la coda, il collaudo e le valutazioni.
- Realistico nelle tre settimane: P1-P2, P3 sulla validazione, al più una o due prove GPU oltre al ramo di GPT già pianificato.

## 8. Domande per Simone

1. **Regime dei 10°:** A (utente nuovo, niente calibrazione né posa iniziale), B (breve calibrazione etichettata: quanti secondi,
   a ogni indossamento o una volta per utente?) o C (posa iniziale nota)?
2. **Pannello del traguardo:** validazione di sviluppo mista (oggi 14,16°), solo utenti nuovi, oppure test ufficiale User o
   User-Stage? Conta la media fra utenti o ogni utente sotto 10°? La stima puntuale o il limite dell'IC?
3. **Offline o streaming** causale con scadenza? Oggi la coda di consegna costa circa 1,2°.
4. **Test ufficiale:** una sola lettura alla fine, sulla ricetta scelta?
5. Va bene un **modello dedicato alla posa** (fine-tuning del FM su emg2pose), o i 10° devono venire dal FM generale con una testa
   leggera?
6. **Priorità** del ramo temporale di GPT (circa 56,7 GPU-ore orientative)? Lavora soprattutto sulla dinamica; sullo scarto
   costante, che pesa due terzi dell'errore quadratico, può incidere poco.
7. **Chi prepara** i pacchetti delle prove sulla posa: GPT, responsabile scientifico della linea 2, con le soglie in
   `decisioni.md` prima di P1-P2?

## 9. Fonti e verifiche

- Agenti in sola lettura, il 17/12:
  - leve misurate: 77 risultati interni, 63 confermati e 14 corretti;
  - letteratura: 16 affermazioni esterne ricontrollate sulle fonti, nessuna smentita;
  - prima bozza con due verifiche indipendenti: 34 errori segnalati (3 sostanziali) e 22 mancanze;
  - rilettura finale con tre verificatori: numeri interni (102 controlli, 6 errori minori), letteratura (67 controlli, 1 errore
    sostanziale e 7 minori), recepimento (52 rilievi su 56 recepiti, 4 in parte; 1 errore nuovo sostanziale e 12 minori).
- Tutti gli errori segnalati sono corretti in questa versione; i punti non verificabili restano indicati nel testo.
- Ricontrollati da me sulle ricevute `c109bfef`: 14,1586° / 15,8401° / 12,4221°; pooled 13,917°; scomposizione 66/34, 84/16,
  54/46; scarto prevalente in 15 utenti su 15 (56-95%).
- Escluso il lavoro IEEE 9630558, non letto sulla fonte.
- File di lavoro: `~/wearusfm_local/posa_10gradi_20261217/` (`leve_misurate_w95b0bfgr.json`, `letteratura_wiyne93ke.json`,
  `piano_w1y6e6r9h.json`, `verifica_finale_wdaicz8lv.json`).
