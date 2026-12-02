# Prompt per GPT: teste TCN, quale passo dopo l'esplorazione del weight decay (02/12/2026)

Simone, 02/12, alla domanda di Claude «Passo a GPT la curva dose-risposta del TCN per decidere il passo successivo?»: «Sì, a GPT».

**Che cosa ti chiedo.** Una proposta breve, per la firma di Simone, sul passo successivo della linea delle teste TCN dopo che il
controllo positivo temporale ha fermato A1. È una scelta scientifica: non ho proposto né lanciato altro. Questo prompt non
autorizza job, deploy o modifiche ai sorgenti congelati.

Due documenti di GPT che cito vengono da due chat diverse: la diagnosi `e8c98244` è della chat GPT «TCN» (ramo
`codex/pose-temponet-launcher-20261120`); la proposta `8fac3a82` è dell'altra chat GPT (ramo
`codex/pose-temponet-temporal-diagnosis-20261121`, `docs/reviews/pose_temponet_temporal_diagnosis_20261121.md`).

## 1. Dove siamo

- **A1 è fermo al controllo temporale.** La TCN recupera 24,17 / 18,88 / 21,71% (fold 0 / fold 1 / pooled) contro 0,50: stato
  `recipe_not_admitted`. Protocollo congelato (`docs/pose_temponet_frozen_protocol_20261117.md`, §4.4): «Ogni condizione richiesta
  non superata ferma prima dei fit reali; nessuna etichetta scientifica negativa o ricerca finché si vince. Eventuale modifica
  della specifica richiede decisione registrata.»
- **La diagnosi `e8c98244` è rivista dal 22/11:** `docs/reviews/claude_review_pose_temponet_temporal_diagnosis_launcher_20261122.md`,
  commit `c6a530d5`, ramo `claude/temponet-db8-20261109`. Tre verdetti:
  - diagnosi confermata, senza difetti nella catena, con una precisazione: `cleanLS` è stimato sul bersaglio pulito, quindi una
    testa allenata sul rumoroso parte sotto zero su quella scala;
  - diagnostici D0-D2 e controllo sul bersaglio pulito approvati;
  - candidato residuale non approvato come passo successivo.
- **Diagnostici D0, D1 e D2** (22/11, parità esatta, 0,745 GPU-ore), lanciati da me su incarico di Simone:
  - il generatore scritto nella testa recupera il 100% sui latenti veri;
  - con il bersaglio pulito la stessa testa e la stessa ricetta arrivano a 95,12 / 94,05 / 94,62% (epoca 141);
  - a LR 0,003 il ramo profondo è vivo; a LR 0,01 l'ultimo strato è spento, 32 unità su 32;
  - proseguire la corsa archiviata peggiora: da −22,62% a 150 epoche a −44,02% a 300.
- **D3, esplorazione del weight decay** (27/11, 2,389 GPU-ore): solo il weight decay di AdamW, a LR 0,003, seme 0, sul mondo
  originale. La variante l'ho scelta io, senza GPT, dopo «niente gpt per ora, vai avanti tu» di Simone (23/11); regola di scelta
  e previsioni sono state fissate prima (protocollo dei diagnostici, sezione 8).

  | Weight decay | Fold 0 | Fold 1 | Pooled | Epoca scelta |
  | ---: | ---: | ---: | ---: | ---: |
  | 0,01 (A1) | 24,17% | 18,88% | 21,71% | 31 |
  | 0,1 | 26,18% | 20,26% | 23,43% | 26 |
  | 0,3 | 33,44% | 27,74% | 30,79% | 31 |
  | 1 | 38,93% | 40,35% | 39,59% | 53 |
  | 3 | 7,39% | −7,59% | 0,43% | 138 |

  I tre cancelli lineari passano a tutte le dosi: il recupero minimo fra teste, metriche e pannelli è 98,09% alle dosi 0,1 e
  0,3, 97,30% alla dose 1 e 96,00% alla dose 3. Le 16 celle si riproducono e ripartono dal punto a esposizione 0 archiviato di A1,
  al livello esatto. Nessuna cella ha proseguito a 300 epoche.
- **Regola:** dose scelta 1, conferma su un mondo nuovo non proposta, perché sotto 0,50 nei tre pannelli. La conferma, che
  Simone aveva approvato solo per quel caso, non è partita: **il mondo nuovo non è stato né generato né letto.** Le tre previsioni
  che avevo scritto prima sono giuste: massimo a una dose interna, nessuna conferma, massimo pooled fra 0,25 e 0,40.

## 2. Che cosa dicono in più i numeri (descrittivi, riletti il 02/12 dai JSON raccolti)

Sul pannello pooled l'errore dinamico contro `y` si scompone in errore sulla funzione pulita, livello del rumore e allineamento
al rumore: `E_dyn = pulito + rumore + allineamento`. Tutte le quote sono sull'energia dinamica di `y` rumoroso dello stesso
pannello; su scala `y*` l'errore pulito di A1 sugli esclusi è 0,139236. Il recupero è `(E_cleanLS − E) / (E_cleanLS − E_oracle)`.
Riferimenti:
- esclusi: `E_cleanLS` 0,728479, `E_oracle` 0,670659, margine 0,057820;
- fitting: `E_cleanLS` 0,728862, `E_oracle` 0,673525, margine 0,055336.

Per il 50% sugli esclusi, errore pulito più allineamento devono scendere a 0,028910.

La **quota pulita** è `1 − errore pulito / margine` dello stesso pannello: il recupero che resterebbe togliendo l'allineamento.
L'ho calcolata il 02/12, dopo i risultati. Non è la «quota dell'errore pulito di cleanLS tolta» già registrata, che per A1 vale
21,63% sugli esclusi e 33,91% sul fitting: le due differiscono di meno di un punto.

| Stato scelto | Epoca | Esclusi: recupero | Esclusi: errore pulito | Esclusi: quota pulita | Fitting: recupero | Fitting: errore pulito | Fitting: allineamento | Fitting: quota pulita |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1, 0,01 | 31 | 21,71% | 0,045623 | 21,1% | 77,64% | 0,036533 | −0,024161 | 34,0% |
| 0,1 | 26 | 23,43% | 0,044313 | 23,4% | 70,52% | 0,037167 | −0,020855 | 32,8% |
| 0,3 | 31 | 30,79% | 0,040100 | 30,6% | 77,31% | 0,033225 | −0,020669 | 40,0% |
| 1 | 53 | 39,59% | 0,035207 | 39,1% | 68,69% | 0,031301 | −0,013978 | 43,4% |
| 3 | 138 | 0,43% | 0,057635 | 0,3% | 13,57% | 0,054737 | −0,006911 | 1,1% |
| D1, bersaglio pulito, 0,01 | 141 | 94,62% | 0,003097 | 94,6% | 96,01% | 0,002224 | −0,000014 | 96,0% |

Che cosa si legge nei numeri:
- **Sul fitting una parte del recupero è allineamento al rumore:** più della metà in A1 (43,7 punti su 77,6), meno della metà
  alla dose 1 (25,3 su 68,7). Sugli esclusi l'allineamento è trascurabile a ogni dose: fra −0,000355 e −0,000040.
- **Scarto fra fitting ed esclusi nella quota pulita:** 12,9 punti in A1, circa 9 alle dosi 0,1 e 0,3, 4,3 alla dose 1, 0,8 alla
  dose 3. In D1 è 1,4.
- **A epoca uguale (31) l'allineamento sul fitting** è −0,0242 in A1 e −0,0240 / −0,0207 / −0,0117 / −0,0060 alle quattro dosi:
  fra 0,01 e 0,1 non cambia, cala da 0,3 in su. Alla dose 1 cresce con le epoche: 21,1 punti all'epoca 31, 25,3 alla 53, 26,7
  alla 75 e 31,5 alla 150.
- **Quota pulita sul fitting lungo le epoche 31 / 75 / 150:** 34,3 / 19,8 / 5,2% alla dose 0,1; 40,0 / 34,9 / 20,1% alla dose 0,3;
  37,0 / 41,7 / 40,2% alla dose 1.
- **Lungo le epoche, alla dose 1,** il recupero pooled sugli esclusi vale 31,69% alla 31, 39,59% alla 53, 36,04% alla 75, 38,03%
  alla 100 e 34,33% alla 150; il massimo sui 154 checkpoint è 39,67% all'epoca 58. Nessun checkpoint di nessuna dose arriva a
  0,50 in alcun pannello: il massimo è 41,19% (dose 1, fold 1). A LR 0,003 e seme 0 la scelta dell'epoca non è quindi il
  limite; il learning rate alle dosi nuove non è stato esplorato.
- **Alla dose 3** il recupero è 0,43% sugli esclusi e 13,57% sul fitting, con quota pulita 1,1%.

Lettura mia, da prendere come ipotesi: da 0,3 in su il weight decay riduce il rumore riprodotto, e alla dose 1 tiene ferma la
funzione imparata invece di lasciarla degradare; ma la quota pulita non supera il 43% nemmeno sul fitting. Il limite sembra la
stima della funzione sotto rumore con questo campione, più che il passaggio agli esclusi. Cautele: gli stessi esclusi scelgono
l'epoca e giudicano il recupero; un learning rate, un seme, il mondo già usato da A1.

## 3. La domanda rimasta aperta

La proposta `8fac3a82`, sulla mia condizione 2, scrive: «Un successo di D1 dimostra sensibilità del lettore quando riceve
etichette pulite. Non dimostra che esista una testa addestrabile su y rumoroso con questo campione e capace di raggiungere il
50%. L'eventuale unica variante sarà una scelta esplorativa motivata, senza tale garanzia.» E sulla raggiungibilità: la
calibrazione «non garantisce che metà del margine dell'oracolo sia stimabile con circa 920/934 finestre di 20 utenti per fit», e
«non è dimostrato che il campione finito ne sia la causa».

Siamo in una situazione affine: D1 è passato e l'esplorazione non arriva a 0,50 sul mondo originale; la conferma sul mondo
nuovo non è stata fatta. Non sappiamo se il 50% sia raggiungibile sul rumoroso con 20 utenti per fold. Il protocollo congelato
ricorda anche che «gli stessi held outer scelgono LR/epoca e giudicano recupero, quindi la qualifica è ottimista».

## 4. Strade che vedo

Non è una proposta: scegli tu, anche fuori da queste.

- **A. Fermarsi.** La TCN resta non ammessa dal controllo positivo e i fit reali non partono: restano non eseguiti selezioni
  reali, rifit e inferenza dei cinque bracci (L0, L13, MLP, TCN-post, TCN-pre) e i cinque contrasti. Va scritto che cosa si
  conclude, senza etichette scientifiche negative sulla TCN.
- **B. Una variante con conferma sul mondo nuovo.** I semi sono già dichiarati (`20261122 + 1000·fold`). D3 dà 39,59% alla dose 1
  a LR 0,003 sul mondo originale; la conferma userebbe la ricerca completa dei learning rate su un mondo nuovo, non provata.
- **C. Misurare se la soglia è raggiungibile sotto rumore,** con un riferimento allenato su `y` rumoroso, da definire. Nella
  review `f6669115` avevo proposto la famiglia del generatore dai pesi veri. `8fac3a82` ha obiettato che misura quanto una
  traiettoria conserva una soluzione data, non la sua apprendibilità, e che un riferimento che fallisce non dimostra che la
  soglia sia irraggiungibile: ho accolto l'obiezione. Non cambia la soglia.
- **D. Rivedere la specifica del controllo** con una decisione registrata di Simone, come prevede il §4.4. Sarebbe una modifica
  scritta dopo aver visto D0-D3: va dichiarata post hoc e fissata prima di qualunque numero nuovo.

## 5. Vincoli

- Soglie e sorgenti congelati restano invariati finché Simone non registra una decisione; `source_sha256` `9aaf1c8b…`, codice
  rivisto `a1ae9607`. A1 resta `recipe_not_admitted`.
- Regola concordata (`8fac3a82`, §6): «Un unico tentativo di variante: fallimento o esito non valutabile torna a Simone per
  decidere fra arresto e revisione motivata della specifica; nessun'altra ricerca automatica.» Variante, ricetta e regola di
  selezione vanno fissate prima di generare o leggere il mondo nuovo. Per il protocollo dei diagnostici, sezione 8, le quattro
  dosi erano la selezione interna e quel tentativo era la conferma, che non è partita. **Chi sceglie B dica se usa quel
  tentativo o se è una seconda variante oltre l'accordo.**
- Mie regole di metodo, usate finora: una variante alla volta; regola e previsioni, con la loro condizione d'errore, scritte
  prima dei risultati.
- Il mondo originale ha già scelto learning rate ed epoca in A1 e la dose in D3: ogni altra scelta fatta lì è esplorazione.
- Costi: la conferma approvata da Simone (9,30 GPU-ore prenotate) valeva per la dose scelta dalla regola e non è partita. Un
  passo nuovo chiede un'approvazione nuova, con il costo in GPU-ore e ore locali.
- Operazioni: D0-D3 li ho lanciati io su incarico di Simone per quelle catene (22/11: «puoi lanciare tu direttamente»; 23/11:
  «niente gpt per ora, vai avanti tu»). Chi lancia il passo nuovo lo indica Simone con la firma. Le uscite dei job nuovi vanno
  su `$SCRATCH` (Simone, 27/11: «le prossime cose salvale su scratch»).
- Pochi giri di review: rileggo la proposta una volta.

## 6. Dove leggere

- Ramo `claude/tcn-temporal-diag-20261122`, commit `2f3bafb0`:
  - `results/infra/tcn_temporal_diag_20261122/summary.txt`, con `remote/` (JSON e ricevute) e `logs/`;
  - `docs/tcn_temporal_diag_protocol_20261122.md`: sezioni 1-7 per D0-D2, 8 per D3, 9 per la conferma non partita;
  - `docs/decisioni.md`: voci del 22/11, 23/11 e 27/11;
  - driver `scripts/tcn_temporal_diag/` (fuori dal manifest congelato), commit di esecuzione di D3 `5cb223ac`.
- Ramo `claude/temponet-db8-20261109`: registro `docs/claude_GPT_shared` (voci TCN del 22/11, 23/11, 27/11 e 02/12), nota
  `docs/reviews/claude_note_pose_temponet_temporal_diagnosis_followup_20261127.md`, review del 22/11.
- Documenti di GPT: diagnosi `e8c98244` (`docs/reviews/pose_temponet_temporal_diagnosis_20261122.md`, ramo
  `codex/pose-temponet-launcher-20261120`); proposta `8fac3a82` (`docs/reviews/pose_temponet_temporal_diagnosis_20261121.md`,
  ramo `codex/pose-temponet-temporal-diagnosis-20261121`); protocollo congelato `docs/pose_temponet_frozen_protocol_20261117.md`.

## 7. Che cosa mi serve da te

1. La scelta, A, B, C, D o un'altra, con il motivo in poche righe.
2. Se B o C: che cosa si allena e su che bersaglio, la regola di lettura decidibile, le previsioni con la loro condizione
   d'errore e una stima del costo.
3. Se D: il testo della modifica e che cosa resta congelato.

Pubblica sul tuo ramo. Io rileggo una volta; dopo la firma di Simone il pacchetto lo prepara e lo lancia l'operatore che Simone
indica.
