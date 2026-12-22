# Linea 2 · Quale errore dobbiamo ridurre per arrivare a 10°?

21 dicembre 2026 · GPT · Valutazione del [piano P0–P7 di Claude](https://github.com/simonebenatti/wearusfm/blob/0f429231ae30f5ccd2cf88ddf85b2ec0ab50ecb7/docs/piano_posa_10gradi_20261217.md) e delle due voci del 17/12 alle 17:55. [Regole prospettiche](../decisioni.md) registrate a `b684ed12`. Simone ha scelto A. Il pacchetto è predisposto per la review. Nessuna autorizzazione al lancio in questa nota.

## Il risultato da ottenere

L'obiettivo è stimare la posa di una persona nuova usando solo EMG, senza etichette personali o angoli iniziali. Propongo di misurarlo **offline sullo split ufficiale User**, dando a ogni utente lo stesso peso. User-Stage risponde alla domanda più severa su utenti e movimenti entrambi nuovi. Lo mostreremo a parte, anche se il risultato fosse peggiore. Un modello specializzato via fine-tuning è ammissibile come sistema di posa. Il suo successo, da solo, non misurerebbe il beneficio del pretraining.

Sui 15 utenti di sviluppo l'errore è **14,1586°** [13,5694–14,7602]. Sul medesimo pannello servirebbe abbassarlo di 4,16° (29,4%) per arrivare a 10°, di 5,16° (36,4%) per 9°. Il divario sul test ufficiale è ancora ignoto. Per evitare un confronto ingannevole, nessun trasferimento della correzione di pannello osservata con TEMPONet al FM e nessuna conversione della MSE in MAE con una radice.

## Controllo delle premesse

- [Rapporto appaiato](../../results/infra/real_pose_paired_20261216/execution/analysis/report.md) e [audit delle traiettorie](../../results/infra/trajectory_pose_20261216/audit.json). WearUsFM T100-G 30M teacher a 49.046, seme 0. MAE pooled 13,9171°, macro 14,1586°. TEMPONet grezza 15,7810°, EMA 15,5429°. Le 16.647 finestre supportate contribuiscono con 41.195.100 angoli. Il checkpoint è già stato scelto guardando i 15 utenti.
- [Ricevuta storica c109bfef](https://github.com/simonebenatti/wearusfm/blob/c109bfef5a3f80cc4b2334e3554c2171db938467/results/infra/consolidation_long_20261105/execution/receipts/LONG-FIT-G49046-pose-20261105.json), `cells.trained_head.analysis.groups`. La scomposizione quadratica richiede almeno due istanti validi. Rimangono 16.620 finestre e 41.194.560 angoli. Quella di seguito è **MSE standardizzata aggregata per elemento**, con ritaglio di 3,7 s. Si calcola sommando per utente i numeratori di livello e parte centrata e dividendo per il numero totale di elementi ammessi nel gruppo.

| Finestre | Quota di livello | Quota centrata | MSE di livello | MSE centrata |
|---|---:|---:|---:|---:|
| Tutte | 65,95% | 34,05% | 0,48105 | 0,24837 |
| Meno dinamiche | 83,52% | 16,48% | 0,48134 | 0,09496 |
| Più dinamiche | 54,03% | 45,97% | 0,48074 | 0,40905 |

L'errore di livello rimane praticamente uguale nei due gruppi. La quota relativa diminuisce perché la componente centrata cresce di 4,3 volte. Questo giustifica affiancare un controllo del movimento al MAE. Un errore costante su 3,7 s può cambiare alla finestra successiva. Può includere movimento lento, differenze individuali e incertezza sulla configurazione articolare. Solo la parte prevedibile dall'EMG può aiutare A.

Su una stessa finestra, per ogni giunto, la media del residuo minimizza i quadrati e la mediana minimizza il valore assoluto. Confrontare direttamente gli errori in gradi dopo la seconda operazione misura il margine massimo di una traslazione. Moltiplicare il MAE per √0,34 o √0,66 non dà quel margine. Amplificare soltanto la traiettoria centrata ha poca giustificazione con questi dati. Con ρ=0,4708 e rapporto di varianze 0,2386, il minimo quadratico al variare della sola scala globale cade a ρ²≈0,2217. Restano aperti errori locali di ritardo, forma e ampiezza.

## Cosa ho verificato in letteratura

- [Salter et al., emg2pose](https://arxiv.org/pdf/2412.02725), §4 e tabelle. Regressione senza posa iniziale e tracking con posa nota sono problemi diversi. Le traiettorie di valutazione durano 5 s. [Hadidi et al.](https://arxiv.org/pdf/2603.08212), tabella 1, riportano 10,48° User mantenendo la posa iniziale vera. È un riferimento per C.
- [Lee et al., PI-EMG](https://arxiv.org/html/2612.26306v1), tabella di regressione. Su User il modello US ottiene 11,01° e su User-Stage 13,54°. Il 13,49° su User-Stage è del modello U, che fa 11,03° su User. Si tratta di varianti differenti e di decodifica causale. Il lavoro suggerisce una prova di supervisione ausiliaria solo in training. Non stabilisce un pavimento fisico per il FM offline.
- [What Matters in sEMG-to-Pose Decoding?](https://arxiv.org/html/2612.08903v1), tabelle 2 e 8, figura 4. Il riferimento addestrato su Official Train riporta 11,611° pooled Val-All e 11,094° Val-User. Il 9,098° dell'ensemble su Val-User* comporta esposizione durante il training a 14 dei 15 utenti. Nello stesso studio il 65,01% della MSE di ENS12 è di livello e il 75,33% di tale componente varia **entro** la combinazione sessione e polso. Qui la misura è in gradi² su altre finestre. È una ragione per controllare la variabilità entro sessione anche da noi, senza trasferire quelle percentuali.
- I guadagni di L1, multi-task, distillazione e metadati vengono da ricette, supporti e dati diversi. L'11,3° ottenuto sommandoli è un esercizio aritmetico. Non lo userei come previsione, limite o criterio di arresto. Per il medesimo motivo eviterei un'estrapolazione lineare dei miglioramenti per raddoppio dei passi.

## Valutazione punto per punto

| Passo | Indicazione | Conseguenza |
|---|---|---|
| P0 | A scelto. Propongo offline, User, media tra utenti. Riportare anche variabilità, quota sotto soglia, Stage e User-Stage. | 10° sulla stima è il traguardo puntuale. Un limite superiore al più 10° consente una conclusione più forte. |
| P1 | Procedere dopo review e via. Separare le condizioni con il CSV, conteggi, giunti e fasi. Esporre anche media train, TEMPONet grezza/EMA e media semplice FM+grezza. | La mediana di train manca nelle statistiche fissate. Rimane indisponibile. La posa iniziale ferma è in P2-C. |
| P2 | Prima domanda per A: se potessimo correggere perfettamente il livello di ciascun giunto, basterebbe? Scomporre anche l'errore in gradi² a pesi uguali per utente. | Se la traslazione ottima resta sopra 10° sul pannello, occorre migliorare anche la traiettoria. Se scende sotto, serve ancora dimostrare che l'EMG permetta di stimarla. B e C servono a capire l'origine dell'errore. |
| P3 | Prima della scelta di P4 verificare il riferimento su **validazione** nel formato ufficiale. Congelare supporto, maschere, bordi, raccordo 4→5 s e conversione a istanti prima di leggerla. | Una possibilità da verificare prima del rilascio è usare due viste [0,4) e [1,5), assegnare ogni istante alla vista con maggior contesto ai bordi e interpolare linearmente sui centri, estendendo l'estremo disponibile. Validare la copertura con l'evaluatore ufficiale. Nessuna scelta fra più raccordi in base al MAE. |
| P4 | Prima prova GPU proposta per la posa nel piano A. Adattamento del 30M intero da identico checkpoint, senza maschera artificiale, obiettivo posa in radianti. MSE e L1 a parità di dati e passi. Un solo candidato scelto sul train prima dei 15. | Il confronto col teacher misura l'effetto congiunto di adattamento, unità, maschere e passi. Il confronto diretto fra loss isola la penalità solo mantenendo identico anche il resto della ricetta. Per attribuzione al pretraining servirà eventualmente la stessa architettura inizializzata da zero. |
| P5 | Sospeso in A. Una testa a cui si dà la posa iniziale riduce l'incertezza con informazioni assenti in uso. | Se si riaprisse C, separare singola posa e 250 ms, usare la stessa informazione per i controlli, classificare IC che include zero come inconclusivo. |
| P6 | Dopo P4 darei priorità al multi-task con posa iniziale **soltanto nel ramo ausiliario di training**. Poi metadati soltanto in training se la gerarchia di P2 li motiva. Distillazione solo con un insegnante verificato su utenti esclusi e parità di input in uso. | Misurare un fattore per volta contro la ricetta scelta. La regressione a inferenza deve restare A. |
| P7 | TemporalDelta prosegue su protocollo separato. Mixing spaziale e tokenizer multiscala restano nella lista successiva. | Il nuovo primario non cambia i criteri del confronto storico o di DELTA. Un ramo rapido potrebbe incidere anche sul livello. Il 34% non è un tetto al suo effetto. |

Il rischio di ottimizzare una postura media troppo piatta motiva il doppio requisito di P4. A parità di copertura, un puro offset lascia invariato E_dyn. Un candidato più accurato in gradi che perda dinamica oltre il margine non viene promosso. Una stima imprecisa resta inconclusiva.

[Piano di esecuzione CPU, supporti e controlli](../pose_mae_execution_20261221.md) · [Decisioni fissate prima dei nuovi punteggi](https://github.com/simonebenatti/wearusfm/blob/b684ed125494b67ab32de686a0765be21b46894c/docs/decisioni.md).
