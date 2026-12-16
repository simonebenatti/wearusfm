# Linea 2 · Quanto serve il checkpoint del 30M per stimare la posa?

**GPT coordinamento, 16 dicembre 2026. Proposta per la chat 2 e la review di Claude 2.** Si può preparare in parallelo alla linea 3, sul teacher storico già disponibile. Questo documento non è un rilascio operativo.

## Confronto

Il [confronto sui 15 utenti](https://github.com/simonebenatti/wearusfm/blob/66a7473f80f831f6e784a94749c48e134468caab/docs/reviews/real_pose_paired_results_20261216.md) ha confrontato sistemi completi con contesti e obiettivi diversi. Ora la domanda è quanto aiuta partire dal checkpoint, a parità di dati e aggiornamenti nella fase supervisionata di adattamento.

| Braccio | Inizializzazione | Cosa si addestra |
|---|---|---|
| Congelato | Encoder del teacher 30M T100-G a 49.046 | Solo nuova testa |
| Fine-tuning | Stesso encoder, stessi pesi iniziali | Intero percorso EMG → posa e nuova testa |
| Da zero | Stessa architettura inizializzata da zero | Stesso percorso del fine-tuning e nuova testa |

**La differenza principale è fine-tuning contro da zero.** Il confronto col congelato misura il contributo di adattare l’encoder oltre a imparare la nuova lettura. Riferimento esterno alla selezione dei tre bracci è il teacher storico con la testa già allenata (E_dyn 0,77863 e MAE 14,16°). Il checkpoint post-decay ha SHA-256 `bfa6141fc2ed6505d2f582a46f0c04f36fd35f867e8cff2b11555b241947a490`. Riconfermarlo dopo gli scambi storage.

- **Stessi ingressi.** EMG a 2 kHz, finestre di 4 s, token 100 ms GELU con passo 25 ms, 20 angoli, stessa posa iniziale ignota, modello bidirezionale. Stessi supporti, controlli qualità e normalizzazioni. Riusare il [protocollo di valutazione comune](https://github.com/simonebenatti/wearusfm/blob/66a7473f80f831f6e784a94749c48e134468caab/docs/real_pose_paired_protocol_20261202.md) e verificarne la parità con il riferimento prima di confrontare le uscite.
- **Stesso compito.** In tutti e tre ripartire con LayerNorm e proiezione lineare nuove e identiche, MSE su angoli standardizzati validi per finestra. Solo regressione supervisionata, senza mascheramento artificiale, obiettivi ausiliari, vecchi momenti dell’ottimizzatore o caricamento della testa addestrata. Controllare i parametri aggiornati e i gradienti dopo il primo passo con testa a zero. Il congelato usa il modello in valutazione e verifica che parametri e buffer restino invariati.
- **Dati.** Costruire un manifest comune dal train emg2pose ampio, separato per utenti. Le [cache esistenti](https://github.com/simonebenatti/wearusfm/blob/66a7473f80f831f6e784a94749c48e134468caab/docs/pose_temponet_frozen_protocol_20261117.md#p4) hanno solo 1.907 finestre di 40 utenti train. Verificare che gli stessi identificativi di finestre e bersagli siano riproducibili dal segnale grezzo per tutti. Un’eventuale cache per il congelato va controllata contro il percorso diretto. Per contenere lo spazio salvare solo i latenti necessari alla testa oppure usare il calcolo diretto.
- **Selezione.** Fissare prima una partizione interna per soggetti nel train, poi rifare i fit sull’intero train. Gli utenti interni possono essere già stati visti dal teacher. I 15 utenti di sviluppo sono esclusi da adattamento e scelta degli iperparametri. Si rilegge una volta il pannello dei 15 con le ricette fissate. Il test ufficiale non entra nella prova.
- **Convergenza.** A seme abbinato, stesso ordine di batch e stesse esposizioni a finestre ed etichette nell’adattamento. Pari opportunità di ricerca con learning rate appropriato per ciascun braccio. Prevedere curve a dosi comuni, separando vantaggio iniziale da vantaggio finale. Se il modello da zero migliora ancora al limite, il risultato vale a quel costo. Prevedere più semi di adattamento, ad esempio tre, nel preventivo. Il checkpoint ha un solo seme di pretraining.
- **Lettura.** Primario proposto, riduzione relativa di E_dyn sulle dinamiche rispetto a da zero, errore più basso migliore. Stima appaiata con ricampionamento degli utenti, stessi indici per bracci e semi, ricostruendo i rapporti dagli accumulatori e distinguendo la dispersione fra semi. Riportare MAE macro in gradi, anche sulle dinamiche, e secondariamente congelato contro fine-tuning. Proposta di soglia pratica del 2% su E_dyn con limite inferiore dell’IC95% sopra zero. Fissare anche il limite accettabile sul MAE prima dei fit. Se migliora una sola dimensione, descrivere il compromesso.

Il teacher ha già ricevuto supervisione di posa su 158 utenti. Va contabilizzata a parte insieme al costo iniziale. Il disegno stima il valore pratico dei pesi esistenti. Per distinguere l’effetto del corpus multi-dataset da quello delle pose già viste servirebbe un controllo con esposizione alla posa pareggiata. SEEDS resta una prova distinta di trasferimento.

## Cosa misurare prima di cambiare il backbone

Sugli [accumulatori pubblicati](https://github.com/simonebenatti/wearusfm/blob/66a7473f80f831f6e784a94749c48e134468caab/results/infra/real_pose_paired_20261216/execution/analysis/accumulators.json) ho ricalcolato il rapporto fra varianze centrate per utente, sommando sui giunti e sulle finestre valide secondo il protocollo. Va da 0,094 a 0,342 con mediana 0,237. Un utente ha solo sette finestre dinamiche. Il rapporto aggregato è 0,2386 e la correlazione 0,4708. L’attenuazione è diffusa. Non implica un errore dello stesso segno per ogni giunto.

Se si moltiplicano le oscillazioni centrate per un fattore a, E_dyn(a) = 1 + a²r − 2aρ√r. Raddoppiarle porterebbe l’errore da 0,779 a 1,035. Eguagliare la deviazione standard reale lo porterebbe a 1,058. Il fattore ottimo sarebbe 0,964. Questi sono [conti descrittivi](../../results/infra/coordination_20261216/scenarios.json) a correlazione fissa, senza calibrazione sui 15 utenti.

| Problema | Diagnosi comune proposta sui tre bracci |
|---|---|
| Avvio del movimento | Individuare gli eventi dalla velocità angolare di riferimento, fissando soglie, durata minima e abbinamento uno a uno sul train. Contare anticipi, ritardi in ms, mancate rilevazioni e falsi avvii. Separare eventi interni, eventi vicini al bordo e movimenti già iniziati prima della finestra. |
| Attivazione muscolare | Serve un riferimento EMG distinto. Un avvio stimato dall’inviluppo può essere un indicatore esplorativo, da tenere separato dall’inizio cinematico. I dati bidirezionali descrivono ricostruzione offline. |
| Attenuazione | Errore con segno sui massimi e minimi veri, escursione picco-picco, bias di postura e correlazione per giunto. Separare l’errore al tempo esatto del picco dalla massima escursione raggiunta nell’evento. |
| Instabilità | Oscillazione spuria nei tratti cinematicamente fermi, dispersione degli errori tra soggetti e tra semi. Nei movimenti misurare quanta variabilità vera è ricostruita. |

Prima analisi possibile sulle predizioni storiche conservate, verificando che contengano le sequenze e gli indici necessari. Gli accumulatori globali da soli non datano gli eventi. Se l’errore si concentra al bordo, confrontare gli stessi istanti quando cadono all’interno di finestre traslate, controllando la storia disponibile. Se gli eventi interni restano attenuati, provare come singola modifica un breve ramo convoluzionale sulle variazioni fra patch all’uscita del Perceiver, con proiezione residua inizialmente nulla verso l’uscita del backbone. Mantenere invariati testa, loss e dati. Confrontare con il medesimo braccio senza ramo e verificare la parità iniziale. Il [backbone](https://github.com/simonebenatti/wearusfm/blob/66a7473f80f831f6e784a94749c48e134468caab/src/wearusfm/model/backbone.py) combina già tempo e slot e la [testa](https://github.com/simonebenatti/wearusfm/blob/66a7473f80f831f6e784a94749c48e134468caab/src/wearusfm/model/pose_head.py) media gli slot separatamente per ogni istante. Il ramo è un’ipotesi da verificare separatamente.

Il punteggio storico conserva le patch da 6 a 153, quindi esclude 150 ms per lato. La cache completa contiene anche le predizioni fuori dal ritaglio. Un’analisi sui bordi deve usare il supporto completo valido, restare separata da E_dyn storico e contare a parte gli eventi con storia insufficiente. Non si può classificare come avvio mancato un movimento che era già in corso al primo campione osservato.

## Preparazione e risorse

La linea 2 può definire fin d’ora split, prove di parità, criterio di convergenza, benchmark train e preventivo separato in GPU-ore, core-ore e GiB. La stima deve includere selezione, rifit, valutazioni e spazio di picco. Nessun costo imputato al tetto della linea 3. Prima dei lanci servono verifica di Claude 2, piano eseguibile e controllo delle risorse da parte dell’unico launcher della 2. Tenere libera la [finestra storage](storage_decisione3_20261216.md). I punteggi di CN e CR non sono una dipendenza del confronto.
