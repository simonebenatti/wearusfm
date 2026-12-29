# DELTA e C0 al primo confine del training

29/12/2026 · Analisi descrittiva dei log già prodotti dai job C0 `67014911` e DELTA `421898`. Entrambi arrivano a 19.618 passi. L'ultima valutazione del pannello è a **19.500**, ogni 500 aggiornamenti. Nessuna nuova inferenza o selezione di checkpoint.

**Il pannello di training mostra un apprendimento simile.** La differenza nell'errore assoluto medio cambia segno fra gli ultimi tre punti. Il leggero vantaggio finale di DELTA non basta per stabilire se segue meglio il movimento.

![MAE e differenza alle quaranta misurazioni](panel.png)

| Misura | C0 | DELTA |
|---|---:|---:|
| MAE iniziale sul pannello | 19,97° | 19,97° |
| MAE a 18.500 | 16,72° | 16,39° |
| MAE a 19.000 | 16,09° | 16,73° |
| MAE a 19.500 | 16,38° | 16,28° |
| MAE medio delle ultime dieci misure, da 15.000 a 19.500 | 16,31° | 16,25° |
| Varianza temporale media delle predizioni standardizzate, stesse dieci misure | 0,04581 | 0,04588 |
| Loss di posa media nei passi 18.619–19.618 del training | 0,79707 | 0,79730 |

A 19.500 DELTA ha un MAE inferiore per 18 utenti su 32. Nelle ultime dieci misure il vantaggio medio è di 0,057°. Sulle 39 misure successive all'inizializzazione il MAE medio è 17,30° per C0 e 17,33° per DELTA. Questi intervalli sono scelti a posteriori per descrivere l'andamento. Le rilevazioni ripetute sugli stessi esempi sono correlate. La varianza delle stime non misura la loro sincronia con il movimento reale.

## Origine e controlli

- Il [trainer](../../../../src/wearusfm/training/run.py#L1083) usa lo studente in modalità di valutazione con maschere sul pannello fisso di 32 utenti di training, 8 finestre per utente. Si converte `mae_rad` in gradi dopo la media uniforme delle 256 finestre valide. La loss del training è la media aritmetica dei valori di `pose` sui passi indicati e riguarda batch diversi dal pannello.
- [Ricevuta DELTA](../restart_20261226/train_start_receipt.json) e ricevuta C0 su WORK verificate. Gli hash delle ricevute sono fissati nello [script di lettura](read_panel.py). Il pannello C0 proviene dal run originale su SCRATCH perché la relativa ricevuta WORK non ne archivia l'impronta. Si sono verificati checkpoint, configurazione e metriche di quella cartella contro la ricevuta. L'impronta attuale del pannello C0 è registrata in [panel.json](panel.json) e non sostituisce la certificazione all'origine.
- Le configurazioni differiscono solo per `model.temporal_delta`. Coincidono gli indici delle sessioni, il learning rate e, decodificando gli indici, tutte le 627.776 origini ordinate fino a 19.618, con controllo anche a 5.000. Sono identici file di definizione del pannello e, a ogni rilevazione, utenti, sessioni, finestre, conteggi validi per giunto ed errori del predittore costante. Questi riscontri non certificano ogni campione o maschera interna.
- Riproduzione con Python 3 su Leonardo, variabili WORK e SCRATCH impostate e dati originali disponibili. `python3 -B read_panel.py` scrive su stdout i dati aggregati, senza identificativi degli utenti. `python3 -B plot_panel.py` ridisegna il grafico locale a partire da `panel.json`.

Il [protocollo](../../../../docs/backbone_delta_20261217.md) mantiene il confronto intermedio distinto dal primario del [17/12](../../../../docs/decisioni.md#L8495). Restano da misurare le due teste native dei teacher EMA a pari passo sui 15 utenti di sviluppo, senza maschere di training, con controllo del supporto, dinamica centrata, estremi, avvii e quiete. La diagnostica del contributo del ramo e dei suoi pesi resta separata. Il verdetto a 49.046 richiede un C0 valido alla stessa dose. Nessuna modifica a durata, ricetta o soglie.
