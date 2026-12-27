# Posa su 15 utenti · lettura scientifica del 27 dicembre 2026

Il teacher T100-G storico a 49.046 passi ha un errore assoluto medio di **14,16°**. Per avvicinarci a 10° su un nuovo utente senza calibrazione occorre capire come il modello ricava dall'EMG la postura attorno alla quale si muovono le dita. Una correzione che migliori soltanto la forma del movimento, lasciando intatti gli errori medi osservati in ciascuna finestra, non basterebbe su questo pannello.

Fonte [raccolta verificata](execution/README.md), commit `1b654a914a3d75a3cec5c83d59bc9c0580949546`. P1 e P2 sono qui le analisi di posa. Dati di validazione misti User e User-Stage, 16.647 finestre con bersaglio su 18.548 e 41.195.100 angoli. MAE sui punti validi per utente, poi media equiponderata. IC95% percentile su 10.000 ricampionamenti degli utenti. Nessun accesso al test ufficiale. Nessuna predizione di DELTA, del C0 lungo o di SPATIAL.

## Confronti sul medesimo pannello

| [P1](execution/p1.json) | MAE | IC95% |
|---|---:|---:|
| Media del train per giunto | 18,48° | 17,66–19,19° |
| TEMPONet grezza | 15,78° | 15,13–16,38° |
| TEMPONet EMA | 15,54° | 14,88–16,16° |
| Media tra FM e TEMPONet grezza | 14,43° | 13,79–15,03° |
| WearUsFM | **14,16°** | **13,55–14,73°** |

Il MAE di WearUsFM è inferiore a quello di entrambe le versioni di TEMPONet per 15 utenti su 15. È un conteggio descrittivo sui valori per utente. Non isola il contributo del pretraining. Il MAE del FM è 13,34° su User e 17,98° su User-Stage. Le due condizioni differiscono anche per attività. I tre giudizi P2 restano sul pannello misto.

## Che cosa succede se conosciamo gli angoli veri

| [P2](execution/p2.json) | Riferimento appaiato | Correzione | IC95% dopo correzione |
|---|---:|---:|---:|
| Solo livello corretto per finestra e giunto, traiettoria invariata | 14,16° | **6,44°** | 5,59–7,10° |
| Movimento perfetto, errore medio per finestra e giunto invariato | 14,16° | 11,62° | 10,96–12,31° |
| Correzione appresa su quattro finestre di un'altra sessione per polso, 14 utenti | 13,96° | 15,78° | 14,66–16,95° |
| Posa della prima patch di ogni finestra, punteggio sulle successive | 14,03° | 9,78° | 8,50–10,78° |

La prima riga usa la mediana dell'errore con segno dell'intera finestra. È il miglior spostamento costante possibile per il MAE, calcolato a posteriori. La seconda lascia soltanto la media temporale dell'errore. I due MAE non si sommano. Il primo controllo soddisfa il criterio fissato per indagare il livello dall'EMG. Non dimostra che si possa ottenere quella correzione senza angoli veri.

La calibrazione da un'altra sessione peggiora il MAE di 1,82° nel sottogruppo disponibile. Manca un utente, quindi il verdetto resta descrittivo. Con una prima posa nota, mantenere quella posa immobile dà già 10,36°. Il FM corretto migliora di 0,57° rispetto a quel riferimento sullo stesso tratto. L'intervallo attraversa 10° e la decisione resta incerta. Nessuna di queste correzioni è utilizzabile nel regime A.

## Implicazione per le prove in corso

Conviene leggere DELTA con i criteri già approvati e riportare separatamente il suo errore di livello. La diagnosi suggerisce di misurare se un diverso trattamento dei canali consenta di stimare meglio la postura dall'EMG senza perdere il movimento. Il vantaggio di un filtro spaziale resta da dimostrare. Le ipotesi vanno sviluppate sul train senza scegliere i parametri sui 15 utenti.
