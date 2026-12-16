# Quanto movimento arriva a scadenza

Teacher WearUsFM 30M T100-G, 49.046 passi, testa di posa congelata. Job Leonardo 109473 completato con uscita 0:0 in 6 min 57 s. Sono state rilette 59 finestre di 4 s su tutti i 15 utenti di sviluppo, 29 nello strato dinamico. Sono confronti entro le stesse finestre. [Rapporto numerico e risultati per utente](execution/report.json). Il campionamento per strato limita l'interpretazione della media come stima sull'intero dataset. [Protocollo registrato](../../../docs/pose_streaming_20261216.md).

## Consegna a 40 Hz

Su una A100, a batch 1, il percorso completo di aggiornamento impiega 36,87 ms di mediana, 37,93 ms al 95° percentile e 38,81 ms al massimo. Un nuovo blocco arriva ogni 25 ms. La simulazione della coda seriale, senza scarto di blocchi, ricomincia per ogni estratto. Sul ritaglio centrale nessuna stima del timestamp richiesto arriva alla sua scadenza. È sempre disponibile una stima precedente. La misura comincia con l'EMG già acquisito in memoria ed esclude il trasporto da un dispositivo.

| Misura sul medesimo ritaglio | Offline bidirezionale | Disponibile a 50 ms | Disponibile a 100 ms |
|---|---:|---:|---:|
| Stima del timestamp esatto in tempo | — | 0% | 0% |
| Ritardo mediano di consegna dello stesso timestamp | — | 1.002 ms | 1.076 ms |
| Età media della posa mantenuta rispetto al bersaglio | — | 656 ms | 672 ms |
| MAE macro per utente | 14,63° | 15,61° | 15,64° |
| RMSE della variazione centrata sulle finestre dinamiche | 13,86° | 17,78° | 17,87° |
| Escursione prevista/reale nei blocchi eleggibili | 46,9% | 44,3% | 44,8% |
| Oscillazione RMS in quiete | 1,42° | 1,53° | 1,55° |

Il MAE disponibile a 100 meno quello a 50 ms è +0,030° (IC95% appaiato sugli utenti da +0,009 a +0,051°). Il divario sull'errore angolare è modesto. In entrambi i regimi la coda cresce perché il costo di un aggiornamento supera il periodo di acquisizione. Il ramo a 100 ms usa 50 ms in più di segnale dopo il centro della patch. Entrambi riservano 37,5 ms di calcolo.

Tra i 2.889 avvii cinematici di riferimento dei singoli giunti, l'allarme online nel verso corretto arriva entro 50 ms in 25 casi (0,87%, 1.903 allarmi senza coppia) ed entro 100 ms in 42 casi (1,45%, 1.942 senza coppia). Si contano gli orari di consegna degli allarmi. Il precedente 9,22% usava un altro rilevatore e una tolleranza offline di ±250 ms.

## La traiettoria che il modello aveva calcolato

Associando ciascuna uscita al suo timestamp anche quando arriva tardi, il MAE è 14,41° e 14,39° e il RMSE dinamico centrato è 14,36° e 14,29° (rispettivamente 50 e 100). L'escursione arriva al 51,7% e al 51,9% di quella vera. Una parte importante dell'errore nel movimento consegnato deriva quindi dalla coda. La compressione dell'ampiezza resta già nelle previsioni dello stesso istante. Il confronto con l'offline comprende anche il passaggio a filtro causale e calibrazione sul passato.

L'R² medio per utente e giunto, usato da solo, è instabile: a 50 ms la media fra utenti è −47,82 e la mediana dei loro punteggi è −0,55. Per un utente la media sui giunti vale −709,67. Il giunto col punteggio peggiore presenta appena 0,148° di deviazione standard nel bersaglio. Un ricalcolo indipendente dagli array pubblicati riproduce sia i due MAE sia le frazioni di stime puntuali. L'errore in gradi, il movimento e il rispetto delle scadenze rispondono a domande distinte.

![Traiettoria dell'indice e distribuzione dei tempi di consegna](traiettoria.png)

Per verificare il miglioramento dovuto a una residual occorre un termine di paragone che sostenga la cadenza. Il primo confronto proposto è sullo stesso checkpoint: eliminare l'accumulo di blocchi e verificare qualità e latenza con la medesima griglia. L'attenuazione residua a timestamp esatto motiva una prova della residual dopo questo controllo.
