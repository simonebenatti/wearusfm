# Linea 2 · Diagnostica CPU P1–P2 del teacher a 49.046

**Preparazione per la review di Claude 2.** Piano bloccato. P0=A deciso da Simone. La review e il via a questa analisi restano distinti dalla scelta di A e da TemporalDelta. [Valutazione scientifica](reviews/pose_mae_10gradi_20261221.md) e [soglie fissate prima della lettura](https://github.com/simonebenatti/wearusfm/blob/b684ed125494b67ab32de686a0765be21b46894c/docs/decisioni.md). Nessun calcolo su nuovi esiti reali durante la preparazione.

## Dati e controlli

Stesso teacher e supporto della [prova appaiata](real_pose_paired_protocol_20261202.md). Gli input sono agganciati agli SHA-256 già presenti nel [manifest](../results/infra/real_pose_paired_20261216/execution/preflight/manifest.json) e nella [ricevuta delle due predizioni](../results/infra/real_pose_paired_20261216/execution/prediction_arrays_WORK.json). Il modulo storico `scripts/trajectory_pose/panel.py` verifica anche le ricevute stesse. File necessari prima della partenza, da controllare senza modificarli.

| File | Collocazione prevista | Byte |
|---|---|---:|
| val.npz | WORK, wearusfm_runs/results/consolidation_long_20261105/49046/pose/val | 4.593.977.338 |
| raw_rad.npy, ema_rad.npy | WORK, wearusfm_runs/results/real_pose_paired_20261216/inference | 439.216.768 ciascuno |
| pose_stats.json | SCRATCH, data/processed/emg2pose_pose, copia identica nota sul Mac in wearusfm_local/pilot_posa | 7.377 |
| emg2pose_metadata.csv | WORK, data/raw/emg2pose_mini | 5.674.462 |

La lettura usa i percorsi nelle ricevute e link temporanei nella directory del risultato. Nessuna copia del grosso archivio sul Mac, nessuna rigenerazione dei bersagli, nessun accesso a segnali o etichette del test. Il CSV serve per condizioni e controllo di disgiunzione degli utenti. Se manca un file, fermarsi prima dell'invio. Il file di statistiche sulla macchina locale ha il digest previsto. Un eventuale ripristino sul cluster non è incluso.

- Applicare le verifiche di `panel.load` a predizioni, checkpoint, statistiche train, maschere, unità, supporto e parità per utente, compresi i momenti centrati e gli E_dyn storici. Controllare sulle 1.950 registrazioni val (1.618 User e 332 User-Stage) l'identità di CSV e manifest, condizione e mano. Agganciare le 18.548 finestre alle registrazioni. Abortire per sovrapposizioni entro registrazione, identità o copertura incoerenti. L'intero pannello deve riprodurre le 16.647 finestre con bersaglio e i 41.195.100 angoli. I due moduli devono restituire la stessa baseline FM anche per ogni singolo utente.
- MAE in gradi per utente aggregando gli angoli validi nel crop [6,154), poi media fra utenti. Intervalli percentili 95% su utenti come fissato il 21/12. Gli IC sui sottogruppi riguardano chi ha supporto. Con meno di due utenti niente IC. Per i tre giudizi di P2 sono necessari 15 utenti, senza sostituire i mancanti. Confronti diagnostici, nessuna selezione di un modello sul migliore dei tre.

## P1 · Come si distribuisce il MAE

`p1.json` riporta per tutte le finestre, condizione CSV, fase e giunto, MAE macro, pooled, IC e per utente, con conteggi. FM teacher, TEMPONet grezza ed EMA, media train costante per giunto, semisomma fra FM e TEMPONet grezza. La statistica train congelata non contiene la mediana. Esclusa, senza ricavarla dalla validazione. Calcolare il peso di User-Stage nella media macro come media fra utenti delle frazioni di angoli validi in quella condizione. Le finestre sono unità di supporto, gli utenti unità di ricampionamento. Non applicare correzioni ricavate da un altro modello per passare alla metrica ufficiale.

## P2 · Diagnostica sulle predizioni FM

`p2.json` riporta riferimenti e differenze sugli stessi punti. Convenzione del residuo r = vero − previsto. Nessuna delle correzioni che accede alla posa vera è un candidato al traguardo A.

1. **Livello.** Aggiungere la mediana temporale di r per finestra e giunto. Controllare che il MAE per finestra non aumenti e che il residuo centrato resti identico entro 10⁻⁹ gradi. Un solo tempo valido consente la correzione esatta su quel punto. Il controfattuale complementare conserva la media di r e pone a zero la parte centrata. Non sommare i due MAE. Confrontare l'oracolo con 10° secondo la regola del 21/12.
2. **Gerarchia dell'errore.** Usare gli stessi istanti e gradi, anche con una sola patch valida. Per ogni utente e giunto aggregare le medie dei residui con pesi pari agli istanti validi. Calcolare la somma dei quadrati delle medie pesate per numerosità a ogni livello annidato, sottraendo il livello precedente. Ordine utente → polso → sessione entro polso → registrazione → finestra → istante. Dividere per gli elementi validi dell'utente, poi media equiponderata. Separare il secondo momento degli scarti utente nelle parti bias comune² e varianza tra utenti, per giunto. Per singolo utente la voce user comprende il bias comune. Le componenti macro devono ricostruire la MSE macro in gradi². L'ordine della gerarchia conta e la scomposizione è descrittiva.
3. **B.** Simulazione di trasferimento tra sessioni. Per ciascun utente e polso, fissare la prima sessione CSV in ordine lessicografico, prima di controllare l'eleggibilità. Ordinare per stem e inizio, prendere i primi k crop completi. Nessuna sostituzione di sessione se mancano esempi. Correggere tutte le altre sessioni dello stesso polso con la mediana dei residui per giunto della calibrazione. La convenzione definisce una partizione riproducibile, senza garanzia di ordine di acquisizione o di nuovo indossamento. k=4 primario del controllo, ossia 14,8 s etichettati **per polso** in quattro finestre di 4 s eventualmente distanti. Nella sensibilità entro sessione escludere tutte le registrazioni usate per calibrare. Mostrare conteggi e righe di calibrazione. Confrontare ogni k con la propria baseline appaiata. Al variare di k può cambiare anche la copertura.
4. **C.** Offset da r alla patch 6, solo se valida, punteggio sulle patch valide [7,154). Il riferimento statico mantiene l'angolo vero della patch 6. Sensibilità con mediana di r su [6,16) interamente valido, punteggio [16,154) e variante a una posa rivalutata sullo stesso suffisso e stesse finestre. Sono stime offline condizionate a patch mediate e su orizzonti più brevi dei 5 s ufficiali. Il proxy a 250 ms contiene più informazione della posa singola.

## Piano e raccolta

[Preventivo CPU](../results/infra/pose_mae_20261221/plan.json), partizione lrd_all_serial. Le durate sono tetti di prenotazione e non misure di runtime.

| Passo | ID | CPU | Memoria | Limite | Minuti-core |
|---|---|---:|---:|---:|---:|
| Checkout | POSEMAE-checkout-20261221 | 4 | 2 GiB | 5 min | 20 |
| Analisi dopo checkout riuscito | POSEMAE-analysis-20261221 | 1 | 12 GiB | 30 min | 30 |
| Totale | | | | 35 min oltre alla coda | 50 |

Zero GPU, 0,8333 core-ore richieste, senza stima delle maggiorazioni di contabilizzazione. Nessuna allocazione effettuata. La macchina legge circa 5,48 GB dai file esistenti, con più passate sui contenuti necessari. Non servono pesi, fit neurali o nuova estrazione.

- Al rilascio, registrare la review di Claude 2 e il via di Simone, cambiare lo stato del piano da `blocked` a `released` in commit esplicito, verificare SHA completo su origin e pubblicare su Leonardo soltanto il riferimento dedicato `deploy/pose_mae_20261221`. Verificare che gli input siano disponibili, che la destinazione non esista e che il launcher sia l'unico operatore. Prima di ogni invio leggere ledger e state dell'ID. Riconciliare qualunque stato ambiguo prima di agire.
- Preparazione dal worktree rilasciato con `python3 scripts/pose_mae/launch.py checkout SHA`, poi `python3 scripts/pose_mae/launch.py analysis SHA`. Il programma chiama il preparatore comune e stampa i campi cmd e workdir. Passarli direttamente allo strumento di esecuzione per ciascuna fase. Il submitter comune vincola la seconda al successo della prima. Nessun invio diretto con sbatch e nessun retry automatico.
- Esigere COMPLETED 0:0 per entrambi, consuntivo di CPU, tempo e memoria, log, stato e hash di receipt.json nel log finale. Recuperare `audit.json`, `p1.json`, `p2.json` e `receipt.json` da WORK sotto `wearusfm_runs/results/pose_mae_20261221`. Verificare con `python3 -m scripts.pose_mae.verify CARTELLA SHA JOB_ID SHA256_RICEVUTA` nel checkout di release. Nessun rapporto parziale. Pubblicare evidenze, risultati, conteggi, consuntivo, decisioni e registro. Una nuova prova richiede una decisione distinta.
