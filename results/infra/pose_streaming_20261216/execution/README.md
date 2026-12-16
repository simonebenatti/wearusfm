# Replay streaming T100-G 49.046 — raccolta conclusa, 16/12/2026

Ramo operativo `codex/pose-streaming-exec-20261216`, codice congelato `c783a0252591e073f719fb3d7acd20a04e3e075e`, protocollo preregistrato `ca591cd7`. Nessuna modifica a src/ o scripts/, nessun aggiornamento pesi.

## Esecuzione e risorse

| ID logico | SLURM | Esito | Tempo | Nodo |
|---|---:|---|---:|---|
| STREAM49-checkout-20261216 | 109455 | COMPLETED 0:0 | 30 s | login08 |
| STREAM49-replay-20261216 | 109473 | COMPLETED 0:0 | 417 s | lrdn0067 |

Due soli invii accettati nel ledger, nessun rifiuto o retry. Replay accodato con `afterok:109455`. Consuntivo sacct -X: **0,115833 GPUh e 0,960000 coreh**, entro i tetti 2 GPUh / 16,333333 coreh. MaxRSS batch: checkout 246716 KiB, replay 1728232 KiB (RAM host, non picco della memoria GPU).

Deploy `refs/heads/deploy/pose_streaming_20261216` e checkout `/leonardo_work/IscrB_WearUsFM/wearusfm_campaigns/pose_streaming_20261216` verificati allo SHA congelato. Coda vuota e nessuno SWAP prenotato al primo invio, quota WORK circa 128,6 GiB libera. EMG e posa esclusi dai nove alberi dello scambio. Nessuno spostamento o rinfresco degli input. Precheck di input: commit `ad685964`, nel ramo operativo della posa appaiata.

## Risultati descrittivi

59 finestre, 15 utenti, 29 finestre dinamiche; campione a chiave previsto dal protocollo, non l'intero pannello offline. Una GPU A100, batch 1, aggiornamenti ogni 25 ms. Servizio per aggiornamento: mediana **36,871 ms**, p95 **37,932 ms**, massimo **38,809 ms**.

| Misura | Riferimento offline | Scadenza 50 ms | Scadenza 100 ms |
|---|---:|---:|---:|
| Uscite dell'istante corretto entro scadenza | — | 0% | 0% |
| Latenza dell'istante corretto, mediana | — | 1002,3 ms | 1076,1 ms |
| Età media dell'ultima posa disponibile | — | 656,1 ms | 672,3 ms |
| MAE macro utenti, gradi | 14,6295 | 15,6059 | 15,6355 |
| RMSE centrato dinamico macro utenti, gradi | 13,8572 | 17,7841 | 17,8688 |
| Rapporto escursione | 0,4685 | 0,4431 | 0,4482 |

Il report ha copertura 1 per entrambi i rami: indica disponibilità di una posa precedente, **non** rispetto della scadenza. Il contrasto appaiato MAE 100−50 è +0,02963 gradi, IC utenti [0,00935; 0,05052], 2.000 repliche con il seme preregistrato. Non rappresenta un successo in tempo reale di uno dei due rami.

Il servizio supera l'intervallo di arrivo: la coda seriale simulata cresce dentro ogni finestra. Questi risultati descrivono questa implementazione del forward su storia di 4 s a ogni aggiornamento. Il replay ricostruisce le consegne dagli intervalli misurati e azzera la coda fra finestre; non è una misura del dispositivo completo. Staging da disco, caricamento e warmup esclusi dal cronometro; sensore, trasporto e display non misurati. Il riferimento offline non usa la medesima preparazione causale. Onset, R² e punteggi per utente sono conservati integralmente nel report; nessuna selezione di un nuovo candidato o modifica scientifica è stata fatta dall'operatore.

## Integrità e consegna

`report.json` e `replay.npz` copiati da WORK e confrontati byte per byte tramite SHA256, come i due log. Il runtime produce questi due risultati, non una ricevuta autonoma: `operator_receipt.json` è esplicitamente un'attestazione di raccolta successiva. `verification.json` e `verify_collection.py` documentano forme, provenienze e ricomputazione delle metriche senza inferenza. Tutti i numeri e conteggi ricostruiti; differenza massima 1,78e-7 nelle riduzioni float32 fra Leonardo e Mac, non uguaglianza a 1e-12. Coda e scadenze ricostruite anche con una ricorrenza indipendente e confrontate a 1e-12. I file originali e il report autoritativo restano invariati.

SHA report `fc7ccf2f60b6e55a6cc14dc350f42c466aad33f97ee4376dfc14816be538b8b2`; SHA NPZ `42ea8aac25bbde2b674e6bb2a2f05292799fb6afbd4d2ec2d62920a5fb6f764f`. Checkpoint `bfa6141fc2ed6505d2f582a46f0c04f36fd35f867e8cff2b11555b241947a490`, manifest preflight `ce59c9637a99b07e9e88464356bef76651e437418cbc7dec8481be157b67f204`.

Originali persistenti: `/leonardo_work/IscrB_WearUsFM/wearusfm_runs/results/pose_streaming_20261216/replay/`. Report, NPZ, log e prove conservati anche in questo ramo. Nessun altro job o monitor attivo previsto dalla campagna; nessuna residual e nessun nuovo training. La lettura scientifica e l'eventuale seguito spettano alla chat richiedente.
