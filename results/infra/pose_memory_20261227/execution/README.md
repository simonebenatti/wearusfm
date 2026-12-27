# Memoria fra finestre · Risultati del 27 dicembre 2026

**Esito primario `worse_than_reset`.** Sul sottoinsieme con una finestra precedente contigua, conservare lo stato della GRU aumenta l'errore di posa di **0,397°** rispetto al lettore addestrato ripartendo da zero. L'IC95% appaiato è **[+0,235°, +0,557°]**. Il punto supera la soglia di danno di 0,30° e l'intervallo esclude zero, come richiesto dal [protocollo](../../../../docs/pose_memory_20261227.md). Il suo limite inferiore rimane sotto 0,30°. L'errore cresce per 13 utenti su 15. Il teacher T100-G 30M da 49.046 passi resta congelato.

## Cosa cambia tra i lettori

MAE macro in gradi sui 15 utenti. Le ultime tre colonne riguardano il medesimo tipo di correzione additiva, costante per ciascun giunto nei quattro secondi. Reset azzera lo stato a ogni finestra anche in training. Off usa i pesi di memoria con azzeramento solo in inferenza.

| Pannello | Unità valutabili | Angoli | Testa originale | Reset | Off | Memoria |
|---|---:|---:|---:|---:|---:|---:|
| Con storia, primario | 3.370 su 3.908 finestre | 8.102.520 | 13,640 | 14,324 | 14,425 | 14,721 |
| Intera validazione | 16.647 su 18.548 finestre | 41.195.100 | 14,159 | 14,854 | 14,874 | 14,924 |
| Errore sul cambio di angolo a 325 ms | 2.578 passaggi | 51.560 | 7,410 | 8,557 | 8,599 | 8,347 |

Differenze appaiate in gradi, memoria meno il lettore indicato. Valori positivi indicano più errore con la memoria. IC95% percentile marginali su 10.000 ricampionamenti degli utenti, seme 20261221.

| Pannello | Rispetto a reset | Rispetto a off | Rispetto alla testa originale |
|---|---:|---:|---:|
| Con storia | +0,397 [0,235, 0,557] | +0,297 [0,200, 0,398] | +1,082 [0,764, 1,414] |
| Intera validazione | +0,070 [0,016, 0,123] | +0,050 [0,030, 0,074] | +0,766 [0,574, 0,923] |
| Cambio a 325 ms | −0,210 [−0,321, −0,074] | −0,252 [−0,312, −0,195] | +0,938 [0,787, 1,112] |

A parità di pesi, mantenere lo stato peggiora la posa rispetto a off per tutti e 15 gli utenti con storia. Anche reset e off restano sopra la testa originale in media. Sui cambi tra l'ultima patch valutata e la prima della finestra successiva, la memoria attenua parte dell'errore rispetto agli altri correttori. La testa originale mantiene l'errore più basso anche su questi cambi. La correzione costante lascia invariata la dinamica centrata entro finestra per costruzione.

La memoria può intervenire sul 20,2% delle finestre valutabili. Fra quelle con storia sono rappresentate 17 attività su 29, di cui 1.532 finestre su 3.370 (45,5%) nell'attività unconstrained. Nel train ci sono 528 transizioni, su appena 60 sequenze di più finestre fra 1.379. Il dato delimita questo lettore e la copertura della cache. La causa del peggioramento rimane aperta. Si tratta di validazione di sviluppo mista User e User-Stage, un solo seme, tutte le informazioni EMG della finestra corrente. Nessuna conclusione sullo streaming o sul test ufficiale. Nessuna promozione o altra esecuzione.

## Tracciabilità

Rilascio `8512e9a889d877d2b03298b2daae8f8bd3bb2e95`. Checkout 473961 e analisi 473964 con dipendenza afterok, entrambi COMPLETED 0:0, nessuna ripartenza. Rispettivamente 20 s × 4 CPU e 79 s × 2 CPU, totale 238 secondi CPU allocati, **0,066111 core-ore e 0 GPU-ore**. Picco RSS del passo batch di analisi 3.173.808 KiB. Nel log un avviso di deprecazione di Transformers. Dati in [contabilità](accounting.txt), [passi SLURM](slurm_steps.txt) e [ledger dei due ID](ledger.tsv).

Verifica sul Mac allo SHA del rilascio, prima di modificare il worktree. ID dal ledger e impronta della ricevuta dal log `MEMORY_COMPLETE`. Su una copia del rilascio con NumPy e la cartella di raccolta in RACCOLTA si ripete con

```bash
python3 -B -m scripts.pose_memory.verify "$RACCOLTA" 8512e9a889d877d2b03298b2daae8f8bd3bb2e95 473964 e761a2683259148b134867ddea3393c3d2b04678235984578cf9870b961eb46a
```

[Controlli operatore](operator_checks.json) e [digest su WORK](sha256_WORK.txt). Identità e parità P1 per utente, 40.788 parametri e 1.056 aggiornamenti per lettore, 21 intervalli ricalcolati anche tramite molteplicità dei ricampionamenti. Scarto massimo degli intervalli inferiore a 6 × 10⁻¹⁵ gradi. Verificata per utente la differenza memoria meno off su tutto il pannello rispetto alla differenza sul sottoinsieme pesata per la frazione di angoli con storia. Copiati dai risultati solo [ricevuta](receipt.json), [audit](audit.json), [fit](fits.json) e [rapporto](report.json). L'impronta di readers.pt è stata verificata su WORK. I pesi rimangono esclusivamente lì.
