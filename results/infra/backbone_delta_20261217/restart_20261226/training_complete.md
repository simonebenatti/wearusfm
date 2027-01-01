# DELTA · Training completato a 49.046 passi

1 gennaio 2027 · [Ricevuta finale](train_resume_receipt.json) · [Controlli e consuntivo](train_resume_evidence.json) · [Piano e vincoli](../../../../docs/backbone_delta_execution_20261217.md)

Il 31 dicembre il job 513183 ha ripreso il modello al passo 19.618 e completato i 29.428 aggiornamenti residui. Avvio alle 12:17:59 e fine alle 20:58:08 CET dopo 73 h 38 min 01 s di coda. SLURM registra COMPLETED 0:0. La ricevuta del trainer riporta PASSED, quattro processi, 272 tensori addestrabili, 49.046 aggiornamenti e arresto alla dose prevista. Tempo del trainer di 1,055 s per aggiornamento della ripresa, picco per GPU di 22,26 GiB.

## Integrità e risorse

- Il checkout remoto riporta `654ae34e02b82d2b25b30e60c189c68fb540418b` e risulta pulito. La review `da5dc074` è ancora su `origin/claude/scaling-49046-ops-20261123` con contenuto invariato. Verificati release, inizializzazione, layout DDP, ricevute del collaudo, genitore 421898 e ultimo segmento.
- Confrontate le due ricevute e ricalcolati dimensioni e SHA-256 dei 34 file elencati su entrambe le radici. Tutti coincidono. Le prime 19.618 righe delle metriche e le prime 40 misure del pannello coincidono con le impronte del segmento iniziale. Riconciliati i parametri finali di student e teacher con il riepilogo del trainer.
- Archivio `$WORK/wearusfm_runs/archive/backbone_delta_20261217/train-resume` con 2.169.696.327 byte di prodotti oltre alla ricevuta. I checkpoint a 39.237 e 49.046 sono rispettivamente `checkpoint_predecay.pt` e `checkpoint_postdecay.pt`. Il secondo coincide con `checkpoint.pt`, SHA-256 `a7ff6654f241b70050fa7576eef0679711aca83103acb6bb3c1f8d8b43cbd3c4`. Nessun peso su Git.

| Fase | Job | Tempo di allocazione | GPU-ore | Core-ore |
|---|---:|---:|---:|---:|
| Checkout | 412981 | 00:00:56 | 0 | 0,0622 |
| Collaudo | 413349 | 00:14:24 | 0,9600 | 7,6800 |
| 0 → 19.618 | 421898 | 05:41:38 | 22,7756 | 182,2044 |
| 19.618 → 49.046 | 513183 | 08:40:09 | 34,6767 | 277,4133 |
| **Totale, inclusi checkout e collaudo** | | **14:37:07** | **58,4122** | **467,3600** |

Il solo training ha richiesto 14 h 21 min 47 s e 57,4522 GPU-ore. Il preventivo includeva 96 GPU-ore prenotate con il collaudo. Tempi di attesa in coda esclusi.

## Pannello di training e limiti

Per continuità con la [lettura intermedia](../panel_interim_20261229/README.md) riportiamo le ultime dieci misure disponibili per segmento sul pannello fisso dello studente mascherato, 32 utenti del training e 256 finestre valide. Si tratta di medie descrittive a posteriori su misure ripetute ogni 500 passi.

| Intervallo | MAE medio | Varianza temporale media delle predizioni standardizzate |
|---|---:|---:|
| 15.000–19.500 | 16,255° | 0,04588 |
| 44.500–49.000 | 14,155° | 0,06491 |

L'errore diminuisce del 12,92% nello stesso modello. La maggiore variabilità non stabilisce se la stima segua il movimento. L'effetto specifico del residuo richiede il confronto appaiato con C0 a pari passo sui 15 utenti di sviluppo, con teacher EMA e criteri C-1. Nessuna valutazione sui 15 inclusa in questo consuntivo. La review del confronto intermedio a 19.618 è separata.
