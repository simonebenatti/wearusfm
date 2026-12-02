# 300M a 49.046: training concluso, valutazione in corso

2 dicembre 2026, lettura scientifica GPT alla richiesta di Simone. Stato
Leonardo verificato in sola lettura alle 17:50 CET; nessun invio o modifica
alla catena. Claude resta l'operatore unico.

## Completamento e stato della valutazione

Il training **ha raggiunto 49.046 passi**. Il job finale 65361388 è
COMPLETED 0:0 dal 29/11 alle 11:44:47, dopo 8:01:15. Ricevuta e quattro
rank confermano il completamento, senza modifica del run precedente.
Codice congelato: `87da975bc0fd4824684e166659bb996e118ff107`.
Checkpoint finale SHA256:
`97da1369991bbc4fbc4396602d48abe1098e3098b8fd561291bc075549b0c3a5`.

Le prove sono nel ramo operativo `claude/scaling-49046-ops-20261123`,
letto a `009c2dda`, sotto
`results/infra/scaling_49046_20261118/evaluation/evidence/`:
`train-final/`, `archive/`, `checkout-extraction/` e `gates/`.
L'archivio dei checkpoint è concluso (65935308, COMPLETED 0:0).

| Fase | Job | Stato osservato |
|---|---:|---|
| Training finale 300M | 65361388 | COMPLETED 0:0 |
| Archivio checkpoint | 65935308 | COMPLETED 0:0 |
| Checkout delle estrazioni | 65935703 | COMPLETED 0:0 |
| Estrazione posa 300M | 65935853 | RUNNING, 1:39:07 |
| Estrazione P1 300M | 65935854 | COMPLETED 0:0, 29:34 |
| Estrazione P2 300M | 65935855 | RUNNING, 1:39:07 |

Le tre estrazioni sono partite il 2/12 alle 16:11. Le estrazioni del controllo
30M sono già concluse e accettate. In questo controllo non risultano ancora
fit o confronto finale a 49k: **le cache non sono score delle sonde**.
Per P1 il COMPLETED è stato verificato nello scheduler; questa lettura non
sostituisce l'accettazione della ricevuta e delle cache da parte dell'operatore.
Snapshot testuale di `sacct -P` archiviato accanto all'estratto diagnostico.

## Nuova evidenza scientifica disponibile

Letti da Leonardo i due file diagnostici già prodotti dal training,
verificandone gli SHA256 completi contro la ricevuta finale prima di
estrarre i valori. Nessuna nuova inferenza o riaddestramento.

- `fixed_eval.jsonl`: `2abee16e3d31a06f071e60d0cb0660743ef655e8cb953263cf207ea0a45db3aa`.
- `pose_panel.jsonl`: `162d5bf56bd527852a373694a87c29bef0351b1fb24ce2f665d54e7a16797741`.

I 20 punti di ciascun file coprono 39.500–49.000, ogni 500 passi.
Il training è concluso a 49.046; **l'ultima misura periodica è a 49.000**.
Il confronto usa i punti cronologici, senza scegliere il punto migliore.
I valori 20.000 e 39.000 provengono dalla lettura verificata del 26/11.

Il pannello principale valuta lo **student su 256 finestre fisse di 32
utenti di training**. Identità e supporto sono invariati fra i due segmenti:
`panel_sha256=04d32d6491d7bb29acdde18898b938f13effc513aded506af7e4e8d9f6a63a6f`.
Definizione delle metriche: `_pose_panel_errors` nel trainer congelato.

| Pannello posa, student/train | 20.000 | 39.000 | 49.000 | 39k → 49k |
|---|---:|---:|---:|---:|
| MSE standardizzata ↓ | 0,941528 | 0,840196 | **0,724507** | **−13,77%** |
| MAE, radianti ↓ | 0,291992 | 0,268223 | **0,239359** | **−10,76%** |
| Varianza temporale predetta | 0,057270 | 0,052116 | **0,071047** | **+36,32%** |

Da 20k a 49k la MSE diminuisce del 23,05% e la MAE del 18,03%.
Il segnale è più incoraggiante della lettura a 39k: l'errore continua a
scendere e la variabilità temporale delle predizioni ora aumenta.
Questo è progresso nell'ottimizzazione sul train, non ancora prova di
generalizzazione o di superiorità del 300M.

Il secondo insieme fisso, più piccolo (8 batch misti, 32 finestre posa),
mostra un beneficio meno uniforme:

| Fixed eval, student/train | 39.000 | 49.000 | Variazione |
|---|---:|---:|---:|
| MSE posa ↓ | 0,736655 | 0,725055 | −1,57% |
| MAE posa, radianti ↓ | 0,253099 | 0,260532 | **+2,94%** |
| Loss totale ↓ | 1,637803 | 1,569662 | −4,16% |

Il peggioramento della MAE rispetto a 39k resta nella lettura; non presentiamo
il miglioramento del pannello ampio come universale. Entrambi gli insiemi
sono diagnostiche fisse di training.

## Interpretazione e passo successivo

La dose aggiuntiva ha prodotto un miglioramento interno misurabile. In questo
segmento aumentano insieme i passi e l'esposizione al decay del learning
rate: non possiamo attribuire separatamente il guadagno al solo decay.

La varianza predetta maggiore significa traiettorie meno piatte, ma non
dimostra che seguano meglio il bersaglio: servono concordanza temporale e
metriche dinamiche sui soggetti esclusi. La MSE del pannello mescola livello
e movimento e **non è E_dyn**. Non va confrontata numericamente con E_dyn
della ridge 30M o con risultati teacher su altri supporti.

La catena già approvata deve ora completare le estrazioni, verificarne
ricevute e integrità, quindi eseguire validazione, benchmark e fit CPU,
aggregati e confronto teacher 30M/300M alla stessa dose. Non serve nuovo
training del FM per ottenere questi risultati. I primari congelati restano
EPN612 ed E_dyn; nessun verdetto sullo scaling viene anticipato dai pannelli.
Restano un solo seme di pretraining e popolazioni di sviluppo.

Estratto scalare e provenienza:
`results/infra/scaling_49046_20261118/science_readout_20261202/diagnostics_300m49k.json`.
Il critico indipendente ha ricalcolato le variazioni dai JSON nuovi e del
26/11 e approvato la lettura, inclusi la discordanza fra pannelli e i limiti
student/train. La sua verifica è locale; gli hash remoti sono stati
verificati da GPT durante questa raccolta.

Nessun nuovo job, retry, modifica del protocollo o richiesta di consenso.
