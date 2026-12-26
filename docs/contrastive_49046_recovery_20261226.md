# Linea 3 · recupero dopo il job 110748

**26/12/2026 · proposta per Simone, nessuna autorizzazione di esecuzione.** Il nuovo tentativo proposto riguarda soltanto C0 da 19.618 a 39.237, su quattro GPU. Claude «0- leggi le tabelline» rimane l’unico operatore. Questo testo e il preventivo non costituiscono una release.

## Esito e limite della diagnosi

Ho verificato il [registro di Claude](https://github.com/simonebenatti/wearusfm/commit/a93ae7fd6786e6c96f0623aac3e716cb8395e44d) contro gli [estratti locali](../results/infra/contrastive_targets_20261118/extension_recovery_20261226/evidence.json) raccolti il 26/12 e il [deploy](https://github.com/simonebenatti/wearusfm/commit/a63d9e275a8ae9eea401e062717b4d06e14d7896). Il checkout 110551 ha impiegato 46 s. Il 17/12 il job C0 110748 ha chiuso con FAILED 1:0 dopo 33.174 s. Lo stato resta quello anche dopo la diagnosi. A 19.618 i tre genitori e i risultati restano invariati.

- L’attesa di 304,66 s su 305,61 al passo 33.350 precede una stampa regolare al 33.400 (attesa 0,01 s su 2,04). Il log stampa un passo ogni 50. Il tempo dei dati è il massimo fra rank dell’attesa residua, compresa la preparazione del batch. L’ultima stampa non certifica l’ultimo aggiornamento. [Raccolta e prefetch](https://github.com/simonebenatti/wearusfm/blob/a63d9e275a8ae9eea401e062717b4d06e14d7896/src/wearusfm/training/run.py#L534-L547)
- Il watchdog ha rilevato sui rank 1–3 due ALLGATHER e una ALLREDUCE in attesa per circa 643 s, con limite di 600 s. Le tracce documentano un blocco distribuito. Una lentezza del percorso dati è plausibile. Mancano dati per attribuire il blocco a un file, al filesystem, al rank 0 o a una causa di sicurezza. Tra l’ora del checkpoint indicato a 33.000 e l’ultima stampa corrono circa 38 minuti per 400 passi. Anche il ritmo medio dell’intero tratto rischia di sottostimare la coda.
- **Secondo problema indipendente.** 32.040 s fra 19.619 e 33.400 danno circa 2,325 s per aggiornamento. Il limite del trainer dopo la preparazione era 38.909 s per 19.619 passi, cioè 1,983 s per passo. Prolungare solo il timeout NCCL lascerebbe questo rischio.

## Scelta del genitore e ordine

La [G-1 firmata a 214a11bd](https://github.com/simonebenatti/wearusfm/blob/214a11bd38e04bd1c9a56e28d00471fe78f93859/docs/contrastive_long_release_20261203.md#L31-L37) richiede lo stesso checkpoint di partenza e gli stessi sorgenti di training per una fase sostitutiva. Il [controllo DDP](https://github.com/simonebenatti/wearusfm/blob/a63d9e275a8ae9eea401e062717b4d06e14d7896/src/wearusfm/training/ddp_resume.py#L15-L41) ammette 19.618 → 39.237 e 39.237 → 49.046. Il file da 463.152.404 byte indicato a 33.000 su SCRATCH va preservato per la diagnosi. Non ho aperto il payload. Mancano una chiusura di fase valida e una rilevazione dei gruppi DDP a quel confine. Usarlo richiederebbe una deroga, nuovi controlli e una ripresa aggiuntiva solo per C0.

**Propongo di rifare C0 dalla copia verificata di WORK** del job 67014911, checkpoint SHA-256 `19d8ed21cd147fb2a116c6417e033b1a7399d189e34a8509d0a194409a99cd58`. Mantenere identici sorgenti di training, stato completo, ordine dati, quattro rank, ricetta, limiti scientifici, preparazione neutra prima dell’aggiornamento 19.619 e WSD fino a 49.046. Non importare i log del tentativo fallito nella nuova cartella. Conservare il suo stato e collegarlo alla nuova ricevuta. La scelta ignora le misure di posa.

**CN e CR restano sospesi.** Il [protocollo dell’operatore](contrastive_49046_handoff_20261216.md#L117) richiede la prima cella in esecuzione o completata con successo. La presenza dei file DDP a 19.619 del job fallito non lo rende idoneo. Inoltre i tre bracci condividono il percorso dati. Propongo di aspettare il completamento della nuova C0 a 39.237 per verificare anche la parte tardiva, prima di dimensionare CN, CR e le tre fasi di decay. Il primo aggiornamento verificato da solo non dà la velocità sul tratto critico.

## Preventivo aggiuntivo

[Conti riproducibili](../results/infra/contrastive_targets_20261118/extension_recovery_20261226/estimate.py) · [Dati e scenari](../results/infra/contrastive_targets_20261118/extension_recovery_20261226/estimate.json). A 4 GPU e 32 CPU valgono il ritmo osservato di 32.040 / 13.781 s, la maggiorazione del 50%, 300 s finali di riserva e l’arrotondamento per eccesso a 5 min del [piano precedente](contrastive_49046_plan_20261216.md). Le ore locali includono un checkout nuovo da 4 CPU per 240 s. La proiezione esclude coda e preparazione.

| Partenza | Passi | Durata stimata | GPU-ore stimate | Limite job | GPU-ore richieste | Ore locali richieste |
|---|---:|---:|---:|---:|---:|---:|
| 19.618, proposta G-1 | 19.619 | 12 h 40 | 50,68 | 19 h 10 | 76,67 | 613,60 |
| 33.000, solo sensibilità con deroga | 6.237 | 4 h 02 | 16,11 | 6 h 10 | 24,67 | 197,60 |

Il limite effettivo del trainer proposto è 68.700 s meno la preparazione. Inviluppo con i margini contabili precedenti di 360 s per allocazione da riconfermare, **77,07 GPU-ore e 617,20 ore locali**. Se torna il ritmo storico di C0 (1,036 s), la sola esecuzione richiederebbe circa 22,59 GPU-ore. Non è una promessa.

I due ID precedenti hanno consumato 36,86 GPU-ore e 294,93 ore locali su 43,67 e 349,60 richieste. La differenza di 6,81 GPU-ore non copre il recupero. Con il tetto del nuovo C0 si arriva a 113,53 GPU-ore fra consumato e nuova richiesta, oppure 120,33 sommando le richieste dei due tentativi. Tenere le due contabilità separate.

Le altre cinque celle avevano 151 GPU-ore previste. Con quei tempi invariati il totale delle richieste raggiungerebbe 271,33 contro 194,67 firmate. Tutti e cinque i limiti risulterebbero insufficienti a 2,325 s/passo. Se la stessa lentezza persistesse e si applicasse lo stesso margine a tutte le fasi, servirebbero 346 GPU-ore future, 389,67 cumulate sulle richieste includendo la cella fallita. È un’analisi di sensibilità. **La decisione richiesta ora copre soltanto il nuovo C0 e un checkout**. Il resto va ricalcolato dopo la misura. Valutazioni escluse.

## Prima della release e dell’invio

1. **Raccolta di Claude, sola lettura.** Conservare ricevuta di fallimento, `allocation.json`, `input_check.json`, `release.json`, log dei rank, dimensioni e SHA di checkpoint e metriche. Chiedere ultimo record completo e tempi `t_step_s`, `t_data_s`, `t_data_s_mean` nel tratto nuovo e negli ultimi 400 aggiornamenti. Separare le attese osservate dalle pause senza record. Nessun riuso di 110748 e nessun ritocco del suo albero.
2. **SCRATCH dopo il 22/12.** Verificare situazione degli scambi e nove cartelle, conservazione per coda e job, radici e priorità del loader, SHA dei quattro ingressi, archivi WORK, spazio, saldo, vincoli e reservation aggiornati. Sul nodo di calcolo ripetere il censimento di tutte le sessioni eleggibili. Il controllo esistente verifica presenza e dimensione non nulla. Aggiungere nel controller controllo di forma, dimensione effettiva e leggibilità degli array, con letture cronometrate di un campione deterministico distribuito fra dataset e file di posa. Nessun accesso in scrittura ai dati e nessuna esclusione silenziosa di una sessione.
3. **Difesa operativa da concretizzare e testare prima di eseguire.** Controlli esterni al trainer. Rifiutare l’avvio se la preparazione lascia meno dei 45.614 s stimati per i passi o se l’accesso fallisce. Osservare l’avanzamento delle righe complete di `metrics.jsonl`, distinguendo preparazione, training, salvataggi e validazioni. Registrare su log tempi e ultimo passo quando il progresso si interrompe. Sospendere gli ulteriori invii anche se la proiezione a finire supera il tempo rimasto. Definire e far rivedere eventuali soglie di arresto anticipato prima dei dati, con gestione coordinata di tutti i rank. Nessun aumento del timeout NCCL e nessun retry automatico.
4. **Rilascio da preparare dopo la decisione.** Percorsi e ID nuovi, budget dedicato, impronte, prove di fallimento e controlli dei genitori. Review di Claude sul nuovo pacchetto, vincolo nuovo e checkout separato. Per la ripresa nuova occorrono prova `FIRST_UPDATE_VERIFIED` a 19.619, O-A/O-C e profili dei quattro rank, prefisso autentico, `checkpoint_predecay.pt` a 39.237, archivio integro, ricevuta PASSED e `COMPLETED 0:0`. Preservare la compatibilità per il futuro passaggio a 39.238. Questa proposta non sblocca alcun job.

## Verifiche locali del 26/12

Trainer, regola DDP, controller, ricette e consegna operativa coincidono con `a63d9e27`. Il controllo CPU con lo stato sintetico di `_production_boundary` accetta 19.618 → 39.237 e rifiuta 33.000 → 39.237 con `unexpected contrastive extension boundary`. Superati 48 test mirati sulle condizioni di ripresa preesistenti. Ricalcolate le durate con frazioni esatte e controllata la riproducibilità di `estimate.json`. Le verifiche non riguardano il payload reale a 33.000 né lo stato attuale di SCRATCH.

```sh
PYTHONPATH=src:scripts python -B -m pytest -q -p no:cacheprovider tests/cpu/test_contrastive_extension_boundary.py tests/cpu/test_contrastive_extension_jobs.py tests/cpu/test_contrastive_extension_recipe.py -k 'wrong_boundary or new_source_never or first_real_update_required or only_dose_changes or even_repinned_wrong_parent'
python3 results/infra/contrastive_targets_20261118/extension_recovery_20261226/estimate.py
```
