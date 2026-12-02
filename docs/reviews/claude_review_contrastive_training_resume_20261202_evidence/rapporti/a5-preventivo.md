# Revisore a5 — preventivo dei training contrastivi (candidato 4bef3160)

Ambito: punto 3 della richiesta di GPT, seconda metà (preventivo). Solo lettura del clone; nessuna rete, nessun invio.
Script mio: `/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_resume/agents/a5-preventivo/scripts/ricalcolo.py`
Uscita: `/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_resume/agents/a5-preventivo/ricalcolo.out`

## Sintesi

I numeri del preventivo sono corretti e riproducibili. Il ricalcolo indipendente dalle evidenze archiviate (metrics, summary,
sacct, readout) ridà esattamente le sei allocazioni, 85,26 GPU-ore attese, 131 richieste, 1.048,27 core-ore, inviluppo 133,40 /
1.067,87, e il residuo del preflight 12,84 / 118,88. Lo stimatore è lo stesso registrato (`measured_allocation`).
La proiezione è prudente: il termine che vince è il tempo totale /576, gonfiato dall'avvio e dalle valutazioni del benchmark corto.
Il riscontro con T100-G (4,22 h per 19.618 passi) e il tempo dei passi normali indicano circa 5,4-5,6 h per braccio, contro 7,0-7,2.
Nessun rilievo bloccante sul preventivo. Tre rilievi importanti: dove vanno le uscite (WORK o SCRATCH), che cosa succede se
una continuazione fallisce (nessuna ripresa intermedia, rilancio non coperto né ammesso nella stessa cartella), e il legame fra
walltime SLURM e tetti (oggi nessun wrapper di training lo controlla).

## 1. Ricalcolo indipendente (ESEGUITO)

Comando: `~/.venvs/wearusfm-tok/bin/python -I agents/a5-preventivo/scripts/ricalcolo.py clone`

| Braccio | passi normali (n) | media normale s | passi diagn. (n) | media diagn. s | elapsed/576 | costo usato | 1-5000 GPU-h | 5001-19618 GPU-h | tetti s |
|---|---|---|---|---|---|---|---|---|---|
| C0 | 497 | 0,9894 | 71 | 2,3201 | 1,3230 | 1,3230 | 7,3500 | 21,4885 | 10500 / 29400 |
| CN | 497 | 0,9562 | 71 | 2,1934 | 1,3074 | 1,3074 | 7,2631 | 21,2343 | 10200 / 29100 |
| CR | 497 | 0,9547 | 71 | 2,1883 | 1,2810 | 1,2810 | 7,1167 | 20,8063 | 10200 / 28500 |

- SHA del readout decompresso: `d4300a2e…` (coincide col pin).
- Confronto con estimate.json: `match_estimate: true` per i tre bracci (proiezione al millesimo, tetti identici).
- Confronto col readout congelato: `match_readout: true` (tetti di fase e `conservative_update_s` a rel_tol 1e-12).
- Totali: proiezione 85,25897 GPU-h e 682,0718 core-h; richieste 131 GPU-h esatte (Fraction), 1.048,2667 core-h con checkout
  (4 CPU × 240 s = 0,2667); margine 2,4 GPU-h e 19,6 core-h; inviluppo 133,4 e 1.067,8667.
- Per braccio richieste 44,333 / 43,667 / 43,000 = `training_allocations_gpu_hours` del readout.
- Walltime: C0 2h55 + 8h10, CN 2h50 + 8h05, CR 2h50 + 7h55. Tabella del protocollo verificata riga per riga
  (28,84 / 28,50 / 27,92; colonne 21,73 e 63,53; totale 85,26).

## 2. Tre numeri distinti (ESEGUITO)

- 85,26 GPU-ore ATTESE = somma delle proiezioni (costo × passi × 4 GPU). È tempo del trainer, senza i ~31-35 s prima del
  trainer misurati in ogni allocazione (sacct ElapsedRaw − summary.elapsed_s = 32,95 / 30,96 / 35,14 s).
- 131 GPU-ore RICHIESTE = somma dei sei tetti; 1.048,27 core-ore con il checkout.
- 133,40 GPU-ore / 1.067,87 core-ore di INVILUPPO = richieste + 360 s per 7 allocazioni (6 GPU + checkout).
- Residuo del preflight: le 17 allocazioni storiche (sacct di audit, calibration, cuda, benchmark, reloads, readout) danno
  4,7400 GPU-h e 47,3322 core-h (mio script inline); più il diagnostico 65366639 (379 s × 4 GPU = 0,4211; core 379×32/3600 +
  checkout 65366456 18×4/3600 = 3,3889) da `raccolta_remota.out.txt` righe 111-112. Residuo 18 − 5,1611 = **12,8389** GPU-h e
  169,6 − 50,7211 = **118,8789** core-h. Coincide con 12,84 / 118,88 di `docs/reviews/contrastive_cn_restart_science_20261202.md:27`.

## 3. Metodo (LETTO + ESEGUITO)

- `estimate.py` righe 52-57 e `scripts/contrastive_benchmark_readout.py:65-92` usano la stessa formula:
  `max(elapsed/576, media_normale + 0,02 × max(0, media_diagn − media_normale))`, riserva 1,5 × + 300 s, arrotondamento a 300 s,
  passi dal nono. Lo stimatore è lo stesso registrato; il mio ricalcolo coincide.
- In tutti e tre i bracci vince il primo termine (1,28-1,32 s) sul secondo (0,98-1,02 s).
- `t_step_s` (run.py:1754) esclude valutazione, pannello fisso, pannello posa e salvataggio (fatti dopo, righe 1783-1818);
  `elapsed_s` li include, con avvio del trainer, pannello al passo 0 e salvataggio finale. Nel benchmark questo sovraccarico è
  94,4 / 110,8 / 96,5 s su 576 passi (0,16-0,19 s per passo) e pesa molto perché il run è corto.
- Diagnostiche di gradiente in produzione (predicato `wants_gradients`, contrastive_objectives.py:107-111, ricetta 19618):
  264 passi su 19.618 (1,35 %): 117 nella fase 1, 147 nella fase 2. Il 2 % usato è prudente.
- Passi normali 300-512: 0,978 / 0,974 / 0,975 s; nessuna deriva nel benchmark. `t_data_s` dal nono passo somma 2,6-2,7 s su 568
  passi (prefetch efficace). Primi 8 passi 11,2-11,5 s (avvio a freddo, trascurabile).
- Modello realistico: ~1,0 s per passo + 39 eventi da 500 + due avvii. Anche con 100 s per evento (stima molto larga) si arriva a
  ~6,6 h per braccio; con il riscontro di T100-G (eventi quasi gratuiti) ~5,5 h. La proiezione da 7,0-7,2 h è prudente del 25-30 %.
- Avvio di una ripresa (reload storici 545-576): overhead del trainer 62-124 s, allocazione 205-265 s. Trascurabile.

## 4. Riscontro esterno (LETTO)

- `results/infra/tokenizer_execution_20261103/{5000,19618}/T100-G/summary.json`: 3.883 s per 1-5.000 e 11.298 s per 5.001-19.618,
  totale 15.181 s = 4,22 h, 0,77 s/passo in entrambe le fasi. T100-L 3.895 + 11.295; T25-L 3.795 + 11.017;
  logsquare 19618: 11.311 s. Quattro GPU, prefetch, stessi eval/ckpt/panel ogni 500.
- Il tempo per passo complessivo di T100-G è uguale al tempo di regime: gli eventi ogni 500 costano poco su un run lungo.
- I bracci contrastivi hanno passi normali più lenti (0,95-0,99 s, memoria 19,2 contro 15,8 GiB). Stima realistica ~5,4-5,6 h per
  braccio, ~65-67 GPU-ore per tre bracci: sotto 85,26 e lontano da 131.

## 5. Fallimenti e timeout (LETTO)

- `validate_resume` (scripts/contrastive_run.py:227-258): pin del checkpoint e del summary nella release, `prior_step = 5000`
  fisso, `summary.steps == 5000`. Non esiste ripresa da un checkpoint intermedio.
- Una continuazione interrotta sovrascrive `checkpoint.pt` ogni 500 passi e (se arriva al salvataggio finale) `summary.json`
  e `config.json`; i pin non coincidono più.
- La stessa cartella non si può riusare: `numeric_profile.resume19618.rank*.json` (contrastive_run.py:378) e
  `ddp_resume_warmup.step0005001.rank*.json` (ddp_resume.py:61) si aprono con `"x"`. Un secondo tentativo fallisce; nel caso della
  ricevuta del backward neutro il trainer segna errore numerico e scrive STOP (run.py:1648-1650 e 1835-1836), che blocca la catena.
- Costo di un rilancio: fino a 32,3-32,7 GPU-ore (continuazione) o 11,3-11,7 (fase 1). Il preventivo lo esclude in modo esplicito
  (estimate.json, assumptions[4]). I 131 sono la somma dei tetti senza riserva; il consumo atteso lascia ~46 GPU-ore non spese,
  ma il cancello per job (sotto) non permetterebbe comunque un secondo job senza nuova release e nuova decisione.
- Probabilità di timeout bassa: tetto di continuazione 8 h contro ~4,1 h realistiche (T100-G 3,14 h).

## 6. Cancello di spesa (LETTO + ESEGUITO)

- `validate_measured_budget` (contrastive_run.py:116-163) legge `training_allocations_gpu_hours` e `..._by_phase` dal RAPPORTO
  DI PREFLIGHT autenticato, non da estimate.json. Somma per braccio ≤ `approved_training_gpu_hours`; somma delle fasi = braccio;
  `4 × time_limit_s / 3600 ≤ by_phase[arm][endpoint]`; pin delle decisioni scientifica e di spesa presenti.
- Numeri coerenti: i valori del readout coincidono con estimate.json. Prova in float: somma 131,0 ≤ 131 vera; per i sei tetti esatti
  e per tetto − 30 s e − 300 s la verifica passa (nessun rifiuto per arrotondamento).
- Oggi il cancello rifiuta comunque: richiede `status == PASSED_FOR_REVIEW` e `failure_reasons == []`, il readout è
  `FAILED_REQUIRES_REVIEW` (verificato). Il protocollo lo dice e rimanda a un adattamento futuro.
- Il cancello non vede: walltime SLURM effettivo, core-ore, checkout, numero di job già eseguiti con lo stesso budget.
  `scripts/contrastive_job.py` lega i secondi allocati solo per i modi di preflight (righe 14-17, 62-68; nessun modo training).
  `scripts/slurm/contrastive_preflight_gpu.sbatch` ha `--qos=boost_qos_dbg` e `--time=00:30:00` fissi.

## 7. Disco (ESEGUITO sulle evidenze + dedotto)

- Checkpoint: 463.190.144 byte (`checkpoints_remote.txt`). Con `ckpt_every 500` e `keep_checkpoints [5000, 19618]` restano per
  braccio `checkpoint.pt`, `checkpoint_step0005000.pt`, `checkpoint_step0019618.pt` = 1,39 GB, più un `.tmp` transitorio da 0,46 GB.
- metrics.jsonl: 14,9 KB per passo normale, 15,8 KB per passo diagnostico → ~293 MB per braccio a 19.618.
- pose_panel ~0,32 MB per pannello × 40 = ~13 MB; origin_sessions 1,8 MB; ricevute trascurabili.
- Totale ~1,70 GB per braccio, ~5,1 GB per tre; con le copie d'archivio della fase 1 (checkpoint e summary, chieste dal protocollo)
  e i `.tmp` il picco è ~7-8 GB.
- Il protocollo non dice dove vanno le uscite. L'unico wrapper esistente (`contrastive_job.py:83-86`) impone
  `$WORK/wearusfm_runs`, e lo sbatch scrive i log in `$WORK/wearusfm_runs/logs`. Simone il 27/11 ha chiesto SCRATCH per i
  prossimi job (fonte: memoria di progetto, voce Storage). T100-G aveva i checkpoint su
  `/leonardo_scratch/large/userexternal/sbenatti/wearusfm_runs/runs/` (receipt.json). Su SCRATCH vale la cancellazione a 40 giorni:
  i checkpoint 5.000 e 19.618 servono alle valutazioni successive.

## Non verificato

- Nulla su CUDA/NCCL: costo reale del backward neutro e dei due `_boundary` (hash di studente, teacher, ottimizzatore) al 5.001.
- Tempo per evento di valutazione/salvataggio non scomponibile: i log non hanno orari per passo.
- Stato attuale delle quote WORK/SCRATCH e del saldo di progetto (servirebbe ssh, vietato).
- Regola di fatturazione corrente di SLURM (core-ore = ore locali) e politica dei 360 s: presa come dichiarata.
