# a8 · Gruppi DDP e equivalenza con il continuo — candidato 4bef3160

Revisore a8. Solo letture del clone e dei risultati raccolti; esperimenti CPU/Gloo in una copia estratta con `git archive`.
Nessuna rete, nessun comando di invio, nessuna scrittura nel clone o nei worktree.
Cartella di lavoro: `/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_resume/agents/a8-gruppi-ddp/`.

## Sintesi

- Le evidenze storiche dicono che l'ordine dei gruppi ricostruiti NON è cambiato fra il batch del passo 1 e quello del passo 545.
  Vale per CN e CR, sul modello vero, su quattro A100, su tutti i rank. Lo stesso ordine compare in 7 run su 7 (28 tracce di rank).
- Fra il passo 1 e il passo 545 il rank 0 cambiava parecchio: posa assente contro presente, pesi contrastivi 0 contro pieni,
  coda vuota contro 32 query idonee, diagnostiche di gradiente spente contro accese. L'ordine è rimasto identico.
- Il grafo ha la stessa INSIEME di parametri a ogni passo (`find_unused_parameters=False` con queste ricette). Cambiano solo
  alcuni rami interni (posa assente, RnC senza finestre). Nessun caso osservato ha cambiato l'ordine.
- Su CPU/Gloo, nei tre bracci, i gruppi ricostruiti dopo il backward preparatorio coincidono con quelli del continuo.
  Senza il backward preparatorio studente e ottimizzatore divergono già al primo update. Il test del candidato quindi distingue.
- Il percorso con hook di riferimento e quello nativo hanno dato gli stessi byte su NCCL (gamba ordinaria = CN_A storico nativo).
- Lacuna: il candidato non registra in produzione i gruppi usati. L'ordine al 5.001 non è mai stato osservato e per C0 non esiste
  nessuna traccia. Propongo un'osservazione a costo zero (rilievo I-1).

Nessun rilievo bloccante dalla mia parte.

## 1. Evidenze storiche (ESEGUITO)

Script: `agents/a8-gruppi-ddp/tracce.py`, uscita in `agents/a8-gruppi-ddp/tracce.out.txt`.
Legge `trace-{0..3}.ddp.jsonl` di benchmark C0/CN/CR, reload CN_A/CN_B/CR_A/CR_B e diagnostico ordinary/warm.

| Run | Gruppi di costruzione | Ricostruiti | Ordine ricostruito | Quando appare nel log |
|---|---|---|---|---|
| benchmark CN, CR (continuo, ricostruito al passo 1) | 114.202.292 + 68.480 byte | 7 gruppi: 3.241.700, 26.631.168, 27.800.064, 28.399.104, 27.912.144, 68.480, 218.112 | hash `6b7e9a804d` (270 indici) | già al 545 |
| reload CN_A, CN_B, CR_A, CR_B (ricostruito sul batch 545) | idem | idem | `6b7e9a804d` | dal 547 (545 null, 546 = 0) |
| diagnostico ordinary (hook, batch 545) | idem | idem | `6b7e9a804d` | dal 547 |
| diagnostico warm (hook, backward preparatorio sul batch 545) | idem | idem | `6b7e9a804d` | dal 546 |
| benchmark C0 | — | — | NESSUNA TRACCIA | — |

- Un solo ordine ricostruito distinto in tutte le tracce: `distinct rebuilt index lists: {'6b7e9a804d': 270}`.
- I quattro rank coincidono sempre (atteso: rank 0 trasmette l'ordine, vedi punto 3).
- Controllo incrociato con le ricevute dell'hook: per i 4 rank di `run/warm/observation.rank*.json` i gruppi effettivi al 545
  coincidono con l'ordine e le dimensioni del continuo CN (True/True per tutti i rank). Per `run/ordinary` no (2 gruppi), come atteso.
  Anche `actual_bucket_order.warm` di `run/report.json` coincide con il continuo.
- Composizione (da `observation.rank0.json`, warm): gruppo 0 = proiettore contrastivo, testa di posa, teste delle ancore, norma e
  ultimo MLP del decoder (21 tensori); gruppi 1-4 = decoder e backbone in ordine inverso; gruppo 5 = 8 tensori float64 del
  frontend del tokenizer; gruppo 6 = embedding d'identità e `tokenizer.proj` (10 tensori). 270 parametri in totale.
- CN e CR hanno gli stessi gruppi. Per C0 non c'è traccia, ma al passo 1 i tre bracci fanno lo stesso calcolo:
  pesi 0 in tutti e tre (fill 256), stessa origine dei batch (verificata al passo 1 e al 545 in `metrics.jsonl`),
  stesso codice di `attach`. Quindi la prima fase di C0 ricostruisce lo stesso ordine per deduzione, non per misura.
- Le ricette della proposta coincidono con quelle del benchmark tranne `max_steps` (576→5000) e `keep_checkpoints` (ESEGUITO:
  confronto campo per campo dei `config.json` storici con `ricette/*.5000.config.json`, 2 differenze per braccio).
  La prima fase dovrebbe quindi rifare il passo 1 del benchmark e lo stesso ordine `6b7e9a804d`.

Che cosa cambiava sul rank 0 fra passo 1 e passo 545 (ESEGUITO, `pose_rank0.out.txt` e `metrics.jsonl` del benchmark):
- passo 1: nessuna finestra emg2pose sul rank 0 (camargo2021, hyser, ninapro_db5, zhang2026, ninapro_db10): ramo `pred.sum() * 0`;
  passo 545: 4 finestre emg2pose sul rank 0, ramo con maschera;
- `contrast_nce_eligible` 0 al passo 1 (coda vuota), 32 al 545;
- pesi contrastivi 0 al passo 1; al 545 0,118 (CN) e 0,329 (CR);
- `wants_gradients`: no all'update 1, sì al 545 (finestra densa 513-576, `autograd.grad` prima del backward);
- `contrast_rnc_windows` 6 al passo 1 e 5 al 545 (il ramo RnC vuoto non è coperto: succede in 1 passo su 576).

## 2. Che cosa decide l'ordine in questo trainer (LETTO)

- `run.py:430-438` `_ddp_wrap`: `find_unused_parameters = bool(rvq_codes) or bool(keep_readout)`. Nelle ricette `rvq_codes=None`
  e `keep_readout=False`, quindi è spento. Con il flag spento ogni parametro deve ricevere un gradiente a ogni passo, altrimenti DDP
  si ferma. L'insieme dei parametri con gradiente è dunque costante; può cambiare solo l'ordine.
- `run.py:512-523` `_Objective`: lo studente è l'unico modulo avvolto; il teacher resta fuori.
- `run.py:730-800` `_accumulate_terms`: un micro-batch (`accum_steps=1`, imposto con il contrastivo), quindi niente `no_sync`.
  `global_gradients` (`contrastive_objectives.py:415-438`) usa `torch.autograd.grad(..., retain_graph=True)`: non esegue i nodi
  AccumulateGrad e non registra l'ordine (confermato dal dato storico: diagnostiche accese al 545 e spente al passo 1, stesso ordine).
- `jepa.py:270-275` `backward_loss`: `sum(self.weight[k] * n * world_size / den[k].clamp(min=1))` su TUTTE le chiavi.
  Nessun termine viene saltato quando il peso è 0: il prodotto per 0.0 resta nel grafo. Vale per C0 (entrambi i pesi 0) e per la
  fase di riempimento. Cambiano solo i valori.
- `contrastive_objectives.py:227-299` `attach`: in tutti e tre i bracci calcola InfoNCE e RnC; il braccio sceglie solo i pesi
  (`weights`, righe 102-105). Struttura uguale nei tre bracci.
- Rami che cambiano la STRUTTURA del grafo (non l'insieme dei parametri):
  - posa assente o senza elementi validi: `jepa.py:189-208` restituisce `pred.sum() * 0.0`; la testa di posa resta nel grafo
    (`jepa.py:556`, «calcolata sempre»). Caso osservato al passo 1: ordine invariato.
  - RnC senza finestre valide: `rank_contrast.py:154-164` restituisce `z_mean.sum() * 0.0`. Non osservato al confine.
  - ancore senza bersagli: `anchors.py:50` `num.sum() * 0.0`.
  - `_numerical_stop`: il passo si ferma comunque.
  - checkpoint del gradiente (`grad_checkpoint=True`, `use_reentrant=False`): ricalcolo deterministico, nessun ramo dipendente dai dati.
- Al 5.001: `pose_grad_every=500` → (5000+1) % 500 = 1, diagnostica di posa spenta; `wants_gradients(5000)`: 5001 % 100 = 1,
  5001 non in `grad_steps` (5000 indica l'update 5000), fuori dalla finestra 513-576 → spenta. Al passo 1 erano spente anche loro.

## 3. Semantica di PyTorch (LETTO)

- torch 2.14 della venv, `include/torch/csrc/distributed/c10d/reducer.hpp:126-152`: ricostruzione «according to when tensors received
  grads in the backward pass»; con `find_unused_parameters=False` «buckets are only rebuilt once»; `should_rebuild_buckets()` =
  `(static_graph_ || !find_unused_parameters_) && !has_rebuilt_bucket_`.
- `reducer.hpp:302-304`: «Broadcast rebuilt buckets from rank 0 to other ranks» (`sync_bucket_indices`). Conta solo l'ordine del rank 0.
- `nn/parallel/distributed.py:1758` `set_runtime_stats_and_log()` precede `:1776` `_rebuild_buckets()` nello stesso `_pre_forward`:
  il log è in ritardo di un'iterazione, come nel 2.2 del cluster (review del 21/11, righe 248-249). Le tracce lo confermano (warm 546, reload 547).
- `distributed.py:153-154`: con `find_unused_parameters=False` i gruppi di costruzione usano `sys.maxsize` (un gruppo per dtype),
  da cui i 2 gruppi osservati.
- Nel candidato il backward preparatorio passa per il forward DDP completo (`run.py`, funzione `backward` → `_accumulate_terms` →
  `model(compute)`), quindi la ricostruzione avviene nel forward dell'update reale 5.001.

## 4. Esperimento CPU/Gloo (ESEGUITO)

Script `agents/a8-gruppi-ddp/esperimento_gruppi.py`, codice del candidato estratto in `agents/a8-gruppi-ddp/albero`.
Quattro rank Gloo, modello e configurazione di `tests/cpu/test_contrastive_training_warmup.py` (`muscle_dropout=0.25`, checkpoint 2 e 3).
Per ogni braccio: continuo 1-4 (gruppi ricostruiti sul batch del passo 1); ripresa da 2 con backward preparatorio (gruppi dal batch
del passo 3); ripresa da 2 con `prepare_reducer` sostituito da una funzione vuota (controllo negativo). A fine run leggo
`_get_ddp_logging_data()`. Due prove: gruppi piccoli forzati (`bucket_cap_mb=0.002`, 22 gruppi) e cap predefinito (25 MB).
Uscite: `esperimento_run1.out.txt`, `esperimento_run2.out.txt`, registri in `registri/`.

| Prova | Continuo: gruppi | Warm = continuo (ordine) | Cold: ricostruiti a fine run | Tre bracci uguali | Checkpoint 3 e 4, warm vs continuo | Cold vs continuo |
|---|---|---|---|---|---|---|
| cap 0,002 MB | 22 gruppi | True in C0, CN, CR | None (ritardo del log) | True | studente, teacher, ottimizzatore, coda, RNG tutti uguali | studente, teacher, ottimizzatore diversi |
| cap 25 MB (come produzione) | 2 gruppi (27.008 float64 + 82.140) | True in C0, CN, CR | None | True | tutti uguali | studente, teacher, ottimizzatore diversi (CN anche la coda a 4) |

- Su CPU l'ordine non cambia fra batch del passo 1 e del passo 3, né fra bracci. Tutti i rank coincidono.
- Il controllo negativo mostra che il test del candidato è sensibile: senza backward preparatorio i checkpoint divergono già al passo 3
  anche con il cap predefinito.
- Limite: modello minuscolo, solo emg2pose, CPU. Non riproduce i rami della posa assente sul rank 0 né il tempo dei thread CUDA.

## 5. Rischio al 5.001 e osservazione proposta

- Rischio concreto: basso. L'ordine dipende dalla struttura del grafo sul rank 0. Le variazioni strutturali più frequenti
  (posa assente sul rank 0, coda vuota, pesi a zero, diagnostiche) sono già state attraversate senza effetto sul modello vero.
  Resta non osservato il ramo RnC vuoto (1 passo su 576 nel benchmark) e un'eventuale dipendenza dal tempo dei thread
  dell'autograd su CUDA.
- Effetto se l'ordine differisse: solo un diverso arrotondamento della somma fra GPU (scarto osservato al 545: 6,62e-8 relativo).
  Non cambia il confronto scientifico fra bracci, ma toglie l'equivalenza bit per bit con il continuo.
- Il candidato non registra i gruppi. La ricevuta `ddp_resume_warmup.step0005001.rank*.json` (`ddp_resume.py:43-75`) contiene solo
  impronte di stato, batch e RNG. Il summary contiene solo `{policy, checkpoint_step, applied_before_update}` (`run.py`, diff riga ~1853).
  Nessun `_get_ddp_logging_data` in `run.py`, `ddp_resume.py` o `contrastive_run.py` (grep eseguito).
- Osservazione a costo zero: in entrambe le fasi, dopo almeno due forward con gradiente (per esempio al primo checkpoint o alla fine
  della fase), scrivere nel summary `rebuilt_bucket_sizes` e `rebuilt_per_bucket_param_indices` di `model._get_ddp_logging_data()`.
  Prima del secondo forward i campi sono vuoti per il ritardo del log. Criterio: la continuazione deve ridare gli stessi valori della prima
  fase dello stesso braccio; per CN e CR anche l'hash storico `6b7e9a804d`. Una differenza non va fermata in corsa: va registrata.

## 6. Hook di riferimento contro percorso nativo (ESEGUITO sui risultati)

- L'hook `allreduce_hook` (divisione per 4 e somma) è registrato in `ReductionObservation.__init__`
  (`contrastive_cn_restart_observe.py`) prima del backward preparatorio e resta per tutta la gamba (545-576).
- Gamba ordinaria con hook = ripresa storica CN_A nativa: `report.json` `endpoint.ordinary.exact_payload = true`,
  impronta `bb39f339…` uguale al riferimento. Copre 32 update, con gruppi di costruzione e poi ricostruiti.
- Gamba riscaldata con hook = continuo nativo `4743abaf…`: `exact_scientific_payload = true`, nessun tensore diverso.
  Differiscono solo `cuda_rng.1-3`, uguali alla gamba ordinaria (stato del processo, non scientifico, già noto).
- La traccia warm (hook) e le tracce native danno lo stesso ordine `6b7e9a804d`.
- Conclusione: su NCCL i due percorsi danno gli stessi byte per i gradienti ridotti e lo stesso ordine ricostruito. L'ordine viene registrato
  quando il gradiente è pronto, prima della comunicazione, quindi l'hook non può cambiarlo. La produzione nativa non è stata eseguita su CUDA.

## Rilievi

I-1 (importante). Gruppi usati non registrati in produzione; ordine al 5.001 e intero C0 mai osservati. Vedi punto 5.

N-1 (nota). Il documento `docs/contrastive_training_resume_20261202.md:16` dice correttamente che l'identità con un continuo fino a
19.618 non è asserita. Non dice che l'ordine ricostruito alla ripresa nasce dal batch del 5.001 e non da quello del passo 1.
Una frase basta, con le evidenze del punto 1.

N-2 (nota). L'evidenza storica dell'invarianza viene da CN e CR al fork 544. Per C0 c'è solo la deduzione (stesso calcolo al passo 1)
e la prova CPU.

## Comandi eseguiti (essenziale)

1. `git -C clone diff --stat d7f62939..4bef3160` e `diff` di `run.py`, `contrastive_run.py`: 13 file, 793+/14-.
2. `python3 tracce.py …` → un solo ordine ricostruito `6b7e9a804d` in 9 run con traccia, 4 rank ciascuno; C0 senza traccia.
3. Confronto `observation.rank*.json` warm/ordinary con la traccia del continuo CN: warm True per 4 rank, ordinary False.
4. Origine dei batch sul rank 0 (`origin_sessions.json`, `metrics.jsonl` CN): passo 1 senza emg2pose, 545 con 4 finestre; 481 passi su 576 con emg2pose sul rank 0.
5. Confronto delle ricette con i `config.json` del benchmark: 2 differenze per braccio (`max_steps`, `keep_checkpoints`).
6. `esperimento_gruppi.py run1 0.002` ed `esperimento_gruppi.py run2 25`: exit 0 entrambi (vedi tabella al punto 4).
7. Lettura di `reducer.hpp` e `distributed.py` del torch 2.14 della venv.
Cartelle `run1` e `run2` (28 MB ciascuna) cancellate dopo aver salvato i registri.
