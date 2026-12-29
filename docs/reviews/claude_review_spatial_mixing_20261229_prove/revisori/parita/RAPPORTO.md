# Parità con C0 e meccanica del training (domanda 5)

Candidato 46f85e29, base 505a893a. Solo CPU e segnali sintetici. Script e uscite in questa cartella; si lanciano con `run.sh script uscita [wt|wt_base]`.

## Esito
Nessun difetto di codice trovato. Una condizione da decidere prima della spesa: C0 a 49.046 non risulta ancora esistere.

## a) Inizializzazione e ricetta — FATTO
- `initial_cpu.json` e `config_49046.json` riprodotti byte per byte (`a_confronto.out.txt`). `matches_leonardo_initial` resta false sul Mac.
- La ricetta differisce da C0 solo per `model.spatial_mixing` (controllo in `spatial_mixing_check.py:21-24`, più `f_h.out.txt`).
- 101 ricette JSON del repo serializzate da base e candidato: uscite identiche (`a_ricette_confronto.out.txt`). 83 differiscono dal proprio file anche sulla base, quindi non per il candidato.

## b) Parametri — FATTO
- 270 tensori contro 271 (28.559.133 e 28.559.135 parametri). Il gain è il numero 0; tutti gli altri indici salgono di 1, il proiettore passa da 266-269 a 267-270 (`b_c_d.out.txt`).
- Dipendono dal numero: `ddp_layout.py:116` e `:157` (270, prova di rifiuto in `f_h.out.txt`), `:124` (bracci C0/CN/CR), `backbone_delta_gate.py:32` (272), `backbone_delta_train.py:149`, `contrastive_extension_jobs.py:134`, `contrastive_long_evidence.py:113` (indici 266-269, solo evidenza storica).
- `record_layout` durante il training non ha numeri fissi; `ddp_resume.py` e `pairing.py` usano nomi e chiavi ordinate.

## c) Primo passo — FATTO (30M, float32, quattro montaggi, percorso `_accumulate_terms`)
- Metriche confrontate uguali (escluse le norme diagnostiche `contrast_global_*`), stesso stato del generatore, 270 gradienti condivisi su 270 uguali bit per bit.
- Dopo clip, AdamW ed EMA: 7 tensori su 273 diversi, al massimo di 5,6e-17 (lr del passo 5,1e-8). DEDUZIONE: viene dalla norma globale che include il gain. Dal passo 2 le traiettorie divergono.
- Gradiente del gain al passo 0: 0 dalla posa (testa a zero), [0,0056; 0,0092] dalle ancore. Con la testa non nulla la posa agisce sull'anello. I valori sono sintetici: contano solo zero e non zero.

## d) Ottimizzatore — FATTO e calcolo
- Un solo gruppo, weight decay 0,05 anche sul gain. Il solo decay su tutto il run moltiplica per 0,806.
- Somma dei lr, scala indicativa dell'escursione possibile del gain: 0,0076 a 544 passi, 0,098 a 1.962, 0,40 a 5.000, 1,86 a 19.618, 4,32 a 49.046. Un collaudo da 544-576 passi non mostra il filtro in azione.
- Clip: il gain pesa 4e-10 sulla norma al quadrato nella prova. EMA aggiorna il gain del teacher; buffer copiati uguali.

## e) DDP — FATTO
- Gradiente zero ma presente con soli sparsi, con anello tutto QC non valido, con ogni canale QC non valido.
- Due processi gloo, `_ddp_wrap` vero, find_unused False, processo 0 con soli camargo, due passi: riesce; processi uguali bit per bit; scarto dal processo singolo 1,2e-16 (`e_ddp.out.txt`).
- Controllo negativo (mixer che salta i montaggi senza geometria): i processi si interrompono (abort di gloo). Il collegamento a zero di `spatial_mixing.py:37-40` è quindi necessario.
- zhang2026 non provato direttamente.

## f) Ripresa — FATTO (`f_h.out.txt`, `f_test_ripresa.out.txt`)
Tutti gli incroci C0/SPATIAL danno errore esplicito: ripresa, `branch_from`, `init_from`, `_load_frozen_encoder`. La ricetta contrastiva vieta comunque `init_from` e `branch_from`. Test di ripresa esatta: 1 passed.

## g) Strumenti
| Strumento | Ricostruisce il mixer | Strict | encode() | Con SPATIAL |
|---|---|---|---|---|
| fm_features | sì | sì | sì | funziona senza proiettore; col proiettore si ferma, come per C0 |
| finetuning | sì | sì | sì | idem; gain allenabile in finetune e scratch |
| random_encoder | sì, gain zero | hash completo | - | funziona |
| channel_readout | dal modello | - | sì | funziona, pool uguale a fm_features |
| eval19618_extract | sì | sì | sì | si ferma: braccio non in `Plan.ARMS`, dose fissa 19.618 |
| pose_slot_extract | via load_model | sì | sì | si ferma: modelli B/R3c, legge lo studente |
| consolidation_long_pose | modello passato da consolidation_long_common | sì | sì | si ferma: ricetta T100-G fissa |
| pannello posa in run.py | modello vivo | - | sì | funziona |
Le prime quattro righe sono provate in `f_h.out.txt`; le altre sono lette dal codice.
- Saltano il filtro in silenzio: `tokenizer_preflight.py:188-193`, `check_tokenizer_window_review.py:82`, i rami di `spectral_branches.py` (leggono `inp.signals`). Irrilevanti qui: diagnostiche del tokenizer, e la ricetta ha `spectral_branches: []`.

## h) Appaiamento
- FATTO in piccolo, un processo: impronte dei batch uguali fra C0, C0 a tratti (2+2+2) e SPATIAL; stesso generatore del dropout; C0 a tratti uguale bit per bit al continuo.
- Il seme dei dati dipende da seme, rank, segmento e classe del worker (`pretraining_loader.py:712-714`): servono 4 processi, 6 worker, segmento 1200, batch 32.
- `data/`, `jepa.py`, `masking.py`, ancore, moduli contrastivi e frontend: nessuna differenza fra il checkout del 03/12 e il candidato (`h_codice_c0.out.txt`).
- Non appaiato: traiettoria dopo il primo passo, punti di riavvio, layout DDP. Un solo seme.
- Il registro del 29/12 (commit b2ffbd70, `docs/claude_GPT_shared`) dà C0 finito a 39.237 e 39.237 -> 49.046 sospeso.

## Non verificato
Vedi l'oggetto strutturato: CUDA/NCCL, inizializzazione di Leonardo, memoria e tempi, dati reali, 4 processi con 6 worker.
