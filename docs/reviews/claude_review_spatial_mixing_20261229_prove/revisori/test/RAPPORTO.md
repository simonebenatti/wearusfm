# Test del candidato SPATIAL (46f85e29) e regressioni

Uscite in questa cartella. Tutto su CPU, segnali sintetici. Nessun rilievo bloccante.

## a) Mutazioni (`mutate.py`, `campaign.sh`, uscite in `mutanti/` e `campagna_mutanti.out.txt`)
FATTO. 42 mutanti contro i due file `test_spatial_mixing*.py` (15 casi): 30 uccisi, 12 sopravvissuti.
Dei 20 mutanti richiesti (18 voci; 06 e 09 in due varianti): 17 uccisi, 3 sopravvissuti (05, 06a, 07).

| Mutante sopravvissuto | Conta sul codice reale? | Test proposto (`test_lacune_spatial.py`) |
|---|---|---|
| 06a offset passato al mixer sempre 0 | SI: geometria del primo campione usata per tutto il batch | `test_encode_equals_a_triple_loop_on_ring_and_grid` |
| 07 mescola anche la coda | SI | `test_final_incomplete_patch_is_untouched_and_kept` |
| 23 coda scartata | SI | idem |
| 32 numero di patch senza +1e-9 | SI, a durate particolari | `test_last_full_patch_is_mixed_when_the_division_is_not_exact` |
| 20, 21 qc_valid ignorato in _spatial_inputs | no con gli insiemi di attention_sets (difesa doppia) | `test_runtime_qc_is_enforced_...` |
| 05 tipo di coppia, 28 se stesso, 29 limite superiore dell'indice, 33 any/all | no con gli insiemi di attention_sets | tre test dedicati |
| 24 nove colonne, 40 dist <= 1 | equivalenti | nessuno |

`invarianti_sets.out.txt`: 320 montaggi (veri con QC casuale, viste virtuali), 14.060 righe, tutti i contatori a zero: per questo 05, 20, 21, 24, 28, 29, 33, 40 non cambiano nulla li'.
Test proposti: 13 casi, passano sul candidato (`lacune_su_candidato.out.txt`) e uccidono 10 sopravvissuti su 12 (`campagna_lacune.out.txt`); restano i due equivalenti.
DEDUZIONE dal passaggio: nei casi provati il codice e' corretto; mancano i test, non il comportamento.

`test_channel_readout.py` NON e' stato rieseguito per ogni mutante: una spia (`spia.py`, `spia_channel_readout.out.txt`) mostra che i suoi 13 casi
non creano mai SpatialMixer e non chiamano mai _spatial_inputs, dove stanno tutte le modifiche dei 12 sopravvissuti: non puo' ucciderli.
La copia non mutata passa 28 su 28 (`mut_00_baseline.out.txt`).

## b) channel_readout
FATTO. Base e candidato in processi separati, 6 configurazioni senza mixer (T100-G piccola e ricetta 30M, identity 25 e 100 ms, log-quadrato, DELTA),
anello + griglia, 3 canali scartati: 132 impronte uguali (`hash_modelli_wt*.out.txt`): forward_layers, encode mascherato, forward_layers in bf16 su CPU, generatore, stato.

## c) zero_hidden_samples
FATTO. 72 casi (fs 200, 1000, 1111, 2000, 2048, 5120; float32/64; negativi, -0,0, NaN, inf): byte uguali fra base e candidato.
x*keep contro masked_fill (`hash_nan_gainzero.out.txt`):
- dati finiti: ingresso al frontend uguale per valore ma non per bit (6.421 zeri con segno diverso); local e z uguali bit per bit;
- NaN nascosto: C0 lo lascia passare (z non finito), SPATIAL lo azzera (z finito);
- NaN/inf visibile: gia' a gain zero SPATIAL lo passa ai vicini (0*NaN), da 1 a 3 canali per il teacher; z non finito in entrambi.
La parita' a gain zero vale quindi per ingressi finiti.

## d) Limiti dei test nuovi (11 funzioni, 15 casi; il compito diceva 12)
- Parita' con C0 solo a gain zero, solo modello minuscolo nella suite; il 30M e' in `spatial_mixing_check.py`, un solo anello.
- Con gain attivo encode() e' provato solo su un anello di 8 canali e un solo campione: nessuna griglia, nessun batch misto, nessuna coda, QC sempre valido.
- Fuga: solo quell'anello, 200/2000/2048 Hz. Verificato qui su anello + griglia a 1000 e 2048 Hz con i gradienti: nessuna fuga.
- `..._no_cross_montage`: gli indici corrotti 16 e 144 stanno in colonne con distanza diversa da 1, quindi li scarta la distanza: togliere il limite superiore o il controllo di se stesso non fa fallire il test.
- Ripresa: 1 processo, CPU, solo emg2pose: si muove il solo gain dell'anello (l'asserzione e' su [0]). Niente DDP, bf16, griglie. Il documento dichiara il DDP come non coperto.
- `test_recipe_and_cli`: confronta file generati dallo stesso codice; difende da derive, non dimostra che la ricetta sia giusta.
- DDP: provato qui solo con un processo gloo e soli canali sparsi, find_unused_parameters=False, 3 giri: gradiente zero, nessun errore.

## e) Raccolta
FATTO. 4.338 casi nella base, 4.353 nel candidato: +15, 0 tolti, 0 rinominati (`collect_diff.out.txt`).

## Nota sugli strumenti
Fino alla campagna compresa `run_mut.sh` aveva un errore di zsh nel PYTHONPATH (`$SRC:s...`): scripts e tests/cpu non c'erano. Le 42 uscite riportano in prima riga la copia mutata, la suite non mutata passava 28/28. Corretto prima del giro sulle lacune.

## Non verificato
DDP con due o piu' processi e batch diversi; GPU e bf16 su CUDA; NaN/inf nei dati reali.
