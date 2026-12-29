# SPATIAL 46f85e29: ordine delle operazioni, attenuazioni, famiglia raggiungibile

Percorsi relativi al checkout del candidato `../wt`; script e uscite in questa cartella (`sN_*.py`, `*.out.txt`). Solo segnali sintetici e metadati di montaggio.

## a) Ordine effettivo (FATTO: codice + s1_ordine.out.txt)
1. Lettura in unità fisiche, dati / int16_scale (`data/pretraining_loader.py:202-207`), salvo GRABMyo (rilievo O-1).
2. Montaggio virtuale mono o bipolare, PRIMA del filtro (`:403`, `VM.apply`).
3. Passa-banda 20-450 Hz (alto limitato a 0,45 fs) e notch 50/60, fase zero, con margine, poi taglio (`:214-221`, `:394-404`).
4. Divisione per UN solo scalare di sessione (`:244-275`, `:618`; per il bipolare lo scalare della derivazione, `:499-508`).
5. Target delle ancore calcolati su questo segnale, prima di maschera e mixing (`:641`).
6. Studente (`training/jepa.py:428`): maschera a campioni, disponibilità = qc e visibile, mixing (`model/fm.py:215-231`). Teacher (`jepa.py:438`): stesso mixing senza maschera.
7. Frontend: segnale float32 convertito in float64, contesto 100 + 37,5 ms per lato, zeri oltre i bordi (`model/frontend.py:186-204`).
8. fe_gain, cast float32, GELU, proiezione (`model/patch_tokens.py:73-82`), poi identità di canale, encoder locale, Perceiver, backbone.

`int16_scale` per canale (Hyser) è annullata in lettura: la differenza fra canali resta fisica. Per gli altri dataset con `to_int16` la scala è una sola.
GRABMyo: `ingest/grabmyo.py:126-136` non applica gain/baseline dell'header e `scripts/ingest_grabmyo.py:62-71,117-121` non li conserva nel sidecar.
Prova sintetica (s9): stesso segnale fisico su tutti i canali, gain 40000/20000 -> ampiezze lette in rapporto 2,0. Che i gain REALI varino fra canali è IPOTESI
(Hyser, stesso formato: circa 1,5x fra canali e diversi in ogni file, `ingest/hyser.py:15-18`).

## b) Attenuazioni
- Linearità (s2): senza maschera mixing prima = mixing dopo il frontend, scarto 2,5e-8 - 3,6e-8. Con maschera a blocchi di 100 ms i token visibili differiscono dal 2% (t 0,1) al 13% (t 0,9).
  GELU(mix) contro mix(GELU): 4,5-4,7% a t 0,1; 21-23% a t 0,5: la posizione prima di GELU conta.
- Catena (s3, 30M all'inizializzazione, rho 0,6, t 0,3): segnale 0,234; frontend 0,235; GELU 0,241; proiezione 0,238; token + identità 0,133; latenti 0,053. Nessun annullamento.
- Autocast bf16 (s1, CPU): mixer float32, identico bit per bit; frontend float64; primo bf16 alla proiezione.
- Clip: C0 storico, 576 passi su 576 con norma > 1, mediana 6,48 (s8). Fattore comune, che Adam riassorbe quasi del tutto. Gradiente del gain 4,8e-3 e 7,5e-3 prima del clip
  (norma 30,1; circa 2e-4 dopo), molto sopra eps 1e-8 (s5).
- Weight decay (s7): somma dei lr 4,316; contrazione cumulata 0,806 a 49.046 passi, 0,911 a 19.618.
- tanh: con gradiente sempre concorde t 0,1 al passo 1.987; 0,3 a 4.100; 0,5 a 6.551; 0,9 a 16.273. Massimo 0,9992. Non limita.
- Resto finale (s4): 104.916 finestre di `window_at` a 200, 1000, 1111, 1926, 2000, 2048, 5120 Hz: 0 con campioni dopo `end`. Il loader taglia a patch intere (`:346-350`).
- Costo (s5, 30M, 3 finestre): forward 11,4-13,2 s C0 contro 9,4-11,8 s SPATIAL; backward 11,5-13,8 contro 11,5-13,2: differenza sotto il rumore della macchina.
  Tensori salvati nel tokenizer 244,8 -> 288,1 MiB (+43,3). DEDUZIONE: quasi tutto (41 MiB) sono i pesi del kernel float64 (patch x supporto x 64 x 8 byte), circa 49 MB per una finestra
  di 4 s a 2 kHz, quindi 1,6 GB per 32 finestre sullo stesso processo. Non misurato su GPU.
- Gradiente per termine (s5 testa): la posa dà 0 al gain della griglia; anello 3,4e-2 (posa) e 4,8e-3 (ancore).

## c) Famiglia raggiungibile (s6)
Ragionamento confermato: r = -t/(1+t) in (-1/2, +inf). La laplaciana pura (r = -1) richiederebbe 1+t = t. Il modo comune ha sempre guadagno 1; i modi spaziali 1+t(1-cos): al più 3.
Per t < -0,5 il modo alternato cambia segno (-0,80 a t -0,9): non è più uno smussamento.

Quota t^2 var(c)/var(y) e, fra parentesi, corr(y, x-m); K = 2 vicini (anello), correlazione uguale fra tutti:

| rho | t 0,1 | t 0,3 | t 0,5 | t 0,9 | corr(x, x-m) a t 0 |
|---|---|---|---|---|---|
| 0 | 1,2% (0,85) | 7,8% (0,90) | 15,8% (0,93) | 30,3% (0,96) | 0,82 |
| 0,3 | 0,9% (0,73) | 6,2% (0,80) | 13,4% (0,85) | 27,3% (0,91) | 0,68 |
| 0,6 | 0,6% (0,57) | 4,2% (0,66) | 9,7% (0,73) | 22,1% (0,82) | 0,52 |
| 0,9 | 0,2% (0,29) | 1,3% (0,36) | 3,3% (0,42) | 9,3% (0,53) | 0,26 |

K = 4 e correlazione che decade con la distanza: stesso ordine (s6). Il filtro cambia anche l'ampiezza: a rho 0,6, t 0,5 la varianza sale di 1,55 volte.

## d) Dinamica del gain (s7)
AdamW effettivo: lr 1e-4, beta (0,9; 0,999), eps 1e-8 (valori di torch, `training/run.py:1451`), wd 0,05; decay dal passo 39.237. 2.000 cammini nulli per caso; equazioni uguali ad AdamW di torch a 1,5e-18.

| ipotesi nulla | 19.618: mediana / 95% / 99% | 49.046: mediana / 95% / 99% |
|---|---|---|
| segno casuale | 0,009 / 0,024 / 0,032 | 0,012 / 0,035 / 0,047 |
| gaussiano | 0,009 / 0,026 / 0,034 | 0,012 / 0,036 / 0,047 |
| t di Student 2,5 | 0,009 / 0,024 / 0,034 | 0,012 / 0,034 / 0,045 |
| assente nel 70% dei passi | 0,008 / 0,025 / 0,033 | 0,013 / 0,036 / 0,047 |
| autocorrelato 0,9 | 0,039 / 0,110 / 0,149 | 0,054 / 0,150 / 0,196 |

Con gradienti indipendenti fra passi, sotto circa 0,05 a 49.046 (0,035 a 19.618) il gain non si distingue dal rumore. Con rumore autocorrelato la soglia sale a 0,15-0,20.
Un segnale piccolo ma costante (media/deviazione 0,05) porta a circa 0,19. Un gain sopra soglia prova una spinta coerente del gradiente, non un beneficio sulla posa.

## Rilievi
O-1 consigliato, guadagni GRABMyo · O-2 consigliato, lettura e registrazione del gain · O-3 consigliato, dichiarare la famiglia · O-4 consigliato, gain griglia senza posa ·
O-5 ipotesi futura, filtro per kernel · O-6...O-10 note positive. Nessun bloccante in questo perimetro.

## Non verificato
Header GRABMyo reali; normalizzazioni per canale nei file sorgente degli altri dataset; autocast, memoria e tempo su GPU; DDP; autocorrelazione reale del gradiente del gain; attenuazione su pesi allenati;
correlazione reale fra vicini; lunghezze delle finestre negli strumenti di valutazione.
