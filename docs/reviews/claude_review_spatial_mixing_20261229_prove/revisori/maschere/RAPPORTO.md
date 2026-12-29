# Maschere, fughe, studente mascherato contro ingresso completo (domanda 4)
Candidato 46f85e29, base 505a893a. Solo segnali sintetici e metadati dei montaggi. Python con `src` del checkout del candidato (percorso stampato in testa a ogni uscita). Nessun rilievo bloccante.

## a) Vicini disponibili sui token visibili (FATTO; a_vicini.py, a_vicini.out.txt)
Generatore vero, specifica della ricetta, 3.000 maschere per layout (2.000 per hyser e csl_hdemg), 40-160 patch uniformi. In valutazione tutti i canali hanno sempre tutti i vicini validi (100% nella colonna «tutti»).

| Layout | 0 | 1 | 2 | 3 | 4 | tutti i vicini | operatore diverso dalla valutazione |
|---|---|---|---|---|---|---|---|
| emg2pose, anello 16 | 6,3% | 39,7% | 54,0% | - | - | 54,0% | 46,0% |
| emg2qwerty, 2 anelli da 16 | 6,2% | 38,2% | 55,5% | - | - | 55,5% | 44,5% |
| NinaPro DB2, anello 8 | 18,1% | 50,8% | 31,0% | - | - | 31,0% | 69,0% |
| hyser, 4 griglie 8x8 | 1,1% | 10,0% | 32,6% | 40,8% | 15,4% | 40,7% | 59,4% |
| csl_hdemg | 0,8% | 8,3% | 29,9% | 42,7% | 18,3% | 38,1% | 61,9% |
| virtuale 4x4 passo 1 | 2,4% | 20,2% | 43,7% | 29,4% | 4,4% | 37,8% | 62,2% |
| virtuale 4x8 passo 1 | 1,6% | 14,5% | 39,7% | 35,9% | 8,3% | 38,7% | 61,3% |
| virtuale 4x4 passo 2 | nessun vicino a passo 1: filtro = identita' | | | | | | |

La maschera che nasconde il vicino mancante e' spaziale nel 39-43% dei casi, media 24-26%, lunga 19-21%, corta 14-15%. La lunghezza della finestra non conta (differenze entro 1,2 punti). Le ripartizioni per grado sono nell'uscita.

## b) Fuga (FATTO; b_fuga.*, b2_controlli.*)
- Gain 0,7: 40 batch impacchettati (anello 16 + griglia 4x4; fs 200, 1000, 2000, 2048, 1111; con e senza resto finale; con e senza canali QC non validi), 1.017.940 campioni nascosti, 495.247 campioni visibili con un vicino nascosto. Gradiente di z (proiezione casuale e somma) e di local sui nascosti: massimo 0 esatto. Uscite uguali bit per bit con rumore x1000 su nascosti e canali QC non validi (40/40) e con NaN sui nascosti (40/40).
- Gain -0,7: 12 batch (200, 1000, 1111 Hz), stessi esiti.
- Controllo positivo (filtro prima della maschera): gradiente 2,19, 0/8 uguali. I test vedono la fuga quando c'e'.
- Oracolo dei campioni nascosti indipendente, in aritmetica razionale.
- Gia' di C0: il token guarda fino a 137,5 ms oltre la patch. Nuovo: il token del canale 1 dipende anche dai canali 0 e 2, stesso intervallo, solo dai loro campioni visibili.
- Resto finale: gradiente 0 sui canali nascosti nell'ultima patch. Nel loader non c'e' resto (`stop = st + ceil(n_patch*patch*fs)`, pretraining_loader.py:347).
- L'uscita di b_fuga e' stata fermata dal limite di 290 s dopo il primo blocco; il seguito e' in b2_controlli.

## c) Scarto fra mascherato e completo (FATTO su sintetici; c_scarto.*)
24 finestre da 2 s, 2 kHz. Quota di campioni visibili con valore diverso: anello 0,448, griglia 8x8 0,613 (C0: 0). Non dipende dal guadagno, se diverso da zero.
RMS(differenza)/RMS sui campioni visibili; fra parentesi, solo i toccati:

| tanh(a) | anello, corr 0,3 | anello, 0,7 | griglia, 0,3 | griglia, 0,7 |
|---|---|---|---|---|
| 0,1 | 0,045 (0,067) | 0,034 (0,050) | 0,033 (0,042) | 0,024 (0,031) |
| 0,3 | 0,118 (0,176) | 0,094 (0,141) | 0,087 (0,112) | 0,069 (0,088) |
| 0,7 | 0,216 (0,322) | 0,192 (0,287) | 0,162 (0,207) | 0,141 (0,180) |

Alle uscite del banco lineare C0 ha gia' uno scarto di 0,215 (anello) e 0,19 (griglia), per gli zeri della maschera. Col filtro (anello, corr 0,7) diventa 0,217 / 0,234 / 0,285 a 0,1 / 0,3 / 0,7. Sui token senza bordi propri entro 2 patch C0 e' identico al completo, il candidato scarta 0,033 / 0,093 / 0,190.
Ampiezza dell'uscita a tanh(a)=0,7, corr 0,7, anello: RMS 1,00 senza vicini, 1,31 con uno, 1,26 con due.

DEDUZIONE: l'operatore di valutazione non e' fuori distribuzione (e' quello del 54% dei token di emg2pose), ma i pesi a valle e il guadagno si formano su una miscela. Il passaggio da maschera a completo esisteva gia' in C0 (attenzione locale, Perceiver, zeri); il filtro lo allarga alla statistica d'ampiezza del token.

**Chi legge che cosa**
- eval19618_extract.py:130,221: teacher (EMA). pose_eval.py (harness):170: `encode(inp, None)`. Valutazione lunga: teacher, una passata senza maschera (consolidation_long_pose.py:34).
- pose_slot_extract.py:311: studente, ingresso completo. fm_features.load_model:208: teacher di default.
- Pannello in run.py:1103: studente, ingresso MASCHERATO (`training_mask_fixed`).

## d) Incentivi (FATTO strutturale + GIOCATTOLO)
- FATTO (d_griglia_posa.*): in un batch misto la posa da' gradiente 0,0 esatto al guadagno delle griglie; solo le ancore lo muovono. La posa esiste solo per emg2pose (pose_targets.py:127-132).
- GIOCATTOLO (d_*.out.txt; anello 16, dim 32, 650 passi, lr del gain 5e-3 senza weight decay, 3 semi): tanh(gain) finale con ancore sole 0,30-0,34; posa sola 0,23-0,35; ricetta 0,38-0,62. Sostituendo il contrasto con una pura scala x(1+tanh a), lo stesso parametro cresce a 0,13-0,25 (ancore) e 0,22-0,24 (ricetta).
- DEDUZIONE: un guadagno diverso da zero non prova che il contrasto serva alla posa: puo' venire dalle ancore e in parte dall'ampiezza prima di GELU.
- Posa a ingresso completo nel giocattolo: SPATIAL 1,349-1,369, C0 1,332-1,417 (costante 1,434): non distinguibili; ne' vantaggio ne' danno dimostrati.

## e) Bordi (FATTO; e_bordi.*, a_vicini)
- Il filtro cambia operatore quando un vicino entra o esce. Gradino RMS (ingresso 1), tanh(a)=0,3, corr 0,7: 0,154 fra uno e due vicini, 0,236 fra zero e uno; a 0,7: 0,358 e 0,550. Il gradino di C0 al bordo proprio (x a zero) e' 1,0.
- C0 non ha gradini nei canali sempre visibili; il candidato si'. Energia sopra 600 Hz in questi canali: da 2,4e-9 a 1,7e-5 (0,3) e 7,3e-5 (0,7), contro 5,9e-4 dei bordi propri di C0.
- Token visibili di emg2pose con un cambio d'operatore entro la finestra nominale: 27,6% (51,5% entro 6 patch). Con bordo nuovo e nessun bordo proprio entro 2 patch: 20,4%. Hyser: 39,7% e 30,0%.
- In valutazione (nessuna maschera) questi gradini non esistono.

## f) Alternative (prototipi in c_scarto.py)
| Variante | Scarto campioni, anello 0,3/corr 0,7 | Pro | Contro |
|---|---|---|---|
| Candidato (media sui disponibili) | 0,094 | ampiezza del contrasto piena | scarto e gradini |
| Denominatore fisso = vicini validi della geometria | 0,076 (-19%; griglia -10%) | identico al candidato a ingresso completo; una riga; gradini minori; modo comune ancora nullo | contrasto attenuato con vicini mancanti; a corr 0,3 -9% sull'anello e nulla sulla griglia |
| Solo con tutti i vicini | 0,107 (griglia 0,116 contro 0,069) | due soli operatori | scarto MAGGIORE; su 4x4 agirebbe sul 38% dei token |
| Filtro sulle 64 uscite lineari, prima di GELU | scarto alle uscite 0,247 contro 0,234 | uguale al filtro sui campioni a ingresso completo (3e-15); operatore costante nel token | nessuna riduzione dello scarto |

Nessuna apre fughe se usa solo canali visibili (DEDUZIONE; il test di fuga e' stato fatto solo sul candidato). «Solo con tutti i vicini» e' sconsigliata.

## Non verificato
Correlazione vera fra elettrodi vicini nei dati; guadagno finale a 49.046 passi; effetto sul MAE della posa; layout con canali QC non validi reali nelle tabelle; GPU, autocast e DDP; distribuzione vera delle lunghezze di finestra (usata uniforme; l'effetto misurato e' piccolo).
