# Geometria e copertura del mixer SPATIAL (domanda 3)

Candidato 46f85e29. Solo segnali sintetici e metadati. Script in questa cartella, uscite in `*.out.txt`, avvio con `run.sh <nome>`.
Nessun rilievo bloccante.

## a) Copertura (FATTO, `01_copertura.out.txt`)
25 varianti di montaggio, 17 dataset. La regola del codice, la matrice misurata sul mixer con impulsi e un oracolo geometrico indipendente coincidono ovunque.

| Gruppi | Topologia | Canali | Passo | Vicini usati |
|---|---|---|---|---|
| emg2pose; emg2qwerty (2 anelli) | anello | 16 | 22,5 | 2 per tutti |
| GRABMyo avambraccio (2), putEMG (3), DB5 (2), DB8 normodotati (2), DB10 prossimale, DB2/3/4/6/7 | anello | 8 | 45 | 2 per tutti |
| GRABMyo polso (2) | anello | 6 | 60 | 2 per tutti |
| DB10 distale | anello | 4 | 90 | 2 per tutti |
| DB10, variante senza elettrodo 8 | anello con varco | 7 | 45 | 2 canali con 1, 5 con 2 |
| CapgMyo 16x8 | griglia | 128 | - | 4 con 2, 40 con 3, 84 con 4 |
| CSL-hdemg 7x24 | griglia | 168 | - | 4 con 2, 54 con 3, 110 con 4 |
| Hyser, 4 griglie 8x8 | griglia | 64 l'una | - | 4 con 2, 24 con 3, 36 con 4 |
| Camargo, Zhang (2 modi), mirati di DB2/3/4/7, distali e colonne vuote di DB6, amputati di DB8 e DB10, variante DB10 a 7 prossimali senza angoli | sparso | 11/8/4/6+2/... | - | 0 per tutti |

## b) Spento in silenzio (`02_spento_in_silenzio.out.txt`)
- FATTO: nei 17 dataset nessuna coppia con 1e-5 < |dist-1| < 0,1 e nessun vicino a un passo oltre la colonna 4. 4.645 configurazioni con QC casuale uguali all'oracolo.
- FATTO: la tolleranza 1e-5 e' fragile fuori da questi costruttori. Anello da 8 con rumore di 0,001 gradi: in media 4,87 canali su 8 senza vicini. Anello da 7 arrotondato a 2 decimali: 5 su 7. Non riguarda questo training ne' `myo8_montage` (45 gradi esatti).
- FATTO: canale non valido = varco: i due adiacenti restano con 1 vicino. In un anello da 8 con validi solo i pari il filtro e' spento (passo calcolato anche sui non validi).
- FATTO: un canale quasi muto ma valido entra nella media: gli adiacenti lasciano passare a/2 del segnale comune. `docs/dataset_access.md:145` riporta per DB10 un canale sotto il 5% della mediana in 18 soggetti, 0 scartati. Effetto sul training: non misurato.
- FATTO: con la maschera vera (`05_maschera.out.txt`) i token visibili senza vicini visibili sono 4-5% sugli anelli da 16, 11-14% su quelli da 8 e misti, 25% nella variante con varco, sotto 1% sulle griglie.

## c) Passi angolari e dati
Quote delle finestre (DB8 e DB10 ripartiti per numero di soggetti: approssimazione): 22,5 gradi 48,35%; solo 45 gradi 7,57%; 45 gradi piu' sparsi 13,33%; 45 e 60 gradi 5,43%; 45 e 90 gradi 6,21%; griglie 7,70%; senza geometria 11,41%.
FATTO (`06_risposta_spaziale.out.txt`): sull'armonica angolare m il filtro vale 1 + tanh(a)(1 - cos(m*passo)). Per m=1 il contrasto e' 0,076 a 22,5 gradi, 0,293 a 45, 0,5 a 60, 1 a 90: fino a 13 volte.
DEDUZIONE: il coefficiente di anello sara' determinato soprattutto dagli anelli da 16 (59,8% delle finestre con anello, e la posa sta solo su emg2pose).

## d) Montaggi virtuali (`03_virtuali.out.txt`, 20.000 estrazioni per dataset)
Classe C: capgmyo (escluso, sempre intero), csl_hdemg, hyser.

| | intera | mono passo 1 | mono passo 2 | bipolare passo 1 | bipolare passo 2 |
|---|---|---|---|---|---|
| Hyser, stimato (esatto) | 49,55% (50) | 18,69% (18,75) | 6,46% (6,25) | 25,30% (25) | 0 (impossibile: non ci sta) |
| CSL-hdemg | 49,56% (50) | 25,02% (25) | 25,41% (25) | 0 (disattivato) | 0 |
| canali con almeno un vicino | 100% | 100% | 0% | 100% | - |

CONFERMATO: a passo 2 il filtro e' sempre spento (68 posizioni enumerate, nessuna eccezione). Peso: 0,324% + 0,557% = 0,88% di tutte le finestre. Il coefficiente di griglia lavora sul 6,82% delle finestre.
La sottogriglia conserva le coordinate d'origine (es. 0, 2, 4, 6): l'encoder locale vede gli stessi canali come vicini a distanza 2, non li perde.

## e) Pesi ai bordi (`04_pesi_e_fuzz.out.txt`)
Righe a somma 1 (scarto massimo 3,3e-16); un segnale comune esce identico bit per bit in float32 anche con disponibilita' casuale. Pesi: angolo 1/2, bordo 1/3, interno 1/4. W non e' simmetrica sulle griglie, lo e' sull'anello completo. Su un gradiente lineare il contrasto e' 0 all'interno, 1/3 di passo sul bordo e 1/2 all'angolo. Su rumore bianco indipendente a +0,5 il guadagno varia poco (1,521-1,541); a -0,9 da 0,461 a 0,644.

## f) Fuzz
400 batch impacchettati: isolamento, permutazione, punti nascosti e 5.588 confronti con un oracolo superati; 399 batch con indici sporchi superati (nel restante la tabella ha meno di 5 colonne). 60 batch misti sul percorso `_spatial_inputs` con fs diverse: isolamento, QC e batch = campione singolo bit per bit.

## g) Giudizio
Mantenere la convenzione e registrarla come limite; nessuna modifica prima del training.
- Sulle griglie native le due convenzioni coincidono (distanza minima 1). La differenza tocca solo lo 0,88% delle finestre, tutte virtuali.
- Le coordinate d'origine sono una scelta firmata (`docs/foglio_d6a_montaggi_virtuali.md`, punto 7) e l'encoder locale usa le stesse distanze.
- L'incoerenza con gli anelli e' reale: li' il passo e' quello del gruppo (90 gradi conta 1), sulle griglie quello registrato.
- Alternativa: dividere per la distanza minima del gruppo. A passo 2 darebbe la stessa matrice del passo 1, applicata a differenze su distanza doppia (onda lunga 8 passi: contrasto 0,500 invece di 0,146). Accende il filtro ma mescola due scale sotto lo stesso coefficiente.

## Correzione a un fatto del contesto
«Niente slab perche' rvq_codes e' null» non segue dal codice: `pretraining_loader.py:624` passa `row["rvq"] == "on"`, indipendente da rvq_codes. Con la specifica della ricetta e rvq acceso il generatore produce slab (15-20% dei token nascosti). Il manifest del training non e' stato letto.

## Non verificato
Sidecar reali (QC, angoli), valore di rvq nel manifest del training, ordine fisico degli elettrodi, distanze in mm, effetto sull'errore di posa.
