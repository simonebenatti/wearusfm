# Ordine dei 16 canali del bracciale sEMG-RD (emg2pose, emg2qwerty): raccolta dalle fonti

Raccolta del 29/12/2026, fatta da un agente di sola lettura (`fact-checker`) per la review SPATIAL.

**Stato: raccolto, non firmato.** Il testo degli articoli e del codice è stato letto con uno strumento che elabora le pagine:
ogni affermazione va riverificata alla fonte, parola per parola, prima di entrare in `docs/fatti_da_verificare.md`. Qui sotto c'è
una sintesi con parole mie, senza citazioni; per ogni punto è indicato dove guardare nella fonte. Le figure sono state guardate
direttamente come immagini.

## Fonti

- [N] articolo Nature 2025 sull'interfaccia neuromotoria da polso, copia su PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC12443603/
  (la pagina dell'editore ha risposto con un errore due volte).
- [N-fig] Extended Data Fig. 1 dello stesso articolo (pannelli a, b, c).
- [B] versione bioRxiv: https://www.biorxiv.org/content/10.1101/2024.02.23.581779v1.full (letta solo la prima parte).
- [Q] articolo di emg2qwerty: https://arxiv.org/html/2410.20081
- [P] articolo di emg2pose: https://arxiv.org/html/2412.02725
- [Q-tr] `emg2qwerty/transforms.py` e [Q-mod] `emg2qwerty/modules.py`, repository facebookresearch/emg2qwerty, ramo main.
- [P-tr] `emg2pose/transforms.py`, repository facebookresearch/emg2pose, ramo main.

## Esiti

| Domanda | Esito | Dove guardare |
|---|---|---|
| (a) Indici contigui = elettrodi vicini? | Sì per la numerazione del dispositivo. Per le colonne dei file è una deduzione forte: nessuna fonte lo scrive in modo esplicito | [N-fig] pannelli b e c: numeri da 0 a 15 in sequenza attorno al polso. [Q] (sezione sull'aumento dei dati) e [P] (appendice C.4): rotazione dei canali di una posizione. [Q-tr] classe `RandomBandRotation` e [P-tr] classe `RotationAugmentation`: `roll` di -1, 0, +1 lungo l'asse dei canali |
| (b) L'ordine è circolare, 15 accanto a 0? | Circolare sì. Ma fra 15 e 0 c'è un varco: non sono a passo regolare | [P] appendice B.1; [N] didascalia di Extended Data Fig. 1c; [N] Methods (matrici di covarianza «arrotolate» oltre il bordo perché la fascia è circolare). Il codice tratta 15 e 0 come vicini con `roll`, senza discutere il varco |
| (c) Canali differenziali? In che direzione? | Sì: 16 canali bipolari, con la coppia allineata all'asse prossimo-distale dell'avambraccio, non lungo la circonferenza. 20 mm fra i centri dei due elettrodi di una coppia | [N] didascalie di Fig. 1b e di Extended Data Fig. 1a; [Q] sezione sull'hardware; [P] sezione 3.1 |
| (d) Equispaziati? | Passo lungo la circonferenza unico per taglia (10,6 / 12 / 13 / 15 mm secondo [N]); la parola «equispaziati» non è stata trovata. Il varco sta sul lato dell'ulna e la sua ampiezza dipende dal polso e da quanto si stringe la fascia; il valore in mm non è stato trovato | [N] testo principale; [B]; [P] appendice B.1. Le fonti non concordano sul numero di taglie: quattro in [N], tre in [P] |
| (e) Verso, origine, destra e sinistra | Origine: lo 0 sta accanto al varco, lato ulnare. Verso letto dalla figura: ulna, lato volare (1-7), radio (8-9), lato dorsale (10-14 circa), ulna (15); i confini sono una lettura a occhio. Le due fasce sono indossate specchiate: gli stessi indici stanno sulla stessa anatomia nei due polsi, ma la polarità del canale differenziale è invertita | [N-fig] pannelli b e c; [Q] sezione sull'hardware e didascalia di Fig. 1; [P] appendice B.1 |
| Polarità del polso sinistro nei dati | emg2pose: l'appendice A dell'articolo (datasheet) dice che il segno dei dati della mano sinistra è stato invertito prima della pubblicazione. emg2qwerty: nessuna correzione equivalente trovata nel `data.py` letto | [P] appendice A; [Q] |

## Che cosa ne segue per il filtro SPATIAL (deduzioni di Claude)

1. Usare gli indici contigui come elettrodi vicini è sostenuto dalle fonti, anche se nessuna lo scrive per le colonne dei file.
2. Il codice del progetto dà a ogni canale l'angolo `360*i/16`: l'anello è trattato come chiuso e uniforme. La coppia 15-0 sta
   invece ai due lati di un varco di ampiezza variabile. Il filtro fa quindi la differenza fra 15 e 0 come se fossero a passo
   regolare. Riguarda 2 canali su 16, ciascuno per uno dei suoi due vicini.
3. Per emg2qwerty un'eventuale inversione di segno sul polso sinistro cambierebbe il segno di tutti i canali di quel polso insieme:
   le differenze fra canali vicini dello stesso polso restano coerenti. Non è verificato.

## Non verificato

- Il testo letterale di ogni passo citato dalle fonti.
- Una frase esplicita «colonna i del file = elettrodo i»: non trovata.
- Il verso (orario o antiorario) scritto a parole, e quale mano e quale punto di vista mostri la figura: non trovati.
- L'ampiezza del varco e le taglie usate nei due dataset.
- La correzione del segno per il polso sinistro in emg2qwerty: non trovata, ma il resto del repository non è stato letto.
- Nessuna misura sui dati: il controllo proposto nella review (correlazione fra canali in funzione della distanza sull'anello,
  coppia 15-0 a parte, sui soli dati di train) resta da fare.
