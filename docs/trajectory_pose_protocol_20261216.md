# Linea 2 · Diagnostica delle traiettorie del teacher 30M
16/12/2026 · Specifica fissata prima della lettura per evento. Simone ha dato il via alla sola diagnostica descrittiva in coordinamento. Base scientifica `66a7473f`, proposta `8a9c99ba` (sezione «Cosa misurare prima di cambiare il backbone»). I risultati aggregati della posa e le tre tracce pubblicate sono già noti. Nessun addestramento, modifica di pesi, test ufficiale o nuova inferenza. Il confronto di adattamento è rinviato.

## Dati e unità
Il Mac legge soltanto file derivati consentiti. Si verifica il digest di `val.npz` integrale, degli array TEMPONet grezzo ed EMA e delle statistiche train usando il manifest del preflight e i pin della raccolta `9d5fa4c0`. Controllare almeno chiavi di finestra, tempi, bersagli, maschere, unità e parità di MAE ed E_dyn rispetto al report archiviato (tolleranza assoluta 10⁻⁷). Le predizioni teacher e i bersagli standardizzati si riconvertono in radianti con le statistiche train, le predizioni TEMPONet sono già in radianti. Le misure seguenti sono in gradi, sulla griglia a 25 ms. Per la parità usare tutte le righe storiche, ritaglio comune [6,154), inclusione dinamica storica. Per gli eventi usare tutte le finestre ammesse senza filtro dinamico preliminare e i 20 giunti. Solo il FM ha 160 patch. Per lui affiancare al confronto comune l’analisi degli avvii su [0,160). Il tempo indicato è quello del centro di patch.

Ordine per utente, registrazione e start. Se finestre si sovrappongono, per ciascuna registrazione prendere la prima e poi la prima che inizia ad almeno 8.000 campioni dall’ultima trattenuta e ripetere. Nessuna preferenza per finestre ricche di eventi o con più dati validi. Trattare separatamente ogni tratto contiguo valido, senza interpolazioni né abbinamenti attraverso buchi. La sola analisi appaiata dei bordi usa tutte le righe.

## Avvii cinematici

Sono variazioni dell’angolo, senza attribuzione a contrazione EMG, latenza di elaborazione o intenzione motoria. La definizione a priori mira a passaggi dal quasi riposo al movimento su scale di 50–150 ms. Sulla curva x nel tratto [a,b), il primo centro t eleggibile soddisfa t≥a+5 e t≤b−6. Richiedere simultaneamente:

- Escursione dei cinque campioni x[t−5:t] ≤2° (100 ms fra primo e ultimo).
- I due spostamenti x[t+1]−x[t−1] e x[t+2]−x[t] hanno lo stesso segno e modulo ≥d=2,5° (50°/s per 50 ms). Nella stessa direzione raggiungere almeno 2d da x[t−1] entro t+5 incluso. La soglia richiede 5° di moto, più del doppio della fascia quieta.
- Trattenere il primo candidato, poi il primo distante almeno 10 patch dal precedente e così via, indipendentemente dal segno. Per un tratto già in moto all’ingresso, contare separatamente il superamento degli stessi due spostamenti a t=a+1 e dell’escursione nei primi sette campioni, senza baseline. Separare inizio di finestra osservata da ripresa dopo lacuna. L’istante di avvio è ignoto e non entra fra gli avvii persi. I tratti troppo brevi non producono avvii.

Rilevare separatamente sul vero e sulla stima. Abbinare nello stesso tratto e giunto, stesso segno, scarto massimo ±10 patch (250 ms), uno a uno in ordine temporale. Massimizzare il numero di coppie e poi minimizzare la somma degli scarti assoluti. A parità preferire la coppia corrente, poi avanzare sul vero. Ritardo = stima meno vero. Negativo indica anticipo. Separare anticipo oltre 25 ms, entro ±25 ms e ritardo oltre 25 ms, oltre a scarto assoluto e con segno in ms sulle coppie. Perdita = avvii veri senza coppia / avvii veri. Falsi = avvii stimati senza coppia / avvii stimati. Una partenza mancata significa mancata corrispondenza secondo queste regole, non necessariamente assenza di ogni movimento predetto.

Zona secondo il centro proprio dell’evento, vero per il richiamo, stimato per i falsi. Bordo se t<20 oppure t≥140 (primo o ultimo mezzo secondo della finestra di 4 s). Interno se altrimenti e la ricerca ±10 è tutta osservabile, cioè t−10≥a+5 e t+10≤b−6. Il resto è contiguo al limite di validità o del ritaglio e viene tabulato a parte. Ai bordi distinguere anche la copertura della ricerca. Le percentuali nelle zone troncate sono condizionate a quanto osservabile.

Sensibilità sugli interni del ritaglio comune con la stessa classificazione delle zone. Ripetere con d=1,5° o 3,5° per entrambi, poi con d=1,5° solo sulla stima a verità fissa per esaminare l’attenuazione. Ridurre separatamente l’abbinamento a ±5 patch a soglie originali. Tutte le impostazioni vengono pubblicate, senza selezione.

## Escursione e tempi degli estremi

Quattro blocchi disgiunti da 36 patch a partire da 8, 44, 80 e 116 usano 144 delle 148 patch comuni. Per ogni giunto richiedere blocco completamente valido, escursione reale ≥10° (cinque volte la fascia quieta, sensibilità 5° e 15°). Rapido se il massimo spostamento assoluto in 100 ms raggiunge 15° (150°/s), lento altrimenti. Sono convenzioni descrittive. Il primo estremo prevale in caso di parità.

- Bias medio e bias ai massimi e minimi veri, stima meno vero. Escursioni media vera, stimata agli stessi due istanti (con segno), massima raggiunta nella stessa finestra di 900 ms (massimo meno minimo). Rapporto fra somme. La misura libera è un limite ottimistico che accredita anche rumore e picchi estranei. Il distacco residuo indica una compressione non spiegabile spostando solo gli istanti entro il blocco.
- Per ciascun segno, estremo vero ad almeno 8 patch dai margini e calo di almeno 5° su ciascun lato entro 8 patch, invertendo per minimi. Estremo previsto nella stessa fascia ±200 ms, strettamente interno e con calo ≥2° sui due lati. Separare frequenza di rilevazione da ritardo firmato e assoluto fra i soli rilevati.

## Contesto e instabilità

MAE per fasce [0,6), [6,20), [20,140), [140,154), [154,160). Per le finestre sovrapposte confrontare direttamente lo stesso istante assoluto nella stessa registrazione. Scegliere una sola coppia con l’esposizione più vicina al bordo e quella più centrale (parità allo start più piccolo), separando 6 esterne e 14 adiacenti da ciascun lato rispetto alle 120 centrali. Verificare identità di maschera e bersaglio, contare disaccordi ed escluderli. Senza supporto sufficiente nessuna attribuzione al contesto.

Blocchi disgiunti di 10 patch complete dal centro di indice 6 nel ritaglio, scartando il resto. Per ogni giunto distinguere quiete cinematica (escursione vera ≤2°) e moto (≥10°). Calcolare errore assoluto del livello medio, RMS delle fluttuazioni centrate di riferimento, stima ed errore, RMS delle differenze prime dell’errore centrate per blocco. L’instabilità apparente comprende eventuale movimento residuo o rumore delle etichette.

## Rendicontazione

Riportare supporto e somme per utente, giunto per eventi ed escursioni. Punti aggregati su tutte le unità ammesse, IC95% percentili con 2.000 campioni appaiati di 15 utenti con rimpiazzo, seme 20261102, ricalcolando i rapporti dalle somme. Contare repliche senza denominatore, nessun intervallo se ne manca una. Nessun test multiplo, soglia di promozione o conclusione su altri semi. Le tracce illustrative sul ritaglio comune mostrano il primo evento interno vero per ciascuna categoria FM (abbinato, perso, falso come evento stimato) secondo minimo SHA256 di `diag1|categoria|utente|stem|start|giunto|t` con categoria matched/missed/false, giunto per nome e t indice assoluto nella finestra. Per categoria successiva escludere utenti già scelti se possibile. Rappresentano casi condizionati all’esito. La frequenza si legge dalle tabelle.

L’analisi descrive fattori che coesistono. Le diverse misure non sono quote additive di una perdita. Un eventuale suggerimento sul backbone resta una proposta. Nessuna sottomissione durante la finestra storage di `8a9c99ba`, nessun intervento sulle altre linee o sugli archivi.
