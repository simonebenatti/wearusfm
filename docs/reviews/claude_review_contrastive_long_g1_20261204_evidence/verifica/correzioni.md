# Review di G-1 · che cosa ho fatto di ogni rilievo dei sei lettori

Uscita completa: `esito_lettori_g1_20261204.json` (campo `result`). Sei agenti in sola lettura, nessuno con comandi o
accesso al cluster. Conteggi presi dall'uscita, non a memoria.

## Verifica avversariale: 25 affermazioni mie (14 confermate, 11 in parte, 0 confutate)

Le 14 confermate senza cambi di sostanza: S1, S2, S3, S4, S8, P1, P2, P3, P4, P8, T3, T4, T7, T8. Su S3 e S4 ho
accolto due precisazioni di forma: «prudente» riferito ai falsi positivi; «un ricalcolo con lo stesso algoritmo
darebbe», perché l'identità dei numeri è dedotta dal codice e non eseguita.

| Id | Che cosa non tornava | Che cosa ho fatto |
|---|---|---|
| S5 | «Senza modificarne il codice» è troppo stretto: basta anche codice nuovo. C'è un secondo blocco: con fit incompleti gli indicatori sono annullati | Integrazione 2: «servono una modifica o codice nuovo»; aggiunta la validità sui due bracci presenti |
| S6 | La citazione del piano non era letterale (nel file: «againstC0 anddirect») | Nessuna citazione fra virgolette: la regola è descritta con il comparatore (punto 5) |
| S7 | Il piano non assegna un ruolo alla posa a 5.000: che stia «fuori dalla famiglia» è dedotto dal comparatore | Punto 6 riscritto; aggiunto che manca lo strumento |
| P5 | G-1 aggiunge «si attende il controllo di fine fase» e non riporta il criterio del messaggio | Punto 8 e M-3 riscritti |
| P6 | A fine fase altri controlli precedono O-B; che il file non venga riscritto è un'ipotesi | M-3: «impedisce la ricevuta PASSED»; ipotesi dichiarata come non verificata |
| P7 | 7,1–7,4 GPU-ore è la fase intera; il resto della fase ha un valore (prima lettura di O-A a 5.000); l'estensione della frase sulla posa non è letterale | M-3 riscritta; tolta la cifra «circa 6 GPU-ore»; tolta l'affermazione sulla posa non utilizzabile |
| P9 | Tre premesse non lette: uscita del trainer, stato SLURM, `torchrun` con un solo processo morto | L'affermazione non è nella review |
| T1 | La prova non riportava gli SHA confrontati | Lo script delle letture locali ora li stampa; rieseguito alle 16:29:11 |
| T2 | `ls cartella/*` non distingue una cartella assente da una vuota | Nuova lettura `letture14` con il controllo sulle cartelle: non esistono |
| T5 | «Non può essere esatta» era troppo forte: l'ora è data come approssimata; non era detto se l'ora del commit fosse dell'autore o del committer | Riscritto: le due ore non tornano; nella prova ci sono entrambe le ore del commit |
| T6 | La lacuna sul braccio rifatto c'era già rispetto al recupero della continuazione previsto dal protocollo | Integrazione 1, punto a, riscritto in quest'ordine |

## Tre lettori indipendenti: 22 rilievi (3 bloccanti, 14 minori, 5 note)

| Rilievo | Gravità data dal lettore | Dove sta nella review |
|---|---|---|
| scenari-1, braccio rifatto e codice che non lo permette | bloccante | Integrazione 1 (a); primo dei tre fatti |
| scenari-2, arresti per altre cause | minore | Integrazione 1 (b) |
| scenari-3, lettura a due bracci non eseguibile | minore | Integrazione 2 |
| scenari-4, difetto del codice comune trattato come locale | minore | M-4; secondo dei tre fatti |
| scenari-5, «appena» contro C-2 | minore | M-2 |
| scenari-6, confronto storico di O-A: diagnosi o esclusione | minore | Integrazione 1 (c). Ho letto `ddp_layout.py`, che il lettore non aveva: la differenza solleva un errore |
| scenari-7, posa a 5.000 senza strumento | nota | Integrazione 2 |
| scenari-8, D-2 e riga O-A riscritte dopo la firma e dopo l'invio | nota | M-5 |
| statistica-1, comparatore; riferimento a C0; validità | minore | Integrazione 2. Non ho ripreso «210 fit»: due bracci sono 280 fit (420 × 2/3) |
| statistica-2, «descrittivo» e indicatori | minore | M-1 |
| statistica-3, «da rivedere» contro «si esclude» | minore | Integrazione 1 (c) |
| statistica-4, recupero deciso dopo aver letto la coppia | minore | Integrazione 1 (d) |
| statistica-5, posa a 5.000: quale lettura | nota | Integrazione 2 |
| statistica-6, «endpoint» con due significati | nota | M-1 |
| coerenza-1, «tetto firmato» superato; braccio rifatto | bloccante | Integrazione 1 (a) |
| coerenza-2, guasto comune o locale | bloccante | M-4: declassato, con il motivo scritto lì |
| coerenza-3, stesso evento e tre conseguenze | minore | Integrazione 1 (a, c) |
| coerenza-4, «appena» contro C-2 | minore | M-2 |
| coerenza-5, comparatore e posa a 5.000 | minore | Integrazione 2 |
| coerenza-6, «endpoint» e «descrittivo» | minore | M-1 |
| coerenza-7, perimetro diverso nei tre testi | minore | Integrazione 1 (b); M-5 |
| coerenza-8, firma assente, D-2 riscritta, ore | nota | M-5; terzo dei tre fatti |

## «Altri problemi» dei tre verificatori: 20 (8, 6, 6)

Sono in gran parte gli stessi temi dei lettori. Ripresi nella review: conseguenze diverse per O-C e per il confronto
storico (Integrazione 1 c); tetto e braccio rifatto (Integrazione 1 a); arresti per altre cause (Integrazione 1 b);
«appena» (M-2); comparatore e posa a 5.000 (Integrazione 2); direzione inversa del confronto diretto (M-1); ora della
voce sul tetto (terzo fatto); cancelli del piano che fermano la coorte (M-6). Uno riguarda la datazione di G-1 nel
registro di GPT: l'ora citata è quella del commit, non della pubblicazione; è scritto al punto 1 di «Che cosa regge».

## Che cosa non è stato verificato

- Nessuno ha eseguito codice: l'identità degli intervalli fra il calcolo a due e a tre bracci è dedotta dalla lettura.
- Il comportamento del trainer quando O-A fallisce al passo 5.000 viene dalla review del 03/12, non da una nuova
  lettura.
- Che il trainer non riscriva le prime righe di `metrics.jsonl`.
