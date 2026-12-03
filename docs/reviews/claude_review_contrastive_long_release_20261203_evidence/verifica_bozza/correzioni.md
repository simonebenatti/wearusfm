# Rilettura della bozza contro le fonti: che cosa hanno trovato i verificatori e che cosa ho corretto

03/12/2026. Cinque verificatori in sola lettura (solo lo strumento di lettura dei file, nessun comando), uno per area
della bozza. 200 affermazioni controllate, 28 segnalazioni: 3 errori di fatto, 16 imprecisioni, 9 affermazioni senza
prova fra le evidenze. Nessuna segnalazione toccava il verdetto. L'esito completo è in `esito_verificatori.json`; lo
script del workflow in `script_workflow.js`.

Le istruzioni operative C-1, C-2 e C-4 sono state confrontate con il codice e confermate: «chi le segue non perde una
cella per un'istruzione sbagliata» (verificatore dell'area 3).

| N. | Area | Tipo | Segnalazione | Che cosa ho fatto |
|---|---|---|---|---|
| 1 | Verdetto | errore di fatto | «75 alterazioni rifiutate su 75» e subito dopo una variante accettata | Corretto: 75 su 76, l'unica accettata scrive il tetto come `131.0` |
| 2 | Intestazione | senza prova | Statistiche del diff (26 file, 2.773 e 10 righe) | Allegata la lettura: `controlli/letture_locali.out.txt`, sezione 2 |
| 3 | Intestazione | senza prova | Ora 19:03 della rilettura della punta del ramo | Tolta l'ora; allegata la lettura fatta prima di pubblicare, sezione 1 |
| 4 | Punto 1 | imprecisione | «Validazione completa» delle sei release senza dire che cosa è sostituito in memoria | Aggiunte le tre sostituzioni: binding, pin della prima fase, impronte degli ingressi remoti |
| 5 | Punto 2, O-B | errore di fatto | «15 rifiutate su 15, sempre con passo e campo»: tre rifiuti danno solo il passo, uno nessuno dei due | Riscritto: chi indica passo e campo, chi solo il passo, l'impronta rifiutata prima del confronto |
| 6 | Punto 2 | imprecisione | I 932 valori non sono tutti «storico contro release» | Riscritto: tre prove, 466 valori confrontano storico e release a politica accesa |
| 7 | Punto 2, O-A | imprecisione | «14 rifiuti su 14 alterazioni»: le alterazioni sono 15 | Riscritto: 15 alterazioni, 14 rifiutate e una accettata come atteso (C0) |
| 8 | Punto 2, O-A | imprecisione | «Due fasi diverse» non descrive il caso provato | Riscritto: gruppi a 5.001 diversi da quelli a 5.000, provato su CR e C0 |
| 9 | Punto 2, O-A | imprecisione | «Nel trainer»: le prove usano DDP vero ma fuori dal trainer | Riscritto: funzione `record_layout`, su DDP vero a due processi, fuori dal trainer |
| 10 | Punto 2, O-B | imprecisione | «Un'unità sull'ultima cifra»: è 1 ULP | Riscritto, anche nell'etichetta di `controlli_finali.py` (rieseguito) |
| 11 | Punto 2, O-C | imprecisione | Elenco dei casi rifiutati incompleto | Elenco completo dei 14 casi |
| 12 | Punto 3 | imprecisione | «Serve la riga esatta» di `COMPLETED` con uscita `0:0`: con il prerequisito attivo il costruttore rende `--dopo` | Precisato: vale per un comando senza `--dopo`; rimando alla C-1 |
| 13 | Punto 3 | imprecisione | «Circa il 50%»: il margine va da +50,5% a +54,6% | Corretto: 50–55%, con i due estremi |
| 14 | Punto 3 | imprecisione | «14 file»: più la ricevuta `phase_receipt.json` | Corretto |
| 15 | Punto 3 | senza prova | Ricevuta del preparatorio del rank 3 non è nelle prove citate | Citata la prova giusta: `controlli/oc_ricevute_vere.out.txt` |
| 16 | Punto 3 | senza prova | Submitter comune uguale a quello del commit | Citata la prova: `controlli/controlli_finali.out.txt`, sezione 1 |
| 17 | Punto 3 | senza prova | Zero voci `CONTRAST-LONG` nel registro vero | Allegata la lettura: `controlli/letture_locali.out.txt`, sezione 3 |
| 18 | C-3 | senza prova | 0,12 GB di checkout | Citata la misura: 116 MB dell'ultimo checkout contrastivo, `leonardo/letture3_20261203.out.txt` |
| 19 | Rischio 1 | imprecisione | Rete dei nodi descritta a metà | Riscritto con le tre reti lette (10.128.x, 10.1.0.x, 10.0.248.x) |
| 20 | Rischio 2 | imprecisione | «Da 7,1 a 11,7 GPU-ore»: 11,7 è il tetto, non la spesa attesa | Corretto: circa 7,1–7,4 secondo la proiezione, tetto richiesto 11,3–11,7 |
| 21 | Raccomandazioni | senza prova | Prova del comando di lettura anticipata | Rieseguito alla lettera e allegato: `controlli/letture_locali.out.txt`, sezione 4 |
| 22 | Raccomandazioni | imprecisione | «Uno scarto vero ha la forma…»: esistono altri messaggi di esito | Riscritto: solo `missing update N` è «file ancora corto»; ogni altro messaggio è un esito |
| 23 | Raccomandazioni | imprecisione | Elenco incompleto dei file che restano solo su SCRATCH | Elenco completato e introdotto da «fra gli altri» |
| 24 | Raccomandazioni | senza prova | Rinfresco di SCRATCH assente dal registro | Allegata la lettura: `controlli/letture_locali.out.txt`, sezione 3 |
| 25 | Come ho lavorato | errore di fatto | «I loro rilievi coincidono con C-1, C-2 e C-3»: vale per un solo revisore | Riscritto: accortezze C-1…C-3, rilievo G-1 e tre raccomandazioni |
| 26 | Prompt per GPT | senza prova | «Ho passato i due SHA» come fatto già avvenuto | Scritto come azione da fare, anche nel corpo (Verdetto, «Passaggio») |
| 27 | Prompt per GPT | imprecisione | «Quattro note»: mancano G-5 e due proposte di G-4 | Prompt riscritto: sei punti che coprono G-1…G-5 |
| 28 | Verdetto e Punto 1 | imprecisione | Lo stesso conteggio scritto in due modi (75 su 75 e 37 su 38) | Stesso conteggio nei due punti (vedi 1) |

Due note dei verificatori fuori elenco, accolte:

- «Ogni alterazione provata viene rifiutata» nella tabella del verdetto: precisato il caso di C0 accettato per disegno.
- Se `sacct` non risponde, su WORK finiscono anche le metriche della fase 1 oltre al checkpoint: la C-2 ora dice
  «circa 0,54 GB stimati».
