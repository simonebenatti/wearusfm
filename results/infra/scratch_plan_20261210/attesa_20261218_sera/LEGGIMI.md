# Attesa della coda, 18/12/2026 sera: uscita con 7 per l'aggiornamento CINECA sulla sospensione dei login

Prove raccolte sul Mac, solo in lettura, dopo che l'attesa della coda (`aspetta_coda_vuota_20261217.py`, la versione in
`../firma_20261217/strumenti/`) è uscita con 7 alle 19:15:22 del 18/12. Nessun job inviato. Le prove della mattina sono in
`../attesa_20261218/`.

| File | Che cosa contiene |
|---|---|
| `attesa_coda_vuota_righe_20261218_sera.txt` | Le righe dell'attesa dopo le 11:29:46 del 18/12, dove finisce il file della mattina: l'uscita con 7 alle 19:15:22 e il primo giro dell'attesa rilanciata (19:17:40-19:17:41): avvisi invariati rispetto alle date nuove, certificato valido fino alle 22:02:58, accesso ancora chiuso. Il file scrive solo i cambiamenti. |
| `avvisi_cineca_ultimi_20261218_1915.json` | Le ultime dieci voci dell'elenco pubblico degli avvisi del sito CINECA HPC lette alle 19:15:48 (titolo, date UTC, collegamento): otto voci della newsletter e due pagine del personale, omesse perché portano il nome di una persona. |
| `avviso_aggiornamento_controllo_20261218.txt` | L'avviso nuovo, «Leonardo, Pitagora, EFGW: Update on Login Node Access Suspension», pubblicato alle 18:10:26 UTC e modificato alle 18:11:52 UTC: 123 parole, conteggi di alcune parole chiave, nessuna data diversa da quella dell'avviso. Il testo non è copiato. |
| `sha256_attesa_20261218_sera.txt` | Lo sha256 dello script dell'attesa in uso e della copia nel repo: uguali (`c220b6cc…`). |
| `rilettura_attesa_20261218_sera.json` | La rilettura in sola lettura prima del commit: tre verificatori (numeri e citazioni, coerenza con il codice e con la firma, riservatezza), 158 affermazioni, 0 rilievi bloccanti e 6 minori (5 distinti), tutti trattati nelle voci del registro, in questa guida e negli strumenti. Percorsi accorciati; nei testi dei verificatori alcune parole sono sostituite per il controllo di riservatezza. |
| `strumenti/` | `salva_prove_attesa_20261218_sera.sh` (copie e controlli di riservatezza), `leggi_avviso_20261218_sera.py` (stampa sul Mac l'elenco degli avvisi senza le pagine del personale e il testo dell'avviso), `scrivi_rilettura_attesa_20261218_sera.py` (scrive la rilettura con i percorsi accorciati e la controlla). |

- **Che cosa dice l'avviso** (riassunto mio; il testo non è copiato). L'accesso ai login di Leonardo, Pitagora ed EFGW resta
  sospeso perché la patch di sicurezza non è ancora stata rilasciata. CINECA valuta misure di mitigazione, ma non ne ha ancora
  trovata una che soddisfi i requisiti di affidabilità, integrità e sicurezza. Per questo l'accesso resterà sospeso per tutto
  il fine settimana. Nessuna data di riapertura.
- **Lettura mia.** Non è la riapertura. L'avviso dice che l'accesso resta sospeso per tutto il fine settimana e non dà una
  data; il 18/12 è venerdì, quindi ne deduco che il login non riapre prima di lunedì 21/12.
- **L'avviso di sospensione del 16/12** non è modificato (ultima modifica alle 19:19:30 UTC del 16/12): l'aggiornamento è una
  voce nuova dell'elenco.
- **Giri fra le due uscite.** L'attesa rilanciata alle 11:29:45 ha fatto il primo giro alle 11:29:46 ed è uscita alle 19:15:22,
  31 giri dopo: 7 ore, 45 minuti e 36 secondi, cioè 15 minuti più circa 1,2 secondi a giro. Nessuna riga in mezzo: con la
  deduzione dal codice scritta in `../attesa_20261218/LEGGIMI.md`, in quei giri gli avvisi erano invariati e il nodo ha chiuso
  la sessione. Il giro precedente all'uscita, verso le 19:00, cade prima della pubblicazione (19:10:26 ora italiana): l'avviso
  è stato letto al primo giro utile.
- **Attesa rilanciata** alle 19:17:40, stesso script e stesso file di uscita: `--ogni 15 --scadenza 2026-12-21T21:00:00
  --esci-alla-riapertura --ultimo-avviso 2026-12-18T18:10:26 --ultima-modifica 2026-12-18T18:11:52`. Da 90 secondi prima della
  scadenza del certificato (22:02:58), se non viene rinnovato, l'attesa non tenta l'accesso e legge solo gli avvisi: vede la
  riapertura solo da un avviso nuovo o modificato (codice 7). Con un certificato valido la vede anche dalla prima lettura
  riuscita (codice 8). Il 9 (12 ore di fila di sessioni chiuse) può scattare solo se il certificato viene rinnovato prima del
  primo giro che lo trova scaduto o a meno di 90 secondi dalla scadenza, perché il conto si azzera a ogni giro senza un
  certificato valido. Il 3 scatta al primo giro dopo le 21:00 del 21/12, quindi fino a circa 15 minuti dopo.
- **Strumenti.** I controlli di riservatezza costruiscono i modelli di ricerca senza le stringhe letterali: la chiocciola in
  ottale nello script di copia e con `chr(64)` in quello della rilettura, una lettera fra parentesi quadre nei modelli di
  `grep`, il prefisso degli account estranei spezzato in due stringhe. Così il controllo degli strumenti non trova i propri
  modelli.
