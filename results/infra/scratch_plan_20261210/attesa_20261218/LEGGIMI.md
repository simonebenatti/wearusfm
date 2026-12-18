# Attesa della coda, 18/12/2026: uscita con 7 per un avviso CINECA che non riguarda Leonardo

Prove raccolte sul Mac, solo in lettura, dopo che l'attesa della coda (`aspetta_coda_vuota_20261217.py`, la versione corretta
in `../firma_20261217/strumenti/`) è uscita con 7 alle 11:28:27 del 18/12. Nessun job inviato.

| File | Che cosa contiene |
|---|---|
| `attesa_coda_vuota_righe_20261218.txt` | Le righe dell'attesa dalle 17:57:23 del 17/12 al primo giro dell'attesa rilanciata (11:29:46 del 18/12): le due scadenze del certificato viste dall'attesa (20:42:33 e 08:58:19), i due certificati nuovi (alle 20:57:33 del 17/12, valido fino alle 08:46:29 del 18/12; alle 10:13:21 del 18/12, valido fino alle 22:02:58), l'uscita con 7 alle 11:28:27 e il primo giro dell'attesa rilanciata: avvisi invariati, accesso ancora chiuso. Il file scrive solo i cambiamenti. |
| `avvisi_cineca_ultimi_20261218_1129.json` | Le ultime dieci voci dell'elenco pubblico degli avvisi del sito CINECA HPC alle 11:29 (titolo, date UTC, collegamento): otto voci della newsletter e due pagine del personale, omesse perché portano il nome di una persona. L'attesa ne legge sei, qui sono dieci per contesto. |
| `avviso_nuovo_controllo_20261218.txt` | L'avviso nuovo, «GAIA HPC Cloud Infrastructure in full production», pubblicato alle 10:09:57 UTC e modificato alle 10:21:10 UTC: 90 parole, nessuna occorrenza di «Leonardo», «login», «suspen», «reopen» o «restor». Il testo non è copiato. |
| `sha256_attesa_20261218.txt` | Lo sha256 dello script dell'attesa in uso e della copia nel repo: uguali (`c220b6cc…`). |
| `rilettura_attesa_20261218.json` | La rilettura in sola lettura prima del commit: tre verificatori (numeri e citazioni, coerenza con il codice e con la firma, riservatezza), 153 affermazioni, 0 rilievi bloccanti e 6 minori, tutti trattati nelle voci del registro e in questa guida. Percorsi accorciati; nei testi dei verificatori alcune parole sono sostituite per il controllo di riservatezza. |
| `strumenti/salva_prove_attesa_20261218.sh`, `strumenti/scrivi_rilettura_attesa_20261218.py` | Gli script che hanno copiato questi file, scritto la rilettura e fatto i controlli di riservatezza: nessuna occorrenza nei file di dati e in questa guida; negli strumenti solo le righe con i modelli di ricerca. |

- **Lettura mia.** L'avviso nuovo riguarda GAIA, l'infrastruttura cloud di CINECA, e non Leonardo. Per Leonardo l'ultima voce resta
  la sospensione del 16/12, non modificata dopo le 19:19:30 UTC. Nessun avviso di riapertura.
- **Giri con il certificato valido.** Il file non ha righe fra l'accettazione di un certificato e la sua scadenza. I giri sono
  stati eseguiti: le ore delle righe cadono ogni 15 minuti, più circa un secondo a giro (12 ore e 46 secondi fra le 20:57:33 e
  le 08:58:19, cioè 48 giri). Nel codice dell'attesa una lettura riuscita la fa uscire con 8, un errore contato si scrive
  sempre, il primo errore di rete e gli avvisi non letti si scrivono; la sessione chiusa si scrive solo la prima volta. Quindi
  in tutti i giri eseguiti con il certificato valido il nodo ha chiuso la sessione.
- **Attesa rilanciata** alle 11:29:45, stesso script e stesso file di uscita: `--ogni 15 --scadenza 2026-12-21T21:00:00
  --esci-alla-riapertura --ultimo-avviso 2026-12-18T10:09:57 --ultima-modifica 2026-12-18T10:21:10`.
