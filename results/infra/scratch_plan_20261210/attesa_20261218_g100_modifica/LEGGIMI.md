# Attesa della coda, 18/12/2026 alle 19:49: uscita con 7 per una seconda modifica dell'avviso CINECA su G100

Prove raccolte sul Mac, solo in lettura. L'attesa della coda (`aspetta_coda_vuota_20261217.py`, la versione in
`../firma_20261217/strumenti/`) è uscita con 7 alle 19:49:15 per una seconda modifica dell'avviso su G100, alle 18:40:57 UTC.
Rilanciata alle 19:49:47. Nessun job inviato. Le prove precedenti su questo avviso sono in `../attesa_20261218_g100/`.

| File | Che cosa contiene |
|---|---|
| `attesa_coda_vuota_righe_20261218_g100_modifica.txt` | Le righe dell'attesa dopo le 19:34:15, dove finisce il file precedente: l'uscita con 7 alle 19:49:15, il rilancio delle 19:49:47 e il suo primo giro (19:49:47-19:49:48): avvisi invariati, certificato valido fino alle 22:02:58, accesso ancora chiuso. Il file scrive solo i cambiamenti. |
| `avvisi_cineca_ultimi_20261218_1949.json` | Le ultime dieci voci dell'elenco pubblico degli avvisi del sito CINECA HPC lette alle 19:49:25 (titolo, date UTC, collegamento): otto voci della newsletter e due pagine del personale, omesse perché portano il nome di una persona. Rispetto alla lettura delle 19:34:05 cambia solo la data di modifica dell'avviso su G100. |
| `avviso_g100_modifica_controllo_20261218.txt` | Il confronto fra la versione delle 18:33:20 UTC (letta alle 19:34:05) e quella delle 18:40:57 UTC (letta alle 19:49:25): titolo e testo visibile uguali (168 parole), un solo collegamento aggiunto, e l'HTML senza quel collegamento uguale alla versione precedente. Il testo non è copiato. |
| `sha256_attesa_20261218_g100_modifica.txt` | Lo sha256 dello script dell'attesa in uso e della copia nel repo: uguali (`c220b6cc…`). |
| `rilettura_attesa_20261218_g100_modifica.json` | La rilettura in sola lettura prima del commit: un verificatore (fatti, coerenza con il codice, riservatezza), 42 affermazioni, nessun rilievo. Percorsi accorciati; nei testi del verificatore alcune parole sono sostituite per il controllo di riservatezza. |
| `strumenti/` | `salva_prove_attesa_20261218_g100b.sh` (copie e controlli di riservatezza) e `scrivi_rilettura_attesa_20261218_g100b.py` (scrive la rilettura con i percorsi accorciati e la controlla). |

- **Che cosa cambia.** La modifica trasforma in collegamento le parole con cui la prima frase dell'avviso cita l'annuncio
  CINECA del 9/12; il collegamento porta a `https://www.hpc.cineca.it/newsletter/leonardo-g100-access-suspended-due-to-a-security-vulnerability/`.
  Il testo visibile non cambia.
- **Lettura mia.** È una modifica redazionale di un avviso su G100: non riguarda Leonardo e non è una riapertura. Per Leonardo
  l'ultima voce resta l'aggiornamento delle 18:10:26 UTC (sospensione per tutto il fine settimana) e l'avviso della
  sospensione del 16/12 non è modificato.
- **Attesa rilanciata** alle 19:49:47, stesso script e stesso file di uscita: `--ogni 15 --scadenza 2026-12-21T21:00:00
  --esci-alla-riapertura --ultimo-avviso 2026-12-18T18:28:01 --ultima-modifica 2026-12-18T18:40:57`. Il giro delle 19:49:15
  è il primo dopo la modifica (19:40:57 ora italiana), 15 minuti dopo il primo giro delle 19:34:14-19:34:15.
