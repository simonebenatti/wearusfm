# Attesa della coda, 18/12/2026 alle 19:32-19:34: due uscite con 7 per un avviso CINECA su G100, che non riguarda Leonardo

Prove raccolte sul Mac, solo in lettura. L'attesa della coda (`aspetta_coda_vuota_20261217.py`, la versione in
`../firma_20261217/strumenti/`) è uscita con 7 alle 19:32:41 per un avviso CINECA nuovo su G100 e, rilanciata alle 19:33:58,
di nuovo con 7 nello stesso secondo per una modifica dello stesso avviso. Rilanciata alle 19:34:14. Nessun job inviato. Le
prove precedenti della sera sono in `../attesa_20261218_sera/`.

| File | Che cosa contiene |
|---|---|
| `attesa_coda_vuota_righe_20261218_g100.txt` | Le righe dell'attesa dopo le 19:17:41, dove finisce il file della sera: l'uscita con 7 alle 19:32:41, il rilancio delle 19:33:58 con la data di modifica letta alle 19:32:52 e la seconda uscita con 7 nello stesso secondo, il rilancio delle 19:34:14 e il suo primo giro (19:34:14-19:34:15): avvisi invariati, certificato valido fino alle 22:02:58, accesso ancora chiuso. Il file scrive solo i cambiamenti. |
| `avvisi_cineca_ultimi_20261218_1932.json`, `avvisi_cineca_ultimi_20261218_1934.json` | Le ultime dieci voci dell'elenco pubblico degli avvisi del sito CINECA HPC lette alle 19:32:52 e alle 19:34:05 (titolo, date UTC, collegamento): otto voci della newsletter e due pagine del personale, omesse perché portano il nome di una persona. Fra le due letture cambia solo la data di modifica dell'avviso su G100. |
| `avviso_g100_controllo_20261218.txt` | L'avviso «G100: Update on Access Suspension and Expected Downtime», pubblicato alle 18:28:01 UTC, nelle due versioni (modificato alle 18:28:02 e alle 18:33:20 UTC): 168 parole in entrambe, una sola parola cambiata, conteggi di alcune parole chiave (nessuna occorrenza di «Leonardo»). Il testo non è copiato. |
| `sha256_attesa_20261218_g100.txt` | Lo sha256 dello script dell'attesa in uso e della copia nel repo: uguali (`c220b6cc…`). |
| `rilettura_attesa_20261218_g100.json` | La rilettura in sola lettura prima del commit: due verificatori (fatti e coerenza con il codice, riservatezza), 76 affermazioni, 0 rilievi bloccanti e 2 minori, trattati nella voce del registro e in questa guida. Percorsi accorciati; nei testi dei verificatori alcune parole sono sostituite per il controllo di riservatezza. |
| `strumenti/` | `salva_prove_attesa_20261218_g100.sh` (copie e controlli di riservatezza) e `scrivi_rilettura_attesa_20261218_g100.py` (scrive la rilettura con i percorsi accorciati e la controlla). L'avviso si stampa sul Mac con `../attesa_20261218_sera/strumenti/leggi_avviso_20261218_sera.py`. |

- **Che cosa dice l'avviso** (riassunto mio; il testo non è copiato). G100 resta non disponibile almeno fino a metà gennaio:
  il rimedio è complesso per il sistema operativo dei suoi nodi, per il quale al momento non ci sono patch; nessuna delle
  mitigazioni valutate finora è adeguata. I dati degli utenti di G100 restano raggiungibili dai data mover di quel cluster. La modifica
  delle 18:33:20 UTC sostituisce una sola parola, il nome del cluster: «Galileo100» diventa «G100».
- **Lettura mia.** L'avviso riguarda G100, un altro cluster CINECA, e non nomina Leonardo; il progetto lavora solo su
  Leonardo. Per Leonardo l'ultima voce resta l'aggiornamento delle 18:10:26 UTC (sospensione per tutto il fine settimana) e
  l'avviso della sospensione del 16/12 non è modificato.
- **Giri.** Il giro delle 19:32:41 è il primo dopo la pubblicazione (19:28:01 ora italiana), 15 minuti dopo il primo giro
  delle 19:17:41. La modifica delle 18:33:20 UTC (19:33:20 ora italiana) è arrivata dopo la mia lettura delle 19:32:52: per
  questo il rilancio delle 19:33:58 è uscito subito.
- **Attesa rilanciata** alle 19:34:14, stesso script e stesso file di uscita: `--ogni 15 --scadenza 2026-12-21T21:00:00
  --esci-alla-riapertura --ultimo-avviso 2026-12-18T18:28:01 --ultima-modifica 2026-12-18T18:33:20`.
- **Limite noto dell'attesa.** Legge le ultime sei voci dell'elenco e, se fra queste non trova l'avviso della sospensione del
  16/12, esce con 7 («non e' piu' fra gli ultimi sei», alla lettera dal codice), prima ancora di tentare l'accesso. Alle 19:34:05 quell'avviso è il quinto
  delle sei voci più recenti: dopo altri due avvisi nuovi l'attesa uscirebbe con 7 a ogni giro. Allora servirà una versione
  che legga quell'avviso direttamente: è uno strumento locale, da provare e far rileggere prima dell'uso.
