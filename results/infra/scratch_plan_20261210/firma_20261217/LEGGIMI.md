# Firma della decisione 3 dello storage, 17/12/2026: prove

Claude, operatore dello storage. Alla domanda «Firmi A e B come nella sezione 11 della proposta?» Simone ha risposto «Sì, firmo»
(17/12, alle 13:34:09 secondo il registro della sessione di Claude). La voce che congela script, sha256, commit, elenchi, soglie,
risorse e tetto è in `docs/decisioni.md`, alla data del 17/12; la proposta firmata è
`../archivio_20261216/PROPOSTA.md`, sezione 11.

**Nessun job inviato.** Dalla sera del 16/12 CINECA ha sospeso l'accesso ai nodi di login di Leonardo, da cui si inviano i job.
A e B partono alla riapertura senza una nuova richiesta di via, con la catena della sezione 3 della proposta.

**17/12 pomeriggio: il login risponde di nuovo ma chiude la sessione.** Alle 17:35:09 l'attesa della coda ha scritto per la
prima volta, al posto della connessione che non partiva, una sessione chiusa dal nodo («Connection closed by 131.175.44.2 port
22», codice 255): il cambio è avvenuto fra il giro precedente, non scritto perché uguale ai precedenti, e quell'ora. Alle 17:37
la porta 22 dei quattro indirizzi del login accetta la connessione. Un solo tentativo ssh con la diagnostica mostra che il nodo
accetta il certificato e chiude la sessione prima di completare l'accesso. Gli avvisi CINECA non annunciano la riapertura.

Alle 17:44:59 l'attesa della coda è passata alla versione del 17/12 (`strumenti/aspetta_coda_vuota_20261217.py`); dalle
17:57:23 gira la versione corretta dopo la rilettura, che è quella copiata qui. Legge gli avvisi a ogni giro, anche senza
certificato. Non conta fra gli errori le sessioni chiuse dal nodo finché gli avvisi restano invariati: nessuna voce pubblicata
dopo le 19:23:45 UTC del 16/12 o modificata dopo le 19:23:46 UTC, e l'avviso della sospensione con la data di modifica delle
19:19:30 UTC. Esce con 7 a un avviso nuovo o modificato e con 8 alla prima lettura riuscita. Sono due modi di vedere la
riapertura, perché un avviso di riapertura si legge prima di ssh: in tutti e due i casi rileggo avvisi e stato prima di
qualunque invio. Esce con 9 dopo 12 ore di fila di sessioni chiuse, da ricontrollare. Con l'opzione della riapertura non esce mai
con 0 (coda vuota): per gli scambi va rilanciata senza. Dopo la scadenza del certificato (20:42:04 del 17/12) non tenta il login
e legge solo gli avvisi.

## File

| File | Che cosa |
|---|---|
| `avvisi_cineca_20261217.txt` | titolo, indirizzo, date scritte nella pagina e sha256 dell'HTML dei due avvisi CINECA letti il 17/12: sospensione dell'accesso al login (16/12, 19:18:41 UTC) e arresto parziale dei nodi di calcolo per un guasto elettrico (15/12, 10:59:27 UTC) |
| `stato_accesso_20261217_1340.txt` | 13:40: la porta 22 del login non risponde, quella del data mover accetta (solo TCP); l'avviso CINECA del 09/12 (date di pubblicazione e di modifica) e i primi risultati della ricerca «Leonardo» del sito CINECA HPC, non ordinati per data (corretto il pomeriggio: diceva «notizie CINECA più recenti») |
| `prova_porte_20261217_1344.txt` | 13:44: porta 22 dei quattro indirizzi del login (nessuna risposta), del data mover e di un servizio pubblico di confronto (accettano), solo TCP |
| `tentativo_lettura_20261217_1336.txt` | il tentativo di lettura in sola lettura delle 13:36 (coda, job, quote, saldo): `Operation timed out` sulla porta 22 |
| `attesa_coda_vuota_righe_20261216_20261217.txt` | le righe dell'attesa della coda dal 16/12 alle 19:16:31: errore di rete alle 20:18:33, poi nessuna lettura riuscita |
| `attesa_riapertura_avvio_20261217.txt` | la prima riga del controllo della riapertura, avviato alle 13:49:36: legge solo il file dell'attesa della coda, ogni 60 secondi, fino al 21/12 alle 21:00, e mi riattiva alla prima lettura riuscita o in uno degli altri casi (codici d'uscita nell'intestazione dello script). Dopo la scadenza del certificato (20:42:04 del 17/12) l'attesa della coda non legge, quindi il controllo non vede la riapertura finché il certificato non è rinnovato. Il controllo è terminato alle 17:35:35 con il codice 7 (vedi sotto) e non è riavviato: ora mi riattiva l'uscita dell'attesa della coda del 17/12 |
| `prova_aspetta_riapertura_20261217.txt` | la prova del controllo su file finti, senza connessioni: 9 casi su 9 come attesi; non prova il caso dell'attesa della coda finita (codice 6) |
| `attesa_riapertura_uscita_20261217.txt` | l'uscita del controllo della riapertura: codice 7 alla riga delle 17:35 (errore che non è di rete) |
| `stato_accesso_20261217_1737.txt` | 17:37: la porta 22 del login e quella del data mover accettano la connessione (solo TCP); l'avviso CINECA del 09/12 e i primi risultati della ricerca «Leonardo» del sito CINECA HPC, non ordinati per data (gli avvisi più recenti sono nel file JSON qui sotto) |
| `prova_porte_20261217_1737.txt` | 17:37: la porta 22 dei quattro indirizzi del login, del data mover e di un servizio pubblico di confronto accetta la connessione (solo TCP) |
| `avvisi_cineca_ultimi_20261217_1737.json` | le ultime sei voci dell'elenco degli avvisi del sito CINECA HPC lette alle 17:37:02 (data di pubblicazione e di modifica in UTC, titolo, indirizzo): cinque avvisi e una pagina del personale, omessa qui perché porta il nome di una persona. La più recente è un avviso EFGW del 16/12 alle 19:23:45 UTC, che dal titolo non riguarda Leonardo (lettura mia); per Leonardo la più recente resta la sospensione del 16/12 (19:18:41 UTC, modificata alle 19:19:30 UTC) |
| `diagnosi_ssh_20261217_1737_estratto.txt` | estratto della diagnostica di un solo tentativo ssh delle 17:37, 9 righe su 73, senza principale, impronte, nome utente e percorsi: il nodo accetta il certificato e chiude la sessione; nessun comando eseguito |
| `attesa_coda_vuota_righe_20261217_pomeriggio.txt` | le righe dell'attesa della coda dalle 17:30: la sessione chiusa delle 17:35:09, l'avvio della versione del 17/12 alle 17:44:59, quello della versione corretta alle 17:57:23 e i loro primi giri |
| `prova_aspetta_coda_vuota_20261217.txt` | la prova della versione corretta del 17/12 con ssh e avvisi finti, senza connessioni: 66 casi su 66 (i 28 della prova del 14/12; 23 casi e 2 usi non validi nuovi del pomeriggio; 11 casi e 2 usi non validi aggiunti dopo la rilettura). Non prova curl che non risponde entro 60 secondi |
| `rilettura_firma_20261217.json` | la rilettura in sola lettura della voce di `docs/decisioni.md`, delle due voci del registro e delle guide, prima del commit: tre verificatori, 165 affermazioni, 0 rilievi bloccanti e 13 minori, tutti corretti |
| `rilettura_attesa_20261217.json` | la rilettura in sola lettura delle prove, dell'attesa del 17/12 e delle voci del pomeriggio, prima del commit: tre verificatori (riservatezza, voci, strumento), 136 affermazioni, 0 rilievi bloccanti e 17 minori, tutti trattati (nome utente e nomi di persone omessi). Restano tre limiti dichiarati: con il disco del Mac pieno l'attesa esce con 1; curl che non risponde non è provato; una voce nuova con date di pubblicazione e di modifica non successive a quelle già viste non fa uscire con 7 |
| `strumenti/` | gli script delle letture, delle porte, del controllo della riapertura e della sua prova, della copia delle prove e della rilettura (`letture_firma_20261217.sh` è la lettura non riuscita, da rifare alla riapertura); dal pomeriggio anche l'attesa della coda del 17/12 e la sua prova, l'estrattore della diagnostica ssh, la seconda copia delle prove (`salva_prove_attesa_20261217.sh`) e la scrittura della seconda rilettura (`scrivi_rilettura_attesa_20261217.py`). Il nome utente su Leonardo non è negli script: l'estrattore e la copia lo leggono da un file locale fuori dal repo. L'attesa usa `aspetta_esito_job.py`, già nel repo in `../attesa_20261212/strumenti/` |

## L'avviso del 16/12, in sintesi

Il testo non è copiato qui. Per una nuova vulnerabilità critica CINECA ha sospeso da subito l'accesso ai nodi di login di Leonardo
e Pitagora, mentre applica le contromisure. I job in esecuzione restano monitorati e quelli in coda possono partire come al
solito. I dati restano raggiungibili attraverso i data mover. Gli aggiornamenti arriveranno dalle notizie HPC di CINECA.

## Che cosa non c'è

- Nessun certificato: della validità c'è solo l'ora di scadenza scritta dall'attesa.
- Nessuna sessione aperta verso il data mover: solo una prova di connessione TCP.
- Nessun job di altri utenti o di altri progetti.
- Nessun nome di persona: la pagina del personale fra le voci degli avvisi è omessa, anche nella rilettura.
