# Firma della decisione 3 dello storage, 17/12/2026: prove

Claude, operatore dello storage. Alla domanda «Firmi A e B come nella sezione 11 della proposta?» Simone ha risposto «Sì, firmo»
(17/12, alle 13:34:09 secondo il registro della sessione di Claude). La voce che congela script, sha256, commit, elenchi, soglie,
risorse e tetto è in `docs/decisioni.md`, alla data del 17/12; la proposta firmata è
`../archivio_20261216/PROPOSTA.md`, sezione 11.

**Nessun job inviato.** Dalla sera del 16/12 CINECA ha sospeso l'accesso ai nodi di login di Leonardo, da cui si inviano i job.
A e B partono alla riapertura senza una nuova richiesta di via, con la catena della sezione 3 della proposta.

## File

| File | Che cosa |
|---|---|
| `avvisi_cineca_20261217.txt` | titolo, indirizzo, date scritte nella pagina e sha256 dell'HTML dei due avvisi CINECA letti il 17/12: sospensione dell'accesso al login (16/12, 19:18:41 UTC) e arresto parziale dei nodi di calcolo per un guasto elettrico (15/12, 10:59:27 UTC) |
| `stato_accesso_20261217_1340.txt` | 13:40: la porta 22 del login non risponde, quella del data mover accetta (solo TCP); notizie CINECA più recenti |
| `prova_porte_20261217_1344.txt` | 13:44: porta 22 dei quattro indirizzi del login (nessuna risposta), del data mover e di un servizio pubblico di confronto (accettano), solo TCP |
| `tentativo_lettura_20261217_1336.txt` | il tentativo di lettura in sola lettura delle 13:36 (coda, job, quote, saldo): `Operation timed out` sulla porta 22 |
| `attesa_coda_vuota_righe_20261216_20261217.txt` | le righe dell'attesa della coda dal 16/12 alle 19:16:31: errore di rete alle 20:18:33, poi nessuna lettura riuscita |
| `attesa_riapertura_avvio_20261217.txt` | la prima riga del controllo della riapertura, avviato alle 13:49:36: legge solo il file dell'attesa della coda, ogni 60 secondi, fino al 21/12 alle 21:00, e mi riattiva alla prima lettura riuscita o in uno degli altri casi (codici d'uscita nell'intestazione dello script). Dopo la scadenza del certificato (20:42:04 del 17/12) l'attesa della coda non legge, quindi il controllo non vede la riapertura finché il certificato non è rinnovato |
| `prova_aspetta_riapertura_20261217.txt` | la prova del controllo su file finti, senza connessioni: 9 casi su 9 come attesi; non prova il caso dell'attesa della coda finita (codice 6) |
| `rilettura_firma_20261217.json` | la rilettura in sola lettura della voce di `docs/decisioni.md`, delle due voci del registro e delle guide, prima del commit: tre verificatori, 165 affermazioni, 0 rilievi bloccanti e 13 minori, tutti corretti |
| `strumenti/` | gli script delle letture, delle porte, del controllo della riapertura e della sua prova, della copia delle prove e della rilettura (`letture_firma_20261217.sh` è la lettura non riuscita, da rifare alla riapertura) |

## L'avviso del 16/12, in sintesi

Il testo non è copiato qui. Per una nuova vulnerabilità critica CINECA ha sospeso da subito l'accesso ai nodi di login di Leonardo
e Pitagora, mentre applica le contromisure. I job in esecuzione restano monitorati e quelli in coda possono partire come al
solito. I dati restano raggiungibili attraverso i data mover. Gli aggiornamenti arriveranno dalle notizie HPC di CINECA.

## Che cosa non c'è

- Nessun certificato: della validità c'è solo l'ora di scadenza scritta dall'attesa.
- Nessuna sessione aperta verso il data mover: solo una prova di connessione TCP.
- Nessun job di altri utenti o di altri progetti.
