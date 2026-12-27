# C1/C2 firmata (27/12/2026): prove

Claude, chat «2- new TCN head», operatore dello storage. Simone ha firmato C1/C2 il 27/12 alle 16:30:26: alla domanda «Firmi
C1/C2 come nella sezione 7 della proposta?» ha risposto «Sì, firmo». La proposta è `../c1c2_20261226/PROPOSTA_C1C2.md` (commit
`33d1e8de`). La catena congelata prima del primo invio è nella voce del 27/12 in `docs/decisioni.md`.

Le uscite per file restano sul Mac e su Leonardo, perché contengono i nomi di soggetti e sessioni. Sono:

- gli elenchi congelati e previsti;
- i percorsi mancanti;
- le ricevute delle copie;
- le righe per soggetto dei log di elenco.

Qui ci sono solo conteggi, byte e sha256.

## File

| File | Che cosa |
|---|---|
| `letture_stato_20261227_1633.txt` | Passo 1 per `emg2pose`, in sola lettura, su login02: coda dell'utente, quota di `$WORK` calcolata come la calcola lo script, `$WORK/data`, destinazione, archivio della linea 3 su `$WORK` |
| `prova_a_secco_comandi_20261227.txt` | I quattro comandi stampati da `stampa_comandi_c12.sh` ed eseguiti con un ssh finto e un registro temporaneo: argomenti come li dividerebbe la shell remota, sha256 dello stdin, righe del registro di prova, righe di C1/C2 nel ledger comune (0) |
| `prove_controllo_elenco_c12_20261227.txt` | Il controllo del passo 3 su otto copie alterate dell'elenco previsto di `emg2pose`: per ogni prova l'alterazione, le righe del controllo e il codice d'uscita |
| `sha256_strumenti_c12_20261227.txt` | sha256 della copia dello script firmato, dei due elenchi previsti e degli strumenti, con le copie nel repo |
| `strumenti/letture_stato_c1c2_20261227.sh` | le letture dello stato |
| `strumenti/stampa_comandi_c12.sh` | lo stampatore dei comandi: ricontrolla lo sha256 dello script e legge il nome utente di Leonardo da un file locale |
| `strumenti/ssh_finto_c12.sh` | l'ssh finto della prova a secco: non si collega a niente |
| `strumenti/controllo_elenco_c12.py` | il controllo del passo 3 sul Mac |
| `strumenti/prove_controllo_elenco_c12.sh` | lo script che rifà le prove del controllo su copie alterate, in una cartella temporanea |
| `strumenti/salva_prove_c12_20261227.sh` | lo script che copia e ripulisce queste prove |

## Il controllo del passo 3

`controllo_elenco_c12.py` confronta l'elenco congelato del job, copiato sul Mac, con l'elenco previsto dalla lettura delle 21:54
del 26/12. Le regole sono quelle della proposta (sezione 4, passo 3):

- una riga fuori dall'elenco previsto, cioè un percorso assente o byte diversi, ferma tutto: codice 1;
- righe malformate, percorsi ripetuti, un ordine diverso da quello dello script (`LC_ALL=C` sul percorso) o uno sha256 stampato
  dal job diverso da quello della copia sul Mac fermano tutto: codice 1;
- righe previste che mancano: codice 4. I loro percorsi si scrivono solo sul Mac e se ne rileggono i metadati prima della copia;
- elenchi uguali: codice 0, con lo sha256 previsto.

Le otto prove su copie alterate:

| Prova | Alterazione | Esito | Codice |
|---|---|---|---:|
| P0 | nessuna, con lo sha256 previsto come sha256 stampato | uguale | 0 |
| P1 | una riga prevista tolta | sottoinsieme | 4 |
| P2 | una riga in più | fermo | 1 |
| P3 | byte cambiati in una riga | fermo | 1 |
| P4 | una riga ripetuta | fermo | 1 |
| P5 | due righe scambiate | fermo | 1 |
| P6 | nessuna, ma sha256 stampato diverso | fermo | 1 |
| P7 | una riga malformata | fermo | 1 |

## Pulizie

- La radice dello scratch personale è scritta `$SCRATCH`, la cartella di casa sul Mac `~`, la cartella temporanea della sessione
  «(cartella temporanea)», il nome utente di Leonardo «(utente)».
- Tolti gli avvisi di ssh sullo scambio di chiavi e le righe che cominciano con il prefisso di un altro account.
- Nessun certificato e nessun job di altri utenti. Nessun nome di persona.
- La coda dell'utente mostra il job DELTA della linea di GPT, dello stesso account del progetto.
- Gli strumenti sono copiati com'erano, quindi contengono i percorsi del Mac, con il nome utente del Mac, come già
  `docs/decisioni.md`.
