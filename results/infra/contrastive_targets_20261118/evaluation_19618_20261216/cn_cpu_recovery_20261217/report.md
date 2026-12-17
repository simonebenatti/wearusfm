> Recupero su CPU locale del 17/12. Il job CN 110247 resta in TIMEOUT. La verifica locale della cache di validazione non sostituisce la ricevuta GPU mancante. Queste stime restano separate dalla valutazione congiunta.

# Posa a 19.618 · rapporto descrittivo

Teacher congelato prima del proiettore. Ridge istantanea sulla media dei 64 latenti. La selezione di α usa solo i 40 utenti di training. Le misure seguenti riguardano le finestre dinamiche.

| Braccio | E_dyn ↓ | Correlazione centrata | Var. predetta / reale | MAE (rad) | MSE livello | MSE dinamica | α |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 | 0,842550 | 0,397159 | 0,171453 | 0,300356 | 0,552109 | 0,442629 | 100000,000000 |
| CN | 0,840307 | 0,403282 | 0,121821 | 0,301870 | 0,539406 | 0,441451 | 1000000,000000 |
| CR | 0,840707 | 0,399119 | 0,158010 | 0,300910 | 0,552467 | 0,441661 | 100000,000000 |
| T100-G | 0,838933 | 0,401443 | 0,168815 | 0,300068 | 0,551459 | 0,440729 | 100000,000000 |

Supporto condiviso di 15 utenti e 8327 finestre. E_dyn divide la somma degli errori quadratici centrati per la somma della variabilità dei bersagli. MSE di livello e dinamica sono sulle variabili standardizzate.

## Riduzione relativa di E_dyn (%)

Un valore positivo favorisce il primo braccio. Per ogni replica si usa il denominatore del secondo braccio.

| Coppia | Stima (%) | IC 95% | IC simultaneo nominale 99,444% |
|---|---:|---:|---:|
| CN − C0 | 0,266285 | [-0,132841 … 0,718328] | [-0,269222 … 0,917680] |
| CR − C0 | 0,218852 | [0,009876 … 0,454480] | [-0,069001 … 0,555980] |
| CN − CR | 0,047537 | [-0,309259 … 0,408628] | [-0,439860 … 0,553130] |
| C0 − T100-G | -0,431257 | [-0,679372 … -0,179253] | — |

Bootstrap appaiato per utente, 100.000 repliche, seme 20261116. I tre contrasti prespecificati conservano la famiglia di nove confronti. C0 contro T100-G storico è descrittivo. Con RMS e spettro rapido cambiati insieme all’infrastruttura, la differenza non identifica l’effetto di un singolo fattore.

Un seme di training per braccio e dati di sviluppo già osservati. Gli intervalli riguardano gli utenti a checkpoint fissi. La posa è già supervisionata nel training. Ogni decisione attende il rapporto congiunto con P1 ed EPN612.
