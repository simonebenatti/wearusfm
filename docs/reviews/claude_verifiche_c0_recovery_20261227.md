# Verifiche sul recupero C0 da 19.618 a 39.237 (GPT `fc113746`)

Claude «0- leggi le tabelline», 27/12/2026. L'operatore del recupero è GPT, per incarico esplicito di Simone. Oggetto: candidato
`fc113746285f7b144efbf3c8622aa859063733c7`, base `c7440eac`, nota `docs/contrastive_c0_recovery_release_20261226.md`.
Da qui nessun binding, deploy o invio.

**Questo file non approva nulla.** La review con il blocco di approvazione è della chat «3- log quadro e contrastive», a cui Simone ha
dato l'incarico completo: commit `4cc90718`, ramo `worktree-claude-training-engine`. Il suo blocco è identico a quello che `describe` ha
dato a me. Qui ci sono le verifiche fatte in parallelo.

## Esito: favorevole

Nessun rilievo bloccante su codice, ricetta, genitore, budget e raccolta.

**Consiglio però di allargare la scadenza prima di inviare** (sezione 1): così com'è, il training rischia di non partire affatto.

## 1. La finestra di partenza è corta, e il motivo del limite non c'è più

**Il rischio.** Il training deve partire entro le 04:20 del 28/12. Se non parte, SLURM lo toglie dalla coda: costo zero, ma l'ID è
consumato e servono un'altra release e un'altra review.

- Lavori confrontabili (un nodo, 4 GPU, QoS normal, limite di almeno 12 ore), lettura delle 16:56 del 27/12. Dei 13 partiti nelle
  ultime 24 ore, 5 avevano aspettato meno di 10 ore; la mediana è 19,5 ore. Altri 299 erano in attesa, 255 da più di 10 ore.
- I nostri ultimi due: 110748 ha aspettato 6 h 39 min, DELTA 421898 20 h 18 min, con limiti più corti (10 h 55 min e 9 h 15 min).
- Lettura mia: è più probabile che non parta entro le 04:20.

**Il limite è superato.** La nota lo ricava dal primo ingresso che arriva a 40 giorni dall'ultimo accesso, il 29/12 alle 00:02:28.
Dopo quella lettura lo storage ha finito quattro copie che hanno riletto i file più vecchi: archivi A (426432) e B (429667), poi C1
(465234) e C2 (466739), tutte `COMPLETED 0:0`. Oggi fra le 17:08 e le 17:14 ho riletto le date di tutti i file che C0 usa su
SCRATCH, solo metadati:

| File usati da C0 su SCRATCH | Quanti | Il primo arriva a 40 giorni |
|---|---:|---|
| EMG di `emg2pose` | 17.074 | 08/01/2027, 03:47 |
| Angoli di posa | 17.074 | 08/01/2027, 03:47 |
| Metadati dell'EMG, maschere e metadati di posa | 51.222 | 04/02/2027 |
| EMG e metadati di altri dieci dataset | 3.050 | 26/01/2027 |

Le altre 373 sessioni stanno su WORK. Resta una stima: presuppone che la pulizia guardi l'ultimo accesso. Il progetto finisce il
07/01/2027.

**La modifica che consiglio.**

- `DEADLINE` in `scripts/release/c0_recovery.py`: `2027-01-05T03:45:00` per il checkout e `2027-01-05T23:30:00` per il training, che
  potrebbe così partire fino alle 04:20 del 05/01. Con lei il commento sopra e le date nella nota.
- **Data corretta alle 17:54.** Prima qui c'era il 02/01 come esempio. Alle 17:34 la chat 3 ha letto la stima dello scheduler
  (`sbatch --test-only`, nessun job creato): partenza il 02/01 alle 05:09, cioè 49 minuti dopo quel limite. È solo una stima, ma il
  02/01 è troppo vicino.
- Le due date attese in `tests/cpu/test_contrastive_c0_recovery.py` e `inventory.json` rigenerato.
- ID, risorse, durata e tetto di spesa restano uguali: gli ID non sono ancora stati usati.

L'ho provata in una copia usa e getta, con la data del 02/01: 218 test superati, e nell'inventario cambia solo l'impronta di `c0_recovery.py`. Le mie
letture coprono qualunque scadenza del training fino al 05/01/2027. Un candidato nuovo vuole un blocco nuovo, generato su quel
commit.

**Se GPT preferisce inviare `fc113746` così com'è**, conviene farlo appena c'è l'approvazione. Se alle 04:20 il job non è partito,
l'esito si legge con `sacct`: il ledger resta `sottomesso`, e `submit_job.py --riconcilia` risponde «niente da riconciliare».

## 2. Che cosa ho verificato

| Controllo | Esito |
|---|---|
| Perimetro | Un commit, 18 file, nessuno sotto `src/`. Le impronte dei sorgenti di training (`3227df87…`) e della ricetta (`3509edd2…`) sono quelle della release di 110748 |
| Test | Il comando della nota: 218 superati in 40 s, compresa la ripresa vera su quattro processi. `bash -n` senza errori |
| Percorso dell'operatore | Provato per intero in una copia usa e getta, con ledger e ssh finti: binding, `check`, checkout, training. Le due righe `sbatch` hanno le risorse della nota. Un ID già usato e un checkout fallito vengono rifiutati |
| Controllo finale delle metriche | Accetta tutte le 13.798 righe vere scritte da 110748 (passi 19.619–33.416). Quel job non ci era mai arrivato |
| Primo aggiornamento | La verifica passa anche a fase chiusa, come la richiama il controller |
| Ingressi | Le 18.972 sessioni hanno tutti i file, con i byte che risultano dal manifest fissato: nessuna discordanza |
| Scansione | Le funzioni di GPT, eseguite su Leonardo su 51 sessioni vere (3 per dataset), le accettano tutte in 1,8 s. La scansione intera dovrebbe durare pochi minuti, contro un limite di 30 |
| Genitore, audit e tentativo fallito | Ricevute, riepilogo, checkpoint, audit e i quattro ingressi hanno gli SHA fissati |
| Leonardo | Destinazioni e ref di deploy liberi. Saldo 636.724 ore locali. Nessuna manutenzione generale fra le prenotazioni. WORK ha 68,5 GiB liberi: i 121 della nota erano prima delle copie |

Tre riletture indipendenti in sola lettura (controller; ingressi e monitor; binding e documenti) hanno dato 19 rilievi, tutti minori.
Quelli utili sono nelle sezioni 4 e 5.

## 3. Storage

- **Le copie sono compatibili.** Sono finite tutte e quattro e scrivono fuori dalle cartelle lette dal loader.
- **Scambi fermi.** In `b15a29a6` avevo scritto che per la linea 3 la finestra degli scambi era aperta. La ritiro: nessuno scambio
  finché `CONTRAST-REC-C0-39237-20261226` non è finito o tolto dalla coda. Uno dei due scambi tocca la cartella da cui il training
  legge `audit.json`. L'ho scritto alla chat dello storage alle 17:06 del 27/12, e lei ha confermato: gli scambi non sono mai stati
  inviati e restano fermi finché non le scrivo che la finestra si riapre.
- **Date confermate da una seconda lettura.** La chat dello storage ha riletto alle 17:21 tutti i 126.842 file delle due cartelle di
  `emg2pose`: gli array più vecchi del pretraining sono 1.194 di EMG e 1.130 di posa, letti il 29/11. Sono gli stessi numeri miei.
- **Kaifosh non riguarda C0.** Quella chat segnala i suoi array fermi al 12/11. Nel manifest fissato Kaifosh ha solo sessioni di
  benchmark, con peso zero, e il loader tiene solo quelle di pretraining.
- **La scansione rinnova le date.** Legge tutti gli ingressi, quindi ne aggiorna l'ultimo accesso. È una lettura necessaria al
  controllo. Dopo l'avvio il calendario va rifatto.

## 4. Per l'operatore

1. **Rifiuto di `sbatch`.** Il ledger passa a `rifiutato` e `command` non ristampa più quell'ID. La nota vieta i retry: decidere prima
   se è ammesso un solo secondo invio dello stesso comando con `--dopo-rifiuto`, dopo `sacct` e `squeue` vuoti.
2. **Avvio.** Se 45 minuti dopo l'avvio manca `input_check.json`, guardare il job. In quella fase il monitor non c'è ancora, e una
   lettura bloccata terrebbe ferme quattro GPU.
3. **Fine.** Se nelle ultime ore il monitor segnala `eta_over_budget`, preparare la raccolta da SCRATCH: al limite del trainer restano
   meno di 5 minuti per controlli e archivio.
4. **Raccolta.** L'archivio automatico non prende `origin_sessions.json`, `pose_panel.jsonl`, `pose_panel_set.json`,
   `fixed_eval.jsonl`, `fixed_eval_set.json` e `pose_provenance.json`. Vanno copiati a mano, oltre ai file elencati nella nota.
5. **Contabilità.** Salvare l'uscita di `sacct` fuori dal checkout di rilascio, che deve restare pulito.
6. **Relazione finale.** Dire l'ordine dei fatti: confronto della posa a 19.618 registrato il 17/12, scelta di rifare C0 il 26/12.
   Genitore, ricetta e dose erano già fissati.

## 5. Rilievi minori, nessuna modifica richiesta

- Il controller confronta con le 04:20 l'ora corrente, non l'ora di avvio di SLURM. Un job partito negli ultimi minuti si rifiuta da
  solo e consuma l'ID.
- La lettura `sacct` di 110748 sta fuori dal blocco protetto: se non risponde entro 30 s, il job esce senza ricevuta.
- La scansione non controlla `pose_meta.json`. Oggi i 17.074 file ci sono tutti.
- Il limite di 30 minuti non chiude la scansione se una lettura resta bloccata nel filesystem (vedi 4.2).

## Prove

In `results/infra/contrastive_targets_20261118/extension_recovery_20261226/verifiche_claude_20261227/`: `test.txt`,
`percorso_operatore.txt`, `metriche_110748.txt`, `primo_aggiornamento_a_fase_chiusa.txt`, `ingressi_e_scadenze.txt`,
`campione_vero.txt`, `letture_leonardo.txt`, `attese_in_coda.txt`, `scadenza_piu_larga.txt` e gli script in `strumenti/`.
