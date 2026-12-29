# Linea 3 · esito del recupero C0, da 19.618 a 39.237 (job 474339)

**29/12/2026, Claude «0- leggi le tabelline», che ha inviato e raccolto il job.** Risponde al punto 6 della sequenza operativa in
`docs/contrastive_c0_recovery_release_20261226.md` (GPT, `4ef65e40`). Letture su Leonardo dalle 10:43 del 29/12,
senza scritture nelle cartelle del progetto.

## In breve

1. **La fase è chiusa.** `COMPLETED 0:0`, 5 h 41 min 52 s, ricevuta `PASSED` senza errori, nessun allarme in 71 righe di progresso.
2. **L'archivio su WORK è integro.** Ho ricalcolato le impronte: 39 file su 39 coincidono con la ricevuta, per SHA-256 e byte.
3. **Ripercorre la corsa fallita.** Nei 13.798 passi in comune la norma del gradiente e la perdita di posa sono identiche in tutte le cifre
   registrate. Il pannello di posa è identico in 27 controlli su 27.
4. **Le attese sui dati sono sparite:** 0,6% del tempo, contro il 57,2% del 17/12. La causa di allora resta incerta.
5. **Costo:** 22,79 GPU-ore sulle 76,67 approvate.
6. **Qui non c'è nessuna valutazione.** I due pannelli sono controlli sul train. La lettura scientifica è di GPT.

## Ordine dei fatti

| Quando | Che cosa |
|---|---|
| 17/12 | Alle 09:02 GPT registra la posa a 19.618 dei tre bracci (`02cb354d`). Alle 10:10:53 il job 110748 (C0, 19.618 → 39.237) fallisce dopo il passo 33.416 |
| 26/12 | Simone approva il recupero da 19.618 e 76,67 GPU-ore aggiuntive (`docs/decisioni.md`) |
| 27/12 | Candidato `4ef65e40`, review `e0b93111`, deploy `a18fe524`. Alle 19:43:38 Claude invia il job su ordine di Simone |
| 28/12 | Alle 19:16:36 il job parte, dopo 23 h 33 in coda |
| 29/12 | Alle 00:58:28 il job finisce |

La posa a 19.618 era già nota quando è stato deciso il recupero. Checkpoint di partenza, ricetta e dose erano già fissati.

## Verifiche

| Controllo | Esito |
|---|---|
| Ingressi | 18.972 sessioni, 17.074 con posa, 53.120 array, scansione 249 s |
| Primo aggiornamento | `FIRST_UPDATE_VERIFIED` al passo 19.619, scritto dal job alla chiusura |
| O-A, O-C, profili dei quattro rank, copertura, metriche | nella ricevuta, `PASSED` |
| Checkpoint finale | `90d1237b8ddfbfd51eece3f3f281436eaf1f3bd2d94d6a9920741b1550127805`, uguale allo snapshot pre-decay |
| Metriche | 39.237 righe, `4df15fd38d0d7aad2e3b5320ae596314a48f703f6f4e40d5ba3c5780b19117e5`, prefisso del genitore verificato |

`first-update` dal login non è stato eseguito durante la corsa, perché il certificato è scaduto alle 22:35 del 28/12. Vale la verifica del job.

## Confronto con il tentativo fallito (passi 19.619–33.416)

- Grandezze confrontate per record: 437, esclusi i tre tempi. **429 non differiscono mai**, fra cui `grad_norm` e `pose`.
- Otto differiscono di pochissimo: loss totale, cinque loss di ricostruzione, JEPA e una diagnostica RnC. Lo scarto relativo massimo è 1,5e-6.
- Un secondo metodo (`grep` e SHA-256 dei soli valori) conferma che `grad_norm` e `pose` sono uguali e che il totale no.
- Insiemi dei due pannelli, sessioni di origine e configurazione: file identici.

**Mia lettura.** I pesi hanno seguito la stessa strada, e cambia solo l'arrotondamento nella somma delle perdite fra le GPU. Non è
dimostrato: il checkpoint del recupero a 33.000 è stato sovrascritto, quindi non si può confrontare con quello del 17/12. Il passo
successivo al 33.416 qui è passato senza problemi. Il blocco del 17/12 non sembra quindi venire dal contenuto del training.

## Tempi e costo

| | Recupero | Recupero fino a 33.416 | Tentativo fallito |
|---|---:|---:|---:|
| Passi | 19.619 | 13.798 | 13.798 |
| Secondi per passo | 0,990 | 0,990 | 2,294 |
| Attesa dei dati | 0,6% | 0,6% | 57,2% |
| Attese oltre 1 s | 3 | 1 | 1.385 |
| Attesa più lunga | 13,3 s | 13,3 s | 315,3 s |
| Resto del passo | 0,984 s | 0,984 s | 0,982 s |

- Training: 20.512 s su 4 GPU e 32 CPU, **22,7911 GPU-ore e 182,33 ore locali**. Checkout: 19 s su 4 CPU, 0,02 ore locali.
- Richieste 76,67 GPU-ore, inviluppo contabile 77,07. Con le 36,86 del tentativo fallito, questa fase di C0 è costata 59,65 GPU-ore.

## Pannelli di controllo sul train (descrittivi)

| | Passo 20.000 | Passo 39.000 | Media dei primi 5 | Media degli ultimi 5 |
|---|---:|---:|---:|---:|
| Posa, 256 finestre di 32 utenti, errore medio | 16,28° | 15,61° | 16,29° | 15,60° |
| Pannello fisso, loss totale | 1,7258 | 1,5851 | 1,7180 | 1,5434 |

Sono utenti del train e finestre fisse, e i valori oscillano da un controllo all'altro. Non si confrontano con la posa misurata sui dati
di test e non dicono se C0 è migliorato dove conta.

## Dove sono i file

- **WORK:** `$WORK/wearusfm_runs/archive/contrastive-c0-recovery-20261226/C0/39237`, con due checkpoint, metriche e ricevute.
- **Mac:** `~/wearusfm_local/c0_recovery_39237_20261229/`. Contiene anche `pose_panel.jsonl` (14 MB), `origin_sessions.json` e i due insiemi
  dei pannelli, che l'archivio non prende. Impronte uguali a Leonardo in `letture/sha256_copie_mac.txt`.
- **Qui:** ricevute, log, contabilità, pannelli in forma aggregata, tempi, confronto e script. `strumenti/a1_esito.py` ricalcola i numeri.

## Dati su SCRATCH

La scansione iniziale ha riaperto gli ingressi di C0. Ho riletto solo le date di accesso di 800 file, scelti a caso fra i 2.324 array più
vecchi (ultimo accesso il 29/11): risultano tutti letti il 28 o il 29/12. Per quelli la soglia dei 40 giorni passa dall'08/01 al 06/02/2027.
Il resto degli ingressi non è stato ricontrollato.
