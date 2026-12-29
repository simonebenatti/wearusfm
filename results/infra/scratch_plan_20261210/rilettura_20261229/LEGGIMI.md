# Rilettura dei soli metadati del 29/12/2026, stato delle nove cartelle e correzione sul certificato: prove

Claude, chat «2- new TCN head», operatore dello storage. Tutte le letture sono in sola lettura. Su `$SCRATCH` e `$WORK` ho letto
solo i metadati: nessun file è stato aperto. Fuori da lì ho aperto soltanto i quattro registri `CLEAN_*` della cartella di casa
su Leonardo, per contarne le righe, e il messaggio del giorno del nodo di login. Nessun job, nessuno scambio, nessuna copia,
nessun `touch`.

Le uscite per file restano sul Mac, perché contengono i nomi di soggetti e sessioni. Qui ci sono solo conteggi, byte, date e
sha256.

## Parole usate

- **Lettura `_e`:** l'elenco di tutti i file delle due cartelle `emg2pose` ed `emg2pose_pose`, con i byte e il giorno
  dell'ultimo accesso di ciascuno.
- **Array:** i file grandi con i segnali. Per `emg2pose` conto come array i file EMG (`data_int16.npy`) e posa
  (`pose_200hz_f16.npy`); i `pose_valid.npy` li conto fra gli altri file. Per `kaifosh` sono i 100 file che fanno i 13,72
  GiB; gli altri 100 sono file piccoli di contorno.
- **Peso 0:** sessioni di pretraining a cui il manifest dà peso zero. Il training non le usa.
- **Bersaglio:** la cartella su `$SCRATCH` a cui punta un collegamento (link) messo su `$WORK`.
- **Ricevuta:** il file scritto dal job di copia, con numero di file, byte e impronte (sha256).
- **C0:** un training della linea 3. Il «recupero C0» è il job 474339.
- **Turno:** una volta in cui la sessione di Claude viene attivata e lavora.
- **«40 giorni dal»:** il giorno dell'ultimo accesso più 40 giorni.
- **Criterio fissato il 16/12:** nel piano di salvaguardia si chiama «Lettura fissata prima della rilettura del 22-23/12».
  Dice, prima di guardare i dati, che cosa concludere se dei file mancano.
- **Cartella:** qui anche ogni dataset di `data/processed` e di `data/raw`, e ognuna delle nove cartelle dei risultati che su
  `$WORK` sono collegamenti. Le uscite degli strumenti le chiamano «voci».

## Perché oggi

- Il piano di salvaguardia (`../archivio_20261216/salvaguardia_ingressi.md`, sezione 4) fissa le riletture: «il 22 o il 23/12»,
  «poi il 26/12, il 29/12, il 02/01 e il 05/01». Questa è quella del 29/12.
- La proposta C1/C2 firmata da Simone il 27/12 (`../c1c2_20261226/PROPOSTA_C1C2.md`, sezione 2) diceva «Rileggo il 28/12».
  **Il 28/12 non l'ho fatta.**
  - Quel giorno questa sessione non ha avuto nessun turno: il suo registro si ferma alle 18:41:25 del 27/12 e riprende alle
    10:44:11 del 29/12 (`orari_sessione_20261229.txt`).
  - Non è saltata per il certificato. Io quel giorno non ho letto l'agente ssh. La relazione dell'operatore della linea 3
    (commit `b2ffbd70`) dice però che «il certificato è scaduto alle 22:35 del 28/12»: quel giorno un certificato c'era.
  - La regola del piano sui giorni senza certificato qui quindi non vale. È una rilettura mancata, fatta con un giorno di
    ritardo.
- Dopo il recupero C0 il calendario delle scadenze degli array, scritto il 27/12, era da rifare. Il job 474339 è girato dalle
  19:16:36 del 28/12 alle 00:58:28 del 29/12 (relazione della linea 3, `b2ffbd70`).

## Correzione: un certificato ssh valido c'era

- **Che cosa avevo scritto.** Nel registro condiviso, commit `6e8d8a24` del 29/12 alle 12:55:00
  (`commit_voce_1255_20261229.txt`):
  - sezione 1: «Oggi non le ho rilette: il certificato ssh è scaduto il 28/12 e il rinnovo è di Simone.» e «Il calendario
    delle scadenze degli array è da rifare con soli metadati dopo il rinnovo del certificato.»;
  - sezione 2: «io non posso leggere Leonardo finché Simone non rinnova il certificato» e «servono coda vuota, accordo scritto
    qui e certificato valido: oggi nessuna delle tre cose c'è.»;
  - nel messaggio dello stesso commit: «Le nove cartelle non rilette oggi (certificato scaduto, rinnovo di Simone): la
    verifica sui percorsi veri resta a chi opera.» Il messaggio di un commit non si cambia: vale la stessa correzione.
- **Che cosa era falso.** Che mancasse un certificato valido, e che per leggere Leonardo servisse un rinnovo.
  - Alle 12:59:42 nell'agente ssh del Mac c'era un certificato valido dalle 10:42:15 alle 22:42:15 del 29/12
    (`orari_sessione_20261229.txt`, `certificato_validita_20261229.txt`). Deduzione mia: c'era già alle 12:55.
  - Potevo quindi leggere Leonardo, e il calendario non doveva aspettare.
  - Delle tre cose della sezione 2 ne mancavano due: la coda vuota e l'accordo scritto.
- **Che cosa era vero.** Il certificato letto il 27/12 era scaduto alle 04:28:12 del 28/12. Il rinnovo lo fa Simone. Il
  calendario era da rifare.
- **Due frasi superate dalla lettura delle 13:04:22.**
  - Sezione 1: «Per quanto dipende da me le nove cartelle sono quindi ancora collegamenti verso SCRATCH, con accanto le copie
    verificate su WORK, come nella lettura del 14/12.» Era una deduzione. La lettura la conferma.
  - Sezione 2, nel titolo e nel testo: la seconda metà della condizione «va verificata da chi opera, sui percorsi veri». L'ho
    letta io. Vale per quell'ora: prima del checkout e di ogni invio chi opera ricontrolla, come chiede il suo documento.
- **Come è successo.** Il 29/12 non avevo riletto l'agente prima di scriverlo. Mi sono fidato della validità letta il 27/12
  alle 16:31:19. Fra le 18:41:25 del 27/12 e la lettura delle 12:59:42, nel registro di questa sessione ci sono 199 comandi
  Bash, e nessuno esegue `ssh`, `ssh-add` o `ssh-keygen` (`orari_sessione_20261229.txt`).
- **Chi l'ha visto.** La sessione «TEMPONET TEST», con un messaggio arrivato alle 12:59:03
  (`messaggio_altra_sessione_20261229.txt`).
  - Il messaggio diceva anche che potevo fare la rilettura mancata del 28/12 entro la scadenza del certificato, e chiedeva
    di correggere la nota. Precisava: «Non è un via per altro: nessun job, nessuno scambio, nessuna copia nuova.» Ho fatto
    solo letture.
  - Il comando che legge l'agente è partito alle 12:59:36 e ha stampato le 12:59:42.
- **Che cosa non cambia.** L'impegno della voce delle 12:55, tutto:
  - scambi sospesi finché la coda dell'utente non è vuota, quindi per tutta la coda e l'esecuzione delle cinque continuazioni
    e di DELTA 513183;
  - nessuno scambio, né la verifica finale delle nove cartelle, senza una nuova voce di registro scritta prima dell'invio e
    l'accordo di chi opera la tranche.
  - La lettura di oggi guarda solo i metadati, dal nodo di login. Non è quella verifica finale, che viene dopo gli scambi
    firmati l'11/12.
- La voce pubblicata non si modifica: la corregge la voce di registro che accompagna queste prove.

## Esito in breve

1. **Nessun file risulta sparito, dove il confronto è possibile.**
   - `emg2pose` ed `emg2pose_pose`: 126.842 file, gli stessi del 27/12 alle 17:21:58, con gli stessi byte
     (110.483.913.966). Confronto file per file.
   - Gli altri undici dataset di `data/processed`: stesso numero di file del 16/12, cartella per cartella.
   - I grezzi di `data/raw`: dodici cartelle, tutte contate per intero (`hyser` con una lettura a parte). Undici hanno lo
     stesso numero di file di un conteggio precedente. Per `hyser` non ho trovato un numero di file precedente completo:
     torna solo la dimensione.
   - Ho riletto solo `data/processed`, `data/raw` e le nove cartelle (punto 4). Il resto di `$SCRATCH` no: vedi «Limiti».
2. **Ci sono ancora file con date di 47 giorni: la pulizia non li ha tolti.**
   - 100 file di `kaifosh` (13,72 GiB) hanno ancora l'ultimo accesso al 12/11.
   - Tutti i 93.551 file dei grezzi (1.119,60 GiB, somma dei valori per cartella) hanno ultimo accesso e data di modifica
     al 12/11.
   - Nella cartella di casa su Leonardo non c'è nessun registro `CLEAN_*` dopo quello del 17/06/2026. Non so quando la
     procedura li scrive: da solo questo non prova nulla.
   - **Restano esposti.** Dal 22/12 hanno più di 40 giorni e la pulizia può toglierli in qualunque momento.
     - Grezzi: è aperta la decisione 6 di Simone (`../LEGGIMI.md`, sezione 6, punto 6): «Rischi dal 22/12 (sezione 5): li
       accetti per grezzi, cache, `diag` e SEEDS?» Oggi ho numeri nuovi solo per i grezzi. Sono dati pubblici. Per quel
       piano (sezione 5) «si riscaricano in alcuni giorni; servono per rigenerare D», dove D è il corpus processato. Per
       dieci cartelle su dodici la copia su `$SCRATCH` è l'unica (`../elenco_scratch.md`, sezione E).
     - Array di `kaifosh`: non sono copiati. Secondo GPT non servono alle linee (piano del 16/12, sezione 3: «no (GPT)»).
       Anche questa decisione resta aperta e di Simone (`../c1c2_20261226/PROPOSTA_C1C2.md`, sezione 6).
3. **Calendario nuovo degli array di `emg2pose`**, se conta l'ultimo accesso (sezione sotto).
   - Tutti i 34.148 array di pretraining hanno ora l'ultimo accesso al 28/12 o al 29/12. Deduzione mia: li ha riletti il
     recupero C0, che è girato in quelle ore.
   - Il più vecchio ultimo accesso delle due cartelle è il 16/12: i 40 giorni passano dal **25/01/2027**. Il 27/12 era il
     29/11, cioè dall'08/01/2027.
   - Entro il 07/01/2027, fine del conto, non supera i 40 giorni nessun file delle due cartelle. I grezzi e `kaifosh` li hanno
     già superati (punto 2).
4. **Le nove cartelle** sono ancora link su `$WORK` verso i bersagli attesi su `$SCRATCH`, tutti presenti, con accanto le
   copie verificate. Numero di file e byte di bersagli e copie sono uguali fra loro e alle ricevute del 14/12.
5. **Scambi fermi.** In coda c'è un job, DELTA 513183, in attesa. La condizione di Simone del 14/12, «Aspetta coda vuota», non
   è soddisfatta.
6. **Che cosa dipende da Simone.**
   - Il rinnovo del certificato per le riletture del 31/12, del 02/01 e del 05/01. Un certificato dura 12 ore: ne serve uno
     in ciascuno dei tre giorni.
   - Le decisioni che la proposta C1/C2 (sezione 6) lasciava aperte e di Simone. Dopo la firma del 27/12 non ho trovato una
     voce che ne chiuda una, né su questo ramo né sulle punte di altri otto rami (`ricerca_decisioni_aperte_20261229.txt`):
     - la decisione 6 e quella sugli array di `kaifosh` (punto 2);
     - la richiesta a CINECA (decisione 4), con la domanda su quale data guardi la pulizia: è ciò che oggi non so. La bozza
       del 16/12 (`../archivio_20261216/richiesta_cineca_20261216.md`) la manda Simone, non io;
     - il data mover (decisione 7).

## Il criterio fissato il 16/12

Il piano di salvaguardia (sezione 4, «Lettura fissata prima della rilettura del 22-23/12») ha fissato, prima di guardare,
tre esiti. Oggi vale il terzo, per ciò che ho potuto confrontare.

- «Se mancano solo file con ultimo accesso fino al 12/11»: **no, dove il confronto è possibile**. Quei file ci sono ancora
  (`kaifosh`, grezzi) e il loro numero torna. Per i grezzi di `hyser` torna solo la dimensione: un file piccolo mancante, che
  ricadrebbe in questo esito, non si vedrebbe.
- «Se mancano file letti dopo il 12/11»: **no, dove il confronto è possibile**. Lì non risulta mancare nessun file.
- «Se non manca nulla: la pulizia non è passata, o usa un'altra regola. Nessuna conclusione; rileggo due giorni dopo.»: **sì**,
  con i limiti qui sotto.

Che cosa ho confrontato, e come:

- **`emg2pose` ed `emg2pose_pose`, file per file.** La catena parte dal 16/12 alle 18:12: 0 file spariti fino al 26/12
  (`../c1c2_20261226/PROPOSTA_C1C2.md`, sezione 2), 0 dal 26 al 27/12 (`../c1c2_20261227/date_accesso_c12_20261227.txt`,
  sezione 4), 0 dal 27 al 29/12.
- **Gli altri undici dataset di `data/processed`:** il numero di file per cartella, contro il 16/12. Non file per file.
- **I grezzi:** il numero di file per cartella, in undici cartelle su dodici. Per `hyser` solo la dimensione totale, a un
  decimale: un file piccolo mancante non si vedrebbe.

Che cosa si può dire, e che cosa no:

- **Fatto.** Il 29/12 ci sono file con l'ultimo accesso al 12/11: 100 di `kaifosh` (letti fra le 13:23 e le 13:26) e
  tutti i grezzi (letti fra le 13:26 e le 13:46). Per i grezzi anche la data di modifica è il 12/11; per `kaifosh` oggi ho
  letto solo l'ultimo accesso. Dal 22/12 hanno più di 40 giorni.
- **Fatto.** Il messaggio del giorno del nodo di login dice che la pulizia di `$SCRATCH` è attiva e toglie ogni giorno i file
  più vecchi di 40 giorni (`letture_stato_20261229_1304.txt`).
- **Fatto.** Fra il 22/12 e il 29/12 questi file non sono stati tolti.
- **Non so** se la pulizia non è passata o se usa un'altra regola. Nessuna conclusione, come fissato il 16/12.
- **Non si può dire** quale data conti. Il calendario qui sotto resta condizionato: vale se conta l'ultimo accesso. Se conta
  la data di modifica, per il piano del 16/12 (sezione 3) ciò che non è copiato è esposto già dal 22/12.
- **Prossima rilettura.** Due giorni dopo è il 31/12; il piano ha poi il 02/01 e il 05/01. Serve un certificato valido, che
  rinnova Simone. Un certificato dura 12 ore (quello di oggi scade alle 22:42:15): serve un rinnovo in ciascuno dei tre
  giorni. Nei giorni senza certificato la rilettura salta, e lo scrivo.

## Calendario degli array di `emg2pose`, se conta l'ultimo accesso

Dalla lettura delle 13:05:02 (`rilettura_metadati_20261229.txt`, sezione 4). La lettura tiene il giorno dell'ultimo accesso,
non l'ora. Il calendario cambia ogni volta che un job rilegge i file.

| Split | Ultimo accesso | Array | GiB | 40 giorni dal |
|---|---|---:|---:|---|
| pretraining | 28/12 | 28.219 | 54,34 | 06/02/2027 |
| pretraining | 29/12 | 5.929 | 15,02 | 07/02/2027 |
| pretraining con peso 0 | 16/12 | 1 | 0,00 | 25/01/2027 |
| pretraining con peso 0 | 27/12 | 123 | 0,11 | 05/02/2027 |
| test | 16/12 | 3.900 | 7,84 | 25/01/2027 |
| test | 26/12 | 6.362 | 3,53 | 04/02/2027 |
| test | 27/12 | 5.972 | 21,20 | 05/02/2027 |

- In tutto 50.506 array, 102,04 GiB: 25.253 EMG e 25.253 pose.
- **Pretraining.**
  - Fatto: tutti i 34.148 array hanno cambiato data dal 27/12, e ora sono al 28/12 o al 29/12. I 2.324 che erano al 29/11 ora
    sono al 28/12 (1.916) o al 29/12 (408).
  - Deduzione mia: li ha riletti il recupero C0. Le date nuove sono i due giorni in cui il job 474339 è girato, e la sua
    relazione dice: «La scansione iniziale ha riaperto gli ingressi di C0» (`b2ffbd70`).
  - L'operatore della linea 3 aveva riletto un campione di 800 file fra quei 2.324: questo è il conteggio completo.
- **Test e pretraining con peso 0:** date invariate dal 27/12.
- **Array che superano i 40 giorni entro una data:** nessuno entro il 07/01 e nessuno entro il 14/01; 3.901 (7,84 GiB) entro
  il 25/01; 10.263 (11,37 GiB) entro il 04/02; tutti entro il 07/02.
- **Gli altri file** delle due cartelle (76.336): il più vecchio ultimo accesso è il 26/12, quindi dal 04/02/2027
  (`rilettura_metadati_20261229.txt`, sezione 5).
  - `metadata.json` e `pose_valid.npy` di pretraining (17.074 e 17.074): tutti al 28/12 o al 29/12.
  - `pose_meta.json` di pretraining (17.074): 2.284 al 26/12, 3.713 al 27/12, 8.127 al 28/12, 2.950 al 29/12.
  - Di quei 3.713, 2.431 hanno preso la data del 27/12 dopo la lettura delle 17:21:58, prima che C0 partisse
    (`confronto_due_letture_20261227_20261229.txt`). Non so chi li abbia letti.
  - `pose_stats.json`: 29/12, quindi dal 07/02/2027.
  - Gli stessi tre tipi di file per il test e per il peso 0, e 576 file con altri nomi (473 di pretraining, 103 di test):
    tutti al 26/12.
- **Gli array copiati da C1/C2** (7.667 e 1.977) sono ancora tutti su `$SCRATCH`. Le copie su `$WORK` ci sono: 7.669 e 1.979
  file nelle due cartelle di destinazione, cioè gli array più l'elenco congelato e la ricevuta. Oggi ne ho contato solo il
  numero; byte e impronte li ha verificati il job di copia il 27/12.
- **Un altro conto degli array.** Il riscontro del job 474339 ne conta 53.120, perché comprende tutti i dataset e i
  `pose_valid.npy`. Deduzione mia: 18.972 EMG, 17.074 pose e 17.074 `pose_valid.npy`. I 34.148 di qui sono EMG e pose di
  `emg2pose`.

Confronto con il calendario del 27/12 (`../c1c2_20261227/date_accesso_c12_20261227.txt`, sezione 5): allora il pretraining
aveva 2.324 array al 29/11 (dall'08/01), 338 al 05/12 (dal 14/01), 6.813 al 16/12, 14.482 al 17/12, 6 al 26/12 e 10.185 al
27/12. Oggi fra gli array di pretraining quelle sei date non ci sono più. Tre restano fra quelli di test e con peso 0: 16/12,
26/12 e 27/12.

## Gli altri dataset e i grezzi

- **`data/processed`, 13 cartelle, tutte lette per intero** (`letture_processed_atime_20261229.txt`, 13:23:10-13:26:13).
  - Undici erano complete anche il 16/12: in tutte il numero di file è uguale (`confronto_altri_dataset_20261229.txt`).
    I GiB sono somme di valori arrotondati per data: fra le due letture differiscono di 0,01 in tre cartelle.
  - Le altre due sono `emg2pose` ed `emg2pose_pose`: il 16/12 questa lettura le aveva contate solo in parte. Per loro vale il
    confronto file per file della lettura `_e`.
  - `kaifosh`: 200 file come il 16/12. Allora erano tutti al 12/11. Oggi 100 sono ancora al 12/11 (13,72 GiB) e 100 al 26/12
    (0,00 GiB). Deduzione mia: questi 100 sono i file piccoli di contorno, riletti dal job A (426432), che il 26/12 li ha
    archiviati. Gli array sono fermi al 12/11.
  - Negli altri dieci dataset l'ultimo accesso più vecchio è il 26/12: i 40 giorni passano dal 04/02/2027.
    - Oggi 3.662 loro file sono al 26/12. Il 16/12 ce n'erano 3.542 al 12/11 e 120, piccoli, al 02/12 (in `ninapro_db2`,
      `ninapro_db3` e `ninapro_db6`): la somma torna in ognuno dei dieci dataset
      (`date_altri_dataset_1612_2912_20261229.txt`). Sono conteggi per data, non un confronto file per file.
    - Deduzione mia: li hanno riletti la sera del 26/12 i job A (426432, file di contorno) e B (429667, array fermi al
      12/11).
    - I 3.050 file che il 16/12 erano al 15/12 oggi sono al 28/12 o al 29/12.
  - Le due cartelle di `emg2pose` danno gli stessi file e gli stessi GiB per data della lettura `_e`, con un altro comando
    (`find`), partito 18 minuti dopo: dieci coppie di cartella e data, tutte uguali (`confronto_e_find_20261229.txt`).
- **`data/raw`, 12 cartelle.**
  - Lo strumento del piano (`letture_raw_atime_20261229.txt`, 13:26:14-13:30:02) ne ha lette undici per intero. `hyser` no:
    23.869 file (107,99 GiB) contati nei suoi 120 secondi, più una riga troncata dall'arresto.
  - Ho riletto `hyser` da solo con lo stesso comando e 600 secondi di tempo (`letture_raw_hyser_20261229.txt`,
    13:45:07-13:45:56): 57.501 file, 153.288.112.758 byte (142,76 GiB), contati in 49 secondi.
  - Con questa lettura le dodici cartelle sono complete: 93.551 file, 1.119,60 GiB (somma dei valori per cartella,
    arrotondati a due decimali). Tutti con ultimo accesso e modifica al 12/11.
  - Nove erano complete anche il 16/12: in tutte il numero di file è uguale (`confronto_altri_dataset_20261229.txt`).
  - `camargo2021_emg_only` (3.147 file) e `grabmyo` (30.716) il 16/12 erano parziali. I loro numeri di oggi sono quelli
    verificati il 04/10/2026, prima di togliere gli originali da `$WORK` (`docs/decisioni.md`, «CHECKSUM IDENTICI»).
  - Per `hyser` non ho trovato un numero di file precedente completo: il 16/12 il conteggio era parziale (2.287 file). La
    dimensione di oggi è quella dell'elenco del 10/12 (142,8 GiB, letture del 04/12), a un decimale.
  - Le dimensioni di tutte e dodici le cartelle sono quelle dell'elenco del 10/12, a un decimale
    (`confronto_grezzi_precedenti_20261229.txt`, «PROBLEMI: 0»).

## Le nove cartelle, la coda e lo spazio

Lettura delle 13:04:22 su login07 (`letture_stato_20261229_1304.txt`, `controllo_nove_voci_20261229.txt`).

- **Coda dell'utente:** un job, `DELTA-train-resume-20261217` 513183, `PENDING` per priorità, inviato il 28/12 alle 10:39:58,
  limite 13:45:00, senza stima di avvio.
- **Quota di `$WORK`:** 66.968.888 kB liberi (63,87 GiB), calcolati come nello script di conservazione.
  - Il 27/12 alle 17:10:40 erano 71.797.712 kB: 4.828.824 kB in meno, cioè 4,61 GiB. Non ho ricostruito chi li ha scritti.
    Il documento di GPT sulla tranche (`79077c9f`) conta 1,413 GiB per l'archivio del recupero C0 su `$WORK`.
  - Lo stesso documento chiede 63,587 GiB liberi nel suo scenario. Con il valore di oggi il margine è circa 0,28 GiB. Il
    documento scriveva circa 0,31, partendo dalla quota delle 10:44 arrotondata a 63,9, e chiedeva di rileggere il valore
    preciso. Vale per quell'ora: il conto delle riserve è di chi opera.
- **Le nove cartelle:** per tutte e nove
  - su `$WORK` c'è un link verso il bersaglio atteso su `$SCRATCH`, e il bersaglio c'è;
  - accanto c'è solo la copia `<cartella>.__copia_work_20261210`;
  - numero di file e byte del bersaglio, della copia e della ricevuta del 14/12 (job 67016708) sono uguali.
- In tutto 911 file e 37.332.226.285 byte (34,77 GiB).
- **Ultimo accesso dei file dei bersagli:** il 14/12 per 908, il 29/12 per 3 (in `contrastive_targets_20261118`). Se conta
  l'ultimo accesso, i 40 giorni passano dal 23/01/2027. Non so quali siano quei 3 file né chi li abbia letti: lo strumento
  conta i file, non ne stampa i nomi.
- **Limite.** Ho confrontato numeri e byte, non il contenuto: rileggere gli sha256 aprirebbe i file e ne cambierebbe la data.
  La verifica delle impronte prima di ogni invio resta a chi opera la tranche della linea 3.

## Controlli

- **Tre conteggi delle due cartelle di `emg2pose`,** con strumenti diversi, danno gli stessi numeri:
  - `rilettura_20261229.py`, nuovo, con il manifest (`rilettura_metadati_20261229.txt`);
  - `conta_array_c12.sh` del 27/12, con `awk` e senza manifest (`conteggio_array_20261229.txt`);
  - `find` sul nodo di login, dentro `letture_processed_atime_20261216.sh` (`letture_processed_atime_20261229.txt`,
    `confronto_e_find_20261229.txt`): questo conta i file per cartella e data, senza distinguere gli array.
- **Due confronti con la lettura del 27/12,** con strumenti già nel repo: `confronta_due_letture.py` del 16/12 (0 spariti, 0
  comparsi, 0 con byte cambiati, 81.805 con data cambiata) e `cambi_data_accesso.py` del 26/12 (34.148 array con data cambiata).
- **Lo strumento nuovo rifà i numeri pubblicati il 27/12.** Sulle letture del 26 e del 27/12 dà gli stessi conteggi di
  `date_accesso_c12.py` in quattro parti (`prova_strumento_confronto.txt`). Ho controllato che il confronto si accorga degli
  errori: su quattro copie alterate li ha segnalati tutti e quattro (`prova_strumento_alterazioni.txt`).
- **Anche gli altri confronti nuovi si accorgono degli errori,** provati su copie alterate:
  - i grezzi contro le fonti precedenti: quattro copie alterate, quattro esiti con problemi
    (`prove_confronto_grezzi_20261229.txt`);
  - il controllo delle nove cartelle (cinque copie alterate) e il confronto fra la lettura `_e` e `find` (una): sei esiti con
    codice 1 (`prove_controlli_20261229.txt`);
  - il confronto con le letture del 16/12: quattro copie alterate, tutte segnalate
    (`prove_confronto_altri_dataset_20261229.txt`). Questo strumento non dà un codice d'errore: scrive la differenza nella
    riga della cartella e nel riepilogo;
  - il conteggio per data degli altri dataset, aggiunto dopo il terzo giro di rilettura: tre copie alterate, tre esiti con
    codice 1 (`prove_date_altri_dataset_20261229.txt`).
- **Le nove cartelle contro le ricevute:** numeri e byte uguali per tutte, «PROBLEMI: 0». Mostra anche che quelle nove
  letture sono complete.
- **Per i conti il piano nomina due strumenti del 16/12** (`esposizione_per_data.py`, `split_array_fermi.py`): oggi non li ho
  usati. Ho usato `rilettura_20261229.py`, che rifà i conteggi pubblicati il 27/12.
- **La lettura `_e` è completa:** 384 secondi per `emg2pose` e 688 per `emg2pose_pose`, sotto i 900 dello strumento. Il
  27/12 erano 29 e 41, da un altro nodo di login (login02; oggi login07). Non so perché oggi sia stata più lenta.

## Rilettura dei testi

Prima del commit questo resoconto e le due voci di registro sono stati riletti da verificatori senza comandi, che possono solo
leggere i file. Il riassunto, con ogni rilievo e come è stato trattato, è in `rilettura_testi_20261229.json`.

- **Tre giri.**
  - Primo: otto lettori, 1.071 affermazioni controllate, 54 rilievi, di cui 3 bloccanti.
  - Secondo, sui testi riscritti: otto lettori, 1.246 affermazioni, 25 rilievi, nessuno bloccante.
  - Terzo, sulle parti corrette dopo il secondo e sul messaggio del commit: cinque lettori, 796 affermazioni, 8 rilievi,
    nessuno bloccante.
- **In tutto 87 rilievi, tutti trattati.** I numeri delle affermazioni sono quelli dichiarati dai lettori, che li contano a
  mano; un lettore del terzo giro avverte che il suo (190) è una stima.
- **I tre bloccanti del primo giro:**
  - «non manca nessun file» era scritto senza la riserva di dove il confronto è possibile;
  - il testo sceglieva fra «la pulizia non è passata» e «usa un'altra regola», cosa che il criterio non permette;
  - la rilettura mancata del 28/12 sembrava rientrare nella regola sui giorni senza certificato.
- **Dopo il terzo giro** ho corretto gli otto rilievi. Queste ultime correzioni non le ha rilette un verificatore: le ho
  riscontrate io sulle fonti, con due uscite nuove (`date_altri_dataset_1612_2912_20261229.txt`,
  `ricerca_decisioni_aperte_20261229.txt`).

## File

| File | Che cosa |
|---|---|
| `certificato_validita_20261229.txt` | Intervallo di validità del certificato ssh nell'agente sul Mac, letto alle 13:18:17. Nient'altro del certificato |
| `orari_sessione_20261229.txt` | Dal registro della sessione di Claude, solo orari e conteggi: giorni con attività, ultima validità letta il 27/12, prima lettura dell'agente ssh dopo il 27/12, comandi nel mezzo, arrivo del messaggio dell'altra sessione |
| `commit_voce_1255_20261229.txt` | Ora del commit `6e8d8a24`, quello delle due voci che questa rilettura corregge, e la frase del suo messaggio sul certificato |
| `messaggio_altra_sessione_20261229.txt` | Il messaggio della sessione «TEMPONET TEST» arrivato alle 12:59:03, testo intero |
| `letture_stato_20261229_1304.txt` | Coda dell'utente, quota di `$WORK`, le nove cartelle con i loro bersagli e le copie, destinazione di C1/C2, registri `CLEAN_*`, righe del messaggio del giorno sulla pulizia. 13:04:22-13:04:46, login07 |
| `controllo_nove_voci_20261229.txt` | Le nove cartelle contro le ricevute della copia verificata del 14/12: «PROBLEMI: 0» |
| `testate_lettura_e_20261229.txt` | Righe di testata, numero di righe e sha256 della lettura `_e` delle 13:05:02-13:22:54. L'uscita per file resta sul Mac |
| `rilettura_metadati_20261229.txt` | I conteggi della lettura `_e`: file spariti e nuovi, date per cartella, tipo e split, passaggi di data, calendario degli array, altri file per nome, elenchi di C1/C2 |
| `conteggio_array_20261229.txt` | Conteggio indipendente per tipo e data, senza manifest |
| `confronto_due_letture_20261227_20261229.txt` | Confronto fra le letture del 27/12 e del 29/12, per nome di file e data nuova |
| `cambi_data_accesso_20261227_20261229.txt` | Array con data cambiata fra le due letture, per data nuova e vecchia |
| `letture_processed_atime_20261229.txt` | Le 13 cartelle di `data/processed`: file e GiB per data di ultimo accesso |
| `letture_raw_atime_20261229.txt` | Le 12 cartelle di `data/raw`: file e GiB per data di ultimo accesso e di modifica. `hyser` parziale |
| `letture_raw_hyser_20261229.txt` | La cartella `hyser` di `data/raw` letta per intero: file e byte per data e per estensione |
| `confronto_altri_dataset_20261229.txt` | Le letture di `data/processed` e `data/raw` contro quelle del 16/12, cartella per cartella |
| `date_altri_dataset_1612_2912_20261229.txt` | Gli altri dataset di `data/processed`: file per data di ultimo accesso il 16/12 e oggi, e quanti sono passati al 26/12 |
| `prove_date_altri_dataset_20261229.txt` | Lo stesso conteggio su copie alterate |
| `ricerca_decisioni_aperte_20261229.txt` | Le righe del registro e di `docs/decisioni.md` che nominano le decisioni rimaste aperte: su questo ramo nelle voci dal 27/12 in poi; sulle punte di altri otto rami, quelle che questo ramo non ha |
| `confronto_grezzi_precedenti_20261229.txt` | I grezzi di oggi contro i numeri di file del 04/10 e le dimensioni dell'elenco del 10/12 |
| `prove_confronto_grezzi_20261229.txt` | Lo stesso confronto su quattro copie alterate |
| `prove_controlli_20261229.txt` | Il controllo delle nove cartelle su cinque copie alterate e il confronto fra la lettura `_e` e `find` su una, più le due prove senza alterazioni |
| `prove_confronto_altri_dataset_20261229.txt` | Il confronto con le letture del 16/12 su quattro copie alterate, più le due prove senza alterazioni |
| `confronto_e_find_20261229.txt` | Le due cartelle di `emg2pose` nella lettura `_e` e nella lettura con `find`: file e GiB per data |
| `prova_strumento_2612_2712.txt`, `prova_strumento_confronto.txt`, `prova_strumento_alterazioni.txt` | La prova dello strumento nuovo sulle letture precedenti |
| `rilettura_testi_20261229.json` | La rilettura dei testi: verificatori, affermazioni controllate, rilievi e trattamento |
| `sha256_strumenti_20261229.txt` | sha256 degli strumenti già nel repo usati oggi, del manifest, degli elenchi di C1/C2, delle tre letture `_e` e degli strumenti nuovi con le loro copie |
| `strumenti/letture_stato_20261229.sh` | La lettura dello stato, in sola lettura. Ricava la radice dello scratch dal nome utente sul nodo di login |
| `strumenti/letture_raw_hyser_20261229.sh` | La lettura completa di `hyser`, in sola lettura e solo metadati |
| `strumenti/rilettura_20261229.py` | I conteggi della lettura `_e` |
| `strumenti/confronta_altri_dataset_20261229.py` | Il confronto con le letture del 16/12 |
| `strumenti/date_altri_dataset_20261229.py` | Il conteggio per data degli altri dataset |
| `strumenti/ricerca_decisioni_aperte_20261229.py` | La ricerca delle decisioni aperte nel registro e in `docs/decisioni.md` |
| `strumenti/confronta_grezzi_precedenti_20261229.py` | Il confronto dei grezzi con il 04/10 e con l'elenco del 10/12 |
| `strumenti/controllo_nove_voci_20261229.py` | Il controllo delle nove cartelle |
| `strumenti/prova_strumento_20261229.py` | Il confronto con i conteggi pubblicati il 27/12 |
| `strumenti/confronta_e_find_20261229.py` | Il confronto fra la lettura `_e` e la lettura con `find` |
| `strumenti/orari_sessione_20261229.py` | Gli orari e i conteggi dal registro della sessione |
| `strumenti/scrivi_rilettura_testi_20261229.py` | Lo script che scrive il riassunto della rilettura dei testi |
| `strumenti/inserisci_voci_registro_20261229.py` | Lo script che inserisce le due voci nel registro senza toccare altro |
| `strumenti/salva_prove_rilettura_20261229.sh` | Lo script che copia e ripulisce queste prove |

Strumenti già nel repo, usati senza modifiche: `../decisione3_20261216/strumenti/letture_decisione3_20261216_e.sh`,
`../decisione3_20261216/strumenti/letture_processed_atime_20261216.sh`, `../archivio_20261216/strumenti/letture_raw_atime_20261216.sh`,
`../archivio_20261216/strumenti/confronta_due_letture.py`, `../c1c2_20261226/strumenti/cambi_data_accesso.py`,
`../c1c2_20261227/strumenti/conta_array_c12.sh`, `../attesa_20261212/strumenti/sshl.sh`.

## Limiti

- **Perimetro.** Come le riletture del piano di salvaguardia, questa guarda gli ingressi: `data/processed` e `data/raw`. In
  più ho letto le nove cartelle e contato i file delle due destinazioni di C1/C2. Il resto di `$SCRATCH` oggi non l'ho
  riletto: per esempio i checkpoint in `runs/`, le cache e le feature, `wearusfm_runs/diag`, SEEDS (le righe del piano,
  `../LEGGIMI.md`, sezione 5). Non so se lì manchi qualcosa né quali date abbiano i file.
- Le letture tengono il giorno, non l'ora.
- Le date sono quelle che il file system mostra al nodo di login. Non so quali date legga la procedura di pulizia.
- Il calendario cambia ogni volta che un job rilegge i file.
- Solo per `emg2pose` ed `emg2pose_pose` il confronto è file per file. Per gli altri dataset e per i grezzi confronto il
  numero di file per cartella, non i byte.
- Per i grezzi di `hyser` non ho trovato un numero di file precedente completo: confronto solo la dimensione totale, a un
  decimale.
- Gli strumenti scartano gli errori di `find`: un file o una cartella non leggibile non lascerebbe traccia. Nella lettura
  dello stato il tempo massimo (60 secondi per cartella, 120 per le due destinazioni di C1/C2) non è segnalato.
- Delle copie di C1/C2 su `$WORK` oggi ho contato solo il numero di file.
- L'assenza di registri `CLEAN_*` nuovi non prova che la pulizia non sia passata.
- Non ho letto gli avvisi di CINECA di oggi.

## Pulizie

- La radice dello scratch personale è scritta `$SCRATCH`, la cartella di casa sul Mac `~`.
- Tolti gli avvisi di ssh sullo scambio di chiavi.
- Nessun certificato, nessun job di altri utenti, nessun nome di persona salvo Simone.
- La coda è quella dell'utente (`squeue -u`): mostra solo il job DELTA 513183. Nessun job di altri utenti.
- Gli strumenti sono copiati com'erano: contengono i percorsi del Mac, come quelli delle cartelle precedenti.
- Lo script di salvataggio e `scrivi_rilettura_testi_20261229.py` contengono, spezzato in due, il prefisso degli account di
  altri progetti. Al primo serve per togliere quelle righe, al secondo per sostituirlo nei testi dei verificatori e per il
  controllo finale. È la stessa forma degli script delle cartelle precedenti.
- Il messaggio dell'altra sessione è copiato per intero: nomina solo Simone e l'intervallo di validità del certificato.
