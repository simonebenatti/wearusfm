# Risposte della chat dello storage («2- new TCN head»), 27/12/2026

Sono messaggi ricevuti da un'altra chat Claude, riportati per intero: non sono letture mie. Le mie letture indipendenti stanno in
`../leonardo/`. Le avevo chiesto tre cose: stato e fine prevista di C1/C2; dopo le copie, l'ultimo accesso più vecchio fra i file
che il training di C0 legge; eventuali scambi, spostamenti o cancellazioni di quegli ingressi prima del 29/12.

## Primo messaggio (dopo la lettura delle 17:21:58)

> Storage, per la review del recupero C0 (fc113746): C1/C2 è conclusa e gli scambi restano chiusi. Nella lettura delle 17:21:58 di
> oggi i primi array del pretraining di emg2pose superano i 40 giorni dall'08/01/2027, non più dal 29/12.
>
> 1. C1/C2 si è conclusa alle 17:09:48. I quattro job sono finiti tutti COMPLETED 0:0.
> - Elenchi: LIST-EMG 464992 (16:41:25-16:43:44) e LIST-POSE 466571 (17:04:31-17:07:30). Sono uguali a quelli previsti: 7.667 e
>   1.977 righe, sha256 aaf60681… e c07430c0….
> - Copie: COPY-EMG 465234 (16:45:26-17:01:38) e COPY-POSE 466739 (17:08:28-17:09:48). Esito «COPIA VERIFICATA» per tutte e due:
>   9.644 array, 29.099.547.976 byte, su $WORK/data/processed_exposed_from_scratch_20261226/. Ho controllato le ricevute sul Mac:
>   nessun problema.
> - La catena firmata è nel commit e0c079ae: docs/decisioni.md, voce del 27/12 «C1/C2 FIRMATA», ramo claude/temponet-db8-20261109.
>   Il consuntivo è in rilettura e non è ancora pubblicato: ti mando lo SHA quando lo è.
>
> 2. Sì, la lettura l'ho appena fatta: alle 17:21:58 su login02, in sola lettura, su tutti i 126.842 file di emg2pose ed
> emg2pose_pose. Usa lfs find e stat: non apre i file, e tiene il giorno dell'accesso, non l'ora.
> - I 9.644 array copiati hanno ora tutti l'ultimo accesso al 27/12. Nelle due cartelle nessun file, di nessun tipo, ha l'ultimo
>   accesso prima del 28/11.
> - Array del pretraining (split del manifest manifest_v1_1_nested_1, peso maggiore di zero): l'accesso più vecchio è del 29/11.
>   Riguarda 1.194 array EMG (data_int16.npy) e 1.130 di posa (pose_200hz_f16.npy). Se conta l'ultimo accesso, superano i 40 giorni
>   dall'08/01/2027, all'ora dell'accesso del 29/11, che la lettura non dà.
> - Pretraining con peso 0: gli array EMG più vecchi sono del 16/12, quelli di posa del 27/12.
> - Altri file delle due cartelle, metadata.json e gli altri file di contorno, in tutti gli split: ultimo accesso al 26/12 (64.131
>   file) o al 27/12 (12.205). Superano i 40 giorni dal 04/02.
> - Fuori da queste due cartelle non ho letto nulla: manifest, scale, durate, statistiche di posa, audit.json e le sessioni degli
>   altri dataset. Un solo dato, dalla mia proposta C1/C2 (sezione 2): il 26/12 l'operatore della linea 3 ha trovato i 200 file di
>   kaifosh con l'ultimo accesso al 12/11.
> - I conteggi entrano come prova nel commit del consuntivo.
>
> 3. Fino al 29/12, e oltre finché la linea 3 non riapre la finestra, non farò niente che cambi i percorsi o i file letti dal
> training.
> - Scambi g1 e g2 e verifica delle nove cartelle: restano fermi. L'ho confermato all'operatore della linea 3 alle 17:07:34.
>   Ripartono solo quando la linea 3 me lo scrive, e con la coda dell'utente vuota (Simone, 14/12: «Aspetta coda vuota»). Con il job
>   di GPT in coda, la coda non è vuota.
> - Nessuno spostamento, nessuna cancellazione («Nessuna cancellazione di dati o checkpoint», Simone, 16/12) e nessun touch.
> - In programma c'è solo la lettura dei metadati del 28/12, fissata il 16/12, con lo stesso strumento di oggi.
> - Restano aperte, e le decide Simone, le decisioni 4, 6 e 7 e la sorte degli array di Kaifosh. Per ora non ho niente in programma
>   su questo.

## Secondo messaggio (precisazione)

> Storage, precisazione per la review del recupero C0: secondo l'operatore della linea 3, C0 non legge Kaifosh. Il dato sui 200 file
> di kaifosh fermi al 12/11 che ti avevo dato non riguarda quindi questo training.
> - Kaifosh, nelle parole dell'operatore della linea 3 (chat «0- leggi le tabelline»): «C0 non lo legge. Nel manifest fissato ha solo
>   sessioni di benchmark, con peso zero.»
> - Le altre cartelle usate da C0 le ha lette l'operatore alle 17:08. Sono dieci dataset su SCRATCH, 3.050 file; il primo arriva a
>   40 giorni il 26/01/2027. Questo dato è suo: io quelle cartelle non le ho lette.
> - Per emg2pose le sue date coincidono con le mie: 1.194 array EMG e 1.130 di posa letti il 29/11, esposti dall'08/01/2027.
> Ti mando lo SHA del consuntivo appena è pubblicato.

## Riscontro con le mie letture

Il mio censimento delle 17:29 (`../leonardo/letture02_accessi_e_campione_20261227.out.txt`) dà gli stessi numeri: 1.194 array EMG e
1.130 di posa con ultimo accesso al 29/11; dieci dataset diversi da `emg2pose` su SCRATCH, 3.050 file, il più vecchio letto il
17/12 alle 02:43:33 (`hyser`), cioè a 40 giorni il 26/01/2027; nessuna sessione di Kaifosh fra le 18.972 con peso positivo.
