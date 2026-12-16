# Replay streaming della posa, 30M T100-G a 49.046 passi

Simone ha approvato il 16/12 il replay a 50 e 100 ms. La linea 2 usa il teacher e la PoseHead congelati del pannello emg2pose di sviluppo. Si misura la ricostruzione disponibile a scadenza, con emissione ogni 25 ms. La scelta sulla residual è successiva alla lettura.

## Pannello del primo replay

Si campionano fino a quattro estratti di 4 s per ciascuno dei 15 utenti della precedente valutazione appaiata. Si scelgono al massimo due finestre dinamiche e due sotto la soglia storica di varianza, entro ciascuno strato ordinando l'hash di utente, registrazione e inizio. Si richiedono almeno il 75% delle 148 patch centrali valide e 4 s di storia nello stesso tratto continuo prima della finestra. Si preferiscono registrazioni distinte nello strato. Si pubblicano numerosità effettive e utenti rappresentati. Il campione stratificato serve per diagnosticare l'inseguimento. I riferimenti sono gli angoli veri e la stima offline sulle identiche righe.

## Orologio e causalità

Il tempo bersaglio è il centro nominale della patch di 25 ms (media dei blocchi cinematici validi). A 2 kHz entrano 50 campioni EMG per passo. Il filtro conserva lo stato: Butterworth 20–450 Hz e notch a 50/60 Hz come nel loader, applicati in avanti. Inizializzazione e scala robusta usano i 4 s già osservati prima della finestra. I canali a MAD nulla in calibrazione sono esclusi. La configurazione geometrica deriva dal montaggio. Il replay scorre registrazioni archiviate e misura il tempo dall'arrivo software dei campioni al ritorno degli angoli sulla CPU. Latenze di sensore, trasporto e display richiedono una prova sul dispositivo.

Un'unica inferenza a batch 1 sull'ultima storia di 4 s produce la previsione dell'ultima patch e della terzultima. I due rami hanno quindi rispettivamente 12,5 e 62,5 ms di contesto successivo al centro del bersaglio e 37,5 ms residui fino alle scadenze di 50 e 100 ms. Il tokenizer centrato e tutto il backbone sono eseguiti soltanto sui campioni già arrivati. Il padding di bordo è quello del tokenizer congelato. Nessuna traslazione scelta dai risultati. I primi sei passi della finestra fanno parte della coda ma restano fuori dal confronto storico. Caricamento e warm-up separati dalla misura a regime.

Ogni passo misura lettura del blocco dalla memoria, filtro, aggiornamento della finestra, trasferimenti, modello e conversione in angoli sulla CPU. Per ciascun estratto si ricostruisce una coda seriale con arrivi regolari e tempi di servizio misurati. Si conta la percentuale di stime del timestamp esatto arrivate in tempo, con latenza mediana, p95 e massima. Per la traiettoria disponibile a scadenza si mantiene l'ultima posa consegnata con timestamp uguale o precedente al bersaglio. Prima della prima consegna il valore è mancante e si riporta la copertura. Si archivia anche la previsione originale per distinguere attenuazione e ritardo di calcolo.

## Lettura prima di decidere sulla residual

MAE in gradi per utente, errore delle variazioni dopo centratura per giunto e finestra, escursione prevista/reale nei blocchi dinamici di 900 ms e oscillazione in quiete (blocchi di 250 ms). Si riportano la disponibilità e l'età della posa mantenuta. R² è secondario, calcolato per utente e giunto e definito solo con varianza positiva. Mai riallineare la traiettoria a posteriori per lo score principale.

Gli avvii veri seguono il rilevatore cinematico del 16/12. Un allarme online usa solo uscite già consegnate: dopo cinque punti in quiete (ampiezza ≤2°) segnala uno spostamento di almeno 2,5° con segno coerente sui due incrementi successivi, con refrattario di 250 ms. Si conta al tempo effettivo della consegna, una sola volta, nel verso corretto fra avvio vero e scadenza. Anticipi, falsi e mancati restano visibili. Ogni estratto e tratto valido ricomincia separatamente nel conteggio.

Prima dell'invio si confrontano i digest del pannello e del checkpoint con la precedente estrazione. L'operatore è «2-TCN head launcher». Tetto prenotato: checkout seriale 4 CPU × 5 minuti, replay 1 GPU e 8 CPU × 120 minuti (2 GPU-ore e 16,33 core-ore complessive). Il confronto è descrittivo su finestre e hardware dichiarati.
