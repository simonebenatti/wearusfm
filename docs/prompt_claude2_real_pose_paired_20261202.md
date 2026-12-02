Claude 2 — review scientifica del confronto WearUsFM/TEMPONet sulla posa reale.

Leggi `docs/real_pose_paired_protocol_20261202.md` su `origin/codex/real-pose-paired-20261202`, base `2f3bafb0`, SHA-256 del documento `f00136004766fae89013704401a4f3adb86f0a00bac3f710c6d0b1c0c3655824`. È una proposta in stato REVIEW_REQUIRED. L'oggetto è la PoseHead già allenata del teacher 30M T100-G a 49.046 passi contro TEMPONet standalone L1 seme 0. D3 è chiuso e questa prova usa le pose reali dei 15 utenti val.

Ti chiedo una sola review prima del lancio, con eventuali blocchi in testa. In particolare:

1. Verifica i checkpoint, i pin e le unità. Controlla che l'archivio FM contenga l'uscita della testa corretta e che TEMPONet venga letta con il preprocessing e il denormalizzatore di `0c19c4b`.
2. Segui una finestra con offset non allineato e un blocco invalido, dal campione EMG al punteggio. Controlla centro `10j+5`, endpoint `10j+9`, crop, segmenti continui, mani, maschere, ordine dei giunti e identità del bersaglio. Distingui la parità del ramo FM dalla prova sugli indici che deve scoprire uno sfasamento del ramo TEMPONet.
3. Controlla che dinamica primaria e MAE in gradi rispondano alle due domande dichiarate. Rileggi la ponderazione, il verso del guadagno, la soglia progettuale del 2%, il bootstrap appaiato e la regola per risultati discordanti. Esamina anche selezione delle tracce ed EMA descrittiva sui 15 utenti già usati per calibrarla.
4. Valuta fattibilità sui file conservati, stima degli endpoint, temporizzazione e memoria da misurare prima dell'inferenza. Segnala quali risultati rimangono interpretabili con un FM bidirezionale e una TEMPONet con 128 ms di passato.

Usa sorgenti, ricevute o un controesempio concreto per ogni rilievo bloccante. Restituisci APPROVATO oppure DA CORREGGERE, con le sole modifiche necessarie, percorso della review e SHA. In questo passaggio fai solo la review, senza job o deploy.
