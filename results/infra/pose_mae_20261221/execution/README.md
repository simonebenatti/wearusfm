# P1–P2: esecuzione e raccolta, 27/12/2026

Codice rilasciato 480dbf1f5e9bf2bdd3c9f0582ec63c8c2c4ac731, sorgenti e criteri invariati. Checkout 465623 COMPLETED 0:0, 20 s / 4 CPU; analisi 465627 COMPLETED 0:0, 42 s / 2 CPU allocate e billing=2 (1 richiesta). Dipendenza afterok inviata immediatamente dopo il checkout. Un solo invio per ID, nessun retry. MaxRSS 255000 e 2626556 KiB. Consumo 0 GPUh e 0,045556 coreh, contro 0,833333 coreh richieste a tetto (la contabilizzazione può assegnare 2 CPU all'analisi). Nessun altro invio.

I cinque ingressi hanno i byte previsti. Destinazioni assenti, ledger e stati assenti prima dei due invii; deploy già pubblicato dal responsabile e verificato senza ripubblicarlo. Quota di progetto via lfs project 20147512, deduzione della sola parte residua C1/C2: margine oltre 40 GiB anche dopo le riserve DELTA/linea3/prova (operator_checks.json). Copia C1/C2 465234 in corso, nessuno scambio in corso; nessuna operazione sugli input o su DELTA. Un primo comando squeue ha perso le virgolette del formato ed è stato corretto in sola lettura; nessun invio fallito.

Copiati per nome soltanto audit.json, p1.json, p2.json, receipt.json, nessun ingresso grezzo o link temporaneo. Digest ricevuta dal log: 9a7b4f8adfce48e3e542446ac5038a699b1e0b612a97893add92a71be4e77e5b.
verify eseguito nel worktree ancora esattamente alla release: passa. Ricontrollo indipendente di 52 gruppi P1 e 12 P2: intervalli macro/pooled, draw_sha256, delta e tre decisioni riprodotti; criteri b684ed12, bootstrap 10000 utenti/seed20261221, val e official_test=false; parità MAE con audit e supporto 18548/16647 finestre, 41195100 angoli. Script e risultato allegati. Nessun rapporto parziale.

| Controllo | MAE gradi | IC95% | Esito congelato |
|---|---:|---|---|
| FM invariato, pannello intero | 14,1586 | [13,5530;14,7285] | descrittivo |
| Oracolo livello per finestra | 6,4397 | [5,5934;7,0960] | investigate_level_from_emg |
| B intersessione k=4 | 15,7774 | [14,6645;16,9504] | descriptive_only, 14 utenti |
| C prima patch | 9,7847 | [8,4974;10,7803] | uncertain |

B4 peggiora rispetto al proprio FM appaiato di +1,8190 gradi [0,9214;2,7568], ma manca un utente: nessun giudizio formale B. C migliora rispetto al FM appaiato di -4,2496 e rispetto alla posa mantenuta di -0,5722; IC MAE attraversa 10°, perciò resta incerto. Il pannello misto User/User-Stage non è il test ufficiale User. Tutte le correzioni P2 usano posa vera e non sono utilizzabili nel regime A, anche se il JSON porta regime A. Il confronto B entro/fra sessioni cambia supporto e calibrazione; non isola ottimismo. La sensibilità C a dieci patch va letta contro one_matched, non come sola differenza informativa rispetto a one. Nessuna selezione di k, nuovo modello, apertura del test o seguito automatico. Lettura scientifica al responsabile.
