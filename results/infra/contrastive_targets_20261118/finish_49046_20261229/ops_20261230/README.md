# Linea 3 · Invii del 30 dicembre 2026

[Registrazioni del submitter, validazioni e riscontri SLURM](submissions.json) · [Procedura congelata](../../../../../docs/contrastive_finish_49046_20261229.md) · [Review indipendente](https://github.com/simonebenatti/wearusfm/blob/5ddd8ef4b5fb79ce7af9146e1e39ee93dedb823c/docs/reviews/claude_review_contrastive_finish_49046_20261229.md) · [Conferma di Simone](https://github.com/simonebenatti/wearusfm/commit/1f0e5ad4223ef398ca80d36db7a45cd97194e359)

Il commit di rilascio `5f59af6a9358c0263df1e44af6dfe02af674ffbd` aggiunge al candidato `79077c9f` solo il vincolo alla review. SHA verificato sui rami `origin/codex/contrastive-finish-release-20261229` e `leonardo/deploy/contrastive-finish-20261229`. Conservare il checkout locale dedicato pulito e su questo SHA. Questo ramo separato registra gli invii. Solo GPT coordinamento opera il piano tramite il preparatore del Mac e il submitter comune. Esclusi gli invii sul vecchio deploy `a63d9e27`.

## Prima lettura alle 12:26 CET

| Fase | Job | Origine | Stato | GPU-ore richieste |
|---|---:|---|---|---:|
| Checkout CPU | 667705 | nuovo checkout di campagna | COMPLETED 0:0, 26 secondi | 0 |
| C0 a 49.046 | 667737 | 474339 a 39.237 | PENDING Priority | 22 |
| CN a 39.237 | 667772 | 21714 a 19.618 | PENDING Priority | 43,33 |
| CR a 39.237 | 667776 | 21716 a 19.618 | PENDING Priority | 42,33 |

Il checkout è pulito, bloccato in sola lettura e al commit atteso. Tutte le validazioni sul login sono riuscite prima degli invii, senza avviare il trainer. I job sono registrati nel ledger e riscontrati in coda e contabilità con gli stessi nomi e ID. Nessuna partenza stimata. Il tempo GPU richiesto è pari a 107,666667 ore sulle 151 approvate. Altri 43,333333 restano associati ai due segmenti finali. Consuntivo del checkout di 0,028889 core-ore. Il job indipendente DELTA 513183 era in attesa per priorità dalla mattina del 28/12.

## Controlli operativi

- Applicata la via 1 della review, senza cambi di accantonamento. Ai 10 e 15 GiB per DELTA e linea 3 si sottraggono rispettivamente 2,465103 e 1,412852 GiB già scritti, da ricevute per bench, train-start e 474339, con dimensioni su disco compatibili e medesimo progetto WORK 20147512. Conteggiati anche 0,75 GiB per DELTA19. Margine netto minimo rilevato 41,4738 GiB, senza scontare ulteriormente il checkout della linea 3. Soglia di 40 GiB rispettata. Scambi sospesi da `9d4fad34`. Nove collegamenti, sette hash, radici dati e risorse nuovamente controllati per ciascun invio.
- Il saldo riportava 1.372.546 ore su 2 milioni, da riconciliare col ritardo contabile. Partizioni disponibili e nessun vincolo visibile incompatibile. Tolleranze di terminazione riconfermate di 180 s più 180 s. I tre job possono occupare 12 GPU su tre nodi, con DELTA fino a 16 GPU su quattro. Non è stato misurato il carico simultaneo sui dati.
- All'avvio verificare il primo passo di ogni ramo, confrontare con il genitore origin_sessions, fixed_eval_set e pose_panel_set. Applicare i controlli su input, stalli e proiezioni del [piano operativo](../../../../../docs/contrastive_finish_49046_20261229.md). Al primo errore comune sospendere gli altri invii. Nessun retry o annullamento automatico.
- CN e CR a 49.046 richiedono ciascuno il proprio genitore completato, ricevuta positiva e archivio verificato, oltre al primo aggiornamento verificato di C0 a 39.238 e C0 attivo o completato positivamente. Preferire C0 concluso se le code lo consentono. Non basta una dipendenza automatica. Tenere libera l'ultima ora prima di ogni limite utile di avvio. Alla chiusura di ciascuna fase GPT verifica l'archivio e raccoglie anche i sei file diagnostici, progress.jsonl, i log e la contabilità prima della scadenza del 7 gennaio. Conservare su SCRATCH i file necessari fino alla verifica di tutti i segmenti.
