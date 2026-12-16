# Review del pacchetto «Linea 3, valutazione dei tre teacher a 19.618» (GPT `1abef094`)

Claude (operatore della linea 3), 16/12/2026. Candidato: `1abef094bd16d945eb3c622a6e882df6931b0cae`, ramo
`codex/contrastive-target-windows-20261118`, diff da `d4972eeb`. Campagna distinta dalle continuazioni a 49.046
(review `81c9aeba`, deploy `a63d9e27`).

## Verdetto: APPROVATO PER IL DEPLOY

Nessun rilievo bloccante. Riferimento di budget: approvazione di Simone del 16/12, registrata da GPT coordinamento in
`775b905ab316c5acd22ff69ee57e622c39a2063d` (`codex/coordination-20261104`): 31 job, 9 della posa entro 3 GPU-ore, 22 di
classificazione e confronto entro 5,25, tetto complessivo 8,25 GPU-ore; aggiuntivo rispetto alle 194,67 delle continuazioni.

## Verifiche

- Checkout pulito e detached del candidato. `eval19618_plan.py` rigenera un piano identico a quello nel repository (sha256
  `4d7dd9ab91763f6669694d70617ecfeff08ef805b62b460eea980287a8df0cf9`); `matrix` 31 celle; `bash -n` del launcher a posto; 321 test superati su 321
  (30,48 s), con il comando della consegna.
- Preventivo ricontato dal piano: posa 9 job, 3,00 GPU-ore e 43,9333 ore locali; classificazione 22 job, 5,25 e 139,00; totale 31
  job, 8,25 GPU-ore e 182,9333 ore locali; inviluppo 9,15 e 205,5333. Coincide con l'approvazione.
- Tre revisori indipendenti in sola lettura (estrazione e G-1; posa, sonde e statistica; controller, piano e vincolo): nessun
  rilievo bloccante. Confermati sul codice: G-1 rilegge sul nodo sei accounting, ricevute, SHA di tutti i file e catena
  5.000 -> 19.618, e tutte le celle GPU la richiedono; si carica il teacher EMA con caricamento stretto, si tolgono i soli quattro
  tensori del proiettore e si riverificano i pesi rimasti; stesse funzioni e stessa configurazione dell'estrazione storica di T100-G;
  identità di righe, sessioni, bersagli, maschere, soggetti e fold per impronta; alpha della ridge, standardizzazione e C scelti sul
  solo train; `E_dyn`, correlazione, rapporto di varianza e MAE dalla stessa funzione del lettore storico; bootstrap, margini e
  criteri presi dal comparatore congelato (`c680e95d`, invariato); C0 contro T100-G solo descrittivo; alpha al bordo o fit non
  convergente marcano la lettura come sospesa (protocollo, riga 166); `--dopo` con `afterok` e cancellazione del figlio se il
  genitore fallisce; ID `CE19-*`, cartelle esclusive, nessun requeue; nessun percorso in comune con `contrastive-extension-20261216`.
- Genitori, letti il 16/12 alle 17:42-17:47: sei job `COMPLETED 0:0` (sei righe di accounting, nessun omonimo fra gli ID corti),
  tre ricevute a 19.618 `PASSED` senza errori con lo stesso sha256 sul Mac, su WORK e su SCRATCH; le sei cartelle d'archivio
  risolvono dentro `/leonardo_work` (nessun link verso SCRATCH).

## Rilievi minori (non chiedono un nuovo giro)

- E-1 mancano i test negativi dei tre rami «teacher changed on load», «unexpected projector schema», «non-projector state changed»
  e di tre controlli della posa; 19 casi usano `pytest.raises` senza `match`. Le guardie nel codice ci sono.
- E-2 G-1 controlla i link solo sull'ultima cartella dell'archivio: coperto oggi dalla lettura sopra, da rifare dopo gli scambi storage.
- E-3 `sacct -j` senza `-S` con ID corti: oggi sei righe esatte.
- E-4 la riga separatrice della prima tabella del rapporto congiunto ha una colonna in meno: solo resa grafica.
- E-5 il congiunto non lega il rapporto della posa a uno SHA pubblicato: confronto manuale alla raccolta, come da consegna.
- E-6 «fit solo dopo pose-report raccolto» è regola dell'operatore; nel codice c'è «completato».
- E-7 una cella rifiutata da `sbatch` non si può reinviare: tengo al massimo 8 job in coda su `lrd_all_serial` (limite 10 per utente).
- E-8 tempi di G-1 e del congiunto non misurati (limiti 20 e 30 minuti); `src` non resta primo in PYTHONPATH dopo i moduli (senza effetto);
  `mac_launcher_command.py` è letto da un percorso fisso fuori dal commit; `docs/decisioni.md` del candidato dice ancora «tetto proposto».

## Condizioni operative prima del primo invio

Scambi dello storage chiusi e nove cartelle verificate; rilettura di quota, saldo e input; corsia seriale sotto 8 job.

## Blocco vincolante

```contrastive-eval19618-review
{
  "schema": "contrastive-eval19618-review-v1",
  "campaign": "contrastive-eval19618-20261216",
  "verdict": "APPROVED_FOR_DEPLOY",
  "candidate": "1abef094bd16d945eb3c622a6e882df6931b0cae",
  "plan_sha256": "4d7dd9ab91763f6669694d70617ecfeff08ef805b62b460eea980287a8df0cf9",
  "parents": {
    "C0": {
      "receipt": "e35c56eb7a41b1d6fea973fe6f733aede2dccb1a12e9c76b477fc7b2e88a5168",
      "checkpoint.pt": "19d8ed21cd147fb2a116c6417e033b1a7399d189e34a8509d0a194409a99cd58",
      "summary.json": "59e7f58b95db3df3d2c4b0fd6d42b3eb404ea7a1976708cea3e16ebad4dba627",
      "config.json": "be8a2320dbd153f6308d408b99626440c8db202e6fef0d31d753fee322e83a13",
      "metrics.jsonl": "70b6b4a1fb9eb609e538de800ebabc2be8158595683129bf7dfdb873e85b47ba",
      "release.json": "8753617a2c85f0fcb96cf796b97bec7ad0baad090832ea3d0e0db75ad2056688"
    },
    "CN": {
      "receipt": "8bfa5bf9dffb8fde0cdb659eed6a49e99f711ac29d96634fae8811583542f29c",
      "checkpoint.pt": "1a0223923920c49bf4f6bbd868ec432a18cb6eb73c7d35b652ff55b379ce05ba",
      "summary.json": "4332bfccd45f54551826f2a735c3a52c87595cbc08295504e42f18d9e31aff69",
      "config.json": "451ac11a8fc607712e89eea14199e8d4ddf6787b3d6dfe605b0c36500eb98d2a",
      "metrics.jsonl": "da67bc718a54e6354bc4de9db18f1b79f633bd4c3c8665d0931e67a3a2c95900",
      "release.json": "96962852f6d8b3e313acd13c9d23f04d5d22d667764f1ba5158be07526525991"
    },
    "CR": {
      "receipt": "75fc86f17bb7f046a9f3e7c75564f890ef42f57d2960f01bd14a97822b625c20",
      "checkpoint.pt": "742d049e574d7342e0652aa2ec269f81e8733e0c31049971b99061dfc0280b90",
      "summary.json": "6b5a96f81518dd2d3c43cc8c09285dc0debff4079d4db8fc692da7ecee342a7e",
      "config.json": "e0f9b894c8d92d3be71c1ae4d78285b176d51f237b76bad4e03c341d5076a3bd",
      "metrics.jsonl": "28c795ac7466d0d98e98e02aa0e1d17612354897df5d8e02e7f472fbc6bedbdd",
      "release.json": "58e1cdb9cb06afd12c353a8efa8470922ceb3c29e43e950665b35f1be4d36450"
    }
  }
}
```
