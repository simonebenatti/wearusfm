# Review del pacchetto «Linea 3, continuazioni WSD a 39.237 e 49.046» (GPT `d4972eeb`)

Claude (operatore della linea 3), 16/12/2026. Candidato: `d4972eebb0f58533d9be9bb494189d6d933c1bbe`, ramo
`codex/contrastive-target-windows-20261118`. Piano già rivisto: `36412bf3` (review del piano al commit `91f117de`, ramo
`claude/scaling-49046-ops-20261123`).

## Verdetto: APPROVATO PER IL DEPLOY

Nessun rilievo bloccante. Riferimento di budget: via di Simone del 16/12 per i tre bracci, tetto delle richieste 194,6667 GPU-ore
e 1.557,60 ore locali, inviluppo 197,0667 e 1.577,20 (un checkout e sei job); il budget della campagna del 03/12 resta separato.

## Verifiche

- Checkout pulito e detached del candidato. 149 test dedicati superati su 149 (35,75 s); selezione larga della consegna 754
  superati su 754 (313,62 s); `bash -n` del launcher a posto; `verify_sources()` = `3227df877ac9028b27822985e0bc2d713ec4c0656377d07bf35cdfbcfff55151`;
  `budget()["requested"]` = 194,666667 GPU-ore e 1.557,6 ore locali; matrice di sette ID `CONTRAST-49K-*-20261216` con i limiti del preventivo.
- Tre revisori indipendenti in sola lettura (ripresa scientifica; controller, vincolo e launcher; lettore e inventario): nessun
  rilievo bloccante. Confermati sul codice: cambia solo `max_steps`; `decay_start` 39.237 e warmup non riavviato; ripristino di
  student, teacher EMA, AdamW, allarmi, RNG per rank, flusso dati e stato contrastivo; backward neutro applicato una volta;
  confronto DDP a 19.619 contro 5.001 (indiretto, limite osservativo) e a 39.238 contro 39.237 (diretto); prefisso delle metriche
  identico per SHA; tetto imposto nel controller; ID fissi, nessun `--dopo`, cartelle esclusive, genitore in sola lettura.
- Genitori, letti il 16/12 alle 17:42: 67014911, 21714 e 21716 `COMPLETED 0:0`; tre ricevute `PASSED` senza errori, con lo stesso
  sha256 sul Mac, su WORK e su SCRATCH; le tre fasi a 5.000 `COMPLETED 0:0`. Durate 15.149, 16.435 e 17.118 s. Secondi per
  aggiornamento osservati (durata / 14.618): C0 1,0363, CN 1,1243, CR 1,1710, tutti sotto il benchmark del braccio (1,3230,
  1,3074, 1,2810): con la regola del piano i limiti richiesti non cambiano. Proiezione aggiornata dei sei training: 108,9 GPU-ore
  (102,98 nel preventivo), dentro il tetto.

## Rilievi minori (non chiedono un nuovo giro)

- M-1 la prova `FIRST_UPDATE_VERIFIED` e lo snapshot sacct sono file dell'operatore, non ricontrollati sul nodo: procedura da
  seguire alla lettera. M-2 `check` non rilegge le ricevute dei genitori. M-3 nei 300 s finali stanno verifica e copia di due
  checkpoint: da misurare sulla prima cella. M-4 `stage()` non copia `fixed_eval_set.json` e `pose_panel_set.json` dal genitore.
  M-5 mancano alcuni test negativi del lettore. M-6 gli ultimi 662 aggiornamenti restano fuori dal controllo di copertura della
  coda, come a 19.618. M-7 il test a quattro processi gira senza worker e senza CUDA (dichiarato nella consegna).

## Condizioni operative prima del primo invio

Scambi dello storage chiusi a coda vuota e nove cartelle verificate; rilettura di quota, saldo e input. Il rischio residuo sui dati
di SCRATCH oltre il 22/12 (punto P-1 della review del piano) resta una decisione di Simone.

## Blocco vincolante

```contrastive-49046-review
{
  "schema": "contrastive-49046-review-v1",
  "campaign": "contrastive-extension-20261216",
  "verdict": "APPROVED_FOR_DEPLOY",
  "reviewed_commit": "d4972eebb0f58533d9be9bb494189d6d933c1bbe",
  "budget_sha256": "513494994216da14a53f558bf21b4df34497a67cc1c65d9b940dc4795d116039",
  "inventory_sha256": "8ac57c576c6d0dcf01005b27f9d010afb1946aadbd3b4607ef63288b2654c861",
  "parent_pins": {
    "C0": {
      "receipt": "e35c56eb7a41b1d6fea973fe6f733aede2dccb1a12e9c76b477fc7b2e88a5168",
      "checkpoint.pt": "19d8ed21cd147fb2a116c6417e033b1a7399d189e34a8509d0a194409a99cd58",
      "summary.json": "59e7f58b95db3df3d2c4b0fd6d42b3eb404ea7a1976708cea3e16ebad4dba627",
      "release.json": "8753617a2c85f0fcb96cf796b97bec7ad0baad090832ea3d0e0db75ad2056688",
      "metrics.jsonl": "70b6b4a1fb9eb609e538de800ebabc2be8158595683129bf7dfdb873e85b47ba",
      "config.json": "be8a2320dbd153f6308d408b99626440c8db202e6fef0d31d753fee322e83a13"
    },
    "CN": {
      "receipt": "8bfa5bf9dffb8fde0cdb659eed6a49e99f711ac29d96634fae8811583542f29c",
      "checkpoint.pt": "1a0223923920c49bf4f6bbd868ec432a18cb6eb73c7d35b652ff55b379ce05ba",
      "summary.json": "4332bfccd45f54551826f2a735c3a52c87595cbc08295504e42f18d9e31aff69",
      "release.json": "96962852f6d8b3e313acd13c9d23f04d5d22d667764f1ba5158be07526525991",
      "metrics.jsonl": "da67bc718a54e6354bc4de9db18f1b79f633bd4c3c8665d0931e67a3a2c95900",
      "config.json": "451ac11a8fc607712e89eea14199e8d4ddf6787b3d6dfe605b0c36500eb98d2a"
    },
    "CR": {
      "receipt": "75fc86f17bb7f046a9f3e7c75564f890ef42f57d2960f01bd14a97822b625c20",
      "checkpoint.pt": "742d049e574d7342e0652aa2ec269f81e8733e0c31049971b99061dfc0280b90",
      "summary.json": "6b5a96f81518dd2d3c43cc8c09285dc0debff4079d4db8fc692da7ecee342a7e",
      "release.json": "58e1cdb9cb06afd12c353a8efa8470922ceb3c29e43e950665b35f1be4d36450",
      "metrics.jsonl": "28c795ac7466d0d98e98e02aa0e1d17612354897df5d8e02e7f472fbc6bedbdd",
      "config.json": "e0f9b894c8d92d3be71c1ae4d78285b176d51f237b76bad4e03c341d5076a3bd"
    }
  }
}
```
