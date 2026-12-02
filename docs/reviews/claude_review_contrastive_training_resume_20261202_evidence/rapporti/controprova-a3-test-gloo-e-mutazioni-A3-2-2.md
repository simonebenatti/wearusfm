# Controprova del rilievo A3-2 (guardie della politica non testate)

Esito: il fatto regge, la gravità «importante» no. Gravità corretta: **minore**.

## Il fatto è vero (LETTO, con grep sui test)
- `grep` su `tests/cpu/*.py`: nessun test fa riprendere un checkpoint storico con la politica accesa, o il caso inverso, per far scattare la guardia di `run.py:1325`. (`validate_resume` invece è testata.) Non è testato il controllo della politica in `validate_release` (`scripts/contrastive_run.py:172`). E nessun test legge il valore che `main()` passa a `train` (riga 388).
- Le mutazioni sopravvissute (R07, R10, C01, C02, C14) non le ho rieseguite. Mi fido del rapporto A3: quello che ho letto nel codice è coerente con quelle mutazioni.

## Perché le conseguenze sono piccole (LETTO)
1. **Il codice attuale è corretto.** Riga 388: `contrastive_resume_warmup=(a.stage == "training")`. Riga 172: la release di training deve avere `ddp_resume_policy == RESUME_POLICY`. Righe 1314 e 1325 di `run.py` fanno quello che promettono. La release fissa `source_sha256` (riga 174): qualunque modifica futura cambia l'impronta e richiede una nuova release e una nuova review. Il buco di test protegge solo da regressioni future, non da un errore presente.
2. **R07 e C01/C02 sono coperti, nel percorso di produzione, da `validate_resume`.** `main()` la chiama prima di `train` (riga 340, prima di `--validate-only` e del training). Alle righe 252-256 richiede la politica sia nella release sia nel checkpoint, più il marcatore nel riepilogo della prima fase. Questi controlli sono testati (`test_contrastive_run.py:177-200`; il rapporto A3 dice che la mutazione C04 viene uccisa). Quindi una ripresa con la politica sbagliata viene fermata prima di qualunque passo, senza costo GPU.
3. **R10 non è raggiungibile in produzione.** `validate_release` impone `world_size == 4` (riga 176). L'ingresso apre sempre `init_process_group("nccl")`. Una chiamata non distribuita non arriva mai a `train`.
4. **C14 non cambia la scienza della prima fase.** In una fase che parte da zero `restart_step` vale None (`run.py:1615`), quindi il backward neutro non scatta mai (riga 1641). Con il flag a False cambierebbero solo i marcatori: `ddp_resume_policy` nel checkpoint (riga 1493) e `contrastive_resume_warmup` nel riepilogo (riga 1853). I pesi, i momenti di Adam e le metriche della prima fase sarebbero identici. Le 21,73 GPU-ore non andrebbero perse dal punto di vista numerico. Si fermerebbe la continuazione, e servirebbe una deroga registrata o un rilancio. Questo però vale solo per un codice diverso da quello del candidato.
5. Il lancio parte con `--validate-only`. Prima di ogni invio questo controllo legge release e ricetta, ma non controlla il valore passato a `train`. Quindi resta utile un controllo economico: dopo la prima fase, prima di inviare la continuazione, leggere nel `summary.json` che `contrastive_resume_warmup` sia presente. È lo stesso controllo che `validate_resume` fa già in automatico.

## Gravità
- Non è «bloccante»: il codice è corretto e congelato per impronta.
- Non è «importante»: tre delle cinque mutazioni sono coperte da controlli testati a valle, oppure sono irraggiungibili. La quinta (C14) riguarda un codice che non esiste nel candidato. Anche in quel caso costerebbe una decisione, non un risultato scientifico diverso.
- È «minore»: è un buco di copertura dei test. Conviene chiuderlo con due o tre test economici (`train` con `resume_state` storico e politica accesa che solleva ValueError; `validate_release` con la politica assente; un test che controlli il valore passato da `main()`). Non serve che chiuda la release.

## Verifiche fatte
- ESEGUITO: grep dei test (nessun test sulle righe 172, 388 e 1325 per i casi indicati; un solo gruppo di test, alle righe 177-200, copre la politica in `validate_resume`).
- LETTO: `contrastive_run.py` righe 160-185, 227-256, 325-345, 370-390; `run.py` righe 1310-1330, 1488-1495, 1615, 1636-1650, 1850-1858.
- NON VERIFICATO: rilancio delle mutazioni; comportamento con CUDA/NCCL.
