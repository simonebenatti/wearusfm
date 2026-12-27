# Primo confronto sul mixing spaziale prima del tokenizer

27 dicembre 2026 · Prototipo CPU sul ramo `codex/spatial-mixing-20261227`, base `505a893a`. Nessun rilascio su Leonardo. La ricetta di C0 proviene da `release.contrastive_extension_recipe`. I job storici e il training DELTA continuano sui rispettivi commit.

## Domanda

Il modello combina già i canali nell'encoder locale e nel Perceiver. Possiamo migliorare la stima degli angoli se il banco temporale vede anche differenze **con segno** tra elettrodi vicini, prima di GELU? La [diagnostica P1–P2](https://github.com/simonebenatti/wearusfm/blob/1b654a914a3d75a3cec5c83d59bc9c0580949546/results/infra/pose_mae_20261221/execution/README.md) rende importante osservare gli errori di livello oltre al movimento. Non stabilisce se la geometria contenga l'informazione mancante.

## Intervento singolo

Lo studente azzera prima i campioni nascosti seguendo i bordi esatti delle patch. Per ogni campione valido dell'elettrodo i, il filtro calcola

```
d_i(t) = media degli x_i(t) − x_j(t) sui vicini j disponibili
y_i(t) = x_i(t) + tanh(a_tipo) × d_i(t)
```

Due coefficienti condivisi, uno per anelli e uno per griglie, inizializzati a zero. Il termine positivo accentua il contrasto, quello negativo smussa. Il segnale comune a tutti i canali resta identico. Il filtro è istantaneo e non stima ritardi. Un guadagno scalare non distingue il verso di propagazione. Il peso di un vicino dipende dal numero di vicini disponibili alla destinazione, quindi i pesi reciproci possono differire sui bordi o in presenza di maschere.

- Geometria fornita da `attention_sets`, ordinata per distanza. Primo passo dell'anello, quattro vicini assiali della griglia. Esclusi canale stesso, padding, altri campioni del batch, gruppi diversi, canali scartati e punti nascosti. I gruppi sono separati a monte da `relative_geometry`. Si usa il passo del gruppo registrato, che per un anello virtuale può differire dal passo del dispositivo originario.
- La maschera decide quali vicini sono disponibili. Un campione visibile di ampiezza zero resta nel denominatore. Le destinazioni nascoste restano a zero. In assenza di vicini, sui montaggi sparsi o sulla coda senza patch completa si mantiene il percorso originale. Con due ingressi di diversa durata vale lo stesso padding di C0.
- Stessa operazione per teacher e studente sui rispettivi ingressi, anche per la lettura per canale. Ancore e bersagli della posa sono quelli originali. Nessun uso delle etichette per selezionare vicini.
- Restano T100-G, passo 25 ms, anti-aliasing, RMS 100 ms, bande veloci 125 ms, posa 1 e ancore 0,2. JEPA e contrastive a peso zero. La ricetta esclude DELTA. Mai inizializzare dal C0 già addestrato.

## Verifica riproducibile

[Configurazione](../results/infra/spatial_mixing_20261227/config_49046.json) e [controllo al passo 0](../results/infra/spatial_mixing_20261227/initial_cpu.json). La ricetta cambia solo `model.spatial_mixing`. Compreso il proiettore si passa da 28.559.133 a 28.559.135 parametri. Sul Mac inizializzazione condivisa, stato del generatore e uscite del backbone sono identici bit per bit su un ingresso sintetico emg2pose completo e mascherato. L'impronta di inizializzazione locale di C0 differisce da quella storica su Leonardo. Occorrerà ripetere il controllo nell'ambiente di produzione con `--require-cohort` prima di qualunque training. Non dedurre efficacia da questa verifica.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts:tests/cpu
~/.venvs/wearusfm-tok/bin/python scripts/spatial_mixing_check.py
~/.venvs/wearusfm-tok/bin/python scripts/spatial_mixing_check.py --config
~/.venvs/wearusfm-tok/bin/python -m pytest -q -p no:cacheprovider tests/cpu/test_spatial_mixing*.py
```

## Sottogriglie virtuali

Il passo è misurato nelle coordinate della griglia di origine. Su una sottogriglia che conserva un elettrodo ogni due, le distanze fra i canali rimasti sono tutte maggiori di uno. Il ramo di contrasto restituisce esattamente l'ingresso anche con guadagno attivo. Nel conteggio di copertura separare griglie fisiche e virtuali, passo e derivazione, includendo i casi senza contributo. Questa osservazione riguarda le griglie e non si estende all'anello di emg2pose.

Su griglie virtuali 4×4 costruite dalla geometria di Hyser abbiamo controllato la risposta a un impulso per ogni canale. Al passo 1 le matrici monopolare e bipolare coincidono con il calcolo manuale. A guadagno −0,5 un angolo assegna 1/4 al vicino sul bordo, che restituisce 1/6. Al passo 2 la matrice monopolare è l'identità. Superati i 21 test locali di `test_spatial_mixing*.py` e `test_virtual_montage.py`, inclusi i tre nuovi casi. Nessun cambiamento a codice del filtro o ricetta.

## Prima di decidere il lancio

1. Sui soli dati di training misurare la quota di campioni con zero, uno o più vicini, per topologia e dataset, con e senza maschera. In collaudo osservare i due guadagni, il rapporto RMS della modifica rispetto all'ingresso ed eventuali discontinuità indotte dai bordi di maschera. Verificare gradienti distribuiti anche se un processo vede soltanto montaggi sparsi, parità alla ripresa, memoria e secondi per passo. Nessuna modifica alle ricette in esecuzione.
2. Proporre un confronto appaiato SPATIAL contro C0 a 49.046 passi, solo descrittivo a 19.618, stesso seme, pannello, lettore e dati. Fissare prima del training una metrica primaria e i vincoli sul movimento. Per l'obiettivo di posa a utente nuovo proporrei il MAE macro, più un vincolo di non inferiorità su E_dyn. Misurare separatamente livello e avvii. Il successo dipende da un C0 verificato a dose uguale.
3. Servono protocollo, preventivo, review indipendente e via per il cluster. Nessuna autorizzazione implicita per questo training o per una combinazione con la residuale.

## Test prima della review

Sul Mac 372 casi superati nei file elencati sotto. In più, 4 casi superati in `test_loader_to_jepa.py` e un caso che richiede un secondo dispositivo MPS saltato. La suite mirata copre anche il ripristino esatto del trainer sintetico dopo 2 dei 4 passi, i gradienti dello studente e l'aggiornamento EMA, i casi con soli canali sparsi, la geometria, il lettore per canale, le maschere a 200, 2.000 e 2.048 Hz e le ricette precedenti. Questo non copre il training distribuito né gli effetti sui dati reali.

```sh
~/.venvs/wearusfm-tok/bin/python -m pytest -q -p no:cacheprovider --tb=short \
  tests/cpu/test_spatial_mixing.py \
  tests/cpu/test_spatial_mixing_integration.py \
  tests/cpu/test_backbone_delta.py \
  tests/cpu/test_channel_codes.py \
  tests/cpu/test_local_encoder.py \
  tests/cpu/test_jepa.py \
  tests/cpu/test_tokenizer_activation.py \
  tests/cpu/test_frontend_window.py \
  tests/cpu/test_consolidation_long_common.py \
  tests/cpu/test_scaling_evaluation.py \
  tests/cpu/test_tokenizer_evaluation.py \
  tests/cpu/test_logsquare_evaluation.py \
  tests/cpu/test_random_encoder.py \
  tests/cpu/test_contrastive_extension_jobs.py \
  tests/cpu/test_channel_readout.py \
  tests/cpu/test_backbone_delta_gate.py \
  tests/cpu/test_backbone_delta_jobs.py \
  tests/cpu/test_backbone_delta_train.py
```
