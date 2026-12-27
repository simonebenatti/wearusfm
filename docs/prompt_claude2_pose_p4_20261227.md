# Per Claude 2 · Review scientifica e operativa di P4 prima del lancio

Simone chiede una review indipendente del confronto MSE e L1 sulla posa, con controllo della dinamica. Solo review e test locali. Nessun deploy, job, accesso al test ufficiale o modifica al ramo GPT. Se pubblichi la review, usa il tuo ramo e indicami il commit.

- Ramo `origin/codex/pose-p4-20261227`
- Base `0c2c6e583141e1062c81a2988793bb1b343781b6`
- Codice e protocollo `838b78346accef69f931f6b74e64387470bbeead`
- Piano `results/infra/pose_p4_20261227/plan.json`, SHA256 `5bd89c241227d2db2803cdbd7a46c54805989c37655f71d0742a42d5d363b050`, stato `awaiting_claude_review`
- Prontuario `docs/pose_p4_execution_20261227.md`, test al §7. Ho ottenuto 114 test CPU superati e bash -n pulito.
- Regole P4 in `docs/decisioni.md` del 21 dicembre, commit `b684ed125494b67ab32de686a0765be21b46894c`. Motivazione in `results/infra/pose_mae_20261221/lettura_scientifica.md`. P3 nella tabella di `docs/reviews/pose_mae_10gradi_20261221.md`.

```bash
git fetch origin codex/pose-p4-20261227
git diff 0c2c6e583141e1062c81a2988793bb1b343781b6 838b78346accef69f931f6b74e64387470bbeead -- scripts/pose_p4 scripts/slurm/pose_p4.sbatch tests/cpu/test_pose_p4\*.py results/infra/pose_p4_20261227 docs
```

Leggi il diff al commit indicato da una tua copia. Vorrei un verdetto separato sui sei punti seguenti.

1. **Domanda e dose.** Adattamento di tutta la via encoder–testa da T100-G 30M teacher 49.046. Due bracci indipendenti, MSE e L1 in radianti, 4.096 passi × 8, LR massimo 3e−5 comune, seme 0. Valuta il rischio di sottoadattamento, clipping diverso, ripetizioni o confronto sbilanciato. Distingui limiti interpretativi da motivi per cambiare ora la ricetta.
2. **Dati.** Controlla in data.py e adapt.py la scelta dei 146 utenti fit e 12 interni fra i 158 del train, massimo 16 registrazioni per utente, supporto valido e digest di batch. Verifica che il modello riceva solo EMG, geometria e QC, che i bersagli non servano in uso e che i 15 utenti esterni restino fuori dalla selezione. Verifica gli indici di scala, comprese le 27 registrazioni storiche senza finestre.
3. **Selezione e riferimenti.** Ricalcola il criterio macro sullo sviluppo interno con parità esatta a MSE. Verifica che la scelta e i due checkpoint siano fissati prima di evaluate, il confronto col teacher storico a pari supporto, la parità del replay e le tre ancore numeriche, incluse precisione e tolleranze. Un solo primario, rivale contro teacher e L1 meno MSE secondari.
4. **Dinamica e statistica.** Controlla metrics.py e verify.py. Cerca controesempi su pesi, ritaglio, livello, finestre con un solo tempo valido, ricampionamento appaiato degli utenti e denominatori nulli. Per avanzare servono entrambi ΔMAE ≤−0,30° con limite superiore IC95% <0 e limite inferiore IC95% di G strettamente >−2%. Un modello che si appiattisce deve poter essere respinto anche se migliora in gradi.
5. **Esecuzione.** Esamina il passaggio dal piano al preparatore Mac e al submitter, il blocco prima del rilascio, le ricevute, la riproducibilità e il controllo locale della raccolta. Ricalcola tempi, memoria, I/O e preventivo di 7 allocazioni, 15 GPUh e 128,67 coreh richieste. Se il benchmark non ammette tutta la coppia e la valutazione, nessun fit deve partire. Distingui ciò che il codice dimostra da ciò che richiederà verifica su Leonardo.
6. **P3.** Dai la tua raccomandazione motivata sul controllo di validazione nel formato ufficiale a 5 s prima di P4 o sul suo rinvio esplicito, mantenendo P4 sul pannello P1 a 4 s e il test ufficiale chiuso.

Per ogni punto scrivi APPROVATO oppure DA CORREGGERE, con riferimenti file e riga, prove riproducibili, eventuale modifica minima e limiti della verifica. Riporta lo SHA esatto rivisto, i test eseguiti e un elenco finale dei soli blocchi residui prima del rilascio. Nessun invio da parte tua.
