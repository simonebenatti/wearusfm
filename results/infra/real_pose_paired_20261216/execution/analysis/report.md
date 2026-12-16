# WearUsFM e TEMPONet sulla posa reale

Validazione di sviluppo emg2pose, ricostruzione offline sui medesimi 15 utenti. WearUsFM 30M teacher a 49.046 passi (seme 0) osserva 4 s bidirezionali. TEMPONet L1 all’epoca 19 (seme 0) usa i 128 ms che terminano all’ultimo campione di ciascun blocco. Il crop comune contiene fino a 148 patch da 25 ms per finestra.

**Esito primario** · vantaggio pratico FM. G = 17.8999 [16.0918, 19.6203]% e Δ° = 1.6224 [1.3141, 1.9327]°. Valori positivi favoriscono WearUsFM per entrambi i contrasti.


## Livelli e differenze appaiate

Intervalli percentili al 95% da 2.000 repliche con rimpiazzo dei medesimi 15 utenti (seme 20261102). E_dyn, correlazione e rapporto di varianza usano le celle dinamiche con almeno due tempi validi. Il MAE in gradi pesa i 15 utenti allo stesso modo e comprende le celle con un singolo tempo valido.

| Indicatore [IC95%] | WearUsFM | TEMPONet grezza | Grezza − FM | TEMPONet EMA | EMA − FM |
|---|---:|---:|---:|---:|---:|
| E_dyn | 0.7786 [0.7573, 0.7988] | 0.9484 [0.9286, 0.9675] | 0.1698 [0.1515, 0.1875] | 0.8765 [0.8593, 0.8939] | 0.0979 [0.0857, 0.1088] |
| Correlazione centrata ρ | 0.4708 [0.4493, 0.4930] | 0.2832 [0.2617, 0.3057] | -0.1877 [-0.2021, -0.1718] | 0.3515 [0.3260, 0.3764] | -0.1194 [-0.1330, -0.1045] |
| Rapporto di varianza r | 0.2386 [0.2123, 0.2684] | 0.2045 [0.1880, 0.2222] | -0.0342 [-0.0585, -0.0119] | 0.1175 [0.1085, 0.1268] | -0.1212 [-0.1463, -0.0986] |
| MAE tutte (°) | 14.1586 [13.5694, 14.7602] | 15.7810 [15.1355, 16.3976] | 1.6224 [1.3141, 1.9327] | 15.5429 [14.8856, 16.1703] | 1.3843 [1.0814, 1.6964] |
| MAE dinamiche (°) | 15.8401 [15.3436, 16.3565] | 17.9298 [17.3976, 18.4679] | 2.0898 [1.8016, 2.3872] | 17.6338 [17.0695, 18.1968] | 1.7938 [1.4867, 2.1026] |
| MAE pooled, tutte (rad) | 0.2429 [0.2319, 0.2543] | 0.2716 [0.2584, 0.2834] | 0.0287 [0.0236, 0.0343] | 0.2673 [0.2538, 0.2794] | 0.0244 [0.0192, 0.0300] |

**Sensibilità EMA** · G = 11.1706 [9.7690, 12.4710]%, categoria vantaggio pratico FM. Gli α per giunto sono quelli pubblicati per le finestre ufficiali da 5 s. Ogni finestra di 4 s riavvia l’EMA prima del crop. Al primo blocco valutato il peso iniziale vale α⁵.

Sulle dinamiche vale E_dyn = 1 + r − 2ρ√r. A correlazione positiva fissata, r = ρ² minimizza E_dyn. La soglia pratica del 2% si applica alla stima puntuale di G. L’IC descrive la precisione della stima su questo pannello.

## Supporto e traiettorie

La tabella individuale comprende finestre con almeno un elemento valido, elementi validi, livelli e differenze appaiate per ciascun utente e gruppo. La tabella dei conteggi include anche le finestre selezionate senza supporto. [MAE individuali](per_user.csv) · [Conteggi](counts.csv)

![MAE appaiato sui 15 utenti](mae_by_user.png)

L’utente ab228f34a5 contribuisce 120840 elementi validi, di cui 6900 dinamici, e riceve peso 1/15 nel MAE medio.

Finestre dinamiche eleggibili scelte su 3 utenti distinti. Le curve si interrompono sui tempi mancanti. Identità e hash sono nella selezione congelata.

![Angoli INDEX_PIP_FE sulla stessa scala](trace.png)

## Limiti di interpretazione

La dose di 49.046 passi è stata selezionata leggendo E_dyn su questo pannello. Anche gli α dell’EMA sono stati scelti su questi utenti. L’obiettivo quadratico standardizzato del FM sulle patch da 25 ms e la L1 standardizzata di TEMPONet sui blocchi da 5 ms assegnano pesi diversi agli errori. Gli intervalli sono condizionati ai checkpoint e ai 15 utenti di sviluppo, con un seme per sistema.

La valutazione TEMPONet firmata usava l’EMA come lettura principale. Le precedenti medie fra utenti erano circa 14,16° per il FM su questo pannello e 15,39° per TEMPONet grezza sulle finestre ufficiali. Il valore pooled a 50 Hz era 15,63°. Qui i due sistemi condividono 18.548 finestre di 4 s su 1.923 registrazioni e target a 25 ms. La valutazione ufficiale TEMPONet usava 12.468 finestre di 5 s su 1.609 registrazioni e target a 200 Hz.
