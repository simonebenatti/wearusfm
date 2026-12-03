# Scaling 30M/300M a 49.046: lettura scientifica finale

3 dicembre 2026. **Lettura verificata: il 300M naturale migliora entrambi i
primari rispetto al 30M; il beneficio della posa è piccolo e non raggiunge
la soglia pratica prespecificata.** P1/P2 sostengono la non inferiorità al
margine di 1 punto percentuale. Questa è la lettura del pacchetto concluso,
non un'estensione del training o una modifica dei criteri.

## Fonte e criteri

Consegna di Claude: `claude/scaling-49046-ops-20261123`, commit
`c006ef86d22b562128ad8d1725349e427ca89d4c`. Confronto finale **66041621**,
COMPLETED 0:0, 185 secondi, terminato il 3/12 alle 10:17:20 CET.
Report completo in
`results/infra/scaling_49046_20261118/evaluation/evidence/compare/report.json`,
SHA256 `83479a4a60e6d8ff2452a74ab3ac938a865b96fe89edfdc3a23972ab6e2fb17d`.

Teacher 30M e 300M a 49.046, encoder congelati, classificatori dei gesti e
ridge della posa. Il training usa la ricetta storica T100-G, senza incorporare
modifiche successive a target o loss. Checkpoint:

- 30M: `bfa6141fc2ed6505d2f582a46f0c04f36fd35f867e8cff2b11555b241947a490`.
- 300M: `97da1369991bbc4fbc4396602d48abe1098e3098b8fd561291bc075549b0c3a5`.

Criteri fissati in `docs/reviews/scaling_19618_crossline_and_49046_20261118.md`
e recepiti dal pacchetto `docs/scaling_49046_execution_20261119.md`:

- Delta = 300M meno 30M. EPN612 superiore se IC95 interamente positivo.
- E_dyn migliore se IC95 interamente negativo. Beneficio pratico della posa
  solo se anche la riduzione relativa puntuale raggiunge almeno il 2%.
- P1/P2 non inferiori se il limite inferiore del delta supera −1 pp.
- Viste naturali primarie; proiezione fissa 896→384 secondaria.
- Bootstrap appaiato per soggetto, 2.000 repliche, seme 20261102.
  Un solo seme di pretraining; utenti di sviluppo; IC marginali separati,
  senza garanzia congiunta al 95% o correzione per confronti multipli.
- Interazione dose×taglia solamente descrittiva in questo rilascio.

## Risultati primari e guardie della classificazione

| Endpoint | 30M | 300M naturale | Delta 300M−30M, IC95 | Lettura congelata |
|---|---:|---:|---|---|
| **EPN612, balanced accuracy** | 84,4480% | **85,3885%** | **+0,9406 pp [0,4501; 1,4862]** | **Superiore** |
| **Posa dinamica, E_dyn ↓** | 0,785902 | **0,777188** | **−0,008714 [−0,011782; −0,005989]** | **Migliore; soglia pratica non raggiunta** |
| P1, aggregato NinaPro | 17,5301% | 18,1971% | +0,6670 pp [0,0442; 1,2873] | Non inferiorità sostenuta |
| P2, aggregato EPN/UCI | 81,8384% | 83,0941% | +1,2557 pp [−0,6107; 3,1899] | Non inferiorità sostenuta |

La riduzione relativa di E_dyn è **1,10877%**, inferiore al 2% fissato.
Non è corretto chiamare la posa «irrisolta»: l'IC esclude lo zero nella
direzione favorevole. Non è neppure corretto dichiarare soddisfatto il
criterio pratico. Il report distingue correttamente `pose=better` da
`pose_practical_signal=false`.

P1 ha anche un IC marginale interamente positivo, ma resta una lettura
secondaria rispetto ai due primari. P2 è compatibile con un piccolo calo o
un vantaggio: non dimostra superiorità, pur rispettando la non inferiorità.
I pesi congelati sono P1 = 8/13, 3/13, 2/13 per DB2/DB3/DB6;
P2 = 1/2, 1/2 per EPN/UCI. Non sono medie semplici dei tre NinaPro.

| Singolo dataset, descrittiva marginale | 30M | 300M naturale | Delta pp, IC95 |
|---|---:|---:|---|
| NinaPro DB2 | 19,0577% | 19,7110% | +0,6534 [−0,3200; 1,5830] |
| NinaPro DB3 | 2,8909% | 3,5507% | +0,6599 [0,1517; 1,3244] |
| NinaPro DB6 | 33,3785% | 34,1106% | +0,7321 [−0,8224; 2,2262] |
| UCI EMG | 79,2287% | 80,7996% | +1,5708 [−2,1332; 5,3801] |

Tutti i punti dei dataset favoriscono il 300M a questa dose, ma non tutti
gli IC escludono lo zero. La perdita DB6 osservata a 19k non si ripresenta
come differenza puntuale negativa a 49k; non è una dimostrazione di
interazione con la dose. I valori assoluti NinaPro restano limitati.

## Dinamica: che cosa è migliorato e che cosa resta debole

La posa è valutata su 15 utenti esclusi dal pretraining, 8.327 finestre
dinamiche valide per la metrica centrata. E_dyn confronta variazioni nel
tempo dopo la rimozione del livello medio: il vantaggio misurato qui non è
soltanto una migliore stima della postura media.

| Diagnostica della ridge sulle dinamiche | 30M | 300M naturale | 300M proiettato |
|---|---:|---:|---:|
| Correlazione centrata aggregata | 0,46277 | **0,47205** | 0,47126 |
| Varianza predetta / varianza bersaglio | 22,12% | **22,66%** | 20,19% |
| MAE assoluta, radianti | 0,28002 | 0,27876 | 0,27885 |

Queste sono diagnostiche descrittive aggiuntive, non nuovi primari. La
ricostruzione del movimento migliora poco e rimane attenuata. Il beneficio
su E_dyn è piccolo ma distribuito: il delta per utente favorisce il 300M
in 14 dei 15 utenti. Non trattiamo questo conteggio come un nuovo test.

La lettura student/train del 2/12 (varianza aumentata del 36% nell'ultimo
segmento) non era una previsione quantitativa del risultato qui: ora si
valutano teacher, ridge e utenti esclusi. Le metriche non vanno confuse.

## Proiezione fissa: secondario

| Endpoint | 300M proiettato a 384 | Delta rispetto al 30M, IC95 |
|---|---:|---|
| EPN612 | 84,3928% | −0,0552 pp [−0,5648; 0,4904] |
| E_dyn ↓ | 0,778395 | −0,007507 [−0,010296; −0,005281] |

Su EPN il vantaggio rispetto al 30M non è più dimostrato; il 300M naturale
supera la propria proiezione di **0,9958 pp [0,6135; 1,3631]**. Non significa
equivalenza fra 300M proiettato e 30M. Sulla posa il vantaggio puntuale rimane
in larga parte, con riduzione relativa dello 0,9552%; il contrasto fra 300M
naturale e proiettato è irrisolto.

Il ruolo della rappresentazione dipende quindi dal compito. La proiezione
può eliminare informazione utile e cambia l'ingresso del lettore: non isola
causalmente la sola larghezza della testa. Questi secondari non annullano
i primari naturali e non dimostrano che «è tutto merito del lettore».

## Da 19.618 a 49.046: traiettorie descrittive

| Modello | EPN612 a 19.618 | EPN612 a 49.046 | E_dyn a 19.618 | E_dyn a 49.046 |
|---|---:|---:|---:|---:|
| 30M | 82,5775% | 84,4480% | 0,838933 | 0,785902 |
| 300M | 83,0743% | 85,3885% | 0,838694 | 0,777188 |

In termini puntuali: EPN guadagna **1,8705 pp** nel 30M e **2,3142 pp** nel
300M; E_dyn si riduce del **6,3212%** e del **7,3335%**, rispettivamente.
La differenza dei delta è +0,4437 pp per EPN e −0,008475 per E_dyn.

Sono traiettorie favorevoli per entrambi i modelli su questi due endpoint.
Non autorizzano un verdetto inferenziale sull'interazione dose×taglia:
`dose_interaction.json` resta `descriptive_only`, `comparable=false`, senza
IC d'interazione. Manca la certificazione congiunta delle quattro celle
per righe, bersagli, fold, preparazione, lettori e contesto numerico.
Non sottraiamo IC separati. Inoltre dose aggiuntiva e decay procedono
insieme: questa campagna non ne separa gli effetti causali.

Per il 30M EPN viene usato il nuovo risultato uniforme **84,4480%**, non
l'84,51% della precedente catena storica della linea 2. La posa 30M coincide
numericamente con la lettura storica, ma non mescoliamo le due valutazioni.

## Valutazione scientifica e priorità

**Il giudizio sul 300M migliora rispetto a 19k.** Allora i due primari erano
irrisolti; al termine della ricetta entrambi favoriscono il 300M. Fermarsi a
19k non descriveva adeguatamente l'endpoint completo. Questo non prova che
qualunque modello grande richieda più passi o che il 300M sia universalmente
superiore: riguarda questa ricetta, questo seme e questi lettori.

Il 300M è ora il riferimento migliore fra i due sui primari naturali misurati,
con un vantaggio contenuto. Non ha risolto il limite della dinamica né
prodotto un salto generale di qualità. Il 30M resta ragionevole come modello
di lavoro per esplorazioni meno costose; le modifiche promettenti possono
essere poi confrontate sul 300M. Una replica con nuovi semi sarebbe utile
prima di sostenere una conclusione generale sullo scaling; non è un lancio
autorizzato da questa lettura. Non propongo di proseguire automaticamente
oltre 49.046 o di scegliere retrospettivamente altri checkpoint.

## Affidabilità e continuità

Gli otto shard contengono 420 fit convergenti; raccolti sei aggregati e
confronto completo. Due verifiche indipendenti locali:

1. Ricalcolati punti e IC di **21 contrasti classificazione** dai conteggi
   per soggetto e **9 contrasti posa** dalle statistiche sufficienti per
   utente, con il bootstrap congelato. Scarto massimo rispettivamente
   8,88×10⁻¹⁶ e zero. Nessun refit o nuova inferenza.
2. **49 controlli** su hash/dimensioni, manifest, sorgenti, piani, aggregati,
   audit, convergenza, supporti e continuità del checkpoint: nessun blocco.

Gli array OOF e predizioni completi non sono locali: la verifica scientifica
qui ricalcola dai conteggi e dalle statistiche raccolte e non pretende di
ricertificare i segnali grezzi. Il comparatore congelato ha eseguito i propri
controlli sugli artefatti originali durante il job.

Il primo job del segmento 2, 65188321, fu annullato senza partire il 23/11.
Il sostituto **65361388**, ID
`SCALING-49046-train-49046-r2-20261126`, ha eseguito i 9.809 update da
39.237 a 49.046 mantenendo la ripresa. Hash finale identico in ricevuta,
archivio e confronto; nessuna selezione di un run alternativo.

Sintesi numerica verificata e pin delle fonti:
`results/infra/scaling_49046_20261118/science_readout_20261203/final_scientific_readout.json`.
Nessun nuovo job, deploy o cambiamento del codice congelato.
