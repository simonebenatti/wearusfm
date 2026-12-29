# Verifica avversaria dei rilievi geometria e test (candidato 46f85e29)
Nessun bloccante. 22 rilievi: 15 confermati, 7 parziali, 0 confutati. Le uscite dei sei script di geometria, NaN, invarianti e hash sono state riprodotte identiche (ri_*.out.txt).

Parziali e perche':
- GEO-1: le varianti sono 26, non 25 (v1_geometria.out.txt; 23*200+3*15 = 4.645 lo conferma).
- GEO-4: il fatto e' giusto; la deduzione «determinato soprattutto dagli anelli da 16» non segue. Quota x contrasto a m=1: 0,0368 (16) contro 0,0953 (8). Vale (59,8%) solo con canali indipendenti.
- GEO-7: il 9,3% e' tutto DB10, solo circa il 6,2% ha geometria; «a» e' tanh(a); canale al 5%: 1,2375 / 0,7625 (v2_any_all.out.txt).
- GEO-11 (confermato, gravita da abbassare): vero, ma non riguarda il candidato; build_manifest.py:59 scrive rvq con rvq_status, jepa.py:174-177 cita gli slab su emg2pose.
- T-1: con offset 0 si leggono le prime n righe della tabella impacchettata, non sempre «la geometria del primo».
- T-2: nel training la coda non esiste (window_at, righe 346-350); 07 e 23 non contano li'. Il +1e-9 invece conta: 39 durate su 121 a 200, 1000, 2000 e 5120 Hz (v3_coda.out.txt).
- T-3: il test di ripresa esegue encode() con gain d'anello non nullo, 4 campioni, 16 canali (spia_resume.out.txt, 20 chiamate); manca la verifica dei valori.
- T-5: il mutante 33 cambia il risultato sugli insiemi IMPACCHETTATI se una griglia 4x4 ha 2-4 canali validi (v2_any_all.out.txt); invarianti_sets.py controllava solo insiemi non impacchettati.

Mutanti: i 12 sopravvissuti e 3 uccisi rieseguiti con PYTHONPATH corretto, stessi esiti (ripeti.out.txt).
Non verificato: DDP a due processi, CUDA/bf16, sidecar reali, manifest del training.
