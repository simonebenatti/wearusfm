# Voci dell'archivio (generato da `tabella_voci.py`, non modificare a mano)

Sorgente: `/leonardo_scratch/large/userexternal/sbenatti/<cartella>`. Destinazione: `/leonardo_work/IscrB_WearUsFM/wearusfm_runs/archivio_scratch_20261216/<cartella>` (stesso percorso relativo).
Il file unico `data/processed/emg2pose_pose/pose_stats.json` (7.377 byte, sha256 fissato) va in
`/leonardo_work/IscrB_WearUsFM/wearusfm_runs/results/storage_archive_20261216/ingressi_congelati/pose_stats.json`.

Regole: `contorno` = ogni file tranne `data_int16.npy` e `pose_200hz_f16.npy` (in emg2pose_pose anche `pose_stats.json`, che e' il file unico); `tutti` = ogni file; `scelti` = ogni file che non finisce in `.pt`, piu' i `.pt` di `KEEP_PT`.

GiB da copiare secondo quanti gemelli e doppi sha256 conferma: A = 7 gemelli, B = 11 gemelli, C = 11 gemelli e 5 doppi.

| # | Voce | Cartella sotto le due radici | Regola | File | Byte | GiB scelti | .pt scelti | GiB da copiare A / B / C |
|---:|---|---|---|---:|---:|---:|---:|---|
| 1 | `contorno_emg2pose_pose` | `data/processed/emg2pose_pose` | contorno | 50506 | 460124280 | 0.429 | 0 | 0.43 / 0.43 / 0.43 |
| 2 | `contorno_emg2pose` | `data/processed/emg2pose` | contorno | 25829 | 458879909 | 0.427 | 0 | 0.43 / 0.43 / 0.43 |
| 3 | `contorno_emg2qwerty` | `data/processed/emg2qwerty` | contorno | 3419 | 517078584 | 0.482 | 0 | 0.48 / 0.48 / 0.48 |
| 4 | `contorno_hyser` | `data/processed/hyser` | contorno | 325 | 63643093 | 0.059 | 0 | 0.06 / 0.06 / 0.06 |
| 5 | `contorno_ninapro_db3` | `data/processed/ninapro_db3` | contorno | 23 | 1750054 | 0.002 | 0 | 0.00 / 0.00 / 0.00 |
| 6 | `contorno_ninapro_db4` | `data/processed/ninapro_db4` | contorno | 25 | 1747898 | 0.002 | 0 | 0.00 / 0.00 / 0.00 |
| 7 | `contorno_ninapro_db8` | `data/processed/ninapro_db8` | contorno | 33 | 2106747 | 0.002 | 0 | 0.00 / 0.00 / 0.00 |
| 8 | `contorno_ninapro_db2` | `data/processed/ninapro_db2` | contorno | 80 | 6485195 | 0.006 | 0 | 0.01 / 0.01 / 0.01 |
| 9 | `contorno_ninapro_db6` | `data/processed/ninapro_db6` | contorno | 200 | 8834448 | 0.008 | 0 | 0.01 / 0.01 / 0.01 |
| 10 | `contorno_ninapro_db7` | `data/processed/ninapro_db7` | contorno | 44 | 2959391 | 0.003 | 0 | 0.00 / 0.00 / 0.00 |
| 11 | `contorno_ninapro_db10` | `data/processed/ninapro_db10` | contorno | 90 | 39933738 | 0.037 | 0 | 0.04 / 0.04 / 0.04 |
| 12 | `contorno_kaifosh` | `data/processed/kaifosh` | contorno | 100 | 2007093 | 0.002 | 0 | 0.00 / 0.00 / 0.00 |
| 13 | `contorno_zhang2026` | `data/processed/zhang2026` | contorno | 734 | 2515983 | 0.002 | 0 | 0.00 / 0.00 / 0.00 |
| 14 | `logs` | `wearusfm_runs/logs` | tutti | 6 | 516981 | 0.000 | 0 | 0.00 / 0.00 / 0.00 |
| 15 | `pose_temponet_diag_20261123` | `wearusfm_runs/results/pose_temponet_diag_20261123` | tutti | 33 | 39659839 | 0.037 | 0 | 0.04 / 0.04 / 0.04 |
| 16 | `rami_diagnostica_20261021` | `wearusfm_runs/rami_diagnostica_20261021` | tutti | 33 | 67798987 | 0.063 | 0 | 0.06 / 0.06 / 0.06 |
| 17 | `baseline_td_20261023` | `wearusfm_runs/baseline_td_20261023` | tutti | 11 | 57561386 | 0.054 | 0 | 0.05 / 0.05 / 0.05 |
| 18 | `pilot_posa` | `wearusfm_runs/runs/pilot_posa` | scelti | 38 | 2343439182 | 2.182 | 5 | 2.18 / 2.18 / 2.18 |
| 19 | `consolidation_20261104` | `wearusfm_runs/runs/consolidation_20261104` | scelti | 14 | 1886559994 | 1.757 | 4 | 0.49 / 0.06 / 0.06 |
| 20 | `scaling_300m_20261104` | `wearusfm_runs/runs/scaling_300m_20261104` | scelti | 40 | 18748962628 | 17.461 | 4 | 13.11 / 8.76 / 4.40 |
| 21 | `scaling_49046_20261118` | `wearusfm_runs/runs/scaling_49046_20261118` | scelti | 24 | 18766025656 | 17.477 | 4 | 8.77 / 0.07 / 0.07 |
| 22 | `tokenizer_20261103` | `wearusfm_runs/runs/tokenizer_20261103` | scelti | 36 | 4229262185 | 3.939 | 9 | 3.52 / 3.52 / 2.25 |
| 23 | `logsquare_20261105` | `wearusfm_runs/runs/logsquare_20261105` | scelti | 12 | 1411103070 | 1.314 | 3 | 1.31 / 1.31 / 0.89 |
| 24 | `pilot_obiettivi` | `wearusfm_runs/runs/pilot_obiettivi` | scelti | 56 | 5619107397 | 5.233 | 12 | 5.23 / 5.23 / 5.23 |
| 25 | `w1arm` | `wearusfm_runs/runs/w1arm` | scelti | 38 | 3038952093 | 2.830 | 6 | 2.83 / 2.83 / 2.83 |
| 26 | `step1_ab_0810` | `wearusfm_runs/runs/step1_ab_0810` | scelti | 24 | 1831026389 | 1.705 | 4 | 1.71 / 1.71 / 1.71 |
| 27 | `sanity_0410` | `wearusfm_runs/runs/sanity_0410` | scelti | 4 | 510298159 | 0.475 | 1 | 0.48 / 0.48 / 0.48 |
| 28 | `w1cal` | `wearusfm_runs/runs/w1cal` | scelti | 41 | 116223842 | 0.108 | 0 | 0.11 / 0.11 / 0.11 |
| 29 | `infra1_ddp_1210` | `wearusfm_runs/runs/infra1_ddp_1210` | scelti | 3 | 257398 | 0.000 | 0 | 0.00 / 0.00 / 0.00 |
| 30 | `pilot_obiettivi_collaudo` | `wearusfm_runs/runs/pilot_obiettivi_collaudo` | scelti | 10 | 2094398 | 0.002 | 0 | 0.00 / 0.00 / 0.00 |
| 31 | `pilot_posa_collaudo` | `wearusfm_runs/runs/pilot_posa_collaudo` | scelti | 7 | 1105951 | 0.001 | 0 | 0.00 / 0.00 / 0.00 |
| 32 | `rvq_diag_channel_0410` | `wearusfm_runs/runs/rvq_diag_channel_0410` | scelti | 3 | 454228 | 0.000 | 0 | 0.00 / 0.00 / 0.00 |
| 33 | `step1_smoke_0710` | `wearusfm_runs/runs/step1_smoke_0710` | scelti | 3 | 177593 | 0.000 | 0 | 0.00 / 0.00 / 0.00 |
| 34 | `w1_collaudo_0710` | `wearusfm_runs/runs/w1_collaudo_0710` | scelti | 3 | 454605 | 0.000 | 0 | 0.00 / 0.00 / 0.00 |
| 35 | `w1_psd_0710` | `wearusfm_runs/runs/w1_psd_0710` | scelti | 3 | 455570 | 0.000 | 0 | 0.00 / 0.00 / 0.00 |
| 36 | `w1arm_collaudo` | `wearusfm_runs/runs/w1arm_collaudo` | scelti | 10 | 2083607 | 0.002 | 0 | 0.00 / 0.00 / 0.00 |
| 37 | `w1gd_1410` | `wearusfm_runs/runs/w1gd_1410` | scelti | 18 | 1798513 | 0.002 | 0 | 0.00 / 0.00 / 0.00 |
| 38 | `w1pf_1510` | `wearusfm_runs/runs/w1pf_1510` | scelti | 9 | 1095120 | 0.001 | 0 | 0.00 / 0.00 / 0.00 |
| 39 | `w1cat_1510` | `wearusfm_runs/runs/w1cat_1510` | scelti | 9 | 909460023 | 0.847 | 2 | 0.85 / 0.85 / 0.85 |
| | **Totale** | | | **81896** | **61154001207** | **56.954** | **54** | **42.20 / 28.72 / 22.68** |
