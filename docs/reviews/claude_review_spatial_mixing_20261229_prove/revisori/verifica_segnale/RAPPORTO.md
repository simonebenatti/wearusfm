# Verifica avversaria dei rilievi «ordine» e «maschere» (SPATIAL 46f85e29)

Nessun bloccante. 20 rilievi: 14 confermati, 6 parziali (O-1, O-11, M-3, M-4, M-6, M-7), 0 confutati.

Prove: script dei revisori rieseguiti (`riesegui.out.txt`, `rifatto_*.out.txt`): s1, s2, s3, s4, s6, s7, s9, b2, c_scarto, e_bordi, d_griglia_posa, d_scala, d_c0 con
uscita identica; d_ricetta diversa solo nei secondi; s5 (tre argomenti) stessi numeri, tempi diversi. La riga «s5 codice=1» e' un mio lancio senza argomento.
NON rieseguiti: a_vicini, b_fuga, d_ancore, d_posa (riletti; a_vicini e b_fuga coperti da v1_indip).
Script miei: v1_indip.py, v2_nullo.py, v3_guadagni.py con le rispettive uscite.

## Correzioni
- O-1: la baseline non conta (il passa-banda toglie la costante, scarto 0). Errore 0,79 con sd del log 0,3, cioe' max/min mediano 2,3 su 8 canali. Con il fattore 1,5 di Hyser: 0,03-0,13 (uniforme in log), 0,09-0,43 (due valori estremi).
- O-11: 1,6 GB vale per 32 finestre su un processo; con 4 processi sono 8 per GPU, circa 0,4 GB (deduzione). A macchina meno carica forward 6,40/6,43 s, backward 7,06/7,21 s.
- M-3: 100% in valutazione solo con vicini QC validi; a guadagno -0,3 lo scarto e' 0,082-0,177, peggiore che a +0,3.
- M-4: sui token dopo GELU il denominatore fisso riduce lo scarto solo dello 0,1-7,1% (anello): gravita' da abbassare a ipotesi futura.
- M-6: nella ricetta giocattolo il contrasto cresce piu' della sola scala (0,38-0,62 contro 0,22-0,24).
- M-7: «mai» vale per le maschere, non per i canali QC scartati.

## Non verificato
Header reali GRABMyo; GPU, bf16 su CUDA, DDP; pesi allenati; correlazione reale fra elettrodi; autocorrelazione reale del gradiente del gain; effetto sul MAE.
