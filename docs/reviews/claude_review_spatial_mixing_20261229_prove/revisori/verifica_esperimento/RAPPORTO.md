# Verifica avversaria dei rilievi «parita» e «scienza» (candidato 46f85e29)

Rieseguiti tutti gli script dei due revisori (tranne g_amp e il test di ripresa): uscite uguali salvo orari, tempi e percorsi (`r_*.out.txt`).
Prove mie: `v1_indipendente` (geometria, vicini, AdamW, maschere, GELU) e `v2_c0_fra_checkout` (C0 su tre codici).

## Esito
Nessun rilievo confutato. Parziali: P-3, S-5, S-7, S-9, S-10, S-13. Tutti gli altri confermati, con precisazioni.
- P-1 e S-2 sono lo stesso punto: C0 si ferma a 39.237. Restano 9.809 passi, circa 10,8 GPU-ore (0,990 s x 4 GPU). Decisione, non difetto.
- S-1: criteri da congelare. Le regole b684ed12 sono una specifica GPT «da sottoporre a review e firma», non regole firmate; hanno anche la voce
  «piccolo con direzione risolta», da riprendere.
- P-3/S-7: la somma dei lr non e' un tetto. Con gradiente crescente AdamW arriva a 0,012-0,015 a 544 passi e 0,014-0,017 a 576. Resta molto piccolo.
- S-9: T25-L contro T100-L (+0,157, IC sopra zero) e' una differenza fra trattamenti risolta, non rumore. Il rumore fra semi resta ignoto.
- S-10: la perdita non usa il teacher (peso JEPA 0). Il punto e' training mascherato contro valutazione completa, divario gia' presente in C0:
  0,190 a t=0, 0,232 a t=-0,5, 0,215 a t=+0,5 (un segnale sintetico, una maschera).
- S-13: il confronto log-quadratico era contro il tokenizer LINEARE, non contro GELU.
- S-4 regge con 10 volte i dati: R2 0,68-0,90; col solo canale proprio 0,04-0,60.

## Nuovi
- V-1 (consigliato): ordine dei 16 canali del bracciale Meta «Non trovato» (fatto n. 20). L'anello e' costruito dall'indice di colonna. Il filtro sulla posa
  presuppone che indici contigui siano elettrodi contigui. Controllo CPU sul train prima della spesa.
- V-2 (consigliato): il conto scade il 07/01/2027; SPATIAL chiede circa 13,5 h di solo calcolo, piu' code, C0 e pacchetto operativo.
- V-3 (positivo): C0 e' uguale bit per bit su codice di deploy a18fe524, base e candidato (inizializzazione, encode, gradienti; CPU, sintetico).
