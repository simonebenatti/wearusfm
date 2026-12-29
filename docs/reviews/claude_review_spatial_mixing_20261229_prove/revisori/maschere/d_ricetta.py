import d_incentivi as I, time
print("GIOCATTOLO: anello 16, 8 sorgenti, modo comune, 400 Hz, dim 32, 650 passi, lr gain 5e-3 senza weight decay; pesi delle perdite della ricetta. Obiettivo: ricetta")
print("tanh(gain anello) a 1/4, 1/2, 3/4, fine; [ancore x0,2 mascherato, posa mascherato, posa a ingresso completo, posa costante]")
for s in (0,1,2):
    t=time.time(); tr,r=I.prova("ricetta",1.,.5,s,650); print("ricetta seme",s,tr,r.round(3),f"{time.time()-t:.0f} s",flush=True)
