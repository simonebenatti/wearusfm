import d_incentivi as I
print("GIOCATTOLO, stessa ricetta SENZA filtro (C0)")
for s in (0,1,2): print("C0 seme",s,I.prova("ricetta",1.,.5,s,650,mix=False)[1].round(3),flush=True)
