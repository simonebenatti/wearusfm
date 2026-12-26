# Forma delle attese: per ora dell'orologio (ora ricostruita dalle somme), durate tipiche, distanza fra attese, pause senza record
import csv
from datetime import datetime, timedelta
import numpy as np
D = "/Users/simonebenatti/wearusfm_local/linea3_20261226/raccolta/"
r = [x for x in csv.DictReader(open(D + "tempi_c0_39237.tsv"), delimiter="\t") if int(x["step"]) >= 19619]
s = np.array([int(x["step"]) for x in r]); d = np.array([float(x["t_data_s"]) for x in r]); a = np.array([float(x["t_data_s_mean"]) for x in r]); t = np.array([float(x["t_step_s"]) for x in r])
t0 = datetime(2026, 12, 17, 1, 5, 19) - timedelta(seconds=59.752)   # inizio passo 19.619: al piu' tardi (i file del passo sono scritti dopo l'attesa dati)
last = datetime(2026, 12, 17, 10, 0, 2)
gap = (last - t0).total_seconds() - t.sum(); n_ev = sum(1 for x in s if x % 500 == 0)
print("inizio passo 19.619 fra", (t0 - timedelta(seconds=5.3)).strftime("%H:%M:%S"), "e", t0.strftime("%H:%M:%S"))
print("pause senza record fra il primo e l'ultimo record: %.0f-%.0f s in tutto; passi con valutazione e salvataggio: %d; media %.1f s" % (gap, gap + 5.3, n_ev, gap / n_ev))
pause = gap / n_ev; clock = []; now = t0
for x, y in zip(s, t):
    now += timedelta(seconds=float(y)); clock.append(now)
    if x % 500 == 0: now += timedelta(seconds=pause)
print("ora ricostruita dell'ultimo record:", clock[-1].strftime("%H:%M:%S"))
print("ora | passi | s/passo | attesa max tot (s) | attesa media per rango (s) | n>10 s | max")
for h in range(1, 11):
    m = np.array([c.hour == h for c in clock])
    if m.any(): print("%02d  | %5d | %.2f | %6.0f | %6.0f | %3d | %.0f" % (h, m.sum(), t[m].mean(), d[m].sum(), a[m].sum(), (d[m] > 10).sum(), d[m].max()))
w = d[d > 1]; e = [1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60, 120, 400]
print("durate delle attese > 1 s:", {("%g-%g" % (e[i], e[i + 1])): int(((w >= e[i]) & (w < e[i + 1])).sum()) for i in range(len(e) - 1)})
i = np.where(d > 1)[0]; q = np.diff(s[i]); print("passi fra due attese > 1 s: mediana", np.median(q), "| resto modulo 6 della distanza:", np.bincount(q % 6, minlength=6).tolist())
sole = (d > 1) & (a / d < 0.30); print("attese > 1 s di un solo rango (media/max < 0,30):", int(sole.sum()), "su", int((d > 1).sum()), "| secondi:", round(d[sole].sum()), "su", round(d[d > 1].sum()))
print("quota del tempo registrato spesa in attesa:", round(d.sum() / t.sum(), 4), "| resto per passo", round((t - d).mean(), 4), "| proiezione senza attese per 19.619 passi (h):", round((t - d).mean() * 19619 / 3600, 2))
print("orologio per passo, valutazioni comprese:", round((last - t0).total_seconds() / len(s), 4))
