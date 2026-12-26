# Orari ricostruiti: i record non hanno l'ora, quindi si ancorano ai file scritti dal rango 0 (mtime) e alle somme di t_step_s.
import csv
from datetime import datetime, timedelta
import numpy as np
D = "/Users/simonebenatti/wearusfm_local/linea3_20261226/raccolta/"
rows = list(csv.DictReader(open(D + "tempi_c0_39237.tsv"), delimiter="\t"))
step = np.array([int(r["step"]) for r in rows]); data = np.array([float(r["t_data_s"]) for r in rows]); mean = np.array([float(r["t_data_s_mean"]) for r in rows]); tot = np.array([float(r["t_step_s"]) for r in rows])
T = lambda s: datetime.strptime("2026-12-17 " + s, "%Y-%m-%d %H:%M:%S")
S = lambda a, b: float(tot[(step >= a) & (step <= b)].sum())
print("== ancore (mtime dei file)")
last = T("10:00:02")          # metrics.jsonl: ultimo record, passo 33.416
line = T("09:59:18")          # .out: riga del passo 33.400
ck = T("09:21:29")            # checkpoint.pt: passo 33.000
print("33.001-33.416: somma t_step", round(S(33001, 33416), 1), "s; orologio dal checkpoint", (last - ck).total_seconds(), "s")
print("33.401-33.416: somma t_step", round(S(33401, 33416), 1), "s; orologio dalla riga di log", (last - line).total_seconds(), "s")
start = T("01:05:19")         # ddp_layout.step0019619: scritto dentro il passo 19.619, dopo l'attesa dei dati
print("19.619-33.416: somma t_step", round(S(19619, 33416), 1), "s; orologio dai file del passo 19.619 all'ultimo record", (last - start).total_seconds(), "s")
print("  passo 19.619: t_step", round(tot[step == 19619][0], 2), "t_data", round(data[step == 19619][0], 2))
n_eval = len([s for s in range(20000, 33417, 500)])
print("  valutazioni ogni 500 passi nel tratto nuovo:", n_eval)
print("== ultimi 100 passi: passo t_data_max t_data_media t_step ora_fine_ricostruita (all'indietro dal 10:00:02)")
end = last; ends = {}
for s, t in zip(step[::-1], tot[::-1]):
    ends[s] = end; end = end - timedelta(seconds=float(t))
    if s <= 33001: break
for s, d, a, t in zip(step, data, mean, tot):
    if s >= 33317 and (d > 1 or s >= 33405): print(s, round(d, 2), round(a, 2), round(t, 2), ends[s].strftime("%H:%M:%S"))
m = (step >= 33377) & (step <= 33416)
print("33.377-33.416: passi", int(m.sum()), "attese > 1 s:", int((data[m] > 1).sum()), "max", round(data[m].max(), 2))
print("== watchdog: 10:10:53,622 (torchrun vede i processi chiusi; li controlla ogni 5 s, r12_torchrun) meno la durata")
for r, ms in ((1, 642984), (3, 642946), (2, 642720)):
    fine = T("10:10:53") + timedelta(milliseconds=622); a = fine - timedelta(milliseconds=ms); b = a - timedelta(seconds=5)
    print("rango", r, "partenza fra", b.strftime("%H:%M:%S.%f")[:-3], "e", a.strftime("%H:%M:%S.%f")[:-3])
print("ritardo oltre i 600 s:", [round(ms / 1000 - 600, 2) for ms in (642984, 642946, 642720)])
print("== rapporto media/max delle attese oltre 1 s nel tratto nuovo")
w = (step >= 19619) & (data > 1); q = mean[w] / data[w]
print("n", int(w.sum()), "mediana", round(float(np.median(q)), 3), "quota con rapporto < 0,30:", round(float((q < 0.30).mean()), 3), "0,30-0,55:", round(float(((q >= .30) & (q < .55)).mean()), 3), ">= 0,55:", round(float((q >= .55).mean()), 3))
w = (step >= 19619) & (data > 10); q = mean[w] / data[w]
print("oltre 10 s: n", int(w.sum()), "mediana", round(float(np.median(q)), 3), "< 0,30:", round(float((q < 0.30).mean()), 3))
