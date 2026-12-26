# Quanto accorcerebbe le attese una coda di batch piu' lunga (prefetch_factor; oggi quello predefinito, 2 = 12 batch per rango).
# Ogni attesa registrata si assegna a un rango a caso (nei record c'e' solo il massimo, e quasi sempre aspetta un rango solo). Ogni rango ha
# una scorta extra di k batch, che si consuma con le sue attese e si ricostituisce di g batch per passo. g non e' misurato: si prova un ventaglio.
import csv
import numpy as np
D = "/Users/simonebenatti/wearusfm_local/linea3_20261226/raccolta/"
r = [x for x in csv.DictReader(open(D + "tempi_c0_39237.tsv"), delimiter="\t") if int(x["step"]) >= 19619]
d = np.array([float(x["t_data_s"]) for x in r]); t = np.array([float(x["t_step_s"]) for x in r]); base = float((t - d).mean()); n = len(d)
print("passo senza attese %.4f s; attese registrate %.0f s; passi %d" % (base, d.sum(), n))
for pf in (4, 8):
    k = 6 * (pf - 2)
    for g in (0.25, 0.5, 1.0):
        res = []
        for seed in range(10):
            who = np.random.default_rng(seed).integers(0, 4, n); scorta = np.full(4, float(k)); resto = 0.0
            for i in range(n):
                if d[i] > 0.1:
                    u = min(d[i] / base, scorta[who[i]]); scorta[who[i]] -= u; resto += d[i] - u * base
                else: resto += d[i]
                scorta = np.minimum(float(k), scorta + g)
            res.append(resto)
        m = float(np.mean(res)); print("prefetch_factor %d, ricarica %.2f batch/passo: attese residue %6.0f s (da %.0f a %.0f sui 10 semi), %.2f s per passo, 19.619 passi in %.1f h" % (pf, g, m, min(res), max(res), base + m / n, (base + m / n) * 19619 / 3600))
