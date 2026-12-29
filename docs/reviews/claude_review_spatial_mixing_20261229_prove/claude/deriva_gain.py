"""Review SPATIAL (Claude, 29/12/2026): dove arriva il coefficiente del filtro con AdamW e la schedule della ricetta,
in funzione del rapporto fra media e deviazione del suo gradiente per passo. Solo numpy, nessun dato, nessun modello.

Il gradiente di ogni passo e' media + rumore gaussiano di deviazione 1 (AdamW normalizza la scala), con autocorrelazione rho fra passi.
La statistica del gradiente e' tenuta costante lungo il training: e' un'approssimazione, perche' nel training vero il gradiente cambia
quando il coefficiente si muove e quando cambiano gli altri pesi. Serve a tradurre una misura (media/deviazione) in un ordine di grandezza.
"""
import math
import numpy as np

LR, WARMUP, TOTAL, DECAY_START, WD = 1e-4, 1962, 49046, 39237, 0.05   # results/infra/spatial_mixing_20261227/config_49046.json
B1, B2, EPS = 0.9, 0.999, 1e-8                                       # default di torch.optim.AdamW (run.py:1451 non li cambia)
LETTURE = (5000, 19618, 39237, 49046)
CAMMINI = 2000


def lr_at(step):   # copia di training/run.py:883-892
    v = LR * min(1.0, (step + 1) / max(1, WARMUP))
    if step >= DECAY_START:
        v *= max(0.0, 1.0 - (step - DECAY_START) / max(1, TOTAL - DECAY_START))
    return v


def simula(snr, rho, seme):
    rng = np.random.default_rng(seme)
    a = np.zeros(CAMMINI); m = np.zeros(CAMMINI); v = np.zeros(CAMMINI)
    rumore = rng.standard_normal(CAMMINI)
    esiti = {}
    for step in range(TOTAL):
        if rho:
            rumore = rho * rumore + math.sqrt(1 - rho * rho) * rng.standard_normal(CAMMINI)
        else:
            rumore = rng.standard_normal(CAMMINI)
        g = -snr + rumore            # media negativa: la discesa porta il coefficiente verso valori positivi
        m = B1 * m + (1 - B1) * g
        v = B2 * v + (1 - B2) * g * g
        lr = lr_at(step)
        a = a - lr * WD * a - lr * (m / (1 - B1 ** (step + 1))) / (np.sqrt(v / (1 - B2 ** (step + 1))) + EPS)
        if step + 1 in LETTURE:
            esiti[step + 1] = np.tanh(a).copy()
    return esiti


print("tanh(a) dopo N aggiornamenti: mediana [5%; 95%] su", CAMMINI, "cammini; media/dev = rapporto fra media e deviazione del gradiente per passo")
for rho in (0.0, 0.5, 0.9):
    print(f"\nautocorrelazione del rumore fra passi {rho}")
    for snr in (0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2):
        e = simula(snr, rho, 20261229)
        riga = "  ".join(f"{n}: {np.median(e[n]):+.3f} [{np.quantile(e[n], 0.05):+.3f}; {np.quantile(e[n], 0.95):+.3f}]" for n in LETTURE)
        nullo = f"  |tanh| 99%: {np.quantile(np.abs(e[19618]), 0.99):.3f} / {np.quantile(np.abs(e[49046]), 0.99):.3f}" if snr == 0 else ""
        print(f"  media/dev {snr:<5} {riga}{nullo}")
