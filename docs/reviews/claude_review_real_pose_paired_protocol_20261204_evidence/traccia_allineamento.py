"""Traccia di una finestra fuori griglia con un blocco di posa invalido, per la review del protocollo appaiato sulla posa reale (04/12/2026).

Usa il codice VERO delle due parti, estratto da git in una cartella esterna (argomento 1):
- `pose_targets_288d7960.py`      = `git show 288d7960:src/wearusfm/data/pose_targets.py`      (bersaglio per patch del FM);
- `emg2pose_regression_0c19c4b.py` = `git show 0c19c4bc:src/wearusfm/harness/emg2pose_regression.py` (geometria del training di TEMPONet).

Dati finti: nessun dato di emg2pose. Solo numpy.
Uso: python traccia_allineamento.py <cartella con i due moduli estratti>
"""
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, sys.argv[1])
import emg2pose_regression_0c19c4b as R  # noqa: E402
import pose_targets_288d7960 as PT  # noqa: E402

FS, PATCH_MS, N_PATCH, CROP = 2000.0, 25.0, 160, 6
N_SAMPLES = 40_000
N_BLOCKS = N_SAMPLES // PT.BLOCK
ZERO, ONE = np.zeros(20, dtype=np.float32), np.ones(20, dtype=np.float32)


def fm_patch_blocks(s, valid, with_square=False):
    """Per ogni patch, che cosa media `window_pose`: lo ricavo dal codice vero con un bersaglio che vale j nel giunto 0 e j^2 nel giunto 1.
    Il solo giunto lineare non basta: togliere il blocco CENTRALE di cinque lascia la media di j invariata (vedi la sezione 4); la media di j^2 no."""
    blocks = np.zeros((N_BLOCKS, 20), dtype=np.float64)
    blocks[:, 0] = np.arange(N_BLOCKS)
    blocks[:, 1] = np.arange(N_BLOCKS, dtype=np.float64) ** 2
    win = SimpleNamespace(start=s, n_patches=N_PATCH, trial=None)
    target, mask = PT.window_pose(blocks, valid, win, FS, PATCH_MS, ZERO, ONE)
    if with_square:
        return target[:, 0].astype(np.float64), mask[:, 0], target[:, 1].astype(np.float64)
    return target[:, 0].astype(np.float64), mask[:, 0]


def expected_blocks(s, p, valid):
    lo, hi = s + 50 * p, s + 50 * (p + 1)
    return [j for j in range(N_BLOCKS) if lo <= 10 * j + 5 < hi and valid[j]]


print("== 1. Esempio del protocollo: s = 7, p = 6, blocco j = 33 invalido ==")
valid = np.ones(N_BLOCKS, dtype=bool)
valid[33] = False
s, p = 7, 6
bounds = PT.patch_bounds(N_PATCH, PATCH_MS, FS) + s
print("intervallo della patch 6:", [int(bounds[p]), int(bounds[p + 1])], "(semiaperto)")
allv = np.ones(N_BLOCKS, dtype=bool)
print("blocchi col centro nella patch, tutti validi:", expected_blocks(s, p, allv), "centri", [10 * j + 5 for j in expected_blocks(s, p, allv)],
      "fini", [10 * j + 9 for j in expected_blocks(s, p, allv)])
js = expected_blocks(s, p, valid)
print("dopo l'invalidazione di j = 33:", js, "fini", [10 * j + 9 for j in js])
t, m, t2 = fm_patch_blocks(s, valid, with_square=True)
print("bersaglio del FM (codice vero) nella patch 6, giunto che vale j:", float(t[p]), "| atteso media di", js, "=", float(np.mean(js)), "| maschera", bool(m[p]))
all5 = expected_blocks(s, p, allv)
print("  ma anche la media di tutti e cinque", all5, "vale", float(np.mean(all5)), ": il giunto lineare non distingue se j = 33 e' stato escluso")
print("giunto che vale j^2 (codice vero):", float(t2[p]), "| atteso senza j = 33:", float(np.mean(np.square(js))), "| con j = 33 incluso sarebbe:",
      float(np.mean(np.square(all5))))
assert m[p] and abs(t[p] - np.mean(js)) < 1e-6
assert abs(t2[p] - np.mean(np.square(js))) < 1e-3 and abs(t2[p] - np.mean(np.square(all5))) > 0.25
tb = R.train_blocks(valid, N_SAMPLES, stride_blocks=1)
print("regola del training di TEMPONet (codice vero, passo 1): j = 31, 32, 34, 35 ammessi?", [int(j) in set(tb.tolist()) for j in (31, 32, 34, 35)],
      "| j = 33 ammesso?", 33 in set(tb.tolist()))
print("fine della finestra d'ingresso per j =", js, "->", R.block_end(np.array(js)).tolist(), "| ingresso EMG[e-255 : e+1], primo campione", (R.block_end(np.array(js)) - R.CONTEXT).tolist())
print("costanti del training: WINDOW", R.WINDOW, "CONTEXT", R.CONTEXT, "BLOCK", R.BLOCK, "TRAIN_STRIDE_BLOCKS", R.TRAIN_STRIDE_BLOCKS)

print()
print("== 2. Tutti gli sfasamenti s = 0..49 (piu' due inizi qualunque: 12.345 e 23.457), tutte le patch del crop 6..153, con il codice vero del FM ==")
rng = np.random.default_rng(20261204)
worst_first, worst_last, counts, mismatch = 10**9, -10**9, set(), 0
for s in list(range(50)) + [12_345, 23_457]:
    valid = rng.random(N_BLOCKS) > 0.15  # 15% di blocchi invalidi
    t, m, t2 = fm_patch_blocks(s, valid, with_square=True)
    for p in range(CROP, N_PATCH - CROP):
        js_all = expected_blocks(s, p, allv)
        counts.add(len(js_all))
        js = [j for j in js_all if valid[j]]
        # j lineare e j^2 insieme: il secondo vede anche l'inclusione di un blocco invalido centrale (tolleranza 2 su valori fino a 1e7 in float32).
        if (len(js) > 0) != bool(m[p]) or (js and (abs(t[p] - np.mean(js)) > 1e-3 or abs(t2[p] - np.mean(np.square(js))) > 2.0)):
            mismatch += 1
        for j in js_all:
            e = 10 * j + 9
            worst_first = min(worst_first, e - 255 - s)          # >= 0: la storia non esce prima dell'inizio della finestra
            worst_last = max(worst_last, e - (s + 8000 - 1))     # <= 0: l'ultimo campione letto sta nella finestra
print("centri per patch (insieme dei conteggi osservati):", sorted(counts))
print("patch in cui la regola «centro 10j+5 nella patch» NON riproduce bersaglio o maschera del codice vero:", mismatch)
print("margine minimo fra il primo campione letto da TEMPONet e l'inizio della finestra (campioni):", worst_first)
print("margine massimo fra l'ultimo campione letto e l'ultimo campione della finestra (campioni, <= 0 = dentro):", worst_last)
assert mismatch == 0 and worst_first >= 0 and worst_last <= 0 and counts == {5}

print()
print("== 3. Uno sfasamento del solo ramo TEMPONet: che cosa lo vede ==")
# EMG finto che codifica l'indice assoluto del campione; «rete» finta che restituisce l'indice dell'ultimo campione dell'ingresso.
s = 7
valid = np.ones(N_BLOCKS, dtype=bool)
valid[33] = False
index_emg = np.arange(N_SAMPLES, dtype=np.int64)


def adapter(shift_samples):
    """Predizione per patch = media, sui blocchi validi della patch, dell'uscita della rete finta; la finestra finisce in 10j+9+shift."""
    out = np.full(N_PATCH, np.nan)
    for p in range(CROP, N_PATCH - CROP):
        js = expected_blocks(s, p, valid)
        if js:
            ends = [10 * j + 9 + shift_samples for j in js]
            out[p] = np.mean([index_emg[e - 255:e + 1][-1] for e in ends])
    return out


oracle = np.full(N_PATCH, np.nan)
for p in range(CROP, N_PATCH - CROP):
    js = expected_blocks(s, p, valid)
    if js:
        oracle[p] = np.mean([10 * j + 9 for j in js])
for shift in (0, 10, -4, 50):
    d = np.nanmax(np.abs(adapter(shift) - oracle))
    print(f"spostamento della fine di {shift:+d} campioni: scarto massimo dall'oracolo sugli indici = {d:g} ->", "passa" if d == 0 else "RIFIUTATO")

# Lo stesso spostamento visto dai punteggi: predittore perfetto di una posa liscia, letto con la fine spostata.
print()
print("Lo stesso spostamento visto da E_dyn (posa finta = somma di sinusoidi a 0,5, 1 e 2 Hz, predittore perfetto ma spostato):")
tt = (np.arange(N_BLOCKS) * 10 + 4.5) / FS
pose = np.sin(2 * np.pi * 0.5 * tt) + 0.6 * np.sin(2 * np.pi * 1.0 * tt + 1.0) + 0.3 * np.sin(2 * np.pi * 2.0 * tt + 2.0)
allv = np.ones(N_BLOCKS, dtype=bool)
for shift_blocks in (1, 2, 5, 10, 20):
    num = den = 0.0
    for s0 in range(1000, 30_000, 8000):
        y, yh = [], []
        for p in range(CROP, N_PATCH - CROP):
            js = np.array(expected_blocks(s0, p, allv))
            y.append(pose[js].mean())
            yh.append(pose[js + shift_blocks].mean())
        y, yh = np.array(y), np.array(yh)
        num += (((yh - yh.mean()) - (y - y.mean())) ** 2).sum()
        den += ((y - y.mean()) ** 2).sum()
    print(f"  spostamento di {shift_blocks:2d} blocchi ({shift_blocks * 5:3d} ms): E_dyn del predittore perfetto spostato = {num / den:.5f}")
print(f"Ordine di grandezza: il 2% di un E_dyn di 0,7786 vale {0.02 * 0.7786289843513977:.4f} in valore assoluto.")
print("Lettura (solo per questo predittore finto e perfetto): uno o due blocchi di spostamento aggiungono a E_dyn meno di 0,003; circa cinque blocchi")
print("(25 ms) aggiungono quanto la soglia. I numeri storici del FM non vedono nessuno di questi spostamenti, perche' riguardano l'altro ramo; li vede")
print("una prova sugli indici che passa per il percorso vero di lettura dell'EMG.")

print()
print("== 4. L'esempio del protocollo (blocco CENTRALE invalido) con un oracolo lineare sugli indici ==")
# Adattatore sbagliato: media anche il blocco invalido. Oracolo corretto: media delle fini 10j+9 dei soli blocchi validi.


def patch_mean_of_ends(s0, p0, valid0, include_invalid):
    js0 = expected_blocks(s0, p0, np.ones(N_BLOCKS, dtype=bool) if include_invalid else valid0)
    return float(np.mean([10 * j + 9 for j in js0])), float(np.mean([(10 * j + 9) ** 2 for j in js0]))


for bad in (33, 31):
    v = np.ones(N_BLOCKS, dtype=bool)
    v[bad] = False
    right, right2 = patch_mean_of_ends(7, 6, v, include_invalid=False)
    wrong, wrong2 = patch_mean_of_ends(7, 6, v, include_invalid=True)
    print(f"s = 7, p = 6, blocco invalido j = {bad}: media delle fini corretta {right:g}, con il blocco invalido incluso per errore {wrong:g} ->",
          "NON distinguibile" if right == wrong else "distinguibile", "| media dei quadrati delle fini:", right2, "contro", wrong2, "->",
          "NON distinguibile" if right2 == wrong2 else "distinguibile")
print("Quindi: con il blocco centrale invalido un oracolo lineare (indice, o qualunque codice lineare in j) lascia passare l'inclusione del blocco")
print("invalido; serve un blocco invalido non centrale oppure un codice non lineare, oppure il confronto di somma e conteggio.")
