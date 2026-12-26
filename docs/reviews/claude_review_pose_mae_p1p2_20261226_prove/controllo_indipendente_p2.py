"""Reimplementazione indipendente (Claude, 26/12) di oracolo, B tra sessioni, C e IC, confrontata con p2.analyze su dati sintetici."""
import sys
import numpy as np

sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + "/src")
from scripts.pose_mae import p2

rng = np.random.default_rng(7)
J, T = 20, 160
rows, ys, fms, vals = [], [], [], []
for u in range(15):
    for side in ("left", "right"):
        for s in range(3):
            level = rng.normal(0, 6, J)                    # scarto per utente-polso-sessione
            for rec in range(2):
                for w in range(4):
                    y = rng.normal(0, 20, (T, J)).cumsum(axis=0) * 0.05
                    fm = y - level - rng.normal(0, 3, (T, J))
                    v = np.ones(T, bool)
                    if rng.random() < 0.3:
                        v[rng.integers(0, T, rng.integers(1, 40))] = False
                    rows.append(dict(user=f"u{u:02d}", side=side, session=f"s{2 - s}", stem=f"u{u}{side}s{s}r{rec}",
                                     start=8000 * w, recording=0))
                    ys.append(np.where(v[:, None], y, np.nan)); fms.append(np.where(v[:, None], fm, np.nan)); vals.append(v)
panel = dict(rows=rows, valid=np.array(vals), y=np.array(ys), fm=np.array(fms))
out = p2.analyze(panel)

C = slice(6, 154)
valid, y, fm = panel["valid"][:, C], panel["y"][:, C], panel["fm"][:, C]
res = y - fm
users = sorted({r["user"] for r in rows})
uidx = {u: [i for i, r in enumerate(rows) if r["user"] == u] for u in users}

def boot(vals):
    vals = np.asarray(vals); n = len(vals)
    idx = np.random.default_rng(20261221).integers(n, size=(10_000, n))
    return np.percentile(vals[idx].mean(axis=1), [2.5, 97.5])

def compare(name, mine, theirs):
    for k, v in mine.items():
        a = np.mean(v); b = theirs["macro_deg"][k]
        ci_a, ci_b = boot(v), np.asarray(theirs["ci95_deg"][k])
        ok = abs(a - b) < 1e-9 and np.allclose(ci_a, ci_b, atol=1e-9)
        print(f"{name:22s} {k:32s} mio {a:9.5f} loro {b:9.5f} IC uguali {ok}")
        assert ok

# oracolo della finestra
mine = {"fm": [], "corrected": [], "perfect_shape_at_original_level": []}
for u in users:
    s_fm = s_or = s_lv = n = 0
    for i in uidx[u]:
        m = valid[i]
        if not m.any(): continue
        r = res[i][m]; med = np.median(r, axis=0); mu = r.mean(axis=0)
        s_fm += np.abs(r).sum(); s_or += np.abs(r - med).sum(); s_lv += np.abs(mu).sum() * m.sum(); n += r.size
    for k, s in (("fm", s_fm), ("corrected", s_or), ("perfect_shape_at_original_level", s_lv)): mine[k].append(s / n)
mine["delta_fm"] = list(np.array(mine["corrected"]) - np.array(mine["fm"]))
compare("oracolo", mine, out["window_oracle"])

# B tra sessioni, k = 1, 2, 4, 8
for k in (1, 2, 4, 8):
    mine = {"fm": [], "corrected": []}
    for u in users:
        s_fm = s_c = n = 0
        for side in ("left", "right"):
            ii = [i for i in uidx[u] if rows[i]["side"] == side]
            first = min(rows[i]["session"] for i in ii)
            src = sorted((i for i in ii if rows[i]["session"] == first), key=lambda i: (rows[i]["stem"], rows[i]["start"]))
            fit = [i for i in src if valid[i].all()][:k]
            if len(fit) < k: continue
            d = np.median(np.concatenate([res[i] for i in fit]), axis=0)
            for i in ii:
                if rows[i]["session"] == first or not valid[i].any(): continue
                r = res[i][valid[i]]; s_fm += np.abs(r).sum(); s_c += np.abs(r - d).sum(); n += r.size
        if n: mine["fm"].append(s_fm / n); mine["corrected"].append(s_c / n)
    mine["delta_fm"] = list(np.array(mine["corrected"]) - np.array(mine["fm"]))
    compare(f"B tra sessioni k={k}", mine, out["B"]["other_session"][str(k)])

# C: posa alla patch 6, punteggio da 7; 250 ms [6,16) con punteggio [16,154); posa singola sullo stesso suffisso
for key, (pre, beg) in {"one": (1, 1), "ten": (10, 10), "one_matched": (1, 10)}.items():
    mine = {"fm": [], "corrected": [], "hold": []}
    for u in users:
        s = np.zeros(3); n = 0
        for i in uidx[u]:
            if not valid[i, :beg].all(): continue
            off = np.median(res[i, :pre], axis=0); m = valid[i, beg:]
            r = res[i, beg:][m]; h = (y[i, beg:] - y[i, 0])[m]
            s += [np.abs(r).sum(), np.abs(r - off).sum(), np.abs(h).sum()]; n += r.size
        if n: [mine[k].append(v / n) for k, v in zip(("fm", "corrected", "hold"), s)]
    mine["delta_fm"] = list(np.array(mine["corrected"]) - np.array(mine["fm"]))
    mine["delta_hold"] = list(np.array(mine["corrected"]) - np.array(mine["hold"]))
    compare(f"C {key}", mine, out["C"][key])

# soglie ai bordi
V = p2.verdict
assert V("window", {"corrected": [10.0, 10.0]}, 15) == "investigate_level_from_emg"
assert V("window", {"corrected": [10.000001, 12]}, 15) == "translation_insufficient"
assert V("window", {"corrected": [9, 10.000001]}, 15) == "uncertain"
assert V("cross4", {"corrected": [9, 10.5], "delta_fm": [-2, -1e-12]}, 15) == "promising_in_B"
assert V("cross4", {"corrected": [9, 10.5], "delta_fm": [-2, 0.0]}, 15) == "uncertain"
assert V("cross4", {"corrected": [12.0, 13], "delta_fm": [-2, -1]}, 15) == "uncertain"
assert V("cross4", {"corrected": [12.000001, 13], "delta_fm": [-2, -1]}, 15) == "far_in_B"
assert V("initial", {"corrected": [9, 10.0], "delta_fm": [-1, -1e-9], "delta_hold": [-1, -1e-9]}, 15) == "promising_in_C"
assert V("initial", {"corrected": [9, 10.0], "delta_fm": [-1, -1e-9], "delta_hold": [-1, 0.0]}, 15) == "uncertain"
assert V("initial", {"corrected": [11.000001, 12], "delta_fm": [-1, 1], "delta_hold": [-1, 1]}, 15) == "far_in_C"
assert V("initial", {"corrected": [9, 10.0], "delta_fm": [-1, -1], "delta_hold": [-1, -1]}, 14) == "descriptive_only"
print("soglie ai bordi: tutte come nelle regole del 21/12")
