"""Seconda parte (Claude, 26/12): B entro sessione, gerarchia MSE con la formula degli scarti, P1 per condizione, su dati sintetici."""
import sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1] + "/src")
from scripts.pose_mae import p1, p2

rng = np.random.default_rng(11)
J, T = 20, 160
rows, ys, fms, vals, cond = [], [], [], [], []
for u in range(15):
    for side in ("left", "right"):
        for s in range(3):
            lv = rng.normal(0, 5, J)
            for rec in range(3):
                lr = rng.normal(0, 2, J)
                for w in range(3):
                    y = rng.normal(0, 15, (T, J))
                    fm = y - lv - lr - rng.normal(0, 4, (T, J))
                    v = rng.random(T) > 0.05 if rng.random() < 0.5 else np.ones(T, bool)
                    rows.append(dict(user=f"u{u:02d}", side=side, session=f"s{s}", stem=f"u{u}{side}s{s}r{rec}",
                                     start=8000 * w, stage=f"st{rec}"))
                    ys.append(np.where(v[:, None], y, np.nan)); fms.append(np.where(v[:, None], fm, np.nan)); vals.append(v)
                    cond.append("User-Stage" if rec == 2 else "User")
panel = dict(rows=rows, valid=np.array(vals), y=np.array(ys), fm=np.array(fms), joints=[f"j{j}" for j in range(J)])
C = slice(6, 154)
valid, y, fm = panel["valid"][:, C], panel["y"][:, C], panel["fm"][:, C]
res = y - fm
out = p2.analyze(panel)

# B entro sessione: calibrazione sulle prime k finestre complete, punteggio sulle altre registrazioni della stessa sessione
for k in (1, 2, 4, 8):
    per_user = defaultdict(lambda: [0.0, 0.0, 0])
    for key in sorted({(r["user"], r["side"], r["session"]) for r in rows}):
        ii = sorted((i for i, r in enumerate(rows) if (r["user"], r["side"], r["session"]) == key),
                    key=lambda i: (rows[i]["stem"], rows[i]["start"]))
        fit = [i for i in ii if valid[i].all()][:k]
        if len(fit) < k: continue
        d = np.median(np.concatenate([res[i] for i in fit]), axis=0)
        stems = {rows[i]["stem"] for i in fit}
        for i in ii:
            if rows[i]["stem"] in stems or not valid[i].any(): continue
            r = res[i][valid[i]]; acc = per_user[key[0]]
            acc[0] += np.abs(r).sum(); acc[1] += np.abs(r - d).sum(); acc[2] += r.size
    got = out["B"]["same_session_other_recording"][str(k)]
    if not per_user:
        print(f"B entro sessione k={k}: nessun utente valutabile nei dati sintetici, loro utenti {got['users']} decisione {got['decision']}")
        assert got["users"] == 0 and got["decision"] == "descriptive_only"
        continue
    mine = np.mean([a[1] / a[2] for a in per_user.values()])
    print(f"B entro sessione k={k}: mio {mine:.6f} loro {got['macro_deg']['corrected']:.6f} utenti {len(per_user)}/{got['users']}")
    assert abs(mine - got["macro_deg"]["corrected"]) < 1e-9 and len(per_user) == got["users"]

# gerarchia: somma pesata degli scarti fra media della cella e media del livello superiore
keys = ("user", "side", "session", "stem")
comp = defaultdict(list)
for u in sorted({r["user"] for r in rows}):
    ii = [i for i, r in enumerate(rows) if r["user"] == u and valid[i].any()]
    n = np.array([valid[i].sum() for i in ii]); mu = np.array([res[i][valid[i]].mean(axis=0) for i in ii])
    N = n.sum() * J
    def cell_means(depth):
        g = defaultdict(list)
        for a, i in enumerate(ii): g[tuple(rows[i][k] for k in keys[:depth])].append(a)
        return {c: (n[a].sum(), (mu[a] * n[a, None]).sum(axis=0) / n[a].sum()) for c, a in g.items()}, g
    prev = None
    for depth, name in enumerate(keys, 1):
        cm, g = cell_means(depth)
        if prev is None:
            ss = sum(w * (m @ m) for w, m in cm.values())
        else:
            pm, _ = prev
            ss = sum(w * ((m - pm[c[:-1]][1]) @ (m - pm[c[:-1]][1])) for c, (w, m) in cm.items())
        comp[name].append(ss / N); prev = (cm, g)
    pm, _ = prev
    comp["window"].append(sum(n[a] * ((mu[a] - pm[tuple(rows[i][k] for k in keys)][1]) @ (mu[a] - pm[tuple(rows[i][k] for k in keys)][1]))
                              for a, i in enumerate(ii)) / N)
    comp["time"].append(sum(((res[i][valid[i]] - mu[a]) ** 2).sum() for a, i in enumerate(ii)) / N)
h = out["mse_hierarchy"]["macro_deg2"]
for name in ("side", "session", "stem", "window", "time"):
    print(f"gerarchia {name:8s} mio {np.mean(comp[name]):.6f} loro {h[name]:.6f}")
    assert abs(np.mean(comp[name]) - h[name]) < 1e-7
print(f"gerarchia utente (bias comune + fra utenti) mio {np.mean(comp['user']):.6f} loro {h['common_bias'] + h['between_users']:.6f}")
assert abs(np.mean(comp["user"]) - h["common_bias"] - h["between_users"]) < 1e-7

# P1: macro, pooled e peso di User-Stage nella media macro
panel['raw'] = panel['fm'] + 1.0; panel['ema'] = panel['fm'] - 1.0
d = p1.analyze(panel, np.array(cond), np.zeros(J))
for c in ("User", "User-Stage"):
    per = []
    w = []
    for u in sorted({r["user"] for r in rows}):
        ii = [i for i, r in enumerate(rows) if r["user"] == u]
        tot = sum(valid[i].sum() for i in ii) * J
        sel = [i for i in ii if cond[i] == c]
        e = sum(np.abs(res[i][valid[i]]).sum() for i in sel); n = sum(valid[i].sum() for i in sel) * J
        per.append(e / n); w.append(n / tot)
    g = d["by_condition"][c]
    print(f"P1 {c:10s} macro mio {np.mean(per):.6f} loro {g['models']['fm']['macro_deg']:.6f} peso mio {np.mean(w):.6f} loro {g['weight_in_full_macro']:.6f}")
    assert abs(np.mean(per) - g["models"]["fm"]["macro_deg"]) < 1e-9 and abs(np.mean(w) - g["weight_in_full_macro"]) < 1e-12
print("seconda parte: tutto coincide")
