"""Ricalcolo indipendente esteso (Claude, 26/12/2026) di P1 e P2 su dati sintetici, confrontato con il codice di GPT.

Uso: controllo_indipendente_v2.py WORKTREE
Esce con codice 1 alla prima differenza. Tolleranza assoluta 1e-9 senza tolleranza relativa, conteggi e decisioni esatti.
Copre: oracolo della finestra; B fra sessioni ed entro sessione con k = 1, 2, 4, 8 (MAE, IC, delta, utenti, righe di
calibrazione); C one, ten, one_matched (MAE, IC, i due delta); quali voci ricevono un giudizio; gerarchia della MSE per
utente e macro; P1 per tutto, condizione, fase e giunto (macro, pooled, IC, per utente, peso di User-Stage); regole dei
verdetti riscritte dal testo di decisioni.md e confrontate su una griglia di casi ai bordi.
Dati: 15 utenti; un utente con 4 sessioni da 4 registrazioni da 14 finestre per polso, quindi in B fra sessioni piu' di
128 finestre da punteggiare; valori sballati (non NaN) fuori dal supporto valido, per scoprire maschere dimenticate.
"""
import hashlib
import itertools
import math
import sys
from collections import defaultdict

import numpy as np

WT = sys.argv[1]
sys.path.insert(0, WT); sys.path.insert(0, WT + "/src")
from scripts.pose_mae import p1, p2  # noqa: E402

SEED, DRAWS, TOL = 20261221, 10_000, 1e-9
J, T = 6, 160
C = slice(6, 154)
MODELS = ("fm", "raw", "ema", "train_mean", "fm_raw_half")
rng = np.random.default_rng(2026_12_26)
checked = defaultdict(int)
maxdiff = [0.0]


def fail(msg):
    print("DIFFERENZA:", msg)
    sys.exit(1)


def close(a, b, what):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        fail(f"{what}: forme {a.shape} e {b.shape}")
    d = float(np.max(np.abs(a - b))) if a.size else 0.0
    maxdiff[0] = max(maxdiff[0], d)
    if not d <= TOL:
        fail(f"{what}: mio {a} loro {b}")
    checked["valori"] += a.size


def same(a, b, what):
    if a != b:
        fail(f"{what}: mio {a!r} loro {b!r}")
    checked["uguaglianze esatte"] += 1


# ----------------------------------------------------------------------------- dati sintetici
rows, Y, FM, RAW, EMA, V, cond = [], [], [], [], [], [], []
for u in range(15):
    for side in ("left", "right"):
        n_sess = 4 if u == 0 else int(rng.integers(2, 5))
        sessions = list(dict.fromkeys(f"s{int(rng.integers(1000, 9999))}" for _ in range(8)))[:n_sess]
        for sess in sessions:                                     # ordine di generazione casuale, non lessicografico
            lv = rng.normal(0, 5, J)
            n_rec = 4 if u == 0 else int(rng.integers(2, 5))
            for rec in range(n_rec):
                lr = rng.normal(0, 2, J)
                stem = f"u{u:02d}-{side}-{sess}-{''.join(rng.choice(list('abcdefgh'), 3))}{rec}"
                label = "User-Stage" if rng.random() < 0.2 else "User"
                stage = f"st{int(rng.integers(1, 6))}"
                n_win = 14 if u == 0 else int(rng.integers(3, 15))
                for w in rng.permutation(n_win):                  # finestre in ordine sparso
                    y = rng.normal(0, 4, (T, J)).cumsum(axis=0) * 0.3
                    fm = y - lv - lr - rng.normal(0, 3, (T, J))
                    raw = y - rng.normal(0, 5, (T, J)); ema = y - rng.normal(0, 4, (T, J))
                    v = np.ones(T, bool); p = rng.random()
                    if p < 0.05:
                        v[C] = False                              # nessun bersaglio nel ritaglio
                    elif p < 0.15:
                        v[6] = False                              # niente posa alla patch 6
                    elif p < 0.25:
                        v[int(rng.integers(7, 16))] = False       # buco nei primi 250 ms
                    elif p < 0.45:
                        v[rng.integers(0, T, int(rng.integers(1, 40)))] = False
                    bad = ~v[:, None]
                    rows.append(dict(user=f"u{u:02d}", side=side, session=sess, stem=stem, start=int(9000 * w), stage=stage))
                    Y.append(np.where(bad, 777.0, y)); FM.append(np.where(bad, -555.0, fm))
                    RAW.append(np.where(bad, 333.0, raw)); EMA.append(np.where(bad, -999.0, ema))
                    V.append(v); cond.append(label)
order = rng.permutation(len(rows))                                  # righe del pannello in ordine sparso
rows = [rows[i] for i in order]
V, Y, FM, RAW, EMA = (np.array(a)[order] for a in (V, Y, FM, RAW, EMA))
cond = np.array(cond)[order]
mean_deg = rng.normal(0, 10, J)
panel = dict(rows=rows, valid=V, y=Y, fm=FM, raw=RAW, ema=EMA, joints=[f"j{j}" for j in range(J)])
print(f"dati sintetici: {len(rows)} finestre, {len({r['stem'] for r in rows})} registrazioni, 15 utenti, {J} giunti")

out2 = p2.analyze(panel)
out1 = p1.analyze(panel, cond, mean_deg)

valid, y, fm = V[:, C], Y[:, C], FM[:, C]
users = sorted({r["user"] for r in rows})
uidx = {u: [i for i, r in enumerate(rows) if r["user"] == u] for u in users}


def absum(err, mask):
    """Somma degli errori assoluti sui soli elementi validi (maschera per tempo, estesa ai giunti)."""
    return float(np.abs(np.where(mask[:, None], err, 0.0)).sum())


def boot(n):
    return np.random.default_rng(SEED).integers(n, size=(DRAWS, n))


# ----------------------------------------------------------------------------- regole dei verdetti, dal testo
def my_verdict(kind, ci, n_users):
    need = {"window": ["corrected"], "cross4": ["corrected", "delta_fm"],
            "initial": ["corrected", "delta_fm", "delta_hold"]}.get(kind)
    if need is None or n_users != 15:
        return "descriptive_only"
    for k in need:
        v = ci.get(k)
        if v is None or len(v) != 2 or not all(math.isfinite(x) for x in v) or v[0] > v[1]:
            return "descriptive_only"
    lo, hi = ci["corrected"]
    if kind == "window":
        return "investigate_level_from_emg" if hi <= 10 else ("translation_insufficient" if lo > 10 else "uncertain")
    if kind == "cross4":
        return "promising_in_B" if hi <= 10.5 and ci["delta_fm"][1] < 0 else ("far_in_B" if lo > 12 else "uncertain")
    return ("promising_in_C" if hi <= 10 and ci["delta_fm"][1] < 0 and ci["delta_hold"][1] < 0
            else ("far_in_C" if lo > 11 else "uncertain"))


def my_summary(kind, per_user, names, what, theirs):
    """per_user: utente -> (elementi, finestre con supporto, {grandezza: somma}); confronto completo con _summary."""
    sup = [u for u in sorted(per_user) if per_user[u][0] > 0]
    same(theirs["users"], len(sup), what + " utenti")
    same(sorted(theirs["per_user"]), sup, what + " utenti con supporto")
    same(theirs["omitted_users"], sorted(set(users) - set(sup)), what + " utenti omessi")
    data = {k: np.array([per_user[u][2][k] / per_user[u][0] for u in sup]) for k in names}
    for u in sup:
        same(theirs["per_user"][u]["elements"], per_user[u][0], f"{what} elementi {u}")
        same(theirs["per_user"][u]["windows"], per_user[u][1], f"{what} finestre {u}")
        close([per_user[u][2][k] / per_user[u][0] for k in names], [theirs["per_user"][u]["mae"][k] for k in names],
              f"{what} MAE per utente {u}")
    if not sup:
        same(theirs["decision"], "descriptive_only", what + " decisione senza utenti")
        return
    data["delta_fm"] = data["corrected"] - data["fm"]
    if "hold" in names:
        data["delta_hold"] = data["corrected"] - data["hold"]
    for k, a in data.items():
        close(a.mean(), theirs["macro_deg"][k], f"{what} macro {k}")
    ci = {}
    if len(sup) >= 2:
        idx = boot(len(sup))
        same(theirs["draw_sha256"], hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest(), what + " draw_sha256")
        for k, a in data.items():
            ci[k] = np.percentile(a[idx].mean(axis=1), [2.5, 97.5]).tolist()
            close(ci[k], theirs["ci95_deg"][k], f"{what} IC {k}")
    same(theirs["decision"], my_verdict(kind, ci, len(sup)), what + " decisione")
    checked["blocchi confrontati"] += 1


# ----------------------------------------------------------------------------- oracolo della finestra
per_user = {}
for u in users:
    e = nw = 0; s = defaultdict(float)
    for i in uidx[u]:
        m = valid[i]
        if not m.any():
            continue
        r = (y[i] - fm[i])[m]
        med, mu = np.median(r, axis=0), r.mean(axis=0)
        s["fm"] += np.abs(r).sum(); s["corrected"] += np.abs(r - med).sum()
        s["perfect_shape_at_original_level"] += np.abs(mu).sum() * m.sum()
        e += r.size; nw += 1
    per_user[u] = (e, nw, s)
my_summary("window", per_user, ("fm", "corrected", "perfect_shape_at_original_level"), "oracolo", out2["window_oracle"])
oracle_fm = {u: per_user[u][2]["fm"] / per_user[u][0] for u in per_user if per_user[u][0]}

# ----------------------------------------------------------------------------- B
for name, cross in (("other_session", True), ("same_session_other_recording", False)):
    for k in (1, 2, 4, 8):
        theirs = out2["B"][name][str(k)]
        acc = {u: [0, 0, defaultdict(float)] for u in users}
        my_groups = []
        for u in users:
            for side in ("left", "right"):
                ii = [i for i in uidx[u] if rows[i]["side"] == side]
                if not ii:
                    continue
                sess = sorted({rows[i]["session"] for i in ii})
                for src in (sess[:1] if cross else sess):         # prima sessione lessicografica, senza sostituzioni
                    cand = sorted((i for i in ii if rows[i]["session"] == src), key=lambda i: (rows[i]["stem"], rows[i]["start"]))
                    fit = [i for i in cand if valid[i].all()][:k]
                    if len(fit) < k:
                        my_groups.append((u, side, src, []))
                        continue
                    my_groups.append((u, side, src, fit))
                    d = np.median(np.concatenate([y[i] - fm[i] for i in fit]), axis=0)
                    fit_stems = {rows[i]["stem"] for i in fit}
                    score = ([i for i in ii if rows[i]["session"] != src] if cross
                             else [i for i in cand if rows[i]["stem"] not in fit_stems])
                    for i in score:
                        m = valid[i]
                        if not m.any():
                            continue
                        r = y[i] - fm[i]
                        a = acc[u]; a[0] += int(m.sum()) * J; a[1] += 1
                        a[2]["fm"] += absum(r, m); a[2]["corrected"] += absum(r - d, m)
        theirs_groups = [(g["user"], g["side"], g["session"], list(g["fit_rows"])) for g in theirs["calibration"]]
        same(sorted(theirs_groups), sorted(my_groups), f"B {name} k={k} righe di calibrazione")
        kind = "cross4" if (cross and k == 4) else "other"
        my_summary(kind, {u: tuple(v) for u, v in acc.items()}, ("fm", "corrected"), f"B {name} k={k}", theirs)
        if kind == "other":
            same(theirs["decision"], "descriptive_only", f"B {name} k={k} senza giudizio")
        max_score = max((sum(1 for i in uidx[g[0]] if rows[i]["side"] == g[1] and rows[i]["session"] != g[2])
                         for g in my_groups if g[3]), default=0) if cross else None
        if cross and k == 1:
            print(f"B fra sessioni: gruppo piu' grande da punteggiare {max_score} finestre (blocchi da 128)")
            if max_score <= 128:
                fail("i dati sintetici non superano i 128 per gruppo")

# ----------------------------------------------------------------------------- C
for key, (pre, beg) in {"one": (1, 1), "ten": (10, 10), "one_matched": (1, 10)}.items():
    acc = {u: [0, 0, defaultdict(float)] for u in users}
    for u in users:
        for i in uidx[u]:
            if not valid[i, :beg].all():
                continue
            r = y[i] - fm[i]
            off = np.median(r[:pre], axis=0)
            m = valid[i, beg:]
            hold = y[i, beg:] - y[i, 0]
            a = acc[u]; a[0] += int(m.sum()) * J; a[1] += int(m.any())
            a[2]["fm"] += absum(r[beg:], m); a[2]["corrected"] += absum(r[beg:] - off, m); a[2]["hold"] += absum(hold, m)
    kind = "initial" if key == "one" else "other"
    my_summary(kind, {u: tuple(v) for u, v in acc.items()}, ("fm", "corrected", "hold"), f"C {key}", out2["C"][key])
    if kind == "other":
        same(out2["C"][key]["decision"], "descriptive_only", f"C {key} senza giudizio")

# ----------------------------------------------------------------------------- gerarchia della MSE
keys = ("user", "side", "session", "stem")
h = out2["mse_hierarchy"]
comp = defaultdict(dict)
user_means = []
for u in users:
    ii = [i for i in uidx[u] if valid[i].any()]
    n = np.array([valid[i].sum() for i in ii], dtype=float)
    mu = np.array([(y[i] - fm[i])[valid[i]].mean(axis=0) for i in ii])
    N = n.sum() * J
    user_means.append((mu * n[:, None]).sum(axis=0) / n.sum())
    parent = {(): np.zeros(J)}
    for depth, name in enumerate(keys, 1):
        cells = defaultdict(list)
        for a, i in enumerate(ii):
            cells[tuple(rows[i][k] for k in keys[:depth])].append(a)
        means = {c: (mu[a] * n[a, None]).sum(axis=0) / n[a].sum() for c, a in cells.items()}
        comp[u][name] = sum(n[a].sum() * float((means[c] - parent[c[:-1]]) @ (means[c] - parent[c[:-1]]))
                            for c, a in cells.items()) / N
        parent = means
    comp[u]["window"] = sum(n[a] * float((mu[a] - parent[tuple(rows[i][k] for k in keys)]) @
                                         (mu[a] - parent[tuple(rows[i][k] for k in keys)])) for a, i in enumerate(ii)) / N
    comp[u]["time"] = sum(float((((y[i] - fm[i])[valid[i]] - mu[a]) ** 2).sum()) for a, i in enumerate(ii)) / N
    for name in (*keys, "window", "time"):
        close(comp[u][name], h["per_user_deg2"][u][name], f"gerarchia {u} {name}")
    mse_u = sum(float(((y[i] - fm[i])[valid[i]] ** 2).sum()) for i in ii) / N
    close(sum(comp[u].values()), mse_u, f"gerarchia {u}: le parti ricostruiscono la MSE")
um = np.array(user_means)
close((um.mean(axis=0) ** 2).mean(), h["macro_deg2"]["common_bias"], "gerarchia bias comune")
close(((um - um.mean(axis=0)) ** 2).mean(axis=0).mean(), h["macro_deg2"]["between_users"], "gerarchia fra utenti")
for name in (*keys[1:], "window", "time"):
    close(np.mean([comp[u][name] for u in users]), h["macro_deg2"][name], f"gerarchia macro {name}")
close(np.mean([sum(comp[u].values()) for u in users]), h["total_macro_deg2"], "gerarchia MSE macro totale")

# ----------------------------------------------------------------------------- P1
pred = {"fm": FM, "raw": RAW, "ema": EMA, "train_mean": np.broadcast_to(mean_deg, Y.shape), "fm_raw_half": (FM + RAW) / 2}
S = np.stack([np.where(valid[:, :, None], np.abs(pred[m][:, C] - y), 0.0).sum(axis=1) for m in MODELS], axis=-1)  # (n, J, 5)
patches = valid.sum(axis=1)
U = np.array([r["user"] for r in rows])


def my_describe(select, sums, nj, theirs, what):
    sup, err, ele = [], [], []
    for u in users:
        take = select & (U == u)
        e = int(patches[take].sum()) * nj
        same(theirs["per_user"][u]["elements"], e, f"{what} elementi {u}")
        same(theirs["per_user"][u]["windows"], int(take.sum()), f"{what} finestre {u}")
        if e:
            s = sums[take].sum(axis=0)
            close(s / e, [theirs["per_user"][u]["mae_deg"][m] for m in MODELS], f"{what} MAE per utente {u}")
            sup.append(u); err.append(s); ele.append(e)
        else:
            same(all(theirs["per_user"][u]["mae_deg"][m] is None for m in MODELS), True, f"{what} {u} senza supporto")
    same(theirs["users"], len(sup), what + " utenti")
    same(theirs["status"], "ok" if len(sup) >= 2 else ("single_user" if sup else "no_support"), what + " stato")
    if not sup:
        return
    err, ele = np.array(err), np.array(ele, dtype=float)
    means = err / ele[:, None]
    for j, m in enumerate(MODELS):
        close(means[:, j].mean(), theirs["models"][m]["macro_deg"], f"{what} {m} macro")
        close(err[:, j].sum() / ele.sum(), theirs["models"][m]["pooled_deg"], f"{what} {m} pooled")
    if len(sup) >= 2:
        idx = boot(len(sup))
        for j, m in enumerate(MODELS):
            close(np.percentile(means[idx, j].mean(axis=1), [2.5, 97.5]), theirs["models"][m]["macro_ci95_deg"], f"{what} {m} IC macro")
            close(np.percentile(err[idx, j].sum(axis=1) / ele[idx].sum(axis=1), [2.5, 97.5]),
                  theirs["models"][m]["pooled_ci95_deg"], f"{what} {m} IC pooled")
    checked["blocchi confrontati"] += 1


allsel = np.ones(len(rows), bool)
my_describe(allsel, S.sum(axis=1), J, out1["all"], "P1 tutto")
for u, v in oracle_fm.items():
    close(v, out1["all"]["per_user"][u]["mae_deg"]["fm"], f"P1 e P2 stessa baseline FM per {u}")
tot = {u: int(patches[U == u].sum()) for u in users}
for c in ("User", "User-Stage"):
    my_describe(cond == c, S.sum(axis=1), J, out1["by_condition"][c], f"P1 {c}")
    w = np.mean([patches[(U == u) & (cond == c)].sum() / tot[u] for u in users if tot[u]])
    close(w, out1["by_condition"][c]["weight_in_full_macro"], f"P1 peso di {c} nella media macro")
stages = np.array([r["stage"] for r in rows])
for s in sorted(set(stages)):
    my_describe(stages == s, S.sum(axis=1), J, out1["by_stage"][s], f"P1 fase {s}")
    w = np.mean([patches[(U == u) & (stages == s)].sum() / tot[u] for u in users if tot[u]])
    close(w, out1["by_stage"][s]["weight_in_full_macro"], f"P1 peso della fase {s}")
for j in range(J):
    my_describe(allsel, S[:, j, :], 1, out1["by_joint"][f"j{j}"], f"P1 giunto j{j}")
same(out1["bootstrap"], dict(unit="supported_user", draws=DRAWS, seed=SEED, percentiles=[2.5, 97.5], min_users=2), "P1 bootstrap")

# ----------------------------------------------------------------------------- verdetti su una griglia ai bordi
L = [9.0, 10 - 1e-9, 10.0, 10 + 1e-9, 10.5 - 1e-9, 10.5, 10.5 + 1e-9, 11 - 1e-9, 11.0, 11 + 1e-9, 12 - 1e-9, 12.0, 12 + 1e-9, 13.0]
D = [-1.0, -1e-12, 0.0, 1e-12, 1.0]
n_cases = 0
for kind in ("window", "cross4", "initial", "other"):
    for lo, hi in itertools.combinations_with_replacement(L, 2):
        for dfm, dh in itertools.product(D, D):
            for nu in (14, 15, 16):
                ci = {"corrected": [lo, hi], "delta_fm": [-2.0, dfm], "delta_hold": [-2.0, dh]}
                same(p2.verdict(kind, ci, nu), my_verdict(kind, ci, nu), f"verdetto {kind} {ci} utenti {nu}")
                n_cases += 1
bad_intervals = [[float("nan"), 9.0], [9.0, float("inf")], [10.0, 9.0], [9.0], None]
for kind in ("window", "cross4", "initial"):
    for field in ("corrected", "delta_fm", "delta_hold"):
        for bad in bad_intervals:
            ci = {"corrected": [9.0, 9.5], "delta_fm": [-2.0, -1.0], "delta_hold": [-2.0, -1.0]}
            if bad is None:
                del ci[field]
            else:
                ci[field] = bad
            expected = my_verdict(kind, ci, 15)
            same(p2.verdict(kind, ci, 15), expected, f"verdetto con intervallo non valido {kind} {field} {bad}")
            n_cases += 1
print(f"verdetti: {n_cases} casi, tutti uguali alle regole riscritte dal testo di decisioni.md")
print(f"confronti: {dict(checked)}; differenza massima {maxdiff[0]:.3g} gradi (tolleranza assoluta {TOL}, nessuna relativa)")
print("decisioni sui dati sintetici: oracolo", out2["window_oracle"]["decision"], "| B fra sessioni k=4",
      out2["B"]["other_session"]["4"]["decision"], "| C one", out2["C"]["one"]["decision"])
print("RICALCOLO INDIPENDENTE: TUTTO COINCIDE")
