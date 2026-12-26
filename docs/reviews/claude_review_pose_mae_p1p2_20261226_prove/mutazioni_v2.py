"""Mutazioni mirate, seconda serie (Claude, 26/12/2026). Per ogni errore introdotto: lo rileva la suite del pacchetto?
Lo rileva il ricalcolo indipendente esteso (controllo_indipendente_v2.py)? Modifica e ripristina i file del worktree di review.
M0 e' il controllo senza modifiche. M1-M16 sono la prima serie; M17-M32 cercano le lacune trovate dai revisori
(T-01, T-02, T-03, T-05, T-06, T-07, T-08, T-09, T-11) e due perdite di disgiunzione in B."""
import os, subprocess, sys
from pathlib import Path

WT = Path(sys.argv[1])
HERE = Path(__file__).resolve().parent
PY = "/Users/simonebenatti/.venvs/wearusfm-tok/bin/python"
TESTS = [f"tests/cpu/test_pose_mae_{n}.py" for n in ("collect", "launch", "metadata", "p1", "p2")]
P2, P1, CO, LA, ME, VE = (f"scripts/pose_mae/{n}.py" for n in ("p2", "p1", "collect", "launch", "metadata", "verify"))
NUM = {P1, P2}   # file esercitati dal ricalcolo indipendente
M = [
    ("M0 controllo, nessuna modifica", None, None, None),
    ("M1 oracolo: > 10 diventa >= 10", P2, "if lo > 10:", "if lo >= 10:"),
    ("M2 B: delta < 0 diventa <= 0", P2, 'if hi <= 10.5 and bands["delta_fm"][1] < 0:', 'if hi <= 10.5 and bands["delta_fm"][1] <= 0:'),
    ("M3 C: offset da due patch e punteggio da 8", P2, '"one": (1, 1)', '"one": (2, 2)'),
    ("M4 B entro sessione: calibrazione inclusa nel punteggio", P2, 'score = [i for i in order if rows[i]["stem"] not in stems]', "score = list(order)"),
    ("M5 B: ultima sessione invece della prima", P2, "sources = [min(sessions)] if cross", "sources = [max(sessions)] if cross"),
    ("M6 C: posa mantenuta dall'ultima patch del prefisso", P2, "held = y[dest, begin:] - y[dest, :1]", "held = y[dest, begin:] - y[dest, begin - 1:begin]"),
    ("M7 C: prefisso valido in parte", P2, "ok = valid[b, :begin].all(axis=1)", "ok = valid[b, :begin].any(axis=1)"),
    ("M8 regola dei 15 utenti tolta", P2, "if users != 15 or not bands", "if users < 2 or not bands"),
    ("M9 C: soglia lontano 11 diventa 12", P2, "if lo > 11:", "if lo > 12:"),
    ("M10 B: prime k finestre anche incomplete", P2, "fit = [i for i in order if full[i]][:k]", "fit = list(order)[:k]"),
    ("M11 parita' per utente tolta", CO, 'raise ValueError("P1 and P2 have different baselines for " + u)', "pass"),
    ("M12 blocco del rilascio tolto", LA, 'if plan.get("status") != "released":', 'if False:'),
    ("M13 disgiunzione utenti val/altri split tolta", ME, '_check(users.isdisjoint(other_users), "validation user present in another split")', "pass"),
    ("M14 P1: peso User-Stage sul gruppo invece che sul pannello", P1, 'fractions = [group["per_user"][u]["elements"] / row["elements"]', 'fractions = [group["per_user"][u]["elements"] / max(1, group["elements"])'),
    ("M15 verify: decisione non ricontrollata", VE, 'if verdict(kind, group["ci95_deg"], group["users"]) != group["decision"]:', "if False:"),
    ("M16 gerarchia: fra utenti con varianza campionaria", P2, 'macro["between_users"] = float(np.mean(np.var(means, axis=0)))', 'macro["between_users"] = float(np.mean(np.var(means, axis=0, ddof=1)))'),
    ("M17 C: lontano con >= 11 (T-01)", P2, "if lo > 11:", "if lo >= 11:"),
    ("M18 C: delta contro FM non richiesto (T-01)", P2, 'if hi <= 10 and bands["delta_fm"][1] < 0 and bands["delta_hold"][1] < 0:', 'if hi <= 10 and bands["delta_hold"][1] < 0:'),
    ("M19 B: promettente fino a 10,6 (T-02)", P2, 'if hi <= 10.5 and bands["delta_fm"][1] < 0:', 'if hi <= 10.6 and bands["delta_fm"][1] < 0:'),
    ("M20 oracolo: approfondire fino a 10,1 (T-02)", P2, "if hi <= 10:", "if hi <= 10.1:"),
    ("M21 C: offset da due patch, punteggio da 7: calibrazione e punteggio sovrapposti (T-05)", P2, '"one": (1, 1)', '"one": (2, 1)'),
    ("M22 B: blocchi da 127 su passo 128, finestre perse (T-07)", P2, "ii = score[start:start + 128]", "ii = score[start:start + 127]"),
    ("M23 verify: controllo dello split tolto (T-11)", VE, 'receipt["split"] != "val" or', "False or"),
    ("M24 B: giudizio anche per k diversi da 4 (T-06)", P2, '"cross4" if cross and k == 4 else "other"', '"cross4" if cross else "other"'),
    ("M25 gerarchia: sessione prima del polso (T-08)", P2, 'keys = ("user", "side", "session", "stem")', 'keys = ("user", "session", "side", "stem")'),
    ("M26 B entro sessione: esclusa solo la finestra, non la registrazione", P2, 'score = [i for i in order if rows[i]["stem"] not in stems]', "score = [i for i in order if i not in fit]"),
    ("M27 B fra sessioni: punteggio anche sulla sessione di calibrazione", P2, "score = [i for s in sorted(sessions) if s != session for i in sessions[s]]", "score = [i for s in sorted(sessions) for i in sessions[s] if i not in fit]"),
    ("M28 P1: IC pooled calcolato come macro", P1, "pooled = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)[:, None]", "pooled = macro"),
    ("M29 P1: seme del bootstrap cambiato", P1, "idx = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))", "idx = np.random.default_rng(SEED + 1).integers(n, size=(DRAWS, n))"),
    ("M30 P2: percentile superiore 97,0 (T-03)", P2, "[2.5, 97.5]).tolist()", "[2.5, 97.0]).tolist()"),
    ("M31 collect: parita' del MAE con l'audit tolta (T-09)", CO, 'raise ValueError("MAE mismatch for " + system)', "pass"),
    ("M32 collect: copertura delle condizioni tolta (T-09)", CO, 'raise ValueError("condition coverage")', "pass"),
]
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
code = "import sys; sys.path.insert(0, 'src'); import pytest; sys.exit(pytest.main(['-q', '-x', '-p', 'no:cacheprovider', *sys.argv[1:]]))"
suite_hits = mine_hits = 0
for name, rel, old, new in M:
    path = WT / rel if rel else None
    orig = path.read_text() if path else None
    if path and orig.count(old) != 1:
        print(f"{name}: testo trovato {orig.count(old)} volte, saltata"); continue
    try:
        if path:
            path.write_text(orig.replace(old, new))
        r = subprocess.run([PY, "-c", code, *TESTS], cwd=WT, env=env, capture_output=True, text=True, timeout=300)
        c = (subprocess.run([PY, "-W", "ignore", str(HERE / "controllo_indipendente_v2.py"), str(WT)], cwd=WT, env=env,
                            capture_output=True, text=True, timeout=300) if (rel is None or rel in NUM) else None)
    finally:
        if path:
            path.write_text(orig)
    suite = "RILEVATA " if r.returncode else "non rilevata"
    mine = "-" if c is None else ("RILEVATA " if c.returncode else "non rilevata")
    if rel:
        suite_hits += bool(r.returncode); mine_hits += bool(c is not None and c.returncode)
    why = ""
    if c is not None and c.returncode:
        why = " | " + next((l for l in c.stdout.splitlines() if l.startswith("DIFFERENZA")), c.stderr.strip().splitlines()[-1] if c.stderr.strip() else "")[:150]
    print(f"suite {suite:12s} | ricalcolo {mine:12s} | {name}{why}")
st = subprocess.run(["git", "status", "--porcelain"], cwd=WT, capture_output=True, text=True).stdout
print(f"mutazioni {len(M) - 1}: la suite ne rileva {suite_hits}, il ricalcolo indipendente {mine_hits} (applicabile solo a p1.py e p2.py)")
print("worktree pulito dopo le mutazioni:", st == "")
