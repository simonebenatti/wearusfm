"""Mutazioni mirate (Claude, 26/12): quali errori plausibili la suite del pacchetto rileva. Modifica e ripristina i file nel worktree di review."""
import os, subprocess, sys
from pathlib import Path

WT = Path(sys.argv[1])
PY = "/Users/simonebenatti/.venvs/wearusfm-tok/bin/python"
TESTS = [f"tests/cpu/test_pose_mae_{n}.py" for n in ("collect", "launch", "metadata", "p1", "p2")]
M = [
    ("M1 oracolo: > 10 diventa >= 10", "scripts/pose_mae/p2.py", "if lo > 10:", "if lo >= 10:"),
    ("M2 B: delta < 0 diventa <= 0", "scripts/pose_mae/p2.py", 'if hi <= 10.5 and bands["delta_fm"][1] < 0:', 'if hi <= 10.5 and bands["delta_fm"][1] <= 0:'),
    ("M3 C: offset da due patch", "scripts/pose_mae/p2.py", '"one": (1, 1)', '"one": (2, 2)'),
    ("M4 B entro sessione: calibrazione inclusa nel punteggio", "scripts/pose_mae/p2.py", 'score = [i for i in order if rows[i]["stem"] not in stems]', "score = list(order)"),
    ("M5 B: ultima sessione invece della prima", "scripts/pose_mae/p2.py", "sources = [min(sessions)] if cross", "sources = [max(sessions)] if cross"),
    ("M6 C: posa mantenuta dall'ultima patch del prefisso", "scripts/pose_mae/p2.py", "held = y[dest, begin:] - y[dest, :1]", "held = y[dest, begin:] - y[dest, begin - 1:begin]"),
    ("M7 C: prefisso valido in parte", "scripts/pose_mae/p2.py", "ok = valid[b, :begin].all(axis=1)", "ok = valid[b, :begin].any(axis=1)"),
    ("M8 regola dei 15 utenti tolta", "scripts/pose_mae/p2.py", "if users != 15 or not bands", "if users < 2 or not bands"),
    ("M9 C: soglia lontano 11 diventa 12", "scripts/pose_mae/p2.py", "if lo > 11:", "if lo > 12:"),
    ("M10 B: prime k finestre anche incomplete", "scripts/pose_mae/p2.py", "fit = [i for i in order if full[i]][:k]", "fit = list(order)[:k]"),
    ("M11 parita' per utente tolta", "scripts/pose_mae/collect.py", 'raise ValueError("P1 and P2 have different baselines for " + u)', "pass"),
    ("M12 blocco del rilascio tolto", "scripts/pose_mae/launch.py", 'if plan.get("status") != "released":', 'if False:'),
    ("M13 disgiunzione utenti val/altri split tolta", "scripts/pose_mae/metadata.py", '_check(users.isdisjoint(other_users), "validation user present in another split")', "pass"),
    ("M14 P1: peso User-Stage sul gruppo invece che sul pannello", "scripts/pose_mae/p1.py", 'fractions = [group["per_user"][u]["elements"] / row["elements"]', 'fractions = [group["per_user"][u]["elements"] / max(1, group["elements"])'),
    ("M15 verify: decisione non ricontrollata", "scripts/pose_mae/verify.py", 'if verdict(kind, group["ci95_deg"], group["users"]) != group["decision"]:', "if False:"),
    ("M16 gerarchia: bias comune con varianza campionaria", "scripts/pose_mae/p2.py", 'macro["between_users"] = float(np.mean(np.var(means, axis=0)))', 'macro["between_users"] = float(np.mean(np.var(means, axis=0, ddof=1)))'),
]
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
code = "import sys; sys.path.insert(0, 'src'); import pytest; sys.exit(pytest.main(['-q', '-x', '-p', 'no:cacheprovider', *sys.argv[1:]]))"
for name, rel, old, new in M:
    path = WT / rel
    orig = path.read_text()
    if orig.count(old) != 1:
        print(f"{name}: testo trovato {orig.count(old)} volte, saltata"); continue
    try:
        path.write_text(orig.replace(old, new))
        r = subprocess.run([PY, "-c", code, *TESTS], cwd=WT, env=env, capture_output=True, text=True, timeout=300)
    finally:
        path.write_text(orig)
    print(f"{'RILEVATA ' if r.returncode else 'NON RILEVATA'} | {name}")
st = subprocess.run(["git", "status", "--porcelain"], cwd=WT, capture_output=True, text=True).stdout
print("worktree pulito dopo le mutazioni:", st == "")
