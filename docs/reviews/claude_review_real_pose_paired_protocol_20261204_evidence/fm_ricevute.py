"""Che cosa si sa gia' del lato FM dalle ricevute versionate (commit 2930d7d6, ramo claude/consolidation-long-exec-20261105).

Sola lettura di oggetti git. Uso, dalla radice del worktree: python fm_ricevute.py
"""
import json
import math
import subprocess

BASE = "2930d7d6:results/infra/consolidation_long_20261105/execution/receipts/"


def load(name):
    return json.loads(subprocess.run(["git", "show", BASE + name], capture_output=True, check=True).stdout)


def find(node, key):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key:
                yield v
            yield from find(v, key)
    elif isinstance(node, list):
        for v in node:
            yield from find(v, key)


print("== LONG-G49046-pose-val-20261105.json (estrazione della cache di validazione): identita' del checkpoint e configurazione ==")
ext = load("LONG-G49046-pose-val-20261105.json")
for key in ("kind", "code_sha", "checkpoint", "checkpoint_sha256", "checkpoint_step", "restored_state_verified", "checkpoint_pose_stats_sha256",
            "n_windows", "n_recordings", "n_users", "seed", "tokenizer_activation", "window_ms", "dim", "pose_head", "pose_weight", "anchor_weight",
            "jepa_weight", "max_window_s", "pose_unprompted"):
    vals = []
    for v in find(ext, key):
        if not isinstance(v, (dict, list)) and v not in vals:
            vals.append(v)
    print(f"  {key}: {vals}")
states = next((v for v in find(ext, "file_states") if isinstance(v, (dict, list))), None)
if states is not None:
    items = list(states.items()) if isinstance(states, dict) else [(s.get("path", ""), s) for s in states]
    roots = {}
    for path, _ in items:
        root = "/".join(str(path).split("/")[:8])
        roots[root] = roots.get(root, 0) + 1
    print("  raw_inputs.file_states: voci", len(items), "| per radice:", sorted(roots.items()))
    print("  campi di una voce:", sorted(items[0][1]) if isinstance(items[0][1], dict) else type(items[0][1]).__name__)
print()
print("== LONG-COMPARE-pose-20261105.json, cella 49046/trained_head (PoseHead del teacher) ==")
doc = load("LONG-COMPARE-pose-20261105.json")
cells = next(c for c in find(doc, "cells") if isinstance(c, dict) and "49046/trained_head" in c)
for group in ("dynamic", "all"):
    g = cells["49046/trained_head"]["groups"][group]
    for k in ("E_dyn", "correlation", "variance_ratio", "level_mse"):
        print(f"  {group:8s} {k:15s} {g[k].get('point')!r:24} IC95 {g[k].get('ci95')}")
d = cells["49046/trained_head"]["groups"]["dynamic"]
rho, r = d["correlation"]["point"], d["variance_ratio"]["point"]
print("  identita' sulle dinamiche: 1 + r - 2*rho*sqrt(r) =", 1 + r - 2 * rho * math.sqrt(r), "| E_dyn =", d["E_dyn"]["point"])
print("  1 - rho^2 =", 1 - rho * rho, "| rho^2 =", rho * rho, "(ampiezza che renderebbe minimo E_dyn a pari correlazione) | r osservato =", r)
print("  con ampiezza piena (r = 1) e la stessa correlazione E_dyn varrebbe", 2 - 2 * rho)
print("  correlazione oltre la quale un sistema con r = 1 scende sotto l'E_dyn del FM:", 1 - d["E_dyn"]["point"] / 2)
e_fm = d["E_dyn"]["point"]
print("  E_dyn = 1 - rho^2 + (sqrt(r) - rho)^2: un altro sistema scende sotto il FM solo se |sqrt(r) - rho| < sqrt(rho^2 - (1 - E_dyn del FM)); 1 - E_dyn del FM =", 1 - e_fm)
print("  quindi gli serve rho >", math.sqrt(1 - e_fm), "| rho del FM meno questa soglia =", rho - math.sqrt(1 - e_fm), "| E_dyn del FM meno (1 - rho^2) =", e_fm - (1 - rho * rho))
print()
print("== Dosi del FM sullo stesso pannello (PoseHead, finestre dinamiche) ==")
for cell in sorted(c for c in cells if c.endswith("/trained_head")):
    e = cells[cell]["groups"]["dynamic"]["E_dyn"]
    print(f"  {cell:22s} E_dyn {e.get('point')!r} IC95 {e.get('ci95')}")
for refs in find(doc, "references"):
    if isinstance(refs, dict) and "trained_head" in refs:
        print("  references.trained_head:", refs["trained_head"])
        break
print()
print("== LONG-FIT-G49046-pose-20261105.json, cella trained_head: MAE per utente in gradi ==")
fit = load("LONG-FIT-G49046-pose-20261105.json")
cell = fit["cells"]["trained_head"]
print("  fit:", cell["fit"])
for group in ("all", "dynamic"):
    a = cell["analysis"]["groups"][group]
    rows = sorted(a["mae_per_user"].items())
    n = sum(v["n_valid_elements"] for _, v in rows)
    err = sum(v["error_sum_rad"] for _, v in rows)
    per = [v["error_sum_rad"] / v["n_valid_elements"] for _, v in rows]
    print(f"  gruppo {group}: finestre {a.get('n_selected_windows')}, utenti {len(rows)}, elementi validi {n}")
    print(f"    MAE pooled {err / n!r} rad = {math.degrees(err / n):.4f} gradi (nella ricevuta mae_rad = {a.get('mae_rad')!r})")
    print(f"    media a ugual peso dei {len(rows)} utenti: {math.degrees(sum(per) / len(per)):.4f} gradi")
    for (u, v), m in zip(rows, per):
        print(f"      {u}  elementi {v['n_valid_elements']:>8d} ({100 * v['n_valid_elements'] / n:6.3f}%)  MAE {math.degrees(m):7.3f} gradi")
