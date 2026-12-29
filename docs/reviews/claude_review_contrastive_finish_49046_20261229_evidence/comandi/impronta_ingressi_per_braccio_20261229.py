"""L'impronta degli ingressi (metadata_and_header_inventory_sha256) dipende dal braccio?

contrastive_c0_inputs.check_inputs la calcola da: righe del manifest con peso > 0 (load_index con manifest, radici,
cfg["datasets"], cfg["nested"]), cartella assoluta di ogni sessione (radici), impronta del sidecar, intestazioni degli
array EMG e di posa (cfg["loader"]["pose_root"]). Qui si confrontano, per le cinque celle e per C0-39237 (il recupero
474339, la cui impronta 3786138b... e' quella attesa), tutti gli ingressi che dipendono dal braccio o dalla dose.
Solo lettura dei file del candidato. Uso (dal clone del candidato, con src e scripts nel path):
  python -B impronta_ingressi_per_braccio_20261229.py
"""
import hashlib
import json
import sys

sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from release import contrastive_extension_jobs as jobs


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


cells = [("C0", 39237), ("C0", 49046), ("CN", 39237), ("CR", 39237), ("CN", 49046), ("CR", 49046)]
rows = {}
for arm, end in cells:
    cfg = jobs.recipe(arm, end)
    history = jobs.read(jobs.old.HISTORICAL / f"benchmark_{arm}.job.json")
    rows[(arm, end)] = {
        "datasets": digest(cfg["datasets"]), "nested": digest(cfg["nested"]), "pose_root": cfg["loader"]["pose_root"],
        "loader": digest(cfg["loader"]), "inputs": digest(history["inputs"]), "roots": digest(history["roots"]),
        "manifest_sha256": history["inputs"]["manifest"]["sha256"], "manifest_path": history["inputs"]["manifest"]["path"],
    }
ref = rows[("C0", 39237)]
print("riferimento C0-39237 (il recupero 474339):")
for k, v in ref.items():
    print("  %s = %s" % (k, v if k in ("pose_root", "manifest_path") else v[:16]))
print("radici:", jobs.read(jobs.old.HISTORICAL / "benchmark_C0.job.json")["roots"])
for cell in cells[1:]:
    diff = [k for k in ref if rows[cell][k] != ref[k]]
    print("%s-%d: ingressi dell'impronta uguali a C0-39237: %s%s" % (cell[0], cell[1], not diff, (" | diversi: %s" % diff) if diff else ""))
print("chiavi delle ricette che differiscono fra C0-39237 e le altre celle:")
base = jobs.recipe("C0", 39237)
for arm, end in cells[1:]:
    cfg = jobs.recipe(arm, end)
    print("  %s-%d: %s" % (arm, end, sorted(k for k in set(base) | set(cfg) if base.get(k) != cfg.get(k))))
