"""Controlli finali della review, tutti in sola lettura.

1. Il submitter comune del Mac coincide byte per byte con quello del commit esaminato.
2. Dimensione delle metriche dei benchmark: byte per riga e stima dell'archivio su WORK.
3. Il comando di lettura anticipata di O-B: file completo, file ancora corto, file con uno scarto.
4. Limite del trainer contro la proiezione del preventivo.
5. Impronte dei quattro ingressi piccoli lette su Leonardo contro quelle fissate nel pacchetto.

Uso: python controlli_finali.py   (dal Mac; non scrive nel clone)
"""
import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path

CLONE = Path("/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_release/clone")
AREA = CLONE / "results/infra/contrastive_targets_20261118"
BENCH = AREA / "benchmark_execution_20261121"
SHARED = Path("/Users/simonebenatti/Documents/ChatGPT/FM per EMG/wearusfm-gpt-science/scripts/submit_job.py")
CHECKPOINT_BYTES = 463_190_144  # letto su Leonardo il 03/12 (letture_20261203.out.txt)

sys.path.insert(0, str(CLONE / "scripts"))
sys.path.insert(0, str(CLONE / "src"))
from release import contrastive_long_readout as R  # noqa: E402


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


print("== 1. submitter comune del Mac contro quello del commit esaminato")
a, b = sha(CLONE / "scripts/submit_job.py"), sha(SHARED)
print("   commit :", a)
print("   comune :", b)
print("   uguali :", a == b)

print("== 2. metriche dei benchmark e stima dell'archivio su WORK")
per_row = []
for arm in ("C0", "CN", "CR"):
    path = BENCH / arm / "metrics.jsonl"
    rows = len(path.read_text().splitlines())
    size = path.stat().st_size
    per_row.append(size / rows)
    print(f"   {arm}: {rows} righe, {size} byte, {size / rows:.0f} byte per riga")
mean = sum(per_row) / len(per_row)
m5, m19 = mean * 5000, mean * 19618
per_arm = 2 * CHECKPOINT_BYTES + m5 + m19
print(f"   metriche stimate: {m5 / 1e6:.0f} MB a 5.000 righe, {m19 / 1e6:.0f} MB a 19.618 righe")
print(f"   archivio stimato: {per_arm / 1e9:.2f} GB per braccio, {3 * per_arm / 1e9:.2f} GB per i tre bracci")

print("== 3. comando di lettura anticipata di O-B (stessa funzione del lettore di chiusura)")
estimate = R.read(R.PROPOSAL / "estimate.json")
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    rows = (BENCH / "C0" / "metrics.jsonl").read_text().splitlines()
    cases = {
        "file completo piu' 24 righe (600 righe)": rows + rows[:24],
        "file ancora corto (300 righe)": rows[:300],
    }
    changed = [json.loads(r) for r in rows]
    value = changed[128]["grad_norm"]  # riga del passo 129
    changed[128]["grad_norm"] = struct.unpack("!d", struct.pack("!q", struct.unpack("!q", struct.pack("!d", value))[0] + 1))[0]
    cases["scarto di 1 ULP (ultimo bit del float) su grad_norm al passo 129"] = [json.dumps(r) for r in changed]
    for name, content in cases.items():
        folder = tmp / str(abs(hash(name))) / "C0"
        folder.mkdir(parents=True)
        (folder / "metrics.jsonl").write_text("\n".join(content) + "\n")
        try:
            out = R.prefix_gradients(folder / "metrics.jsonl", R.BENCHMARK / "C0" / "metrics.jsonl",
                                     estimate["arms"]["C0"]["metrics_sha256"])
            print(f"   {name}: ACCETTATO, valori confrontati {sum(out['fields_compared'].values())}")
        except Exception as exc:  # il messaggio e' cio' che vedrebbe l'operatore
            print(f"   {name}: {type(exc).__name__}: {exc}")

print("== 4. limite del trainer (tempo richiesto meno 300 s) contro la proiezione")
for arm, item in estimate["arms"].items():
    for phase in item["phases"]:
        limit = phase["requested_wall_s"] - 300
        print(f"   {arm}-{phase['end_step']}: proiezione {phase['projected_wall_s']:.0f} s, limite {limit} s, "
              f"margine {100 * (limit / phase['projected_wall_s'] - 1):.1f}%, "
              f"GPU-ore attese {phase['projected_gpu_h']:.2f}, richieste {phase['requested_gpu_h']:.2f}")
    print(f"   {arm}: {item['update_s']:.3f} s per aggiornamento; 576 passi in {576 * item['update_s'] / 60:.1f} minuti, "
          f"5.000 in {5000 * item['update_s'] / 60:.0f} minuti")

print("== 5. ingressi piccoli: impronte lette su Leonardo alle 18:24 contro quelle fissate nel pacchetto")
read_on_cluster = {
    "manifest": "6d6d8167b882eb4079fcc566748028dc6de81692859f220a0246291c198574ec",
    "scales": "76486d882b5deeca66f152c3541534e9f35efca35f944f6f8677b6478b877486",
    "window_seconds": "e660e324a28a339c038ed07dbaa7d4c358f78f613cd32226eea3f522119a48b0",
    "pose_stats": "757f2aeebf688063747d50e55d983dd6b3c4cea268ce43d2bae06f3e99524a7e",
}
for arm in ("C0", "CN", "CR"):
    pinned = json.loads((AREA / "releases/benchmark_20261121" / f"benchmark_{arm}.job.json").read_text())["inputs"]
    same = {k: pinned[k]["sha256"] == v for k, v in read_on_cluster.items()}
    print(f"   {arm}: {same}")
