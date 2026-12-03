"""Controlli sulla premessa di O-B con i dati veri dei benchmark del 21/11 e del diagnostico del 27/11.
Uso: python ob_premessa.py <clone> <cartella controlli>. Sola lettura."""
import json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "scripts"))
sys.path.insert(0, str(Path(sys.argv[1]) / "src"))
from release import contrastive_long_readout as R

clone, here = Path(sys.argv[1]), Path(sys.argv[2])
B = clone / "results/infra/contrastive_targets_20261118/benchmark_execution_20261121"
est = json.loads((clone / "results/infra/contrastive_targets_20261118/training_proposal_20261202/estimate.json").read_bytes())
rows = {}
print("== 1. confronto di ogni benchmark con se stesso tramite prefix_gradients (la funzione vera di O-B)")
for arm in ("C0", "CN", "CR"):
    ref = B / arm / "metrics.jsonl"
    out = R.prefix_gradients(ref, ref, est["arms"][arm]["metrics_sha256"])
    lines = [json.loads(l) for l in ref.read_text().splitlines()]
    rows[arm] = lines
    print(arm, "righe:", len(lines), "passi:", lines[0]["step"], "-", lines[-1]["step"], "| valori confrontati:", out["values_compared"])
    print("   per campo:", {k: v for k, v in out["fields_compared"].items() if v})
print("== 2. a quali passi compaiono i campi non presenti a ogni passo (C0)")
for name in R.FIELDS:
    steps = [r["step"] for r in rows["C0"] if name in r]
    if 0 < len(steps) < 576:
        print(f"   {name}: {len(steps)} passi; primi {steps[:6]} ... ultimi {steps[-3:]}")
print("== 3. uguaglianza bit a bit fra bracci sui campi comuni (prefisso prima della rampa)")
bits = lambda v: struct.pack("!d", v)
for a, b in (("C0", "CN"), ("C0", "CR"), ("CN", "CR")):
    first = None; same = 0
    for ra, rb in zip(rows[a], rows[b]):
        common = [n for n in ("grad_norm", "grad_clip_factor") if n in ra and n in rb]
        if all(bits(ra[n]) == bits(rb[n]) for n in common): same += 1
        elif first is None: first = ra["step"]
    print(f"   {a} contro {b}: passi con grad_norm e grad_clip_factor identici = {same}; primo passo diverso = {first}")
print("== 4. diagnostico del 27/11 (altro job, sei giorni dopo, codice del diagnostico) contro il benchmark CN continuo, passi 545-576")
for kind in ("warm", "ordinary"):
    diag = [json.loads(l) for l in (here / f"diag_{kind}.metrics.jsonl").read_text().splitlines()]
    by_step = {r["step"]: r for r in diag if isinstance(r.get("step"), int)}
    cmp_n = diff_n = 0; first = None
    for r in rows["CN"]:
        s = r["step"]
        if s < 545 or s not in by_step: continue
        for n in R.FIELDS:
            if n in r and n in by_step[s]:
                cmp_n += 1
                if bits(r[n]) != bits(by_step[s][n]):
                    diff_n += 1; first = first or (s, n)
    print(f"   {kind}: righe del diagnostico {len(diag)} (passi {min(by_step)}-{max(by_step)}); valori di gradiente confrontati {cmp_n}; diversi {diff_n}; primo scarto {first}")
print("== 5. tipi: 'step' intero e campi float in tutte le righe dei tre benchmark")
for arm in rows:
    bad = [(r.get("step"), n) for r in rows[arm] for n in R.FIELDS if n in r and type(r[n]) is not float]
    print(f"   {arm}: step tutti int = {all(type(r.get('step')) is int for r in rows[arm])}; campi non float = {bad[:3]}")
