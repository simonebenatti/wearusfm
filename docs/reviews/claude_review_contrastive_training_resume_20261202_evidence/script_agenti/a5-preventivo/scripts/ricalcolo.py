"""Ricalcolo indipendente del preventivo (revisore a5). Solo lettura delle evidenze."""
import csv, gzip, hashlib, json, math, sys
from fractions import Fraction as F
from pathlib import Path
C = Path(sys.argv[1]) / "results/infra/contrastive_targets_20261118"
B = C / "benchmark_execution_20261121"
raw = gzip.decompress((C / "readout_execution_20261121/preflight_readout.json.gz").read_bytes())
print("readout sha", hashlib.sha256(raw).hexdigest())
rd = json.loads(raw)
sacct = {r["JobIDRaw"]: r for r in csv.DictReader((B / "allocation.sacct.tsv").read_text().splitlines(), delimiter="|")}
est = json.loads((C / "training_proposal_20261202/estimate.json").read_text())
JOB = {"C0": "65017240", "CN": "65017310", "CR": "65020151"}
def diag_prod(u):  # predicate from contrastive_objectives.wants_gradients, production recipe
    return u % 100 == 0 or u in (256, 512, 1962, 5000, 19618) or 513 <= u <= 576
nd = {ph: sum(diag_prod(u) for u in r) for ph, r in {"1-5000": range(1, 5001), "5001-19618": range(5001, 19619), "tot": range(1, 19619)}.items()}
print("passi diagnostici in produzione", nd, "frazione", nd["tot"] / 19618)
tot_proj = 0.0; tot_req_s = 0; out = {}
for arm, job in JOB.items():
    rows = [json.loads(l) for l in (B / arm / "metrics.jsonl").read_text().splitlines()]
    s = json.loads((B / arm / "summary.json").read_text())
    assert [r["step"] for r in rows] == list(range(1, 577)) and s["stopped"] == "max_steps"
    ts = [r["t_step_s"] for r in rows]; td = [r["t_data_s"] for r in rows]
    isd = ["contrast_global_grad_base" in r for r in rows]
    norm = [t for t, d in zip(ts[8:], isd[8:]) if not d]; dia = [t for t, d in zip(ts[8:], isd[8:]) if d]
    mn, md = sum(norm) / len(norm), sum(dia) / len(dia)
    # steady state: normal steps 9..512 only (before dense window) and 300..512
    norm_pre = [t for t, d, r in zip(ts, isd, rows) if not d and 9 <= r["step"] <= 512]
    norm_late = [t for t, d, r in zip(ts, isd, rows) if not d and 300 <= r["step"] <= 512]
    srt = sorted(norm); med = srt[len(srt) // 2]
    el = s["elapsed_s"]; alloc = int(sacct[job]["ElapsedRaw"])
    cost = max(el / 576, mn + 0.02 * max(0, md - mn))
    prem_prod = nd["tot"] / 19618
    cost_prod_diag = mn + prem_prod * (md - mn)
    overhead_trainer = el - sum(ts)
    phases = []
    for n in (5000, 14618):
        w = cost * n; cap = 300 * math.ceil((1.5 * w + 300) / 300)
        phases.append(dict(n=n, wall_s=w, gpu_h=4 * w / 3600, cap_s=cap, cap_gpu_h=4 * cap / 3600, cap_core_h=32 * cap / 3600))
        tot_proj += w; tot_req_s += cap
    e = est["arms"][arm]
    ok = all(abs(p["wall_s"] - q["projected_wall_s"]) < 1e-3 and p["cap_s"] == q["requested_wall_s"] for p, q in zip(phases, e["phases"]))
    fr = rd["arms"][arm]["resources"]
    out[arm] = dict(n_norm=len(norm), n_diag=len(dia), mean_norm=mn, mean_diag=md, median_norm=med,
                    mean_norm_9_512=sum(norm_pre) / len(norm_pre), mean_norm_300_512=sum(norm_late) / len(norm_late),
                    first8_sum=sum(ts[:8]), step1=ts[0], sum_tstep=sum(ts), elapsed=el, el_over_576=el / 576,
                    alloc_elapsed=alloc, startup_outside_trainer=alloc - el, overhead_trainer=overhead_trainer,
                    tdata_max=max(td), tdata_sum=sum(td), tdata_sum_from9=sum(td[8:]),
                    cost=cost, cost_prod_diag_premium=cost_prod_diag, phases=phases, match_estimate=ok,
                    match_readout=(fr["phase_allocation_seconds"] == [p["cap_s"] for p in phases] and math.isclose(fr["conservative_update_s"], cost, rel_tol=1e-12)))
    t5 = [t for t, r in zip(ts, rows) if r["step"] in (500, 501, 544, 545, 576)]
    out[arm]["t_step_500_501_544_545_576"] = t5
for a, v in out.items():
    print(a, json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items() if k != "phases"}))
    for p in v["phases"]: print("   ", {k: round(x, 4) if isinstance(x, float) else x for k, x in p.items()})
proj_gpu = 4 * tot_proj / 3600; req_gpu = F(4 * tot_req_s, 3600); req_core = F(32 * tot_req_s, 3600) + F(4 * 240, 3600)
mg = F(4 * 6 * 360, 3600); mc = F((32 * 6 + 4) * 360, 3600)
print("proiezione GPU-h", proj_gpu, "core-h", 32 * tot_proj / 3600)
print("richieste GPU-h", req_gpu, float(req_gpu), "core-h", float(req_core))
print("margine GPU-h", float(mg), "core-h", float(mc), "inviluppo", float(req_gpu + mg), float(req_core + mc))
print("per braccio richieste", {a: sum(p["cap_gpu_h"] for p in v["phases"]) for a, v in out.items()})
print("readout allocations", rd["training_allocations_gpu_hours"])
print("walltimes h:m", {a: [f"{p['cap_s']//3600}h{(p['cap_s']%3600)//60:02d}" for p in v["phases"]] for a, v in out.items()})
print("projected h per arm", {a: sum(p["wall_s"] for p in v["phases"]) / 3600 for a, v in out.items()})
print("phase sums proj gpu", sum(v["phases"][0]["gpu_h"] for v in out.values()), sum(v["phases"][1]["gpu_h"] for v in out.values()))
