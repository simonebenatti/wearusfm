"""Offline audit of the published collection; no inference or training."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
root=Path("results/infra/real_pose_paired_20261216")
e=root/"execution"; a=e/"analysis"
H=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan=json.load(open(root/"plan.json")); ph=H(root/"plan.json")
chain=("preflight","benchmark","infer","analysis"); previous=None
for stage in chain:
 r=json.load(open(e/"receipts"/(stage+".json")))
 assert r["complete"] is True and r["code_sha"]=="db16bc7b643f739659d5896a834d9ffbc0c45bbb"
 assert r["plan_sha256"]==ph and r["logical_id"]==plan["stages"][stage]["id"]
 assert r["previous_receipt_sha256"]==previous
 assert H(e/r["result"])==r["result_sha256"]
 previous=H(e/"receipts"/(stage+".json"))
idx=json.load(open(a/"analysis.json"))
for name,pin in idx["artifacts"].items():
 p=a/name
 assert p.stat().st_size==pin["bytes"] and H(p)==pin["sha256"]
manifest=json.load(open(e/"preflight/manifest.json"))
bench=json.load(open(e/"benchmark/benchmark.json"))
infer=json.load(open(e/"inference/inference.json"))
assert idx["manifest_sha256"]==bench["manifest_sha256"]==infer["manifest_sha256"]==H(e/"preflight/manifest.json")
assert infer["benchmark_sha256"]==H(e/"benchmark/benchmark.json")
assert idx["inference_receipt_sha256"]==H(e/"inference/inference.json")
assert infer["n_rows"]==18548 and infer["endpoint_count"]==13818260 and infer["status"]=="passed"
result=json.load(open(a/"results.json")); acc=json.load(open(a/"accumulators.json"))
assert result["bootstrap"]["seed"]==20261102 and result["bootstrap"]["replicates"]==2000
users=result["bootstrap"]["users"]; assert len(users)==15 and users==sorted(users)
counts=list(csv.DictReader(open(a/"counts.csv"))); assert len(counts)==30
counts={(r["group"],r["user"]):r for r in counts}
rng=np.random.default_rng(20261102); draws=rng.integers(0,15,(2000,15),dtype=np.int64)
h=hashlib.sha256(json.dumps([draws.dtype.str,draws.shape]).encode());h.update(draws.tobytes())
assert h.hexdigest()==result["bootstrap"]["indices_sha256"]
samples={m:{k:[] for k in ("E_dyn","rho","r","mae_all_deg","mae_dynamic_deg","pooled_mae_all_rad","pooled_mae_dynamic_rad")} for m in ("fm","raw","ema")}
for ids in [np.arange(15),*draws]:
 selected=[users[int(i)] for i in ids]
 for model in samples:
  sums={k:sum(acc["centered"][model][u]["sums"][k] for u in selected) for k in ("centered","vary","varp","cov")}
  vals={"E_dyn":sums["centered"]/sums["vary"],"rho":sums["cov"]/np.sqrt(sums["varp"]*sums["vary"]),"r":sums["varp"]/sums["vary"]}
  for group in ("all","dynamic"):
   errors=[acc["absolute_error_sums_rad"][model][group][u] for u in selected]
   n=[int(counts[group,u]["valid_elements"]) for u in selected]
   vals["mae_"+group+"_deg"]=np.mean([err/count*180/np.pi for err,count in zip(errors,n)])
   vals["pooled_mae_"+group+"_rad"]=sum(errors)/sum(n)
  for k,v in vals.items():samples[model][k].append(v)
worst=0.
def check(values,ref):
 global worst
 assert ref["evaluable"] and ref["invalid_replicates"]==0
 v=np.asarray(values);err=max(abs(v[0]-ref["point"]),np.max(abs(np.percentile(v[1:],[2.5,97.5])-ref["ci95"])))
 worst=max(worst,float(err));assert err<1e-11
for m,metrics in samples.items():
 for k,v in metrics.items():check(v,result["levels"][m][k])
for model in ("raw","ema"):
 c=result["comparisons"][model]
 for k,v in samples["fm"].items():check(np.asarray(samples[model][k])-v,c[k+"_TEMP_minus_FM"])
 gain=100*(1-np.asarray(samples["fm"]["E_dyn"])/samples[model]["E_dyn"]);check(gain,c["G_percent"])
 assert c["reading"]=="vantaggio_pratico_FM" and gain[0]>=2 and c["G_percent"]["ci95"][0]>0
for model in samples:
 l=result["levels"][model]
 assert abs(l["E_dyn"]["point"]-(1+l["r"]["point"]-2*l["rho"]["point"]*np.sqrt(l["r"]["point"])))<1e-12
assert sum(int(v["valid_elements"]) for (g,u),v in counts.items() if g=="all")==41195100
assert sum(int(v["centered_elements"]) for (g,u),v in counts.items() if g=="dynamic")==20119920
out={"status":"passed","all_four_receipts_code_plan_chain_and_result_hashes_verified":True,"all_analysis_artifacts_hashes_verified":True,"all_levels_and_paired_intervals_recomputed_from_archived_user_accumulators":True,"maximum_absolute_numerical_difference":worst,"bootstrap_seed":20261102,"bootstrap_replicates":2000,"bootstrap_indices_digest_verified":True,"windows":18548,"users":15,"all_valid_elements":41195100,"centered_dynamic_elements":20119920,"no_new_inference_or_training":True,"raw_G":result["comparisons"]["raw"]["G_percent"],"ema_G":result["comparisons"]["ema"]["G_percent"]}
(e/"collection_verification.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))
