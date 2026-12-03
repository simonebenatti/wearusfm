import copy, json, gzip, hashlib
from release import contrastive_long_evidence as E
R0=E.checked_json(E.HISTORICAL,E.READOUT_SHA,gzip_sha=E.READOUT_GZIP_SHA)
D0=E.checked_json(E.DIAGNOSTIC,E.DIAGNOSTIC_SHA,gzip_sha=E.DIAGNOSTIC_GZIP_SHA)
E.check_explained_finding(R0,D0); print("REAL: accepted; status", R0["status"])
def P(r,arm="CN",pair="continuous__reload_a"): return r["arms"][arm]["resume"]["pairs"][pair]
def setv(p,k,v,consistent=True):
    p["floating_tensor_relative_to_left"][k]=v
    if consistent:  # keep comparison self-consistent so only the content check matters
        allowed={kk for kk,vv in p["floating_tensor_relative_to_left"].items() if vv>.01}
        p["floating_state_errors"]={kk:{"bound":.01,"relative_error":p["floating_tensor_relative_to_left"][kk]} for kk in allowed}
        p["failure_reasons"]=[f"{kk}: floating tensor exceeds historical 1%" for kk in sorted(allowed)]
        p["passed"]=not allowed
cases={}
def c(name):
    def deco(f): cases[name]=f; return f
    return deco
@c("quinto tensore >1% (param.0, coerente)")
def _(r,d): setv(P(r),"model.0" if "model.0" in P(r)["floating_tensor_relative_to_left"] else next(iter(P(r)["floating_tensor_relative_to_left"])),.02)
@c("quinto tensore >1% su continuous__reload_b")
def _(r,d): setv(P(r,pair="continuous__reload_b"),"optimizer.state.265.exp_avg",.0101)
@c("uno dei quattro sotto 1% (coerente)")
def _(r,d): setv(P(r),"optimizer.state.268.exp_avg",.009)
@c("exp_avg_sq 266 >1% (coerente)")
def _(r,d): setv(P(r),"optimizer.state.266.exp_avg_sq",.02)
@c("indice 265 exp_avg >1%")
def _(r,d): setv(P(r),"optimizer.state.265.exp_avg",.02)
@c("sostituzione 269->265 (resta quattro)")
def _(r,d):
    p=P(r); setv(p,"optimizer.state.269.exp_avg",.001); setv(p,"optimizer.state.265.exp_avg",.011)
@c("CR non passato (status)")
def _(r,d): r["arms"]["CR"]["resume"]["status"]=E.FAILURE
@c("CR con tensore >1% ma status/pass invariati")
def _(r,d): r["arms"]["CR"]["resume"]["pairs"]["continuous__reload_a"]["floating_tensor_relative_to_left"]["optimizer.state.266.exp_avg"]=.02
@c("CR passed False")
def _(r,d): r["arms"]["CR"]["resume"]["passed"]=False
@c("voce inconclusiva")
def _(r,d): r["inconclusive_reasons"]=["x"]
@c("repliche A/B: norma 1e-15")
def _(r,d): P(r,pair="reload_a__reload_b")["floating_tensor_relative_to_left"]["optimizer.state.0.exp_avg"]=1e-15
@c("repliche A/B: moto studente 1e-15")
def _(r,d): P(r,pair="reload_a__reload_b")["relative_to_left_displacement_from_initial"]["student"]=1e-15
@c("repliche A/B checkpoint diversi")
def _(r,d): P(r,pair="reload_a__reload_b")["final_checkpoint_sha256"]["reload_b"]="c"*64
@c("CR repliche diverse")
def _(r,d): P(r,"CR","reload_a__reload_b")["floating_tensor_relative_to_left"]["optimizer.state.0.exp_avg"]=1e-9
@c("studente .0101")
def _(r,d): P(r)["relative_to_left_displacement_from_initial"]["student"]=.0101
@c("teacher .0101 su CR")
def _(r,d): P(r,"CR")["relative_to_left_displacement_from_initial"]["teacher"]=.0101
@c("teacher NaN")
def _(r,d): P(r)["relative_to_left_displacement_from_initial"]["teacher"]=float("nan")
@c("norma NaN")
def _(r,d): P(r)["floating_tensor_relative_to_left"]["model.x"]=float("nan")
@c("diag status INCONCLUSIVE")
def _(r,d): d["status"]="INCONCLUSIVE"
@c("diag training_approved True")
def _(r,d): d["training_approved"]=True
@c("diag altro fork")
def _(r,d): d["historical"]["fork_sha256"]="0"*64
@c("diag altro rapporto")
def _(r,d): d["historical"]["report_sha256"]="0"*64
@c("diag update 546")
def _(r,d): d["update_observed"]=546
@c("diag ordinary actual diverso")
def _(r,d): d["actual_endpoint_sha256"]["ordinary"]="0"*64
@c("diag ordinary exact False")
def _(r,d): d["endpoint"]["ordinary"]["exact_payload"]=False
@c("diag historical_status PASSED")
def _(r,d): d["historical_status"]="PASSED"
@c("rapporto storico status PASSED")
def _(r,d): r["status"]="PASSED_FOR_REVIEW"
@c("C0 assente")
def _(r,d): del r["arms"]["C0"]
@c("bound 0.02")
def _(r,d): P(r)["bound"]=.02
@c("rng counter diff")
def _(r,d): P(r)["input_rng_counter_order_differences"]=["x"]
@c("steps 544,577")
def _(r,d): r["arms"]["CN"]["resume"]["steps"]=[544,577]
@c("boundary mismatch")
def _(r,d): r["arms"]["CN"]["resume"]["boundary_mismatches"]=["x"]
@c("missing active support")
def _(r,d): r["arms"]["CN"]["resume"]["missing_active_support"]=["x"]
@c("one percent gate False")
def _(r,d): r["arms"]["CN"]["resume"]["historical_one_percent_gate_applied"]=False
@c("norm count 6519")
def _(r,d): P(r)["floating_tensor_relative_to_left"].pop("optimizer.state.0.exp_avg")
@c("continuous ckpt diverso da evidence")
def _(r,d): r["arms"]["CN"]["evidence_sha256"]["checkpoint.pt"]="0"*64
@c("diag ref ordinary diverso")
def _(r,d): d["historical"]["reference_endpoint_sha256"]["ordinary"]="0"*64
@c("zero weight parity FAIL")
def _(r,d): r["zero_weight_parity"]["assessment"]["status"]="FAILED"
for name,f in cases.items():
    r,d=copy.deepcopy(R0),copy.deepcopy(D0); f(r,d)
    try: E.check_explained_finding(r,d); print("ACCETTATO  ",name)
    except (ValueError,KeyError,TypeError) as e: print("rifiutato  ",name,"|",type(e).__name__,str(e)[:90])
