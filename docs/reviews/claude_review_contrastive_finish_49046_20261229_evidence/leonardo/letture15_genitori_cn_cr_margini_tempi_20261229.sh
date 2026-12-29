# Sola lettura. Nessun file scritto, nessun job. Codice dei controlli: checkout congelato del recupero (a18fe524),
# i cui moduli di trainer, runner e lettori sono identici a quelli del candidato 79077c9f.
set -u
W=/leonardo_work/IscrB_WearUsFM
S=/leonardo_scratch/large/userexternal/$USER
echo "ora: $(date '+%d/%m/%Y %H:%M:%S %Z')"
echo "== A. contabilita' dei genitori a 5.000 con il comando di check_accounting"
sacct -X -n -P -j 66101775,66101777,66101801 -o JobIDRaw,JobName,State,ExitCode
echo "== B. inizio e fine dei job storici (per vedere le sovrapposizioni)"
sacct -X -n -P -j 66101775,66101777,66101801,67014911,21714,21716,110748,474339 -o JobIDRaw,JobName,State,Start,End,Elapsed,Submit
echo "== C. altri job dell'utente nei giorni delle tre campagne (senza MONALISA)"
for win in "2026-12-03T00:00 2026-12-06T00:00" "2026-12-16T00:00 2026-12-18T12:00" "2026-12-27T00:00 2026-12-30T00:00"; do
  set -- $win
  echo "-- finestra $1 .. $2"
  sacct -X -n -P -u "$USER" -S "$1" -E "$2" -o JobIDRaw,JobName,State,Start,End,Elapsed,AllocTRES | grep -v -E '\|(mona_|t1_|t2_|evalf_)' | cut -c1-230
done
echo "== D. collegamenti simbolici negli archivi dei genitori (atteso 0)"
for d in "$W/wearusfm_runs/archive/contrastive-c0-recovery-20261226/C0/39237" "$W/wearusfm_runs/archive/contrastive_targets_long_20261203"; do
  echo "$(find "$d" -type l | wc -l) collegamenti in ${d#$W/}"
done
echo "== E. dimensioni degli archivi (byte)"
for a in C0 CN CR; do for s in 5000 19618; do
  echo "$a/$s $(find "$W/wearusfm_runs/archive/contrastive_targets_long_20261203/$a/$s" -type f -printf '%s\n' | awk '{t+=$1} END {print t, NR " file"}')"
done; done
echo "C0/39237 (recupero) $(find "$W/wearusfm_runs/archive/contrastive-c0-recovery-20261226/C0/39237" -type f -printf '%s\n' | awk '{t+=$1} END {print t, NR " file"}')"
echo "== F. orari dei file del recupero su SCRATCH (solo metadati)"
RC="$S/wearusfm_runs/contrastive-c0-recovery-20261226"
stat -c '%y %s %n' "$RC/control/C0-39237/allocation.json" "$RC/control/C0-39237/input_check.json" "$RC/control/C0-39237/release.json" \
  "$RC/runs/C0-39237/numeric_profile.resume39237.rank0.json" "$RC/runs/C0-39237/ddp_resume_warmup.step0019619.rank0.json" \
  "$RC/runs/C0-39237/checkpoint_predecay.pt" "$RC/runs/C0-39237/summary.json" "$RC/control/C0-39237/first_update.json" \
  "$RC/control/C0-39237/progress.json" "$RC/control/C0-39237/phase_receipt.json" 2>&1 | sed -e "s#$S/##" | cut -c1-200
echo "-- file nella cartella di lavoro del recupero (nome e byte)"
ls -l "$RC/runs/C0-39237" | awk 'NR>1 {print $5, $9}' | grep -v -E 'ddp_(layout|resume_warmup)|numeric_profile' | cut -c1-120
echo "-- cartella di controllo"
ls -l "$RC/control/C0-39237" | awk 'NR>1 {print $5, $9}' | cut -c1-120
echo "-- log del job"
ls -l "$S/wearusfm_runs/" 2>/dev/null | awk '{print $5, $9}' | grep -E 'CONTRAST-REC-C0-39237-20261226_474339' | cut -c1-120
echo "== G. versione di SLURM"
sbatch --version
module purge >/dev/null 2>&1
module load profile/deeplrn >/dev/null 2>&1
module load cineca-ai/4.3.0 >/dev/null 2>&1
source "$W/venv_wearusfm/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "== H. timeout predefinito dei gruppi di processi in torch"
python3 -B -c "
import torch, torch.distributed.constants as c
print('torch', torch.__version__, '| default_pg_timeout', c.default_pg_timeout, '| default_pg_nccl_timeout', getattr(c, 'default_pg_nccl_timeout', 'assente'))"
cat > /dev/null <<'NOTA'
Lo script Python qui sotto arriva a python3 su stdin: nessun file viene creato.
NOTA
for ARM in CN CR C0; do
echo "== I. genitori di $ARM a 5.000 e 19.618: verifica che fara' la validazione, margini di copertura, righe delle metriche"
ARM=$ARM python3 -B - <<'PY'
import json, os, sys, time, resource
from pathlib import Path
CODE = "/leonardo_work/IscrB_WearUsFM/wearusfm_campaigns/contrastive-c0-recovery-20261226"
sys.path.insert(0, CODE + "/src"); sys.path.insert(0, CODE + "/scripts")
arm = os.environ["ARM"]
import torch
from release import contrastive_extension_jobs as base
from release.contrastive_long_readout import verify_recorded_phase
from release.contrastive_extension_readout import _check_update
from release.contrastive_extension_recipe import recipe
from contrastive_prepare import config_from_dict, _read_json_line
from wearusfm.training.contrastive_objectives import ContrastiveConfig
def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF); return r.ru_utime + r.ru_stime
def q(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))]
t0 = time.time()
for step in (5000, 19618):
    folder = base.archive(arm, step)
    rec = json.loads((folder / "phase_receipt.json").read_bytes())
    bad = [n for n, pin in rec["files"].items() if base.identity(folder / n) != pin]
    try:
        obs = verify_recorded_phase(folder, arm, step, base.sources.RELEASE_SOURCE)
        same = obs == rec["observations"]
    except Exception as exc:
        same = "FALLITO: %s %s" % (type(exc).__name__, exc)
    print("  %s-%d: job %s | %d file della ricevuta, diversi %d | osservazioni riprodotte uguali alla ricevuta: %s" % (arm, step, rec["slurm_job_id"], len(rec["files"]), len(bad), same))
folder = base.archive(arm, 19618)
summary = json.load(open(folder / "summary.json"))
c = summary["contrastive"]
blocks = c["coverage_completed_blocks"]
pol = blocks[0]["policy"]
print("  soglie di copertura:", {k: pol[k] for k in ("coverage_min_queries", "coverage_dataset_fraction", "coverage_nce_fraction", "coverage_rnc_fraction")}, "| esenti:", blocks[0]["exempt_datasets"])
def margins(blocks):
    mq = min((r["queries"], d, b["through_step"]) for b in blocks for d, r in b["datasets"].items() if not r["exempt"])
    mf = min((r["fraction"], d, b["through_step"]) for b in blocks for d, r in b["datasets"].items() if not r["exempt"])
    return {"blocchi": len(blocks), "tutti_passati": all(b["passed"] for b in blocks), "min_queries": mq, "min_fraction": (round(mf[0], 4), mf[1], mf[2]),
            "min_nce_fraction": round(min(b["nce_fraction"] for b in blocks), 4), "min_rnc_active_fraction": round(min(b["rnc_active_fraction"] for b in blocks), 4)}
print("  copertura fino a 19.618:", margins(blocks), "| blocco parziale:", c["coverage_partial_block"]["updates"], "| fallito:", c["coverage_failed_block"])
state = torch.load(str(folder / "checkpoint.pt"), map_location="cpu", weights_only=False, mmap=True)
print("  alarm_counts nel checkpoint:", state["alarm_counts"], "| regola:", state["config"].get("alarm"))
cfg = config_from_dict(recipe(arm, 39237))
objective = ContrastiveConfig(**cfg.contrastive)
ok = {"1-5000": 0, "5001-19618": 0}; ko = {"1-5000": [], "5001-19618": []}
alarm_rows = 0; tstep = []; tdata = []
with open(folder / "metrics.jsonl", "rb") as f:
    for step, line in enumerate(f, 1):
        row = _read_json_line(line)
        key = "1-5000" if step <= 5000 else "5001-19618"
        alarm_rows += "alarm" in row
        try:
            _check_update(row, step, cfg, objective); ok[key] += 1
        except Exception as exc:
            ko[key].append("%d: %s" % (step, exc))
        if step > 5000:
            tstep.append(row["t_step_s"]); tdata.append(row["t_data_s"])
print("  righe lette:", step, "| con chiave alarm:", alarm_rows)
for key in ok:
    print("  _check_update con la ricetta %s-39237, righe %s: superate %d, fallite %d%s" % (arm, key, ok[key], len(ko[key]), (" | prime: " + "; ".join(ko[key][:3])) if ko[key] else ""))
n = len(tstep)
print("  tempi 5.001-19.618 (%d righe): t_step_s media %.4f p50 %.4f p95 %.4f p99 %.4f max %.2f somma %.0f | t_data_s media %.4f p95 %.4f p99 %.4f max %.2f | righe con t_data_s > 5 s: %d, > 30 s: %d" % (
    n, sum(tstep) / n, q(tstep, .5), q(tstep, .95), q(tstep, .99), max(tstep), sum(tstep), sum(tdata) / n, q(tdata, .95), q(tdata, .99), max(tdata), sum(x > 5 for x in tdata), sum(x > 30 for x in tdata)))
print("  tempo reale %.1f s, CPU %.1f s" % (time.time() - t0, cpu()))
PY
done
echo "== L. recupero C0 a 39.237: margini di copertura, allarmi, tempi, preparazione"
python3 -B - <<'PY'
import json, sys, time, resource
from pathlib import Path
CODE = "/leonardo_work/IscrB_WearUsFM/wearusfm_campaigns/contrastive-c0-recovery-20261226"
sys.path.insert(0, CODE + "/src"); sys.path.insert(0, CODE + "/scripts")
import torch
from contrastive_prepare import _read_json_line
def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF); return r.ru_utime + r.ru_stime
def q(v, p):
    v = sorted(v); return v[min(len(v) - 1, int(p * len(v)))]
REC = Path("/leonardo_work/IscrB_WearUsFM/wearusfm_runs/archive/contrastive-c0-recovery-20261226/C0/39237")
summary = json.load(open(REC / "summary.json")); c = summary["contrastive"]; blocks = c["coverage_completed_blocks"]
mq = min((r["queries"], d, b["through_step"]) for b in blocks for d, r in b["datasets"].items() if not r["exempt"])
mf = min((r["fraction"], d, b["through_step"]) for b in blocks for d, r in b["datasets"].items() if not r["exempt"])
print("  copertura fino a 39.237: blocchi", len(blocks), "| tutti passati", all(b["passed"] for b in blocks), "| min queries", mq, "| min fraction", (round(mf[0], 4), mf[1], mf[2]),
      "| min nce_fraction", round(min(b["nce_fraction"] for b in blocks), 4), "| min rnc_active_fraction", round(min(b["rnc_active_fraction"] for b in blocks), 4))
late = blocks[19:]
print("  solo i 19 blocchi del recupero: min queries", min((r["queries"], d, b["through_step"]) for b in late for d, r in b["datasets"].items() if not r["exempt"]),
      "| min fraction", min((round(r["fraction"], 4), d, b["through_step"]) for b in late for d, r in b["datasets"].items() if not r["exempt"]))
print("  dataset attesi:", c.get("expected_datasets"))
print("  ultimo blocco, per dataset:", {d: (r["queries"], round(r["fraction"], 3), r["exempt"]) for d, r in blocks[-1]["datasets"].items()})
state = torch.load(str(REC / "checkpoint.pt"), map_location="cpu", weights_only=False, mmap=True)
print("  alarm_counts nel checkpoint:", state["alarm_counts"], "| regola:", state["config"].get("alarm"))
release = json.load(open(REC / "release.json")); scan = json.load(open(REC / "input_check.json")); rec = json.load(open(REC / "phase_receipt.json"))
print("  preparation_s: release", release["preparation_s"], "| input_check", scan["preparation_s"], "| time_limit_s", release["time_limit_s"], "| config uguale alla release:", rec["files"]["C0.39237.config.json"]["sha256"] == release["config_sha256"])
print("  ricevuta: archive_copy_verify_s", rec.get("archive_copy_verify_s"), "| slurm_walltime_notice", rec.get("slurm_walltime_notice"))
print("  progress.json:", open(REC / "progress.json").read().strip()[:600])
alarm_rows = 0; tstep = []; tdata = []
with open(REC / "metrics.jsonl", "rb") as f:
    for step, line in enumerate(f, 1):
        if step <= 19618: continue
        row = _read_json_line(line)
        alarm_rows += "alarm" in row
        tstep.append(row["t_step_s"]); tdata.append(row["t_data_s"])
n = len(tstep)
print("  tempi 19.619-39.237 (%d righe, chiave alarm in %d): t_step_s media %.4f p50 %.4f p95 %.4f p99 %.4f max %.2f somma %.0f | t_data_s media %.4f p95 %.4f p99 %.4f max %.2f | righe con t_data_s > 5 s: %d, > 30 s: %d" % (
    n, alarm_rows, sum(tstep) / n, q(tstep, .5), q(tstep, .95), q(tstep, .99), max(tstep), sum(tstep), sum(tdata) / n, q(tdata, .95), q(tdata, .99), max(tdata), sum(x > 5 for x in tdata), sum(x > 30 for x in tdata)))
print("  CPU %.1f s" % cpu())
PY
echo "fine: $(date '+%d/%m/%Y %H:%M:%S %Z')"
