# Sola lettura. (A) reservation dal 01/01; (B) il controllo del genitore che il runner fara' in validazione,
# riprodotto sui genitori veri con il codice del checkout del recupero (moduli identici nel candidato).
set -u
W=/leonardo_work/IscrB_WearUsFM
echo "ora: $(date '+%d/%m/%Y %H:%M:%S %Z')"
echo "== A reservation"
scontrol show reservation s_res_cmcc | tr ' ' '\n' | grep -E '^(ReservationName|StartTime|EndTime|NodeCnt|CoreCnt|PartitionName|Flags|TRES|Accounts|State)=' | grep -v -i 'users='
scontrol show reservation | tr ' ' '\n' | grep -E '^(ReservationName|NodeCnt|PartitionName|StartTime|EndTime)=' | paste - - - - - 2>/dev/null | head -8
echo "== B validate_parent sui genitori veri"
module purge >/dev/null 2>&1
module load profile/deeplrn >/dev/null 2>&1
module load cineca-ai/4.3.0 >/dev/null 2>&1
source "$W/venv_wearusfm/bin/activate"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B - <<'PY'
import json, sys, time
t0 = time.time()
CODE = "/leonardo_work/IscrB_WearUsFM/wearusfm_campaigns/contrastive-c0-recovery-20261226"
sys.path.insert(0, CODE + "/src"); sys.path.insert(0, CODE + "/scripts")
import torch
from release import contrastive_extension_recipe as ext
print("torch", torch.__version__, "| moduli da", ext.__file__)
REC = "/leonardo_work/IscrB_WearUsFM/wearusfm_runs/archive/contrastive-c0-recovery-20261226/C0/39237/"
LONG = "/leonardo_work/IscrB_WearUsFM/wearusfm_runs/archive/contrastive_targets_long_20261203/%s/19618/"
release = json.load(open(REC + "release.json"))
print("release del recupero, chiavi:", sorted(release))
print("campaign:", release["campaign"], "| recovery_campaign:", release.get("recovery_campaign"), "| endpoint:", release["endpoint"], "| source:", release["source_sha256"][:16])
def prova(etichetta, folder, rel):
    summary = json.load(open(folder + "summary.json"))
    state = torch.load(folder + "checkpoint.pt", map_location="cpu", weights_only=False, mmap=True)
    c = summary.get("contrastive", {})
    print("--", etichetta)
    print("   summary: steps", summary.get("steps"), "| stopped", summary.get("stopped"), "| warmup", summary.get("contrastive_resume_warmup"), "| code", summary.get("code"))
    print("   checkpoint: step", state.get("step"), "| world_size", state.get("world_size"), "| policy", state.get("ddp_resume_policy"), "| max_steps", state["config"]["max_steps"], "| braccio", state["config"]["contrastive"]["arm"], "| queue.last_step", state["contrastive_state"]["queue"]["last_step"], "| rank_rng", len(state["rank_rng"]))
    print("   provenance.source del checkpoint:", state["contrastive_provenance"]["source_sha256"][:16], "| attesa da parent_source:", ext.parent_source(rel)[:16])
    try:
        ext.validate_parent(rel, summary, state)
        print("   validate_parent: SUPERATO")
    except Exception as exc:
        print("   validate_parent: FALLITO:", type(exc).__name__, exc)
prova("C0-49046 sul genitore vero (recupero a 39.237)", REC, dict(release, endpoint=49046))
for arm in ("CN", "CR"):
    prova("%s-39237 sul genitore vero a 19.618" % arm, LONG % arm, dict(release, arm=arm, endpoint=39237))
prova("riscontro: C0-39237 sul genitore a 19.618 (gia' superato in produzione dal recupero)", LONG % "C0", dict(release, endpoint=39237))
print("secondi:", round(time.time() - t0, 1))
PY
echo "fine: $(date '+%d/%m/%Y %H:%M:%S %Z')"
