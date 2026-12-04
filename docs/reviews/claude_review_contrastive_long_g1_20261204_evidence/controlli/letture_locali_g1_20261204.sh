#!/bin/bash
# Sul Mac, dalla radice del worktree, dopo `git fetch origin`. Sola lettura del repository.
# Uso: bash <questo file> > letture_locali_g1_20261204.out.txt
REL=d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545   # release rivista il 03/12
TIP=e8463320fb1cd73626be139eca7d9fab8a5945f9   # punta di GPT con G-1
DEP=08f9281177517a81c6564e59b2cdb7667507ebe6   # commit consegnato su Leonardo (binding)
OPS=a3bcc7c2a4080f25b46e7aa32247fb532e2f00f8   # commit della chat di lancio con la decisione sul tetto
echo "lettura del $(date '+%d/%m/%Y %H:%M:%S')"
echo "== punte su origin"
git ls-remote origin refs/heads/codex/contrastive-target-windows-20261118 refs/heads/claude/scaling-49046-ops-20261123 refs/heads/worktree-claude-training-engine
echo "== commit di GPT dopo la release rivista: SHA, ora del commit, titolo"
git log --format='%H %cI %s' "$REL..$TIP"
echo "== file cambiati da GPT dopo la release rivista"
git diff --stat "$REL" "$TIP"
echo "== il commit consegnato differisce dalla release rivista solo per il file di binding? git diff --stat $REL $DEP"
git diff --stat "$REL" "$DEP"
echo "== il piano statistico e il comparatore sono uguali nella release, alla punta di GPT e nel commit consegnato? (righe vuote = uguali)"
echo "-- git diff --stat $REL $TIP -- plan.json, contrastive_compare.py, scripts/release, src/wearusfm/training/ddp_layout.py"
git diff --stat "$REL" "$TIP" -- results/infra/contrastive_targets_20261118/plan.json scripts/contrastive_compare.py scripts/release src/wearusfm/training/ddp_layout.py
echo "-- git diff --stat $REL $DEP -- plan.json, contrastive_compare.py, contrastive_long_jobs.py, contrastive_long_readout.py, contrastive_long_evidence.py, contrastive_run.py, ddp_layout.py"
git diff --stat "$REL" "$DEP" -- results/infra/contrastive_targets_20261118/plan.json scripts/contrastive_compare.py scripts/release/contrastive_long_jobs.py scripts/release/contrastive_long_readout.py scripts/release/contrastive_long_evidence.py scripts/contrastive_run.py src/wearusfm/training/ddp_layout.py
echo "(fine confronto)"
echo "== commit della chat di lancio sul tetto: SHA, ora del committer (%cI), ora dell'autore (%aI), titolo; poi il testo aggiunto"
git log -1 --format='%H committer %cI autore %aI %s' "$OPS"
git show --format='' "$OPS" -- docs/decisioni.md | grep '^+' | grep -v '^+++'
echo "== piano statistico (plan.json alla punta di GPT): coppie, endpoint primari, famiglia, dosi"
git show "${TIP}:results/infra/contrastive_targets_20261118/plan.json" | python3 -c '
import json, sys
e = json.load(sys.stdin)["evaluation"]
for k in ("pose_steps", "classification_steps", "primary_endpoints", "descriptive_endpoints", "pairs", "bootstrap", "margins", "reading", "expected_classification_fits", "comparator"):
    print(k, "=", json.dumps(e[k], ensure_ascii=False))
print("1 - 0.05/9 =", 1 - 0.05/9)
'
echo "== piano statistico: i cancelli di calibrazione fermano l'intera coorte"
git show "${TIP}:results/infra/contrastive_targets_20261118/plan.json" | python3 -c '
import json, sys
c = json.load(sys.stdin)["calibration"]
print("out_of_range_policy =", c["out_of_range_policy"])
print("benchmark_ratio_rule.outside_rule =", c["benchmark_ratio_rule"]["outside_rule"])
'
echo "== protocollo alla punta di GPT, righe citate nella review: tabella dei controlli (21-23), G-1 (27-33), continuazione interrotta (56), passo 5 dell'ordine operativo (79)"
git show "${TIP}:docs/contrastive_long_release_20261203.md" | sed -n '21,23p;27,33p;56p;79p'
echo "== decisioni.md alla punta di GPT: firma del 03/12 e voce G-1 (righe 8435-8447)"
git show "${TIP}:docs/decisioni.md" | sed -n '8435,8447p'
echo "== comparatore nel commit consegnato: famiglia, livello, griglia completa richiesta, dose"
git show "${DEP}:scripts/contrastive_compare.py" | grep -n -E '^ARMS|^PAIRS|^FAMILY_SIZE|^SIMULTANEOUS_LEVEL|^PRIMARY_ENDPOINTS|^DESCRIPTIVE_ENDPOINTS|^MARGINS|q = ALPHA|incomplete classification grid|incomplete pose grid|manifest grid incomplete|incomplete/extra probe fit audit|only at 19618|supported_for_confirmation|rng.integers|default_rng\(seed\)|useful_without_material_loss"\]$|descriptive_only_not_in_decision_family|"useful_superiority": bool|"noninferiority": bool|"demonstrated_material_harm": bool|"practical_equivalence": bool|OOF pairing differs|unpaired pose users|pose denominator differs|for ds in sorted\(DATASETS\)'
echo "== costruttore dei job nel commit consegnato: celle, ID, prerequisito, rifiuti"
git show "${DEP}:scripts/release/contrastive_long_jobs.py" | grep -n -E '^CELLS|^CAMPAIGN|^RUNS|^ARCHIVE|CONTRAST-LONG-|def parent_cell|return None if cell|logical ID already used|existing phase, receipt or output|unknown training cell|prerequisite did not complete'
echo "== ricevuta di fase nel commit consegnato: stato di partenza, quando diventa PASSED, che cosa chiede la continuazione"
git show "${DEP}:scripts/release/contrastive_long_jobs.py" | grep -n -E '"status": "FAILED_REQUIRES_REVIEW"|record\["status"\] = "PASSED"|if not errors:|no successful first-phase receipt|first phase allocation was not COMPLETED|approved_training_gpu_hours|errors.append\(f"archive'
echo "== tetto firmato nel codice consegnato: somma delle sei celle uguale a 131 e alla firma D-3"
git show "${DEP}:scripts/release/contrastive_long_evidence.py" | grep -n -E 'approved_training_gpu_hours|requested_gpu_hours|signed three-arm resource allocation'
git show "${DEP}:scripts/contrastive_run.py" | grep -n -E 'approved_training_gpu_hours|exceeds reviewed measured budget'
echo "== confronto dei gruppi DDP nel commit consegnato: una differenza fra rank, fra fasi o dalle tracce storiche solleva un errore"
git show "${DEP}:src/wearusfm/training/ddp_layout.py" | grep -n -E '^def verify_layout|Different DDP layout at step|Production DDP layout differs from|First resumed DDP reduction layout differs'
echo "== matrice del protocollo alla punta di GPT: tempi richiesti per cella (4 GPU)"
git show "${TIP}:docs/contrastive_long_release_20261203.md" | grep -n -E '^\| C0-5000|^\| CN-5000|^\| CR-5000|Rifare l.intera continuazione'
echo "== lettore della release nel commit consegnato: funzione di O-B e dove la usa il controllo di fine fase"
git show "${DEP}:scripts/release/contrastive_long_readout.py" | grep -n -E '^def prefix_gradients|^def verify_phase|^def warm_receipts|result\["O-[ABC]"\] ='
