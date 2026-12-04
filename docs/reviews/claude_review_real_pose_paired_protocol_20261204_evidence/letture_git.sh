#!/bin/zsh
# Letture di soli oggetti git per la review del protocollo appaiato sulla posa reale (04/12/2026). Da eseguire nella radice del worktree.
P=288d7960861d7e8a9758102005092bced2a67d8b
T=0c19c4bc32a96e3b72d15a09770d204a747fa13b
echo "# Letture git (Mac), $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "## ultimo git fetch (data di FETCH_HEAD)"
date -r "$(git rev-parse --git-path FETCH_HEAD)" '+%Y-%m-%d %H:%M:%S %Z'
echo "## punte dopo git fetch: ramo di GPT, main"
git rev-parse origin/codex/real-pose-paired-20261202 origin/main
echo "## file cambiati fra il commit del protocollo e la punta del ramo di GPT"
git diff --stat ${P} origin/codex/real-pose-paired-20261202
echo "## 0c19c4b antenato di 288d7960? (0 = si', 1 = no)"
git merge-base --is-ancestor ${T} ${P}; echo $?
echo "## file TEMPONet presenti sul ramo della proposta (conteggio su cinque percorsi)"
git ls-tree -r --name-only ${P} | grep -c -e "model/temponet.py" -e "scripts/temponet_emg2pose.py" -e "scripts/temponet_db8.py" -e "harness/emg2pose_regression.py" -e "harness/db8_regression.py"
echo "## blob dei cinque file a 0c19c4b"
git ls-tree ${T} src/wearusfm/model/temponet.py scripts/temponet_emg2pose.py scripts/temponet_db8.py src/wearusfm/harness/emg2pose_regression.py src/wearusfm/harness/db8_regression.py
echo "## blob degli stessi file su origin/main"
git ls-tree origin/main src/wearusfm/model/temponet.py scripts/temponet_emg2pose.py scripts/temponet_db8.py src/wearusfm/harness/emg2pose_regression.py src/wearusfm/harness/db8_regression.py
echo "## 0c19c4b:src/wearusfm/model/temponet.py, righe con causal"
git show ${T}:src/wearusfm/model/temponet.py | grep -n "causal"
echo "## 0c19c4b:scripts/temponet_emg2pose.py, righe 75, 189, 191, 282-293, 308, 326, 488-492, 498"
git show ${T}:scripts/temponet_emg2pose.py | sed -n '75p;189p;191p;282,293p;308p;326p;488,492p;498p'
echo "## 0c19c4b:scripts/temponet_emg2pose.py, righe con train_rows, block_index e salvataggio del modello finale"
git show ${T}:scripts/temponet_emg2pose.py | grep -n "train_rows = \|ys.append\|ends.append\|model_final.pt\"\|allow_tf32"
echo "## 288d7960:scripts/consolidation_long_pose_runtime.py, come nasce il file delle predizioni della testa"
git show ${P}:scripts/consolidation_long_pose_runtime.py | grep -n "P.OFFSET:-P.OFFSET\|historical trained post head\|predictions.npz"
echo "## a70e29e4 (code_sha della ricevuta LONG-FIT-G49046-pose-20261105.json):scripts/consolidation_long_pose_runtime.py, righe 278-279"
git show a70e29e4abb09e6e23fad34ca6b7b9e28874952a:scripts/consolidation_long_pose_runtime.py | sed -n '278,279p'
echo "## 288d7960:scripts/consolidation_long_pose.py, regola pratica"
git show ${P}:scripts/consolidation_long_pose.py | grep -n -A 9 "^def practical_assessment"
echo "## 288d7960:scripts/tokenizer_pose_readout.py, costanti"
git show ${P}:scripts/tokenizer_pose_readout.py | grep -n "^OFFSET\|^THRESHOLD"
echo "## 7d276c98:src/wearusfm/model/backbone.py, attenzione temporale: righe 55-59 (solo maschera delle chiavi valide, nessuna maschera causale)"
git show 7d276c98fc54d66dab1226226eb6c5e447422c69:src/wearusfm/model/backbone.py | sed -n '55,59p'
echo "## 7d276c98:src/wearusfm/model/backbone.py, occorrenze di causal o tril (conteggio)"
git show 7d276c98fc54d66dab1226226eb6c5e447422c69:src/wearusfm/model/backbone.py | grep -c -i "causal\|tril"
echo "## f3484c2b:results/temponet_emg2pose/eval_20261111/eval.json, tempi di caricamento"
git show f3484c2b:results/temponet_emg2pose/eval_20261111/eval.json | /Users/simonebenatti/.venvs/wearusfm-tok/bin/python -c "
import json,sys
d=json.load(sys.stdin)
def walk(n,p=''):
    if isinstance(n,dict):
        for k,v in n.items():
            q=p+'/'+k
            if isinstance(v,(int,float)) and ('load' in k or k=='seconds'): print(q,v)
            walk(v,q)
walk(d)
"
echo "## 0c19c4b:src/wearusfm/harness/emg2pose_regression.py, train_blocks e block_end"
git show ${T}:src/wearusfm/harness/emg2pose_regression.py | grep -n -A 12 "^def train_blocks"
echo "## 288d7960:src/wearusfm/harness/pose_eval.py, righe 76, 170-172, 184-185"
git show ${P}:src/wearusfm/harness/pose_eval.py | sed -n '76p;170,172p;184,185p'
echo "## 288d7960:docs/decisioni.md, righe 6138-6143 (V-R1), 6668-6670 (dose 49.046), 7023-7025 (voce del 02/12)"
git show ${P}:docs/decisioni.md | sed -n '6138,6143p;6668,6670p;7023,7025p'
echo "## f3484c2b:results/temponet_emg2pose/train_20261111/history.json, ultima epoca e tempi di validazione"
git show f3484c2b:results/temponet_emg2pose/train_20261111/history.json | /Users/simonebenatti/.venvs/wearusfm-tok/bin/python -c "import json,sys; h=json.load(sys.stdin); print('epoche', len(h)); print(h[-1]); print('val_seconds min e max', min(r['val_seconds'] for r in h), max(r['val_seconds'] for r in h))"
echo "## stima a priori dell'inferenza (14.838.400 endpoint)"
/Users/simonebenatti/.venvs/wearusfm-tok/bin/python -c "
n=14838400
lo=13.1/4376498; hi=(1112.1-170.2-374.0)/((12468+48299)*1000)
print('secondi per endpoint: da', lo, '(validazione per epoca, 4.376.498 endpoint in 13,1 s) a', hi, '(eval 64169772 tolti i caricamenti, 60.767.000 istanti)')
print('inferenza: da', round(n*lo,1), 'a', round(n*hi,1), 'secondi di GPU; predizioni float32:', round(n*20*4/1e9,2), 'GB')
"
echo "## 288d7960:scripts/consolidation_long_pose.py, righe 301-311: il valutatore storico si ferma se conteggi o denominatori differiscono"
git show ${P}:scripts/consolidation_long_pose.py | sed -n '301,311p'
echo "## 288d7960: PoseStore nell'estrazione storica (scripts/consolidation_long_pose_runtime.py:121) e default di include_unprompted (src/wearusfm/data/pose_targets.py:45)"
git show ${P}:scripts/consolidation_long_pose_runtime.py | sed -n '121p'
git show ${P}:src/wearusfm/data/pose_targets.py | sed -n '45p'
echo "## 0c19c4b:scripts/temponet_emg2pose.py, riga 518: lettura principale della valutazione firmata"
git show ${T}:scripts/temponet_emg2pose.py | sed -n '518p'
echo "## validazione per epoca di TEMPONet: 0c19c4b:src/wearusfm/harness/emg2pose_regression.py:35, scripts/temponet_emg2pose.py:343 e 406-407; f3484c2b:run.json"
git show ${T}:src/wearusfm/harness/emg2pose_regression.py | sed -n '35p'
git show ${T}:scripts/temponet_emg2pose.py | sed -n '343p;406,407p'
git show f3484c2b:results/temponet_emg2pose/train_20261111/run.json | grep -n "n_val_windows_epoch\|n_val_recordings"
echo "## file con E_dyn sotto results/temponet_emg2pose sul ramo di review (conteggio)"
grep -rl "E_dyn" results/temponet_emg2pose | wc -l
echo "## 250bb2f0:docs/claude_GPT_shared, riga 181: voce di GPT del 04/12"
git show 250bb2f0df7b39dad3e83aa49d146b01ffb3570e:docs/claude_GPT_shared | sed -n '181p'
echo "## ramo di review:docs/decisioni.md, riga 1332: cadenza del rinfresco di SCRATCH"
sed -n '1332p' docs/decisioni.md
echo "## 288d7960:splits/v1/splits_v1.json, voce emg2pose: i 15 utenti della cache del FM rispetto allo split firmato"
git show ${P}:splits/v1/splits_v1.json | /Users/simonebenatti/.venvs/wearusfm-tok/bin/python -c "
import json,sys
d=json.load(sys.stdin)
e=d['datasets']['emg2pose']
val=['1f6de69ab3','2251681168','29ddab35d7','2af4aec870','2d0838950a','3875521008','7016fd5330','737fb9d2eb','9b8c99cdc2','a993d16f6e','ab228f34a5','d387095792','e51f6d97cf','e86f1eaf2f','f3a4630adf']
pre={x[1:] if x.startswith('u') else x for x in e['pretraining']}
tst={x[1:] if x.startswith('u') else x for x in e['test']}
print('draft:', d['draft'], '| ruolo:', e['role'], '| regola:', e['rule'])
print('utenti pretraining', len(pre), '| utenti test', len(tst), '| in comune', len(pre & tst))
print('15 utenti della cache (id senza il prefisso u): in test', sum(v in tst for v in val), '| in pretraining', sum(v in pre for v in val), '| in nessuna lista', sum(v not in tst and v not in pre for v in val))
"
