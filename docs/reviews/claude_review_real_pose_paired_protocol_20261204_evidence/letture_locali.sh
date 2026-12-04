#!/bin/bash
# Letture locali (Mac) per la review del protocollo appaiato sulla posa reale, 04/12/2026. Sola lettura: git show, shasum, ls.
# Si lancia dal worktree della review; l'uscita va ridiretta nella cartella delle evidenze.
set -u
D=/Users/simonebenatti/wearusfm_local/plots/temponet_emg2pose_20261116/data
PY=/Users/simonebenatti/.venvs/wearusfm-tok/bin/python
P=288d7960861d7e8a9758102005092bced2a67d8b
T=f3484c2b
echo "# Letture locali (Mac), $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "## punta del ramo di GPT e commit del protocollo"
git rev-parse origin/codex/real-pose-paired-20261202
git log -1 --format='%H %ci %s' "$P"
echo "## SHA-256 del protocollo al commit del protocollo (il prompt di GPT dichiara f00136004766fae89013704401a4f3adb86f0a00bac3f710c6d0b1c0c3655824)"
git show "$P:docs/real_pose_paired_protocol_20261202.md" | shasum -a 256
echo "## il protocollo e' cambiato fra il commit del protocollo e la punta del ramo? (vuoto = no)"
git diff --stat "$P" origin/codex/real-pose-paired-20261202 -- docs/real_pose_paired_protocol_20261202.md
echo "## SHA-256 di run.json ed eval.json di TEMPONet al commit $T"
git show "$T:results/temponet_emg2pose/train_20261111/run.json" | shasum -a 256
git show "$T:results/temponet_emg2pose/eval_20261111/eval.json" | shasum -a 256
echo "## copie sul Mac del 16/11: byte e SHA-256"
stat -f '%z byte  %N' "$D/model_final.pt" "$D/pose_stats.json" "$D/eval.json"
shasum -a 256 "$D/model_final.pt" "$D/pose_stats.json" "$D/eval.json"
echo "## campi di run.json (training di TEMPONet)"
git show "$T:results/temponet_emg2pose/train_20261111/run.json" | grep -E '"(code_sha|slurm_job_id|scale_exponent_k|n_train_recordings|n_val_recordings|train_users|status|parameters|seed|epochs|lr|batch|train_stride_blocks|cudnn_mode|processed_root|pose_root|csv)"'
echo "## campi di eval.json (valutazione di TEMPONet): validazione e alpha dell'EMA"
git show "$T:results/temponet_emg2pose/eval_20261111/eval.json" | "$PY" -c "
import json, sys
e = json.load(sys.stdin)
v = e['val']
print('code_sha', e['code_sha'], 'job', e['slurm_job_id'], 'k', e['k'], 'seconds', e['seconds'])
print('val: finestre ufficiali', v['windows'], 'registrazioni', v['recordings'], 'utenti', v['ema']['n_users'])
for kind in ('ema', 'raw', 'constant'):
    print('val', kind, 'media fra utenti (gradi)', v[kind]['mean_over_users_deg'], 'pooled (gradi)', v[kind]['pooled_deg'], 'n_values', v[kind]['n_values'])
print('alpha per giunto', e['alpha'])
print('alpha minimo e massimo', min(e['alpha']), max(e['alpha']))
print('cancello', e['gate'])
print('utenti di validazione', sorted(v['ema']['per_user_deg']))
"
echo "## pose_stats.json (copia sul Mac, stesso SHA-256 del file su Leonardo)"
"$PY" -c "
import json
d = json.load(open('$D/pose_stats.json'))
print('split', d['split'], '| n_recordings', d['n_recordings'], '| altre split saltate', d['n_recordings_other_splits_skipped'])
print('per_side', d['side_criterion']['per_side'])
print('giunti', len(d['joints']), d['joints'])
print('indice di INDEX_PIP_FE', d['joints'].index('INDEX_PIP_FE'))
"
echo "## conti del protocollo"
"$PY" -c "
print('18548*148*5 =', 18548*148*5)
print('18548*800 =', 18548*800)
print('8327*20 =', 8327*20)
print('20119920/20 =', 20119920/20, '| patch valide medie per finestra dinamica supportata =', 20119920/20/8327)
print('0.24289918836129762 rad in gradi =', 0.24289918836129762*180/3.141592653589793)
print('ingressi materializzati, GiB (14838400 x 256 x 16): int16', 14838400*256*16*2/2**30, 'float32', 14838400*256*16*4/2**30)
"
