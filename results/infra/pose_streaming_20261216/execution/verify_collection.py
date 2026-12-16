"""Post-collection verification; no inference or source changes."""
import hashlib
import json
from pathlib import Path
import numpy as np
from pose_streaming.report import summarize

ROOT = Path(__file__).parent
report = json.loads((ROOT / 'report.json').read_text())
expected = {
    'report.json': 'fc7ccf2f60b6e55a6cc14dc350f42c466aad33f97ee4376dfc14816be538b8b2',
    'replay.npz': '42ea8aac25bbde2b674e6bb2a2f05292799fb6afbd4d2ec2d62920a5fb6f764f',
    'STREAM49-checkout-20261216.log': 'cec309e62badd57d2ce9e6d3fffdf8086dcbc76d64358685c9d02f42c7c7f5fa',
    'STREAM49-replay-20261216.log': 'f3c1be4f1c016418c87326442a54bef12318359fe681369c724fd0a493af26d5',
}
artifacts = {}
for name, sha in expected.items():
    data = (ROOT / name).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    assert actual == sha, (name, actual)
    artifacts[name] = dict(sha256=actual, bytes=len(data))
assert report['replay_sha256'] == expected['replay.npz']
assert report['code_sha'] == 'c783a0252591e073f719fb3d7acd20a04e3e075e'
assert str(report['slurm_job']) == '109473'
assert report['checkpoint_sha256'] == 'bfa6141fc2ed6505d2f582a46f0c04f36fd35f867e8cff2b11555b241947a490'
assert report['manifest_sha256'] == 'ce59c9637a99b07e9e88464356bef76651e437418cbc7dec8481be157b67f204'
with np.load(ROOT / 'replay.npz', allow_pickle=False) as archive:
    arrays = {key: archive[key] for key in archive.files}
assert arrays['y_deg'].shape == arrays['offline_deg'].shape == (59, 148, 20)
assert arrays['mask'].shape == (59, 148)
assert arrays['predictions_deg'].shape == (59, 156, 2, 20)
assert arrays['service_ms'].shape == (59, 156)
assert np.isfinite(arrays['predictions_deg']).all()
assert np.isfinite(arrays['service_ms']).all() and (arrays['service_ms'] > 0).all()
assert len(np.unique(arrays['row_index'])) == 59
np.testing.assert_array_equal(arrays['row_index'], [w['index'] for w in report['windows']])
assert np.isfinite(arrays['y_deg'][arrays['mask'].astype(bool)]).all()
assert np.isfinite(arrays['offline_deg'][arrays['mask'].astype(bool)]).all()
recomputed = summarize(report['windows'], arrays['y_deg'], arrays['offline_deg'],
                       arrays['mask'], arrays['predictions_deg'], arrays['service_ms'])
max_error = [0.0]
def compare(a, b, path=''):
    if isinstance(a, dict):
        for key in a:
            compare(a[key], b[key], path + '/' + key)
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, path + '/' + str(i))
    elif isinstance(a, (float, np.floating)):
        # Float32 reductions can differ between x86 CUDA host and Mac NumPy.
        # This is an archival recheck, not the campaign's numerical gate.
        assert np.isclose(a, b, rtol=2e-6, atol=1e-6), (path, a, b)
        max_error[0] = max(max_error[0], abs(a-b))
    else:
        assert a == b, (path, a, b)
compare(recomputed, report)
# Independently reconstruct the serial queue and exact timestamp deadlines.
latencies = [[], []]
for service in arrays['service_ms']:
    completion = []
    free = 0.0
    for tick, cost in enumerate(service):
        free = max(free, (tick + 1) * 25.0) + float(cost)
        completion.append(free)
    for arm, offset in enumerate((0, 2)):
        latencies[arm].extend(completion[patch + offset] - (patch + .5)*25.0
                              for patch in range(6,154))
for arm, deadline in enumerate((50, 100)):
    values = np.asarray(latencies[arm])
    assert float((values <= deadline).mean()) == report['systems'][str(deadline)]['exact_on_time_fraction']
    np.testing.assert_allclose(np.quantile(values,[.5,.95,1]),
        report['systems'][str(deadline)]['exact_latency_ms_p50_p95_max'], rtol=1e-12, atol=1e-12)
result = dict(complete=True, kind='operator_post_collection_verification_not_runtime_receipt',
              artifacts=artifacts, array_shapes={k:list(v.shape) for k,v in arrays.items()},
              summary_recomputed=True, summary_rtol=2e-6, summary_atol=1e-6,
              strict_1e_12_summary_match=False,
              cross_platform_float32_reductions_declared=True,
              maximum_absolute_summary_difference=max_error[0],
              independent_serial_queue_verified=True, n_windows=59, n_users=15,
              source_code_sha=report['code_sha'], slurm_job='109473')
(ROOT / 'verification.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
print(json.dumps(result, indent=2))
