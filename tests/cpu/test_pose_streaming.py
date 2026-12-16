import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from pose_streaming import replay as R, report as S


def test_future_emg_never_changes_prefix_and_filter_keeps_state():
    rng = np.random.default_rng(42)
    emg = rng.normal(size=(4, 8200)).astype("float32")
    other = emg.copy()
    other[:, 8100:] += rng.normal(100, 8, size=(4, 100))
    def run(source):
        front = R.CausalInput(source[:, :8000])
        return [front.append(source[:, a:a+50]).copy() for a in range(8000, 8200, 50)]
    x, z = run(emg), run(other)
    np.testing.assert_array_equal(x[:2], z[:2])
    assert not np.array_equal(x[2], z[2])
    whole = R.CausalInput(emg[:, :8000]).append(emg[:, 8000:])
    np.testing.assert_array_equal(x[-1], whole)


def test_full_replay_never_feeds_changed_future_samples_to_encoder(monkeypatch):
    class View:
        fs = 2000
        montage = {}

        def __init__(self, x):
            self.x = x

        def read(self, trial, a, b):
            return self.x[:, a:b]

    def observe(model, inp, history, mu, sd):
        return np.array([history.mean(), history[0,-1]])

    monkeypatch.setattr(R, "encoder_inputs", lambda *args: None)
    monkeypatch.setattr(R, "forward", observe)
    x = np.random.default_rng(16).normal(size=(2,16000)).astype("float32")
    changed = x.copy()
    changed[:, 8000+11*50:] *= -1
    before,_ = R.replay_window(None,View(x),8000,None,None)
    after,_ = R.replay_window(None,View(changed),8000,None,None)
    np.testing.assert_array_equal(before[:11], after[:11])
    assert not np.array_equal(before[11], after[11])


def test_deadlines_backlog_and_shared_forward_mapping():
    p = np.arange(156)[:,None].astype(float)
    for service in (5., 30., 80.):
        d = S.delivery_ms(np.full(156, service))
        for delay,offset in [(50,0),(100,2)]:
            h, age, lag = S.at_deadline(p-offset, d, delay, offset)
            for i, t in enumerate(S.CENTERS):
                eligible = [j for j in range(offset,6+i+offset+1) if d[j] <= t+delay]
                if eligible:
                    assert h[i,0] == eligible[-1]-offset
                    assert age[i] == 25*(i+6-h[i,0])
                else:
                    assert np.isnan(h[i,0])
            if service == 5:
                np.testing.assert_array_equal(lag, 12.5+25*offset+service)
                np.testing.assert_array_equal(h[:,0], np.arange(6,154))
            else:
                assert lag[-1] > lag[0]


def test_trajectory_perfect_and_flat_prediction_and_constant_r2():
    y = np.broadcast_to(np.linspace(0,90,148)[None,:,None], (1,148,20)).copy()
    y[:,:,0] = 45
    valid = np.ones(y.shape[:2], bool)
    for p, gain in [(y,1.),(np.zeros_like(y),0.)]:
        r = S.scores(y,p,valid,[True])
        assert r["excursion_ratio"] == gain and r["r2_defined_joints"] == 19
        if gain:
            assert r["r2_mean_joints"] == 1 and r["mae_deg"] == 0
        json.dumps(r,allow_nan=False)


def test_online_alarm_is_scored_at_delivery_and_not_backdated():
    x = np.zeros(148)
    x[24:30] = np.arange(1,7)*2.
    x[30:] = x[29]
    y = x[:,None]
    early = S.onset_counts(y,y,np.ones(148,bool),S.CENTERS+10,100)
    late = S.onset_counts(y,y,np.ones(148,bool),S.CENTERS+160,100)
    assert early["reference"] == early["matched"] == 1
    assert late["alerts"] == 1 and late["matched"] == 0


def test_full_report_uses_same_target_with_different_output_slots():
    time = np.arange(156)
    seq = np.zeros((1,156,2,20))
    for j in (0,1):
        seq[0,:,j,:] = (time-2*j)[:,None]
    target = seq[:,6:154,0].copy()
    summary = S.summarize([dict(user="u", dynamic=True)], target, target, np.ones((1,148),bool),
                          seq, np.full((1,156), 4.))
    for d in ("50","100"):
        assert summary["systems"][d]["macro_users"]["mae_deg"] == 0.
        assert summary["systems"][d]["exact_on_time_fraction"] == 1.
    assert summary["paired_100_minus_50_mae_deg"]["ci95_users"] == [0.,0.]
    json.dumps(summary, allow_nan=False)
