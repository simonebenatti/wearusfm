import numpy as np
import pytest
import torch

from scripts.pose_memory import reader as r, metrics as m


def toy():
    rng = np.random.default_rng(42)
    return dict(features=rng.standard_normal((6, 8, 384), dtype='f'),
                valid=np.ones((6, 148), bool), error=np.full((6, 148, 20), 4.),
                meta=[dict(user=u, stage="s") for u in "aaabbb"])


def test_identical_exposure_and_labels_do_not_control_state(monkeypatch):
    monkeypatch.setattr(r, "EPOCHS", 4)
    tr = toy()
    tr["valid"][1] = False
    seq = [[2, 1, 0], [3], [4, 5]]
    norm = r.normalize(tr["features"])
    net, info = r.fit(tr, seq, norm, True)
    _, reset = r.fit(tr, seq, norm, False)
    assert info["updates"] == reset["updates"] == 4
    assert info["order"] == reset["order"] and info["init"] == reset["init"]
    assert info["final"] != reset["final"]
    tr["error"][1] += 500
    assert r.fit(tr, seq, norm, True)[1]["final"] == info["final"]
    x = tr["features"]
    carry = r.predict(net, x, seq, norm, True)
    off = r.predict(net, x, seq, norm, False)
    np.testing.assert_allclose(carry[[2, 3, 4]], off[[2, 3, 4]], atol=2e-5)
    x[1] += 100
    changed = r.predict(net, x, seq, norm, True)
    assert not np.allclose(changed[0], carry[0])
    np.testing.assert_array_equal(changed[2:], carry[2:])
    np.testing.assert_array_equal(off[0], r.predict(net, x, seq, norm, False)[0])


def test_equal_users_true_predecessor_and_fixed_edges():
    val = toy()
    seq = [[2, 1, 0], [3], [4, 5]]
    val["error"][5] = 10
    val["valid"][1, -1] = False
    val["valid"][2] = False
    pred = {k: np.zeros((6, 20)) for k in m.ARMS}
    pred["memory"][[0, 1, 5]] = 2.
    scores = m.measure(val, seq, pred)
    history = scores["history"]
    assert scores["decision"] == "descriptive_only"
    assert history["windows"] == 3 and history["supported"] == 3
    assert history["estimates"]["native"]["mean"] == 7.
    assert history["estimates"]["vs_reset"]["mean"] == -2.
    assert scores["boundary_325ms"]["windows"] == 1
    assert scores["boundary_325ms"]["estimates"]["memory"]["mean"] == 4.
    pred["memory"][3, 0] = 1.
    with pytest.raises(ValueError):
        m.measure(val, seq, pred)


@pytest.mark.parametrize("delta,lo,hi,aux,n,verdict", [
    (-.30, -.4, -.1, -.01, 15, "memory_signal"),
    (-.30, -.4, -.1, 0., 15, "reset_only_advantage"),
    (-.30, -.4, 0., -.1, 15, "inconclusive"),
    (-.29, -.4, -.1, -.1, 15, "inconclusive"),
    (.30, .1, .4, -.1, 15, "worse_than_reset"),
    (-.31, -.4, -.1, -.01, 14, "descriptive_only")])
def test_criteria(delta, lo, hi, aux, n, verdict):
    est = {k: dict(ci95=[-.5, aux]) for k in ("vs_off", "vs_native")}
    est["vs_reset"] = dict(mean=delta, ci95=[lo, hi])
    assert m.decision(dict(users=n, estimates=est)) == verdict
