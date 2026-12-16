"""Synthetic event checks, independent of emg2pose arrays."""
import numpy as np
import pytest

from scripts.trajectory_pose import events as e


def ramp(t):
    return np.clip(np.arange(160.) - t, 0, 10) * 3


def run(y, p, a=6, b=154, gap=None, limit=10):
    mask = np.ones((1, 160), bool)
    if gap:
        mask[:, slice(*gap)] = False
    return e._batch(y[None, None], p[None, None], mask, 2.5, 2.5, limit, a, b, True)


@pytest.mark.parametrize("delay", [-11, -10, -5, -1, 0, 1, 6, 10, 11])
def test_delay(delay):
    counts, _, examples = run(ramp(50), ramp(50+delay))
    c = dict(zip(e.FIELDS, counts[0, 0]))
    assert c["true"] == c["pred"] == 1
    assert c["matched"] == int(abs(delay) <= 10)
    if c["matched"]:
        assert c["lag_ms"] == delay * 25 and c["abs_lag_ms"] == abs(delay) * 25
        assert c["early"] == int(delay < -1)
        assert c["late"] == int(delay > 1)
        assert c["on_time"] == int(abs(delay) <= 1)
        assert examples == [(0, 0, 0, 50, 50+delay)]
    else:
        assert c["false"] == 1
        assert [x[0] for x in examples] == [1, 2]


def test_shorter_limit_and_mismatched_sign():
    assert not run(ramp(35), ramp(41), limit=5)[0][0, 0, 1]
    c, _, _ = run(-ramp(40), ramp(40))
    assert c[0, 0, 1] == 0 and c[0, 0, 8] == 1


def test_censored_left_and_missing_data():
    x = ramp(6) + ramp(72)
    c, ent, _ = run(x, x, gap=(67, 72))
    assert not c.any()
    np.testing.assert_array_equal(ent, [1, 1, 1, 1, 0])
    c, ent, _ = run(ramp(54), ramp(54), gap=(54, 57))
    assert not c.any() and ent[3] == 1
    c, ent, _ = run(ramp(7), ramp(7), b=13)
    assert not c.any() and ent[4] == 1


def test_boundary_separation():
    assert run(ramp(14), ramp(14))[0][0, 2, 0] == 1
    assert run(ramp(15), ramp(15), a=0, b=160)[0][0, 1, 0] == 1
    assert run(ramp(20), ramp(20))[0][0, 3, 0] == 1
    assert run(ramp(21), ramp(21))[0][0, 0, 0] == 1
    assert run(ramp(139), ramp(139))[0][0, 3, 0] == 1
    assert run(ramp(140), ramp(140))[0][0, 2, 0] == 1


def test_min_cost_and_ties():
    def match(x, y):
        return e.match(np.array(x), np.ones(len(x)), np.array(y), np.ones(len(y)), 10)[0].tolist()
    assert match([10, 20], [19, 30]) == [0, 1]
    assert match([10, 20], [19]) == [-1, 0]
    assert match([10, 20], [15]) == [0, -1]
    assert match([20], [12, 21]) == [1]


def test_quiet_and_threshold():
    assert len(e.detect(ramp(50) * .1, 0, 160, 2.5)[0]) == 0
    assert len(e.detect(ramp(50) * .3, 0, 160, 1.5)[0]) == 1
    assert len(e.detect(ramp(50) * .3, 0, 160, 2.5)[0]) == 0
    assert len(e.detect(np.arange(160.)*3, 0, 160, 2.5)[0]) == 0
    assert run(np.ones(160), np.ones(160))[0].sum() == 0


def test_nonoverlap_and_deterministic_selection():
    rows = [dict(user="a", stem="r", start=t) for t in (400, 0, 8000, 7800)]
    rows += [dict(user="b", stem="r", start=0)]
    ids = e.nonoverlap(rows)
    assert ids.tolist() == [1, 2, 4]
    data = np.tile(ramp(40)[None, :, None], (5, 1, 1))
    panel = dict(rows=rows, joints=["J"], valid=np.ones((5, 160), bool),
                 y=data, fm=data, raw=data, ema=data)
    result, traces = e.analyze(panel, ids)
    assert result["a"]["main"]["J"]["fm"]["matched"] == 2
    assert set(traces) == {"matched"}
    assert traces["matched"]["row"] in ids
