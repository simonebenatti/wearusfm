"""Paired participant bootstrap properties and treatment of missing comparisons."""
import numpy as np
from scripts.trajectory_pose.summarize import bootstrap, metrics, interval


def test_draws_sum_people_and_recompute_ratios():
    w, digest = bootstrap(15)
    assert w.shape == (2001, 15) and (w.sum(axis=1) == 15).all()
    assert digest == "e22f0e59a61db86368251496547f7c4708f3be55545773a3156fe5980f68021e"
    draws = np.random.default_rng(20261102).integers(15, size=(2000,15))
    obs, counts = np.arange(15.), np.arange(15.)+3
    a = metrics("bands", {"abs":w@obs,"n":w@counts})["mae"]
    b = metrics("bands", {"abs":w@(obs+counts),"n":w@counts})["mae"]
    np.testing.assert_allclose(a[1:],obs[draws].sum(1)/counts[draws].sum(1))
    np.testing.assert_allclose(interval(b-a), [1,1,1,0], atol=1e-14)


def test_no_denominator_no_interval():
    pair = metrics("pairs", dict(n=np.array([2.,0,2]), edge_abs=np.array([4.,0,4]),
                                 interior_abs=np.array([2.,0,2])))
    assert interval(pair["delta"]) == [1, None, None, 1]
    assert interval(np.full(4,np.nan)) == [None,None,None,3]


def test_zones_have_distinct_denominators():
    source = dict(true=100, matched=10, pred=30, false=19, early=3,
                  late=5, on_time=2, lag_ms=100, abs_lag_ms=500)
    est = metrics("events", {k:np.array([v]) for k,v in source.items()})
    assert est["recall"][0] == 10 and est["missed"][0] == 90
    assert np.isclose(est["false_pct"][0], 100*19/30)
    assert est["lag_ms"][0] == 10 and est["abs_lag_ms"][0] == 50


def test_rms_is_root_after_pooling_and_uses_nine_differences():
    s = dict(n=2, abs_bias=10, y_ss=80, p_ss=180, err_ss=20, err_diff_ss=450)
    v = metrics("blocks", {k:np.array([a]) for k,a in s.items()})
    assert [v[k][0] for k in ("abs_bias","y_rms","p_rms","err_rms","err_diff_rms")] == [5,2,3,1,5]
