"""The linkage recovery stages of fit_object.fit_orbit: which nights the drop screen offers
(_suspect_night_groups) and the non-gravitational exit taken before the re-seeding stages
(_nongrav_clears_trouble)."""
import os

import numpy as np
import pytest

import pyroorb.fit_object as fo
from pyroorb import ngscreen, obs_sources
from _fixtures import FIX, load_fixture


def _nightly(n_nights, per_night=3, start=2460000.0):
    return [start + d + 0.01 * k for d in range(n_nights) for k in range(per_night)]


def test_long_subarc_offers_only_its_end_nights():
    # a single-night apparition far away, then a 7-night sub-arc
    times = np.array([2459000.0, 2459000.01] + _nightly(7))
    clusters = [(0, 1), (2, len(times) - 1)]
    groups = fo._suspect_night_groups(times, clusters, (2, len(times) - 1))
    assert groups[0] == frozenset({0, 1})                 # the single-night apparition stays
    assert groups[1:] == [frozenset({2, 3, 4}),
                          frozenset({20, 21, 22})]        # first and last night only


def test_short_subarc_offers_every_night():
    n = fo.DROP_NIGHT_ENDS_MIN - 1
    times = np.array(_nightly(n))
    groups = fo._suspect_night_groups(times, [(0, len(times) - 1)], (0, len(times) - 1))
    assert len(groups) == n


def test_stepped_residuals_take_the_least_squares_step(monkeypatch):
    rng = np.random.default_rng(1)
    W = rng.normal(size=(40, 9))
    r = W @ rng.normal(size=9)                            # fully explained by the nine terms
    monkeypatch.setattr(ngscreen, "_linear_system", lambda ctx, st, mask: (r, W))
    after = ngscreen.stepped_residuals({}, np.zeros(6), np.ones(20, bool))
    assert after.shape == (20,)
    assert np.allclose(after, 0.0, atol=1e-9)


@pytest.mark.slow
def test_main_belt_comet_skips_the_reseeding_stages(monkeypatch):
    """2003 BM80: gravity strands the 2012 apparition and no re-seeding can link it; the
    non-gravitational exit hands the fit to delivery, whose comet discovery links it."""
    fx = load_fixture(os.path.join(FIX, "2003_BM80.json"))

    def never(*a, **k):
        raise AssertionError("a re-seeding stage ran")
    monkeypatch.setattr(fo, "_recover_drop_night", never)
    monkeypatch.setattr(fo, "_recover_short_seed", never)
    fit = fo.fit_orbit(fx["obs"], obs_sources.load_obscodes(), desig=fx["meta"]["designation"],
                       meta=fx["meta"], verbose=False)
    assert fit.nongrav_model == "comet2"
    assert fit.n_observations() >= fx["golden"]["used"] - 2
