"""Multi-opposition orbits are shown at today's epoch (engine_api.display_fit).

The fit's own epoch sits inside the observed arc, decades back for a long one; the elements
panel and the orbit exports show the orbit re-anchored to 0h of the current date instead, as
catalogue orbits are. A single opposition keeps its in-arc epoch (where the elements, and the
perihelion nearest the observations, are best determined), and an epoch the user set is kept.
The fit itself -- residuals, re-solves -- never moves.
"""
import os
import time
import warnings
warnings.filterwarnings("ignore")
import pytest

import _fixtures as FX                       # noqa: E402
import pyroorb.web.engine_api as E           # noqa: E402
import pyroorb.fit_object as fo              # noqa: E402
from pyroorb import egress, obs_sources      # noqa: E402

pytestmark = pytest.mark.slow


def _fit(first_opposition_only=False):
    fx = FX.load_fixture(os.path.join(FX.FIX, "2001_UN18.json"))
    obs = sorted(fx["obs"], key=lambda o: o["jd_utc"])
    if first_opposition_only:
        gap = next(i for i in range(1, len(obs)) if obs[i]["jd_utc"] - obs[i - 1]["jd_utc"] > 120)
        obs = obs[:gap]
    return fo.fit_orbit(obs, obs_sources.load_obscodes(), desig="2001 UN18", meta=fx["meta"])


def test_multi_opposition_orbit_is_shown_at_today():
    fit = _fit()
    assert fit.n_oppositions() >= 2
    own_epoch, own_rms = fit.epoch_tdb, fit.rms_residual()
    today = E.display_epoch_jd()
    p = E.serialise_fit(fit)
    assert p["epoch"]["jd"] == pytest.approx(today)
    assert fit.epoch_tdb == own_epoch                   # the fit itself is not moved
    disp = E.display_fit(fit)
    assert disp is not fit and disp.epoch_tdb == pytest.approx(today)
    assert disp.rms_residual() == pytest.approx(own_rms, abs=1e-6)   # same trajectory
    el = {r["name"]: r["value"] for r in p["elements"]}
    assert el["a"] == pytest.approx(disp.elements()["a"])
    period_d = 360.0 / disp.elements()["n"]
    assert abs(el["Tp"] - today) <= period_d / 2 + 1e-6  # the perihelion nearest today's epoch
    assert E.display_fit(fit) is disp                   # cached per display epoch
    year = time.gmtime((today - 2440587.5) * 86400.0).tm_year
    assert f"Epoch {year} " in egress.to_eightline(disp)   # the export shows today's epoch too


def test_display_epoch_is_midnight_of_the_date():
    assert E.display_epoch_jd(now=0.0) == 2440587.5               # 1970-01-01 0h
    assert E.display_epoch_jd(now=86399.0) == 2440587.5
    assert E.display_epoch_jd(now=86400.0) == 2440588.5


def test_single_opposition_keeps_its_own_epoch():
    fit = _fit(first_opposition_only=True)
    assert fit.n_oppositions() == 1
    assert E.display_fit(fit) is fit
    assert E.serialise_fit(fit)["epoch"]["jd"] == pytest.approx(fit.epoch_tdb)


def test_an_epoch_the_user_set_is_kept():
    fit = _fit()
    sid = E._store_session(fit)
    p = E.set_epoch(sid, "2015-01-01")
    assert p.get("ok", True)
    assert p["epoch"]["iso"].startswith("2015-01-01")


def test_nongravitational_orbit_is_not_moved():
    fit = _fit()
    fit.nongrav_model = "yarkovsky"                    # re-anchoring one would be a refit
    assert E.display_fit(fit) is fit
