"""The two screens that keep non-gravitational discovery off objects with nothing to find
(ngscreen: SCREEN_GAIN / SCREEN_STRAIN before round 1, STAGE_DBIC
inside the asteroid sequence)."""
import os

import numpy as np
import pytest

import pyroorb.fit_object as fo
from pyroorb import ngdiscover
from pyroorb import ngscreen, obs_sources
from _fixtures import FIX, load_fixture


class _Ev:
    def fit(self, state, mask, thin=False):
        return np.asarray(state, float), None


def _screen(monkeypatch, gain, chi2, n, tell=0):
    monkeypatch.setattr(ngdiscover, "_coherent_block_nights", lambda fit: tell)
    monkeypatch.setattr(ngscreen, "linear_gain", lambda ctx, st, mask: (gain, chi2, n))
    return ngscreen.screen({"ev": _Ev()}, object(), np.zeros(6), np.ones(4, bool))


def test_screen_skips_only_a_small_gain_on_an_unstrained_fit(monkeypatch):
    monkeypatch.delenv("PYROORB_NG_SCREEN", raising=False)
    assert _screen(monkeypatch, 3.0, 80.0, 100)["skip"] is True
    # either clause failing keeps discovery: a gain at the bar, or a strained gravity fit
    # (the linear step under-predicts exactly there: 2007 XB23 predicted 5, found 290)
    assert _screen(monkeypatch, ngscreen.SCREEN_GAIN, 80.0, 100)["skip"] is False
    assert _screen(monkeypatch, 3.0, 100.0 * ngscreen.SCREEN_STRAIN + 1, 100)["skip"] is False


def test_screen_stands_down(monkeypatch):
    monkeypatch.delenv("PYROORB_NG_SCREEN", raising=False)
    # an apparition gravity gutted is always looked at
    assert _screen(monkeypatch, 0.0, 10.0, 100, tell=ngdiscover.COHERENT_BLOCK_NIGHTS) is None
    # a score that cannot be computed never skips
    monkeypatch.setattr(ngdiscover, "_coherent_block_nights", lambda fit: 0)

    def boom(ctx, st, mask):
        raise RuntimeError("no force model")
    monkeypatch.setattr(ngscreen, "linear_gain", boom)
    assert ngscreen.screen({"ev": _Ev()}, object(), np.zeros(6), np.ones(4, bool)) is None
    assert _screen(monkeypatch, float("nan"), 10.0, 100) is None
    monkeypatch.setenv("PYROORB_NG_SCREEN", "0")
    assert _screen(monkeypatch, 0.0, 10.0, 100) is None


def _out(chi2_srp, chi2_yark, chi2_0=100.0, N=200):
    fitted = object()
    return {"chi2_0": chi2_0, "N": N,
            "models": {"srp": {"fit": fitted if chi2_srp is not None else None,
                               "chi2": chi2_srp if chi2_srp is not None else float("inf")},
                       "yarkovsky": {"fit": fitted if chi2_yark is not None else None,
                                     "chi2": chi2_yark if chi2_yark is not None else float("inf")}}}


def test_stage_stops_when_no_single_axis_model_gains(monkeypatch):
    monkeypatch.delenv("PYROORB_NG_SCREEN", raising=False)
    quiet = _out(99.0, 98.0)                       # dBIC -4.3 and -3.3
    assert ngscreen.stage_stops(quiet, "yarkovsky") is True
    assert ngscreen.stage_stops(quiet, "srp") is False          # asked only once both are in
    # the bar is BELOW justification: a two-axis model is chosen where neither single axis
    # is justified (1999 SH10: best single-axis dBIC 12.8, under NONGRAV_BIC_MARGIN)
    assert ngscreen.STAGE_DBIC < 12.8 < ngdiscover.NONGRAV_BIC_MARGIN
    shows = _out(99.0, 100.0 - 12.8 - np.log(200))
    assert ngscreen.stage_stops(shows, "yarkovsky") is False
    # one failed trial is judged by the other; two failed trials give nothing to judge by
    assert ngscreen.stage_stops(_out(None, 98.0), "yarkovsky") is True
    assert ngscreen.stage_stops(_out(None, None), "yarkovsky") is False
    monkeypatch.setenv("PYROORB_NG_SCREEN", "0")
    assert ngscreen.stage_stops(quiet, "yarkovsky") is False


@pytest.mark.slow
def test_screened_out_object_keeps_its_gravity_orbit(monkeypatch):
    """2008 KB12: nothing to find (the unscreened trials justify no model). Screened, no trial
    is fitted and the delivered gravity orbit is the same orbit."""
    fx = load_fixture(os.path.join(FIX, "2008_KB12.json"))
    oc = obs_sources.load_obscodes()

    def run():
        fit = fo.fit_orbit([dict(o) for o in fx["obs"]], oc, desig=fx["meta"]["designation"],
                           meta=fx["meta"], auto_nongrav=False)
        return ngdiscover.discover_nongrav(fit)

    monkeypatch.setenv("PYROORB_NG_SCREEN", "0")
    plain, info0 = run()
    monkeypatch.delenv("PYROORB_NG_SCREEN")
    calls = []
    real = fo.refine_nongrav
    monkeypatch.setattr(fo, "refine_nongrav", lambda *a, **k: calls.append(1) or real(*a, **k))
    screened, info = run()
    assert info0.get("applied") is None and "screen" not in info0
    assert info["screen"]["skip"] is True and not calls
    assert screened.nongrav_model is None and plain.nongrav_model is None
    assert np.array_equal(np.asarray(screened._mask), np.asarray(plain._mask))
    assert screened.rms_residual() == pytest.approx(plain.rms_residual(), rel=1e-6)
