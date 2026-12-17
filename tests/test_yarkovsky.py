"""The second asteroid test: 3 sigma with an A2 the body's size allows (pyroorb.yarkovsky)."""
import pytest

import pyroorb.fit_object as fo
from pyroorb import obs_sources, yarkovsky
from _fixtures import load_fixture, FIX


def _fit(name):
    if not hasattr(obs_sources._force_backend()[0], "predict_radec_jac_ng"):
        pytest.skip("ASSIST backend unavailable")
    fx = load_fixture(f"{FIX}/{name}.json")
    return fo.fit_orbit(fx["obs"], obs_sources.load_obscodes(), desig=fx["meta"]["designation"],
                        meta=fx["meta"], mpc_seed=fx.get("mpc_seed_state"))


def test_expected_maximum_is_bennu_scaled_by_size():
    # H 20.65 at the standard albedo is a body close to Bennu's own size
    assert yarkovsky.expected_max_a2(20.65) == pytest.approx(yarkovsky.BENNU_A2, rel=0.25)
    # five magnitudes fainter is ten times smaller, so ten times the drift
    assert yarkovsky.expected_max_a2(25.0) == pytest.approx(10 * yarkovsky.expected_max_a2(20.0))


@pytest.mark.parametrize("a2, H, ok", [
    (7.45e-13, 25.2, True),      # 2003 LN6, JPL's value
    (-3.4e-15, 16.2, True),      # (1862) Apollo
    (-7.9e-14, 15.9, False),     # (3554) Amun: 8 times what its size allows
    (-1.0e-11, 21.1, False),     # 1998 US18: 98 times
    (1e-15, None, False),        # no size, no judgement
])
def test_size_plausibility(a2, H, ok):
    assert yarkovsky.size_plausible(a2, H) is ok


def test_three_sigma_is_a_gain_of_nine():
    assert yarkovsky.significant(9.0) and not yarkovsky.significant(8.9)


@pytest.mark.slow
def test_2004_fh_has_jpls_a2():
    """The strict test refuses it (raw rms moves 0.8%); JPL has A2 = 1.7e-13 +/- 0.4e-13."""
    fit = _fit("2004_FH")
    rec = fit.nongrav_discovery["yarkovsky"]
    assert fit.nongrav_model == "yarkovsky" and rec["gain"] > 15
    assert fit.nongrav_params["A2"] == pytest.approx(1.7e-13, rel=0.3)


@pytest.mark.slow
def test_first_order_gain_predicts_the_solved_one():
    """What decides, for one integration, whether a screened-out object is solved at all."""
    fit = _fit("2004_FH")
    record = yarkovsky._Record(fit)
    grav, yark = record.solve_both()
    assert record.first_order_gain() == pytest.approx(grav.score - yark.score, abs=1.0)


@pytest.mark.parametrize("predicted, solved", [(4.9, False), (5.1, True)])
def test_a_screened_object_is_solved_only_on_a_predicted_gain(monkeypatch, predicted, solved):
    class Record:
        def __init__(self, fit): pass
        def first_order_gain(self): return predicted
        def solve_both(self): raise RuntimeError("solved")
    monkeypatch.setattr(yarkovsky, "_Record", Record)
    f = _Orbit(0.0, 20.0, 0.0)
    if solved:
        with pytest.raises(RuntimeError, match="solved"):
            yarkovsky.discover(f, {}, screened=True)
    else:
        out, rec = yarkovsky.discover(f, {}, screened=True)
        assert out is f and not rec["applied"] and "not fitted" in rec["reason"]


@pytest.mark.slow
def test_bennu_keeps_its_force_through_the_radar():
    """Optically the force earns little; with the 29 radar rows gravity cannot hold the record."""
    fit = _fit("Bennu_101955")
    assert fit.nongrav_model == "yarkovsky"
    assert fit.nongrav_params["A2"] == pytest.approx(-4.5e-14, rel=0.1)


@pytest.mark.slow
def test_under_three_sigma_stays_gravity():
    fit = _fit("2007_XB23")
    assert fit.nongrav_model is None
    assert fit.nongrav_discovery["yarkovsky"]["gain"] < yarkovsky.MIN_GAIN


@pytest.mark.slow
def test_switch(monkeypatch):
    monkeypatch.setenv("PYROORB_YARKOVSKY_3SIGMA", "0")
    fit = _fit("2021_LW3")
    assert fit.nongrav_model is None and "yarkovsky" not in fit.nongrav_discovery


def test_an_a2_too_strong_for_its_size_is_not_called_yarkovsky():
    """2003 RM: A2 2.1e-12 at H 19.6, 39 times what its size should have. The name follows the
    same limit the second test uses, and only for the A2-only 1/r² model."""
    strong = {"A2": 2.1e-12}
    assert yarkovsky.label("yarkovsky", strong, 19.63) == yarkovsky.TOO_STRONG
    assert yarkovsky.label("yarkovsky", {"A2": -4.4e-14}, 20.2) is None           # Bennu
    assert yarkovsky.label("yarkovsky", strong, None) is None
    assert yarkovsky.label("comet_a2", strong, 19.63) is None
    assert yarkovsky.label(None, {}, 19.63) is None


@pytest.mark.parametrize("gain, applied, said", [
    (10.2, True, "marginal detection: 3.2 sigma"), (16.0, True, None), (10.2, False, None)])
def test_a_detection_under_four_sigma_is_called_marginal(gain, applied, said):
    record = {"yarkovsky": {"applied": applied, "gain": gain}}
    assert yarkovsky.label("yarkovsky", {"A2": -4.4e-14}, 20.2, record) == said


class _Orbit:
    nongrav_model, asteroids, radar = "yarkovsky", False, None

    def __init__(self, a2, H, score):
        self.nongrav_params, self.H, self.score = {"A2": a2}, H, score
        self._mask = [True]

    def absolute_magnitude(self):
        return self.H, None


@pytest.mark.parametrize("ratio, comet_score, moved", [
    (9.0, 50.0, None),          # the size may be wrong: not asked
    (39.0, 50.0, True), (39.0, 58.9, True), (39.0, 59.1, False)])
def test_an_a2_far_too_strong_takes_the_comet_law(monkeypatch, ratio, comet_score, moved):
    """Over COMET_LAW_RATIO the comet law is delivered unless 1/r^2 fits better by MIN_GAIN."""
    import pyroorb.fit_object as fo
    f = _Orbit(ratio * yarkovsky.expected_max_a2(19.6), 19.6, 50.0)
    twin = _Orbit(3.3e-12, 19.6, comet_score)
    twin.nongrav_model = "comet_a2"
    monkeypatch.setattr(fo, "refine_nongrav", lambda *a, **k: twin)
    monkeypatch.setattr(fo, "_lift_nongrav_state", lambda *a: None)
    monkeypatch.setattr(yarkovsky, "_optical_score", lambda o: o.score)
    out, rec = yarkovsky.comet_law_instead(f, {})
    assert out is (twin if moved else f)
    assert (rec and rec["applied"]) == moved
    if moved:
        assert "39 times too strong" in yarkovsky.label("comet_a2", {}, 19.6, {"law": rec})


@pytest.mark.parametrize("rows, used, kept", [(0, False, False), (3, False, False), (3, True, True)])
def test_only_radar_in_the_orbit_stands_in_for_the_jackknife(monkeypatch, rows, used, kept):
    """An A2 whose sign flips without one tracklet: radar supplied but refused by the joint fit is
    no evidence for it."""
    import copy
    from types import SimpleNamespace as N
    import numpy as np
    from pyroorb import radar
    mask = np.ones(5, bool)
    orbit = N(nongrav_params={"A2": 1e-15}, nongrav_sigmas={"A2": 3e-16}, radar=None,
              rms_residual=lambda: 0.3, absolute_magnitude=lambda: (20.0, 0.1),
              nongrav_jackknife_detail=lambda: {"A2": {"assessed": True, "spans_zero": True}})
    monkeypatch.setattr(yarkovsky, "_Record", lambda fit: N(asteroids=False, solve_both=lambda: (
        N(score=100.0, mask=mask, x=np.zeros(6)), N(score=80.0, mask=mask, x=np.zeros(7)))))
    monkeypatch.setattr(yarkovsky, "_gravity_orbit", lambda record, grav: copy.copy(orbit))
    monkeypatch.setattr(yarkovsky, "_optical_score", lambda f: 80.0)
    monkeypatch.setattr(fo, "refine_nongrav", lambda *a, **k: orbit)

    def refine(f, radar_rows, obscodes, verbose=False):
        out = copy.copy(f)
        out.radar = {"applied": used and f is orbit, "rows": [{"z": 0.1}] * len(radar_rows)}
        return out
    monkeypatch.setattr(radar, "refine_radar", refine)
    _f, rec = yarkovsky.discover(orbit, {}, radar_rows=[{}] * rows)
    assert rec["applied"] is kept
