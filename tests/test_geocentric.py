"""Element and reporting controls for the geocentre, independent of the orbit search."""
import math

import numpy as np
import pytest
from astropy.time import Time

import pyroorb
from pyroorb import egress, planetocentric as pc
from pyroorb.fit_object import FittedOrbit
from pyroorb.web import engine_api

EPOCH = Time(2460000.5, format="jd", scale="tdb")


def _state(speed_factor=1.0):
    # Independent geocentric control at perigee. Units here are km and seconds.
    r, a = 40000., 180000.
    v = math.sqrt(398600.435507 * (2 / r - 1 / a)) * speed_factor
    rel = np.array([r, 0., 0., 0., v * 86400., 0.]) / 149597870.7
    return pc.planet_helio_state("earth", EPOCH.jd) + rel


def test_earth_elements_use_the_mass_at_the_origin():
    for name in ("earth", "geocentric", "terran"):
        el = pyroorb.osculating_elements(_state(), EPOCH, center=name)
        assert el["a"] * 149597870.7 == pytest.approx(180000., abs=1e-4)
        assert el["q"] * 149597870.7 == pytest.approx(40000., abs=1e-4)
        period = 2 * math.pi * math.sqrt(180000.**3 / 398600.435507)
        assert el["P"] * 365.25 * 86400 == pytest.approx(period, abs=1e-3)
        assert el["i"] == pytest.approx(23.43928111)


def test_a_little_above_earth_escape_is_unbound():
    # 0.3% above escape is below escape if the Moon's GM is counted with Earth's.
    state = _state(1.003 * math.sqrt(2 / (2 - 40000. / 180000.)))
    el = pc.planetocentric_elements(state, EPOCH.jd, "earth")
    assert pc.classify(el) == "non-negative geocentric energy"
    assert not el["bound"] and el["e"] > 1 and math.isnan(el["P"])


def test_earth_output_does_not_change_the_initial_search():
    from pyroorb.forward_model import MU_SUN, PLANETS

    assert pc.search_gm("earth") == MU_SUN * PLANETS["earth"]
    state = _state(1.003 * math.sqrt(2 / (2 - 40000. / 180000.)))
    # This trial still enters the old search. Its measured orbit is unbound.
    trial = pc.planetocentric_elements(state, EPOCH.jd, "earth", for_search=True)
    assert trial["a"] > 0
    assert not pc.planetocentric_elements(state, EPOCH.jd, "earth")["bound"]


def test_failed_start_inside_earth_is_identified():
    state = _state()
    state[0] -= 37000. / 149597870.7
    assert pc.classify(pc.planetocentric_elements(state, EPOCH.jd, "earth")) == "invalid state inside Earth"


def test_fitted_acceleration_is_not_part_of_the_velocity():
    fit = FittedOrbit.__new__(FittedOrbit)
    fit.epoch_tdb = EPOCH.jd
    fit.center, fit.center_held = "earth", False
    fit._state = np.r_[_state(), 1e-10]
    fit.covariance_matrix = lambda frame: np.eye(7) * 1e-20
    r, v = fit.state_vector()
    assert r.shape == v.shape == (3,)
    np.testing.assert_array_equal(np.r_[r, v], fit.state()[:6])
    assert fit.state()[6] == 1e-10
    report = pc.report(fit, "earth")
    assert "geocentre" in report and "180,000.000" in report
    block = engine_api._planetocentric_block(fit)
    assert block["bound"] and "geocentre" in block["frame"]
    assert block["class"] == "negative geocentric energy"
    assert not block["validated"]
    assert egress._elements(fit, "earth")["a"] * 149597870.7 == pytest.approx(180000.)

    fit.designation = fit.packed_designation = "TEST"
    fit.designations = ["TEST"]
    fit.nongrav_model = "srp"
    fit._mask = np.ones(5, bool)
    fit._resid_all = np.zeros((5, 2))
    fit.absolute_magnitude = lambda: (None, None)
    fit.slope_parameter = lambda: 0.15
    assert "# Center: geocentre" in egress.to_eightline(fit, about="earth")
    doc = egress.state_vector_document(fit, "earth")
    assert doc["center"] == "geocentre"
    assert doc["nongrav_model"] == "srp"
    relative = list(doc["equatorial_J2000"]["state"].values())
    assert relative[0] * 149597870.7 == pytest.approx(40000.)
    assert len(relative) == 6
