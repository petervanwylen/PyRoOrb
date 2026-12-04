"""Tp of an elliptic orbit is the perihelion passage NEAREST the epoch, not the last one
before it: a day before perihelion Tp is tomorrow, not a period ago."""
import pytest

from pyroorb.orbital_elements import ELEM_NAMES, element_vector, state_eq_from_elements

EPOCH = 2461000.5
A, E = 2.5, 0.2


def _el(M_deg):
    v = element_vector(state_eq_from_elements(A, E, 10.0, 80.0, 120.0, M_deg), EPOCH)
    return dict(zip(ELEM_NAMES, v))


@pytest.mark.parametrize("M_deg", [0.5, 90.0, 179.0, 181.0, 270.0, 359.5])
def test_tp_nearest_epoch_and_consistent_with_M(M_deg):
    el = _el(M_deg)
    assert el["M"] == pytest.approx(M_deg, abs=1e-6)            # M itself stays 0-360
    period_d = 360.0 / el["n"]
    dt = EPOCH - el["Tp"]
    assert abs(dt) <= period_d / 2 + 1e-6                       # nearest passage
    M_signed = (M_deg + 180.0) % 360.0 - 180.0
    assert dt == pytest.approx(M_signed / el["n"], abs=1e-5)


def test_just_before_perihelion_tp_is_after_epoch():
    el = _el(359.5)
    assert 0 < el["Tp"] - EPOCH < 0.5 / el["n"] + 1e-6
