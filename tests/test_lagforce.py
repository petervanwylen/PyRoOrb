"""The comet force with a perihelion offset DT (lagforce.py) and the model that carries it."""
import math

import numpy as np
import pytest

import pyroorb.force_assist as fa
import pyroorb.nongrav as ng
from pyroorb import lagforce

STATE = np.array([1.05, 0.1, 0.05, -0.002, 0.0215, 0.004])      # an eccentric orbit near perihelion
T0 = 2455000.5
A = (1e-8, -3e-9, 2e-9)
PATHS = [False] + ([True] if lagforce.COMPILED else [])


def _sweep(A4, times, compiled=None, monkeypatch=None):
    if compiled is not None:
        attach = lagforce.attach
        monkeypatch.setattr(lagforce, "attach", lambda *a: attach(*a, compiled=compiled))
    return fa.helio_states_multi(T0, [STATE, STATE], times, nongrav=(A4, ng.COMET_GR),
                                 asteroids=False)


@pytest.mark.parametrize("compiled", PATHS)
def test_a_vanishing_offset_is_assists_own_force(compiled, monkeypatch):
    """With DT -> 0 the hook adds exactly what ASSIST's own non-gravitational force adds."""
    times = T0 + np.array([-400.0, 5.0, 300.0, 2000.0])
    own = _sweep(A, times)
    none = fa.helio_states_multi(T0, [STATE, STATE], times, asteroids=False)
    mine = _sweep([[*A, 1e-9], [*A, 1e-9]], times, compiled, monkeypatch)
    assert np.abs(own - none)[:, :, :3].max() > 1e-5
    assert np.abs(mine - own)[:, :, :3].max() < 1e-11


@pytest.mark.skipif(not lagforce.COMPILED, reason="numba not installed")
def test_the_two_paths_agree(monkeypatch):
    times = T0 + np.array([-300.0, 700.0])
    both = []
    for compiled in (True, False):
        with monkeypatch.context() as m:
            both.append(_sweep([[*A, 25.0], [*A, -40.0]], times, compiled, m))
    assert np.abs(both[0] - both[1]).max() < 1e-12
    assert np.abs(both[0][:, 0] - both[0][:, 1])[:, :3].max() > 1e-6     # each particle its own DT


@pytest.mark.parametrize("state", [STATE, STATE * [1, 1, 1, 1.5, 1.5, 1.5]], ids=["bound", "unbound"])
def test_distance_after_follows_the_orbit(state):
    """The two-body distance, on an ellipse and a hyperbola, against a direct integration."""
    from scipy.integrate import solve_ivp
    for dt in (-150.0, -1.0, 0.0, 30.0):
        want = np.linalg.norm(state[:3])
        if dt:
            s = solve_ivp(lambda t, y: np.r_[y[3:], -lagforce.GM_SUN * y[:3]
                                             / np.linalg.norm(y[:3]) ** 3],
                          (0.0, dt), state, rtol=1e-12, atol=1e-14)
            want = np.linalg.norm(s.y[:3, -1])
        assert lagforce.distance_after(*state, dt) == pytest.approx(want, abs=1e-9)


def test_a_positive_offset_peaks_after_perihelion():
    """g is read at r(t - DT): DT days past perihelion the force is the one perihelion itself has."""
    q, e = 1.0, 0.6
    v = math.sqrt(lagforce.GM_SUN * (1 + e) / q)
    after = lagforce.distance_after(q, 0, 0, 0, v, 0, 20.0)
    assert after > q
    from scipy.integrate import solve_ivp
    y = solve_ivp(lambda t, y: np.r_[y[3:], -lagforce.GM_SUN * y[:3] / np.linalg.norm(y[:3]) ** 3],
                  (0.0, 20.0), [q, 0, 0, 0, v, 0], rtol=1e-12, atol=1e-14).y[:, -1]
    assert lagforce.distance_after(*y, -20.0) == pytest.approx(q, abs=1e-9)


def test_dt_travels_in_days_beside_the_accelerations():
    assert ng.free_indices("comet_dt") == [0, 1, 2, 3]
    assert list(ng.scales("comet_dt")) == [1e-8, 1e-8, 1e-8, ng.DT_SCALE]
    assert ng.full_A("comet_dt", [1, 2, 3, -1.5]) == pytest.approx([1e-8, 2e-8, 3e-8, -15.0])
    assert ng.vector_of({"A1": 1e-9, "A2": 2e-9}) == [1e-9, 2e-9, 0.0]
    assert ng.vector_of({"A2": 2e-9, "DT": 4.0}) == [0.0, 2e-9, 0.0, 4.0]
    assert ng.vector_of({"A2": 2e-9, "DT": 0.0}) == [0.0, 2e-9, 0.0, 0.0]     # fitted, at zero


def test_jacobian_column_of_dt():
    """d(ra, dec)/dDT from the fitting sweep against a central difference of whole sweeps."""
    times = T0 + np.linspace(5.0, 900.0, 12)
    earth = [np.array([math.cos(i), math.sin(i), 0.0]) for i in range(12)]
    vec = [*A, 20.0]

    def sky(dt, free=()):
        return fa.predict_radec_jac_ng(T0, STATE, [*A, dt], list(free), ng.COMET_GR, times, earth,
                                       hA=np.full(len(free), 1e-2), asteroids=False)
    _, jac = sky(vec[3], free=[3])
    central = (sky(21.0)[0] - sky(19.0)[0]) / 2.0
    assert np.abs(jac[:, :, 6] - central).max() < 2e-3 * np.abs(central).max()


@pytest.mark.slow
def test_a_named_offset_fit_starts_from_the_three_coefficients():
    """comet_dt asked for by name is never worse than comet3 and gives DT a finite sigma in days;
    automatic discovery does not choose it."""
    import os
    import pyroorb.fit_object as fo
    from _fixtures import FIX, load_fixture
    from pyroorb import ngdiscover, obs_sources
    assert "comet_dt" not in ngdiscover.COMET_MODEL_SEQUENCE
    fx = load_fixture(os.path.join(FIX, "243P.json"))
    fit = fo.fit_orbit(fx["obs"], obs_sources.load_obscodes(), desig=fx["meta"]["designation"],
                       meta=fx["meta"], auto_nongrav=False)
    mask = np.asarray(fit._mask, bool)
    three, four = (fo.refine_nongrav(fit, m, mask=mask, revert_if_worse=False)
                   for m in ("comet3", "comet_dt"))
    assert four.rms_normalized() <= three.rms_normalized() * (1 + 1e-6)
    at_zero = fo.refine_nongrav(fit, "comet_dt", mask=mask, revert_if_worse=False)
    at_zero.nongrav_params["DT"] = 0.0
    import pyroorb
    assert len(pyroorb.sample_orbits(at_zero, n=20)) == 20
    t0 = at_zero.epoch_jd()
    assert len(pyroorb.ephemeris(at_zero, t0, t0 + 2.0)) == 3
    assert list(four.nongrav_params) == ["A1", "A2", "A3", "DT"]
    assert four.nongrav_params["DT"] != 0.0 and 0.0 < four.nongrav_sigmas["DT"] < 1e4
    cov, names = four.parameter_covariance()
    assert names[6:] == ["A1", "A2", "A3", "DT"] and cov.shape == (10, 10)


def test_the_offset_is_never_chosen_automatically():
    """comet_dt is the user's choice: no automatic step may name it."""
    import inspect
    import pyroorb
    from pyroorb import fixedmodels, ngdiscover
    assert "comet_dt" not in ngdiscover.COMET_MODEL_SEQUENCE
    code = [l.split("#")[0] for l in inspect.getsource(ngdiscover).splitlines()]
    assert not [l for l in code if "comet_dt" in l]
    assert all(m.model != "comet_dt" for m in fixedmodels.FIXED_MODELS)
    assert "comet_dt" in pyroorb._FORCED_NONGRAV


@pytest.mark.skipif(not lagforce.COMPILED, reason="numba not installed")
def test_no_writable_cache_folder_still_compiles(monkeypatch):
    """numba refuses cache=True when no folder takes its files (a read-only install without a
    writable home); the force is then compiled without one."""
    def refuses(*args, cache=False, **_k):
        if cache:
            def wrap(_f):
                raise RuntimeError("cannot cache function: no locator available")
            return wrap
        return ("compiled", args[0])
    monkeypatch.setattr(lagforce, "_njit", refuses)
    assert lagforce.njit(len) == ("compiled", len)
