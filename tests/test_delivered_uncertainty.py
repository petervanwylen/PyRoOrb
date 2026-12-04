"""The delivered uncertainty (`pyroorb.delivered`): observation errors loosened where the data show
them understated, never smaller than the fit's own covariance, with the orbit, residuals and every
internal decision unchanged."""
import contextlib
import json
import math
import pathlib
import types
import warnings

import numpy as np
import pytest

from pyroorb import delivered as D


# --- the rejection-rate scale --------------------------------------------------------------------
def test_rate_scale_is_the_chance_rate_of_the_engine_threshold():
    T = D.rejection_threshold()
    assert abs(T - 3.3) < 1e-9
    assert D.rejection_rate_scale(1000, 0) == 1.0
    assert D.rejection_rate_scale(1000, 4) == 1.0              # 0.4% is below chance (0.43%)
    for f, want in ((0.02, 1.18), (0.05, 1.35), (0.10, 1.54), (0.20, 1.84)):
        assert abs(D.rejection_rate_scale(1000, int(f * 1000)) - want) < 0.01
    s = [D.rejection_rate_scale(100, k) for k in range(1, 60)]
    assert all(b >= a for a, b in zip(s, s[1:])) and min(s) >= 1.0
    s10 = D.rejection_rate_scale(100, 10)                       # self-consistent at the scale
    assert abs(math.exp(-T * T / (2 * s10 * s10)) - 0.10) < 1e-12


def test_photocentre_term_by_perihelion_distance():
    assert D.photocentre_sigma(0.5) == 0.49
    assert D.photocentre_sigma(2.5) == 0.41
    assert D.photocentre_sigma(7.0) == 0.32


class _Fit:
    """The few members the delivered model reads, on synthetic numbers."""

    def __init__(self, desig="2025 AB1", e=0.2, tj=3.5, q=2.5, n_total=40, n_kept=40,
                 jac=None, fun=None, fsig=None, extra_rows=0, seed=0):
        rng = np.random.default_rng(seed)
        self.designation = desig
        self.designations = [desig]
        self._e, self._tj, self._q = e, tj, q
        self._n_total, self._n_kept = n_total, n_kept
        self._mask = np.array([True] * n_kept + [False] * (n_total - n_kept))
        fsig = np.full(n_total, 1.0) if fsig is None else np.asarray(fsig, float)
        self._ctx = {"ev": types.SimpleNamespace(fit_sig_ra=fsig.copy(), fit_sig_dec=fsig.copy())}
        rows = 2 * n_kept + extra_rows
        J = rng.normal(size=(rows, 6)) if jac is None else jac
        f = 0.3 * rng.normal(size=rows) if fun is None else fun
        self._res = types.SimpleNamespace(jac=J, fun=f)
        # residuals consistent with the rows (observed - computed = -row x sigma)
        self._resid = [{"d_ra_arcsec": 0.0, "d_dec_arcsec": 0.0} for _ in range(n_total)]
        for k, i in enumerate(np.flatnonzero(self._mask)):
            self._resid[i] = {"d_ra_arcsec": -f[2 * k] * fsig[i], "d_dec_arcsec": -f[2 * k + 1] * fsig[i]}

    def elements(self):
        return {"e": self._e, "q": self._q}

    def tisserand_jupiter(self):
        return self._tj

    def n_total_observations(self):
        return self._n_total

    def n_observations(self):
        return self._n_kept

    def residuals(self):
        return self._resid


def _fit_inverse(f):
    J, fun = f._res.jac, f._res.fun
    s2 = max(float(np.sum(fun ** 2)) / max(1, J.shape[0] - J.shape[1]), 1.0)
    return s2 * np.linalg.inv(J.T @ J)


def _never_smaller(big, small):
    return np.linalg.eigvalsh(big - small).min() > -1e-9 * np.abs(small).max()


def test_comet_rule_designation_or_cometary_orbit():
    assert D.is_comet_like(_Fit(desig="C/2025 A1"))
    assert D.is_comet_like(_Fit(desig="P/2024 B3"))
    assert D.is_comet_like(_Fit(desig="12P"))
    assert D.is_comet_like(_Fit(desig="GS26063", tj=0.8))        # an unnamed comet-like orbit
    assert D.is_comet_like(_Fit(desig="GS26063", e=1.02))
    assert not D.is_comet_like(_Fit(desig="2025 AB1"))
    assert not D.is_comet_like(_Fit(desig="A/2017 U7", tj=3.1))  # A/ is an asteroid on a comet orbit


def test_no_loosening_returns_the_fit_covariance_itself():
    f = _Fit()
    inv = _fit_inverse(f)
    assert D.delivered_param_inverse(f, inv) is inv


def test_rejections_scale_every_optical_row_and_never_shrink():
    f = _Fit(n_total=50, n_kept=45)
    inv = _fit_inverse(f)
    out = D.delivered_param_inverse(f, inv)
    s = D.rejection_rate_scale(50, 5)
    assert np.allclose(out, inv * s * s)                         # s2 floored at 1: cov x s^2
    assert _never_smaller(out, inv)


def test_a_resolve_on_chosen_observations_keeps_the_automatic_fits_rate():
    auto = _Fit(n_total=50, n_kept=45)                           # the engine left out 5
    assert D.rejection_counts(auto) == (50, 5)
    chosen = _Fit(n_total=50, n_kept=25)                         # a person left out 25 more
    assert D.keep_rejection_counts(chosen, auto) is chosen
    assert D.loosening(chosen)["scale"] == D.loosening(auto)["scale"]
    again = D.keep_rejection_counts(_Fit(n_total=50, n_kept=50), chosen)   # and re-included all
    assert D.rejection_counts(again) == (50, 5)                  # carried through any number of steps


def test_comet_term_weighs_tight_sigmas_most_and_leaves_extra_rows_alone():
    fsig = np.r_[np.full(20, 0.3), np.full(20, 1.0)]
    f = _Fit(desig="C/2025 X9", q=1.0, fsig=fsig, extra_rows=3)
    inv = _fit_inverse(f)
    out = D.delivered_param_inverse(f, inv)
    assert _never_smaller(out, inv)
    # the same model written out row by row
    v = np.ones(f._res.jac.shape[0])
    sig = np.column_stack([fsig, fsig]).ravel()
    v[:80] = 1.0 + (0.49 / sig) ** 2
    J = f._res.jac
    assert np.allclose(out, np.linalg.inv(J.T @ (J / v[:, None])))


def test_fit_covariance_switch_nests_and_restores():
    assert not D.using_fit_covariance()
    with D.fit_covariance():
        assert D.using_fit_covariance()
        with D.fit_covariance():
            assert D.using_fit_covariance()
        assert D.using_fit_covariance()
    assert not D.using_fit_covariance()

    @D.fit_covariance
    def inside():
        return D.using_fit_covariance()
    assert inside() and not D.using_fit_covariance()


# --- on a real fit -------------------------------------------------------------------------------
@pytest.mark.slow
def test_real_fit_orbit_residuals_and_decisions_unchanged_uncertainty_never_smaller():
    import pyroorb
    from pyroorb import constraint
    d = json.loads((pathlib.Path(__file__).parent / "fixtures" / "2017_SN33.json").read_text(encoding="utf-8"))
    obs = sorted(d["obs"], key=lambda o: o["jd_utc"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = pyroorb.fit_orbit(pyroorb.Observations([o for o in obs if o["jd_utc"] <= obs[0]["jd_utc"] + 10]))
    with D.fit_covariance():
        c_fit = fit.covariance_matrix("state")
        s_fit = fit.element_sigmas()
        det_fit = constraint.assess(fit)
        res_fit = [r["resid_sigmas"] for r in fit.residuals()]
        st_fit = fit.state().copy()
    c_del = fit.covariance_matrix("state")
    s_del = fit.element_sigmas()
    assert _never_smaller(c_del, c_fit)
    assert all(s_del[k] >= s_fit[k] * (1 - 1e-9) for k in s_fit)
    assert constraint.assess(fit) == det_fit                     # the gate reads the fit's own
    assert [r["resid_sigmas"] for r in fit.residuals()] == res_fit
    assert np.array_equal(fit.state(), st_fit)


@pytest.mark.slow
def test_refit_on_half_the_arc_is_not_loosened_as_half_rejected():
    import pyroorb
    d = json.loads((pathlib.Path(__file__).parent / "fixtures" / "2017_SN33.json").read_text(encoding="utf-8"))
    obs = sorted(d["obs"], key=lambda o: o["jd_utc"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = pyroorb.fit_orbit(pyroorb.Observations([o for o in obs if o["jd_utc"] <= obs[0]["jd_utc"] + 30]))
        n = fit.n_total_observations()
        half = pyroorb.refit(fit, include=np.arange(n) < n // 2)
    assert half.n_observations() == n // 2
    assert D.loosening(half)["scale"] == D.loosening(fit)["scale"]   # was 2.8 (f read as 0.5)


# --- the non-gravitational coefficients ------------------------------------------------------------
class _LinearBackend:
    """A model linear in the state and the three A coefficients: chi^2 is exactly quadratic, so a
    profile interval has a closed form to be checked against."""

    def __init__(self, G, scale):
        self.G, self.scale = G, scale                    # arcsec per unit of [state6, A / scale]

    def predict_radec_jac_ng(self, t0, state6, A, others, gr, tt, Rs, hA=None):
        theta = np.concatenate([np.asarray(state6, float), np.asarray(A, float) / self.scale])
        pred = (self.G @ theta) / 3600.0
        J = np.empty(self.G.shape[:2] + (6 + len(others),))
        J[:, :, :6] = self.G[:, :, :6] / 3600.0
        for j, ax in enumerate(others):
            J[:, :, 6 + j] = self.G[:, :, 6 + ax] / 3600.0 / self.scale
        return pred, J


def test_profile_interval_is_taken_at_the_rise_the_error_model_calls_one_sigma():
    """With every observation variance v times the assigned one, one sigma of a coefficient is
    where the assigned-sigma chi^2 has risen by v (others re-fitted): sqrt(v) times the
    assigned-sigma interval when chi^2 is quadratic, and the rise of 1 when v is 1."""
    from pyroorb import fit_object as fo
    rng = np.random.default_rng(3)
    n, scale, free = 40, 1e-10, [0, 1]
    G = rng.normal(size=(n, 2, 9))
    G[:, :, 8] = 0.0                                      # A3 is not in the model
    truth = np.concatenate([rng.normal(size=6), [2.0, -1.0, 0.0]])
    obs = (G @ truth) / 3600.0 + rng.normal(size=(n, 2)) / 3600.0
    M = G.reshape(2 * n, 9)[:, :8]
    hat, *_ = np.linalg.lstsq(M, (obs * 3600.0).ravel(), rcond=None)
    chi2_min = float(np.sum((M @ hat - (obs * 3600.0).ravel()) ** 2))
    unit = np.sqrt(np.diag(np.linalg.inv(M.T @ M))[6:]) * scale
    one = np.ones(n)
    args = (_LinearBackend(G, scale), 0.0, hat[:6], [hat[6] * scale, hat[7] * scale, 0.0], free,
            False, scale, np.arange(n, dtype=float), [None] * n, obs[:, 0], obs[:, 1], one, one, one,
            chi2_min)
    for rise in ((1.0, 1.0), (4.293, 3.112)):
        got = fo._profile_nongrav_sigmas(*args, lin_sig=list(unit * np.sqrt(rise)), dchi2=list(rise))
        for j, axis in enumerate(free):
            w_lo, w_hi, unconstrained = got[axis]
            want = unit[j] * math.sqrt(rise[j])
            assert not unconstrained
            assert abs(w_lo - want) < 1e-3 * want and abs(w_hi - want) < 1e-3 * want
    default = fo._profile_nongrav_sigmas(*args, lin_sig=list(unit))          # no rise named: 1
    assert abs(default[0][1] - unit[0]) < 1e-3 * unit[0]


@pytest.mark.slow
def test_a_comets_coefficient_sigmas_are_those_of_the_covariance_it_reports():
    """243P (10% of its observations rejected, a comet): the A1 and A2 shown are solved from the
    same residuals as the state, so they carry the same loosened observation errors. The profile
    at a chi^2 rise of 1 showed A1 +-6.4e-10 beside a delivered covariance of 1.33e-9."""
    import pyroorb
    d = json.loads((pathlib.Path(__file__).parent / "fixtures" / "243P.json").read_text(encoding="utf-8"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = pyroorb.fit_orbit(pyroorb.Observations(sorted(d["obs"], key=lambda o: o["jd_utc"])),
                                nongrav="comet2", perturbers="off")
    params = dict(fit.nongrav_params)
    with D.fit_covariance():
        cov_fit, names = fit.parameter_covariance()
        shown_fit = fit.rational_nongrav_sigmas()
    cov, _ = fit.parameter_covariance()
    shown = fit.rational_nongrav_sigmas()
    assert fit.nongrav_params == params                              # the coefficients themselves do not move
    for nm in ("A1", "A2"):
        k = names.index(nm)
        assert shown[nm] == pytest.approx(math.sqrt(cov[k, k]), rel=0.05)          # one number, not two
        assert shown_fit[nm] == pytest.approx(math.sqrt(cov_fit[k, k]), rel=0.05)  # the fit's own, on request
        assert shown[nm] > 1.5 * shown_fit[nm]                                     # 2.07x and 1.76x measured
    assert fit.as_dict()["nongrav_sigmas"] == shown and fit.nongrav_unconstrained == []


@pytest.mark.slow
def test_a_coefficient_is_never_shown_tighter_than_the_covariance_beside_it():
    """2007 XB23 with a Yarkovsky model asked for: the solve stops short of the minimum, the
    chi^2 profile is no parabola about it, and a half-width read off it came out at a fifth of
    the covariance's sigma. The shown interval is the covariance's there, on both sides."""
    import pyroorb
    d = json.loads((pathlib.Path(__file__).parent / "fixtures" / "2007_XB23.json").read_text(encoding="utf-8"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = pyroorb.fit_orbit(pyroorb.Observations(sorted(d["obs"], key=lambda o: o["jd_utc"])),
                                nongrav="yarkovsky", perturbers="off")
    for basis in (D.fit_covariance, contextlib.nullcontext):
        with basis():
            cov, names = fit.parameter_covariance()
            sigma = math.sqrt(cov[names.index("A2"), names.index("A2")])
            lo, hi = fit.rational_nongrav_intervals()["A2"]
            assert min(lo, hi) >= sigma * (1 - 1e-9)
            assert fit.rational_nongrav_sigmas()["A2"] >= sigma * (1 - 1e-9)
