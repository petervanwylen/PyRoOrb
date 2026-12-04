"""The DELIVERED orbit uncertainty: the fit's covariance recomputed from observation errors loosened
where the data show they are understated. The orbit, the weights, the rejection and every
normalised residual are those of the fit; only the uncertainty it reports grows.

Why a fit's own covariance is too small, measured on 1259 short arcs (the first 3-8 nights of 368
objects discovered 2023-25: NEOs, main-belt asteroids, comets) against the orbits their later
observations determine -- the share of truths inside the 95% region of the arc's fit:

  * no observation rejected: 96%; any rejected: 81%; comets with rejections: 67%. A rejection is the
    visible sign that the astrometry carries errors its sigmas do not describe. The kept residuals
    look clean against the assigned sigmas (fitted shared-offset and heavy-tailed noise terms find
    nothing), so the evidence is the rejection itself.
  * comet astrometry scatters 0.44" per axis about the true orbit against 0.18" for asteroids,
    more near the Sun: the photocentre of a coma is uncertain however precisely it was centroided.

Two loosenings follow, each at the level of the OBSERVATION errors, never a multiplier on the
result:

1. Rejection-rate scale. With correct sigmas a 2-D residual lands beyond the engine's rejection
   limit T (`arc_extend.REJECT_LIMIT` x 1.1 = 3.3) with probability exp(-T^2/2) = 0.43%. If every
   sigma is s times too small that becomes exp(-T^2/(2 s^2)); equating it to the rejected fraction
   f gives s = T / sqrt(2 ln(1/f)), floored at 1 (2% -> 1.18, 5% -> 1.35, 10% -> 1.54, 20% -> 1.84).
   No constant is fitted. Arcs with rejections: 81% -> 91% inside the 95% region; NEOs with
   rejections 90% -> 96%. f is the AUTOMATIC fit's (`rejection_counts`): a re-solve on
   observations someone chose keeps the fit's f (`keep_rejection_counts`), because its mask also
   holds what a person left out -- not evidence about the sigmas -- and the fit records no reason
   per observation (counting a refit of half an arc as half rejected loosened it 2.9x).
2. Comet photocentre term, added in quadrature to every observation of a comet: the measured excess
   comet scatter over asteroid scatter, by perihelion distance -- 0.49" (q < 2 au), 0.41" (2-4 au),
   0.32" (beyond). Comets with rejections 67% -> 94% (sky) and 53% -> 86% (full 6-D state); all
   comets' state 72% -> 92%.

Rejected observations are NOT reclaimed at the loosened sigmas: tested, reclaiming made the orbits
worse (comets x1.07 the prediction miss).

The loosened covariance is built from the fit's own Jacobian with each optical row's variance
raised from max(s2, 1) to max(s2, s^2) + (comet term / fit sigma)^2 (radar and penalty rows keep
theirs). Adding variance to the observations can only enlarge a least-squares covariance, so the
delivered uncertainty is never smaller than the fit's, and equals it exactly for an arc with no
rejection that is not a comet.

Internal decisions -- the fitting pipeline, the determinacy gate, ITF corridors and gates,
hazard screens, mislinkage features -- were calibrated against the fit's own covariance and keep
it: they run inside `fit_covariance`, under which every accessor reports the fit's covariance.
"""
import contextlib
import contextvars
import functools
import math
import re

import numpy as np

_BASIS = contextvars.ContextVar("pyroorb_covariance_basis", default="delivered")

# Comet photocentre excess per axis, arcsec (quadrature over the asteroid scatter), by q (au).
PHOTOCENTRE_SIGMA = ((2.0, 0.49), (4.0, 0.41), (math.inf, 0.32))
# A comet-like orbit: Tisserand parameter with respect to Jupiter below 2 (Halley-type and
# long-period comets; the class that NEOCP comets without a comet designation fall in).
COMET_TJ_MAX = 2.0
_COMET_DESIG = re.compile(r"^\s*(\d+[PDI]\b|[CPDXI]/)")


def using_fit_covariance():
    """True inside `fit_covariance`: accessors report the fit's own covariance."""
    return _BASIS.get() == "fit"


class _FitCovariance(contextlib.ContextDecorator):
    """Context manager AND decorator: within it, every covariance accessor of every fit reports
    the fit's own (unloosened) covariance. Re-entrant; restores the outer basis on exit."""

    def __enter__(self):
        self._tok = _BASIS.set("fit")
        return self

    def __exit__(self, *exc):
        _BASIS.reset(self._tok)
        return False


def fit_covariance(func=None):
    """Use as ``with fit_covariance():`` or as a ``@fit_covariance`` decorator."""
    if func is None:
        return _FitCovariance()
    @functools.wraps(func)
    def wrapper(*a, **k):
        with _FitCovariance():
            return func(*a, **k)
    return wrapper


def rejection_threshold():
    """The engine's rejection limit in raw-sigma units (a kept observation is rejected beyond
    REJECT_LIMIT x 1.1), read from the engine so the two cannot drift apart."""
    from pyroorb.arc_extend import REJECT_LIMIT
    return 1.1 * REJECT_LIMIT


def rejection_rate_scale(n_total, n_rejected, threshold=None):
    """s = T / sqrt(2 ln(1/f)): the factor by which every sigma must grow for the rejected
    fraction f to be what the rejection rule expects by chance; 1 at or below chance."""
    T = rejection_threshold() if threshold is None else float(threshold)
    if n_total <= 0 or n_rejected <= 0:
        return 1.0
    f = min(n_rejected / n_total, 0.999)
    if f <= math.exp(-T * T / 2.0):
        return 1.0
    return max(1.0, T / math.sqrt(2.0 * math.log(1.0 / f)))


def photocentre_sigma(q):
    """The comet photocentre term (arcsec per axis) for perihelion distance q (au)."""
    for q_max, s in PHOTOCENTRE_SIGMA:
        if q < q_max:
            return s
    return PHOTOCENTRE_SIGMA[-1][1]


def is_comet_like(fit):
    """A comet designation (C/, P/, D/, X/, I/, numbered P/D/I), or a fitted orbit with T_J < 2
    or e >= 1. Reads the fit's own designations and elements only."""
    names = [getattr(fit, "designation", "")] + list(getattr(fit, "designations", []) or [])
    if any(_COMET_DESIG.match(str(n or "")) for n in names):
        return True
    try:
        el = fit.elements()
        if el["e"] >= 1.0:
            return True
        tj = fit.tisserand_jupiter()
        return tj is not None and np.isfinite(tj) and tj < COMET_TJ_MAX
    except Exception:
        return False


def _row_sigmas(fit, n_rows):
    """The fit sigma of each optical residual row (interleaved RA, Dec per kept observation),
    or None when the rows cannot be matched to the observations (a thinned arc). Checked against
    the residuals: a row matches when its normalised residual equals the observation's."""
    ctx = getattr(fit, "_ctx", None) or {}
    ev = ctx.get("ev")
    if ev is None:
        return None
    mask = np.asarray(fit._mask, bool)
    idx = np.flatnonzero(mask)
    if 2 * len(idx) > n_rows:
        return None
    sra = np.asarray(ev.fit_sig_ra, float)
    sdec = np.asarray(ev.fit_sig_dec, float)
    if len(sra) != len(mask):
        return None
    sig = np.column_stack([sra[idx], sdec[idx]]).ravel()
    res = fit.residuals()
    exp = np.column_stack([[res[i]["d_ra_arcsec"] for i in idx], [res[i]["d_dec_arcsec"] for i in idx]]).ravel() / sig
    got = np.asarray(fit._res.fun, float)[:2 * len(idx)]
    # the LM rows are computed-minus-observed, the residual report observed-minus-computed
    match = max(np.mean(np.isclose(got, exp, rtol=1e-3, atol=1e-3)),
                np.mean(np.isclose(got, -exp, rtol=1e-3, atol=1e-3)))
    if match < 0.95:
        return None
    return sig


def rejection_counts(fit):
    """``(n, k)`` for the rejection-rate scale: the observations the automatic fit was given and
    how many it left out -- its own, or the ones a re-solve carries (`keep_rejection_counts`)."""
    rc = getattr(fit, "rejection_counts", None)
    if rc is not None:
        return rc
    n = int(fit.n_total_observations())
    return n, n - int(fit.n_observations())


def keep_rejection_counts(fit, source):
    """Give `fit` -- a re-solve on observations a caller chose -- the rejection counts of the fit
    it was solved from, and return it."""
    fit.rejection_counts = rejection_counts(source)
    fit._delivered_cache = None
    return fit


def loosening(fit):
    """What the delivered uncertainty adds for this fit: ``scale`` (rejection-rate s),
    ``rejected_fraction``, ``comet`` (bool), ``photocentre_arcsec`` (0 when not a comet)."""
    n, k = rejection_counts(fit)
    comet = is_comet_like(fit)
    pc = 0.0
    if comet:
        try:
            pc = photocentre_sigma(float(fit.elements()["q"]))
        except Exception:
            pc = PHOTOCENTRE_SIGMA[0][1]
    return {"scale": rejection_rate_scale(n, k), "rejected_fraction": k / n if n else 0.0,
            "comet": comet, "photocentre_arcsec": pc}


def delivered_param_inverse(fit, fit_inverse):
    """The delivered covariance over the fit's whole parameter vector, in the LM's own units
    (the shape and units of `FittedOrbit._fit_param_inverse`, `fit_inverse`).

    Each optical row's variance (in fit-sigma units) rises from max(s2, 1) to
    max(s2, s^2) + (photocentre / fit sigma)^2; other rows keep max(s2, 1). With no loosening it
    returns `fit_inverse` itself."""
    lo = loosening(fit)
    s, pc = lo["scale"], lo["photocentre_arcsec"]
    if s <= 1.0 and pc <= 0.0:
        return fit_inverse
    J = np.asarray(fit._res.jac, float)
    fun = np.asarray(fit._res.fun, float)
    R, npar = J.shape
    s2 = float(np.sum(fun ** 2)) / max(1, R - npar)
    base = max(s2, 1.0)
    n_opt = 2 * int(fit.n_observations())
    v = np.full(R, base)
    sig = _row_sigmas(fit, R) if pc > 0 else None
    if sig is None and pc > 0:
        # rows not matchable (a thinned arc): the photocentre term against the median fit sigma
        ctx = getattr(fit, "_ctx", None) or {}
        ev = ctx.get("ev")
        med = float(np.median(np.concatenate([ev.fit_sig_ra, ev.fit_sig_dec]))) if ev is not None else 1.0
        sig = np.full(min(n_opt, R), med)
    m = min(n_opt, R)
    v[:m] = max(s2, s * s) + ((pc / sig[:m]) ** 2 if pc > 0 else 0.0)
    try:
        out = np.linalg.inv(J.T @ (J / v[:, None]))
    except np.linalg.LinAlgError:
        out = np.linalg.pinv(J.T @ (J / v[:, None]))
    return out
