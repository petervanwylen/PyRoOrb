"""A 3-sigma Yarkovsky detection on an asteroid whose A2 is what a body of its size should have.

Asteroid discovery has two tests, asked in this order:

1. The strict one (``ngdiscover.discover_nongrav``): any model (A1, A2, A1+A2, A1+A2+A3) at any
   size, held to the BIC margin and the raw-rms floor. It is the only door for a coefficient
   the Yarkovsky effect cannot explain.
2. This one, asked only where the first ends in gravity: A2 alone, kept when BOTH hold:

   * ``significant``: A2 lowers the score of the whole record by at least ``MIN_GAIN`` = 9,
     which is 3 sigma for one coefficient;
   * ``size_plausible``: |A2| is at most ``MAX_SIZE_RATIO`` = 2 times the largest Yarkovsky A2 a
     body of that absolute magnitude should have, scaled from (101955) Bennu as 1 / diameter.

   and, unless the radar is solved into the orbit, the sign of A2 must survive leaving out any one tracklet.

   These are the criteria of the published surveys (Del Vigna et al. 2018: SNR >= 3 and S <= 2;
   Fenucci et al. 2024: SNR >= 3 and agreement with the size). JPL's A2 values show the gap the
   second one sits in: of 591 at 3 sigma or more, 97% are under 1.4 times the Bennu scaling, and
   those above 5 sigma that exceed 3 times it start at 7 times (the dark comets).

A detection is not asked to hold without its oldest astrometry (Greenberg et al. 2020 ask it):
the long baseline is what measures a drift, and of six detections with data from before 1965 the test
refused three that JPL publishes along with the one doubtful case, (433) Eros.

The score (``_optical_score`` plus ``_radar_score``) is chi2 over EVERY observation, optical and
radar, each term capped at the rejection limit squared. Gravity and Yarkovsky each get the orbit
and the included set that minimise it, and each is also started from the other's. Comparing them on
one fixed set does not work: the observations gravity rejects are often the ones that carry the
force (2003 LN6: 2 in chi2 on the 76 observations gravity keeps, 585 over all 199, at JPL's A2).
"""
import math
import os

import numpy as np

MODEL = "yarkovsky"
MIN_GAIN = 9.0
MAX_SIZE_RATIO = 2.0

BENNU_A2 = 4.6e-14              # |A2|, au/day^2 (Farnocchia et al. 2021)
BENNU_DIAMETER_KM = 0.49

# An A2 this many times the expected maximum is not sunlight whatever the albedo, and the comet
# law (the same one coefficient, water-ice g(r)) is the better name for it: comet_law_instead.
# The data seldom tell the two laws apart (nine asteroids: within 2.2 in chi2 on the observations
# kept, either way, and 6.1 at most over the whole record). JPL
# fits the comet law on the six of them at 18 times or more and 1/r^2 on the three at 8.5 or less.
COMET_LAW = "comet_a2"
COMET_LAW_RATIO = 10.0

# An object ngscreen skipped is solved only when first_order_gain predicts at least this much. On 382
# asteroids the prediction missed none of the 55 gains of 9 or more, and came within 0.1 of nearly all.
MIN_PREDICTED_GAIN = 5.0

# Below this gain (4 sigma) a detection is delivered but called marginal (label): the few objects
# with no force that reach MIN_GAIN by chance lie here.
MARGINAL_GAIN = 16.0

_DESCENT_ROUNDS = 12            # solve / re-choose the included set; converges in 2-5
_LM_TOL = 1e-11
_LM_NFEV = 100


def enabled():
    return os.environ.get("PYROORB_YARKOVSKY_3SIGMA", "1") != "0"


def expected_max_a2(H):
    """The largest |A2| (au/day^2) the Yarkovsky effect should give a body of absolute magnitude H."""
    from pyroorb.nongrav import diameter_km_from_h
    return BENNU_A2 * BENNU_DIAMETER_KM / diameter_km_from_h(H)


def size_plausible(a2, H):
    """Is ``a2`` within MAX_SIZE_RATIO of the expected maximum? An unknown H is never plausible:
    the strict test then stands alone."""
    if H is None or not math.isfinite(float(H)):
        return False
    return abs(float(a2)) <= MAX_SIZE_RATIO * expected_max_a2(float(H))


TOO_STRONG = "transverse force A2 (1/r²), too strong for Yarkovsky"


def label(model, params, H, discovery=None):
    """TOO_STRONG for an A2-only 1/r² orbit whose A2 its size does not allow, else None: the model
    is named after the thermal effect, and that fit shows only a push along the orbit. None too
    when H is unknown: nothing then says it is too strong. An orbit comet_law_instead moved to the
    comet law (its record in ``discovery``) says why, and one the 3-sigma test kept on a gain under
    MARGINAL_GAIN says how strong the detection is."""
    a2 = (params or {}).get("A2")
    law = (discovery or {}).get("law") or {}
    if model == COMET_LAW and law.get("applied"):
        return (f"transverse force A2 (comet law), {law['size_ratio']:.0f} times too strong for "
                "Yarkovsky")
    if model != MODEL or not a2 or H is None or not math.isfinite(float(H)):
        return None
    if not size_plausible(a2, H):
        return TOO_STRONG
    found = (discovery or {}).get("yarkovsky") or {}
    if found.get("applied") and found["gain"] < MARGINAL_GAIN:
        return f"marginal detection: {math.sqrt(found['gain']):.1f} sigma"
    return None


def comet_law_instead(f, obscodes, radar_rows=(), verbose=False):
    """``(orbit, record)``: an asteroid's A2-only 1/r^2 orbit whose A2 is over COMET_LAW_RATIO times
    what its size allows, re-solved under the comet law on the same observations (and its radar).
    The comet law is delivered unless 1/r^2 fits better by MIN_GAIN. One coefficient replaces
    another, so this never makes a detection. Record None when there was nothing to ask."""
    import pyroorb.fit_object as fo
    H = f.absolute_magnitude()[0] if getattr(f, "nongrav_model", None) == MODEL else None
    if H is None or not math.isfinite(float(H)):
        return f, None
    ratio = abs(float(f.nongrav_params["A2"])) / expected_max_a2(float(H))
    if ratio <= COMET_LAW_RATIO:
        return f, None
    rec = {"size_ratio": round(ratio, 1), "applied": False}
    twin = fo.refine_nongrav(f, COMET_LAW, mask=np.asarray(f._mask, bool), revert_if_worse=False,
                             seed_state=fo._lift_nongrav_state(f, COMET_LAW),
                             asteroids=getattr(f, "asteroids", False) or False)
    radar_rows = list(radar_rows or []) if os.environ.get("PYROORB_RADAR", "1") != "0" else []
    old, new = _optical_score(f), _optical_score(twin)
    if radar_rows and (getattr(f, "radar", None) or {}).get("applied"):
        old += _radar_score(f, len(radar_rows))
        twin, new = _with_radar(twin, new, radar_rows, obscodes, verbose)
    rec.update(score_inverse_square=round(old, 2), score_comet_law=round(new, 2),
               A2_inverse_square=float(f.nongrav_params["A2"]))
    rec["applied"] = bool(new < old + MIN_GAIN)
    if verbose:
        print(f"  A2 is {ratio:.0f} times what its size allows: comet law {new:.1f} against 1/r^2 "
              f"{old:.1f} -> {COMET_LAW if rec['applied'] else MODEL}")
    return (twin if rec["applied"] else f), rec


def significant(gain):
    return gain >= MIN_GAIN


def _cap():
    """The score of one rejected observation: the rejection limit squared."""
    import pyroorb.arc_extend as ae
    return (ae.REJECT_LIMIT * 1.1) ** 2


class _Orbit:
    """One model's best orbit on the whole optical record: its LM vector, included set and score."""

    def __init__(self, x, mask, score):
        self.x, self.mask, self.score = x, mask, score


class _Record:
    """The optical record of a gravity fit, solved under gravity (model None), Yarkovsky, or any
    other A1/A2/A3 model of nongrav.MODELS."""

    def __init__(self, fit):
        import pyroorb.fit_object as fo
        from pyroorb import ngdiscover
        self.fit, self.ctx, self.ev = fit, fit._ctx, fit._ctx["ev"]
        self.asteroids = fo._nongrav_field(ngdiscover._nongrav_asteroids_gate(fit), self.ctx)
        self.backend = (fo._AsteroidForce(self.ctx["backend"], self.asteroids)
                        if self.asteroids else self.ctx["backend"])

    def _problem(self, idx, model):
        import pyroorb.fit_object as fo
        import pyroorb.nongrav as ng
        ev, spec = self.ev, ng.model(model or MODEL)
        free = ng.free_indices(model) if model else []
        return fo._make_ng_residual(
            self.backend, self.ctx["epoch_tdb"], ev.times_tdb[idx], [ev.Robs[i] for i in idx],
            ev.ra[idx], ev.dec[idx], ev.cosd[idx], ev.fit_sig_ra[idx], ev.fit_sig_dec[idx],
            spec["gr"], np.full(len(free), 1e-3 * spec["scale"]),
            a_of_p=(lambda p: ng.full_A(model, p[6:])) if model else (lambda p: np.zeros(3)),
            free_cols=free, col_scale=np.full(len(free), spec["scale"]), m=len(idx))

    def _sigma_sq(self, x, model):
        resid_only = self._problem(np.arange(self.ev.n), model)[2]
        s2 = np.sum(np.asarray(resid_only(x)).reshape(-1, 2) ** 2, axis=1)
        return np.where(np.isfinite(s2), s2, np.inf)

    def starting_masks(self):
        """The gravity fit's own set, every observation, and all but the two worst."""
        import pyroorb.fit_object as fo
        from pyroorb import ngdiscover
        everything = np.ones(self.ev.n, bool)
        trimmed = everything.copy()
        s2 = self._sigma_sq(np.asarray(self.fit._state, float)[:6], None)
        trimmed[np.argsort(s2)[::-1][:ngdiscover.NONGRAV_DROP_WORST]] = False
        return [np.asarray(self.fit._mask, bool), trimmed, everything]

    def descend(self, x, mask, model):
        """Lower the score from ``x``: solve on ``mask``, include what the solution fits within the
        rejection limit, repeat while the score falls."""
        from scipy.optimize import least_squares
        cap, best = _cap(), None
        for _ in range(_DESCENT_ROUNDS):
            resid, jac, _ = self._problem(np.flatnonzero(mask), model)
            x = least_squares(resid, x, jac=jac, method="lm", x_scale="jac", xtol=_LM_TOL,
                              ftol=_LM_TOL, max_nfev=_LM_NFEV).x
            s2 = self._sigma_sq(x, model)
            score, kept = float(np.minimum(s2, cap).sum()), s2 < cap
            if best is not None and score >= best.score - 1e-6:
                break
            best = _Orbit(x, kept, score)
            if (kept == mask).all() or 2 * kept.sum() <= len(x):
                break
            mask = kept
        return best

    def first_order_gain(self):
        """The chi2 gain of A2 that ``solve_both`` would find, to first order: the same descent
        (each model choosing its own observations, capped score) on the residuals and partials at
        the gravity orbit, so for one integration in place of some tens. inf when they are not
        finite: nothing is then predicted."""
        resid, jac, _ = self._problem(np.arange(self.ev.n), MODEL)
        x0 = np.r_[np.asarray(self.fit._state, float)[:6], 0.0]
        r, J = np.asarray(resid(x0), float).ravel(), np.asarray(jac(x0), float)
        if not (np.isfinite(r).all() and np.isfinite(J).all()):
            return math.inf
        J = J / np.maximum(np.linalg.norm(J, axis=0), 1e-300)
        cap = _cap()

        def descend(mask, columns):
            best = (math.inf, mask)
            for _ in range(_DESCENT_ROUNDS):
                rows, W = np.repeat(mask, 2), J[:, :columns]
                step = np.linalg.lstsq(W[rows], -r[rows], rcond=None)[0]
                s2 = np.sum((r + W @ step).reshape(-1, 2) ** 2, axis=1)
                score, kept = float(np.minimum(s2, cap).sum()), s2 < cap
                if score >= best[0] - 1e-6:
                    break
                best = (score, kept)
                if (kept == mask).all() or 2 * kept.sum() <= columns:
                    break
                mask = kept
            return best

        lowest = lambda found: min(found, key=lambda b: b[0])
        masks = self.starting_masks()
        grav, yark = (lowest(descend(m, columns) for m in masks) for columns in (6, 7))
        grav = lowest([grav, descend(yark[1], 6)])
        yark = lowest([yark, descend(grav[1], 7)])
        return grav[0] - yark[0]

    def solve_both(self):
        """(gravity, Yarkovsky): each model's lowest-score orbit, each also started from the
        other's, so neither loses because it started in the worse place."""
        x0, masks = np.asarray(self.fit._state, float)[:6], self.starting_masks()
        lowest = lambda orbits: min(orbits, key=lambda o: o.score)
        grav = lowest(self.descend(x0, m, None) for m in masks)
        yark = lowest(self.descend(np.r_[x0, 0.0], m, MODEL) for m in masks)
        for _ in range(2):
            grav = lowest([grav, self.descend(yark.x[:6], yark.mask, None)])
            yark = lowest([yark, self.descend(np.r_[grav.x, 0.0], grav.mask, MODEL)])
        return grav, yark


def _gravity_orbit(record, grav):
    """The finished gravity orbit of ``grav``, in the asteroid field the comparison was made in."""
    import pyroorb.fit_object as fo
    ev, ctx = record.ev, record.ctx
    if record.asteroids and not ctx.get("asteroids"):
        ev, ctx = fo.with_force_model(ctx, record.asteroids, record.fit)
    state, result = ev.fit(grav.x.copy(), grav.mask, thin=False)
    return fo._build_orbit(ctx, state, grav.mask, result, record.fit.history)


def _optical_score(f):
    """The capped chi2 of a finished orbit over its whole optical record, in the fit's weights."""
    ev = f._ctx["ev"]
    s2 = np.sum((np.asarray(f._resid_all, float)
                 / np.stack([ev.fit_sig_ra, ev.fit_sig_dec], 1)) ** 2, axis=1)
    return float(np.minimum(np.where(np.isfinite(s2), s2, np.inf), _cap()).sum())


def _radar_score(f, n_rows):
    """The same for its radar rows; a row the orbit has no residual for costs the cap."""
    rows = (getattr(f, "radar", None) or {}).get("rows") or []
    z2 = [float(r["z"]) ** 2 for r in rows if r.get("z") is not None and math.isfinite(r["z"])]
    return float(np.minimum(z2, _cap()).sum()) + _cap() * (n_rows - len(z2))


def _with_radar(f, optical_score, radar_rows, obscodes, verbose):
    """(orbit, score) of ``f`` joined with the radar, or of ``f`` alone paying the cap for every
    row when that is lower."""
    if not radar_rows:
        return f, optical_score
    from pyroorb import radar
    alone = optical_score + _cap() * len(radar_rows)
    joint = radar.refine_radar(f, radar_rows, obscodes, verbose=verbose)
    if not (getattr(joint, "radar", None) or {}).get("applied"):
        return f, alone
    score = _optical_score(joint) + _radar_score(joint, len(radar_rows))
    return (joint, score) if score < alone else (f, alone)


def _sign_survives_jackknife(f):
    """The sign of A2 must survive leaving out any one tracklet (unassessable: not held against it)."""
    d = f.nongrav_jackknife_detail().get("A2") or {}
    return not (d.get("assessed") and d.get("spans_zero"))


def discover(fit, obscodes, radar_rows=(), verbose=False, screened=False):
    """Test 2 on the gravity orbit ``fit``; with ``screened``, only when the first-order gain says
    there is something to find. Returns ``(orbit, record)``: the Yarkovsky orbit when it
    is kept, else ``fit``; the record says which, with the numbers the decision was made on."""
    import pyroorb.fit_object as fo
    radar_rows = list(radar_rows or []) if os.environ.get("PYROORB_RADAR", "1") != "0" else []
    H = fit.absolute_magnitude()[0]
    rec = {"applied": False, "model": None, "H": H}

    def declined(reason):
        rec["reason"] = reason
        if verbose:
            print(f"  yarkovsky (3 sigma): {reason}")
        return fit, rec

    if H is None:
        return declined("no absolute magnitude, so no size to judge A2 against")
    record = _Record(fit)
    if screened:
        rec["predicted_gain"] = round(record.first_order_gain(), 2)
        if rec["predicted_gain"] < MIN_PREDICTED_GAIN:
            return declined(f"a linear step gains {rec['predicted_gain']:.1f} in chi2 with A2: "
                            "not fitted")
    grav, yark = record.solve_both()
    g = _gravity_orbit(record, grav) if radar_rows else fit
    y = fo.refine_nongrav(fit, MODEL, mask=yark.mask, seed_state=yark.x, revert_if_worse=False,
                          asteroids=record.asteroids)
    g, g_score = _with_radar(g, grav.score, radar_rows, obscodes, verbose)
    optical = y
    y, y_score = _with_radar(y, yark.score, radar_rows, obscodes, verbose)
    gain, a2 = g_score - y_score, float(y.nongrav_params["A2"])
    rec.update(gain=round(gain, 2), score_gravity=round(g_score, 2), score_model=round(y_score, 2),
               n_gravity=int(grav.mask.sum()), n_model=int(yark.mask.sum()), A2=a2,
               size_ratio=round(abs(a2) / expected_max_a2(H), 2), radar_rows=len(radar_rows))
    if not significant(gain):
        return declined(f"A2 gains {gain:.1f} in chi2, under {MIN_GAIN:g} (3 sigma)")
    if not size_plausible(a2, H):
        return declined(f"A2 is {rec['size_ratio']:g} times the most a body of H = {H:.1f} should "
                        "have; only the strict test can keep it")
    # the jackknife leaves out optical tracklets: asked unless the delivered orbit holds the radar
    if y is optical and not _sign_survives_jackknife(y):
        return declined("the sign of A2 does not survive leaving out one tracklet")
    rec.update(applied=True, model=MODEL, reason=None, params=dict(y.nongrav_params),
               sigmas=dict(y.nongrav_sigmas), rms=y.rms_residual())
    if verbose:
        print(f"  yarkovsky (3 sigma): A2 = {a2:+.2e} kept, gain {gain:.1f}, size ratio "
              f"{rec['size_ratio']:g}")
    return y, rec
