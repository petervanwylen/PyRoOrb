"""The screens that keep asteroid non-gravitational discovery off objects with nothing to find.

Most objects inside the gate carry no detectable force, and the trial fits are slowest exactly
there (a flat chi2 valley takes the LM tens of integrations). Two screens, asked by
ngdiscover.discover_nongrav, keep that cost off them; PYROORB_NG_SCREEN=0 switches both off.

(1) Before round 1 (screen): ONE Jacobian at the gravity solution, with A1, A2 and A3
    free, gives the chi2 a Gauss-Newton step would remove with all three (linear_gain).
    Discovery is skipped when that is under SCREEN_GAIN AND the gravity fit is
    unstrained (chi2 per residual under SCREEN_STRAIN), read on the FULL round-1
    mask. Both clauses are needed: the linear step badly under-predicts a signal the gravity
    fit could not absorb (2007 XB23: predicted 5, found 290, at chi2 per residual 5), and
    on a subsample of a long arc it reads far low ((35107): 1.2 on 363 observations, 69 on
    all 6196).
(2) Inside every evaluation of the asteroid sequence (stage_stops): after A1 alone and
    A2 alone, the two- and three-axis models are fitted only when one of them gained
    STAGE_DBIC over gravity -- a bar BELOW justification, since a two-axis model is
    chosen where neither single axis is justified (1999 SH10: best single-axis dBIC 12.8).

Measured on 1212 objects (the regression fixtures and every object JPL lists with an A1,
A2 or A3): the largest thresholds that lose no model the unscreened code delivers are a
gain of 6.5 (2012 TC4 is lost at 7) and a dBIC of 12; the values below keep a margin. On
random multi-opposition asteroids inside the gate the first screen skips about nine
discoveries in ten. The comet sequence is not screened: it already stops after A1 alone."""
import math
import os

import numpy as np

SCREEN_GAIN = 5.0
SCREEN_STRAIN = 1.0
STAGE_DBIC = 10.0


def screens_on():
    return os.environ.get("PYROORB_NG_SCREEN", "1") != "0"


def _linear_system(ctx, state6, mask):
    """The normalised residuals ``r`` (RA, Dec interleaved per observation) of the gravity
    solution ``state6`` on ``mask`` and their column-scaled design matrix ``W`` over the
    state and A1, A2, A3, in the weights the trial fits use (refine_nongrav). One
    force-model integration."""
    import pyroorb.nongrav as ng
    ev, backend = ctx["ev"], ctx["backend"]
    spec = ng.model("srp3")
    idx = np.flatnonzero(np.asarray(mask, bool))
    tt = ev.times_tdb[idx]
    Rs = [ev.Robs[i] for i in idx]
    ra, dec, cosd = ev.ra[idx], ev.dec[idx], ev.cosd[idx]
    sra, sdec = ev.fit_sig_ra[idx], ev.fit_sig_dec[idx]
    m = len(idx)
    pred, J = backend.predict_radec_jac_ng(
        ctx["epoch_tdb"], np.asarray(state6, float)[:6], np.zeros(3), [0, 1, 2], spec["gr"],
        tt, Rs, hA=np.full(3, 1e-3) * spec["scale"])
    d = ((pred[:, 0] - ra + 180) % 360 - 180) * cosd
    r = np.column_stack([d * 3600.0 / sra, (pred[:, 1] - dec) * 3600.0 / sdec]).ravel()
    W = np.empty((m, 2, 9))
    W[:, 0, :] = J[:, 0, :] * (cosd * 3600.0 / sra)[:, None]
    W[:, 1, :] = J[:, 1, :] * (3600.0 / sdec)[:, None]
    W = np.where(np.isfinite(W), W, 0.0).reshape(2 * m, 9)
    r = np.where(np.isfinite(r), r, 0.0)
    nrm = np.linalg.norm(W, axis=0)
    nrm[nrm == 0] = 1.0
    return r, W / nrm                             # column scaling only: the step is invariant


def linear_gain(ctx, state6, mask):
    """``(gain, chi2, n)``: the chi2 one Gauss-Newton step from the gravity solution
    ``state6`` (A = 0) would remove on ``mask`` with A1, A2 and A3 all free, the gravity chi2
    and the residual count, in the weights the trial fits use (refine_nongrav). One force-
    model integration. The step is taken in the state and the coefficients together and
    what the state alone would gain is subtracted, so a ``state6`` not exactly at the
    minimum on this mask is not read as signal."""
    r, W = _linear_system(ctx, state6, mask)

    def _gain(cols):
        dp = np.linalg.lstsq(W[:, cols], -r, rcond=None)[0]
        return float(r @ r - np.sum((r + W[:, cols] @ dp) ** 2))

    return _gain(slice(0, 9)) - _gain(slice(0, 6)), float(r @ r), len(r)


def stepped_residuals(ctx, state6, mask):
    """Each observation's normalised residual (sigma, both axes combined) on ``mask`` after
    one Gauss-Newton step from the gravity solution ``state6`` with the state and A1, A2, A3
    free: where a non-gravitational orbit would put the observations, to first order."""
    r, W = _linear_system(ctx, state6, mask)
    dp = np.linalg.lstsq(W, -r, rcond=None)[0]
    after = (r + W @ dp).reshape(-1, 2)
    return np.hypot(after[:, 0], after[:, 1])


def screen(ctx, fit, seed_state, mask):
    """The screen before round 1 of asteroid discovery: a record ``{"gain", "strain",
    "skip"}``, or None when it does not apply (switched off, the gutted-apparition tell
    fired: an apparition gravity cannot hold is a reason to look -- or the score
    could not be computed). ``skip`` is the rule in the module docstring."""
    if not screens_on():
        return None
    from pyroorb.ngdiscover import COHERENT_BLOCK_NIGHTS, _coherent_block_nights
    try:
        if _coherent_block_nights(fit) >= COHERENT_BLOCK_NIGHTS:
            return None
        st0, _ = ctx["ev"].fit(np.asarray(seed_state, float), mask, thin=False)
        gain, chi2, n = linear_gain(ctx, st0, mask)
    except Exception:                             # a screen that cannot run never skips
        return None
    if not (n > 0 and math.isfinite(gain) and math.isfinite(chi2)):
        return None
    strain = chi2 / n
    return {"gain": round(gain, 3), "strain": round(strain, 4),
            "skip": bool(gain < SCREEN_GAIN and strain < SCREEN_STRAIN)}


def stage_stops(out, key):
    """True when the asteroid sequence should fit nothing past its single-axis models: asked
    once both are in (after ``yarkovsky``), and neither gained STAGE_DBIC over
    gravity. With no single-axis fit to judge by (both trials failed) it never stops."""
    if key != "yarkovsky" or not screens_on():
        return False
    from pyroorb.ngdiscover import _dbic
    chi2_0, N = out.get("chi2_0"), out.get("N")
    best = None
    for k in ("srp", "yarkovsky"):
        d = out["models"].get(k)
        if d and d.get("fit") is not None and math.isfinite(d.get("chi2", float("inf"))):
            g = _dbic(chi2_0, d["chi2"], 1, N)
            best = g if best is None else max(best, g)
    return best is not None and best < STAGE_DBIC
