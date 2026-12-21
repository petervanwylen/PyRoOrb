"""The orbit search for an object said to orbit a given planet (``fit_orbit(center=...)``).

The fit itself is the ordinary heliocentric n-body one; what a satellite needs is a way into the
right minimum. Angles give the position and motion ACROSS the line of sight; the two numbers they
give poorly are how far in front of or behind the planet the object is (z) and how fast that
changes (vz). Both are bounded, because the orbit is bound:

  1. take the best-observed window of at most WINDOW_DAYS and scan (z, vz) over the bound region,
     each node a starting orbit (``_starts``);
  2. correct each on that window, then add the observations one run at a time outward, keeping
     the best few orbits at every step (``search``) -- over years the phase of a satellite with
     a period of months is only known once the orbit has been improved on a shorter span;
  3. where a correction cannot cross a gap, start again from orbits drawn from the uncertainty
     the shorter span left (``_cloud``); where that fails too, from another window (``fit``).

``hold`` is the second half of "told the center". On an arc of a few nights z and vz stay free
and an unconstrained solve leaves the planet altogether (one Saturn night: 7 au away). There the
evaluator carries a weak Gaussian prior on the two (Evaluator.prior), centred on zero: the least
energetic orbit through the measured position and motion, which is bound whenever any orbit
through them is. Once the observations measure both to HOLD_RATIO of the prior's width the prior
is dropped and the orbit is the observations' alone.
"""
import math

import numpy as np

from pyroorb import planetocentric as pc
from pyroorb.forward_model import los_unit

WINDOW_DAYS = 40.0        # the starting window: a small part of any irregular satellite's period
STEP = 1.3                # each widening multiplies the span by at least this
RUN_DAYS = 30.0           # and takes in this much after the next observation
POOR = 9.0                # mean capped squared sigma above which an orbit does not fit
CLOUD = 150               # orbits drawn per kept orbit to cross a gap
CLOUD_TRY = 8             # of them corrected, best first
ANCHORS = 4               # starting windows tried
BEAM = 6                  # orbits carried from one span to the next
CLIP = 6.0                # sigmas: the cost of one observation stops growing here
Z_NODES = (0.0, 0.3, -0.3, 0.7, -0.7, 0.95, -0.95)     # of the largest bound |z|
V_NODES = (0.0, 0.5, -0.5, 0.9, -0.9)                  # of the escape-limited |vz|
HOLD_Z_HILL = 1.0 / 3.0   # prior width on z, in Hill radii
HOLD_RATIO = 0.3          # the prior is dropped once sigma(data)/sigma(prior) is below this


def anchors(times):
    """Up to ANCHORS disjoint starting windows ``(t0, indices)``, best first: at most WINDOW_DAYS
    long, the most nights (then the longest) first; t0 is the window's middle.

    A window gives the search a position AND a motion across the line of sight (``_starts`` scans
    the other two numbers of the state), so it holds observations at two times or more. A lone
    observation starts nothing; ``search`` takes it in when its widening span reaches it. With no
    two times within WINDOW_DAYS the closest two in the record are the window."""
    t = np.asarray(times, float)
    keyed = []
    for a in np.unique(t):
        idx = np.flatnonzero((t >= a) & (t <= a + WINDOW_DAYS))
        if t[idx].max() == a:
            continue
        keyed.append(((len(np.unique(np.round(t[idx]))), float(t[idx].max() - a), len(idx)), idx))
    if not keyed:
        u = np.unique(t)
        if len(u) < 2:
            raise ValueError("an orbit about a planet needs observations at two times or more")
        k = int(np.argmin(np.diff(u)))
        keyed = [(0, np.flatnonzero((t == u[k]) | (t == u[k + 1])))]
    keyed.sort(key=lambda x: x[0], reverse=True)
    out, used = [], np.zeros(len(t), bool)
    for _, idx in keyed:
        if not used[idx].any():
            used[idx] = True
            out.append((0.5 * float(t[idx].min() + t[idx].max()), idx))
            if len(out) == ANCHORS:
                break
    return out


def _relative(ev, planet, idx):
    """Offsets from the planet (n, 3), each observation placed at the planet's distance."""
    out = []
    for i in idx:
        d = pc.planet_helio_state(planet, ev.times_tdb[i])[:3] - ev.Robs[i]
        out.append(np.linalg.norm(d) * los_unit(ev.ra[i], ev.dec[i]) - d)
    return np.array(out)


def _frame(ev, planet, idx):
    """``(los, P, r, v)`` at the evaluator's epoch: the line of sight, the planet's state, and
    the satellite's offset and velocity across the line of sight (a straight-line fit over the
    observations nearest the epoch)."""
    idx = np.asarray(idx)
    t = ev.times_tdb[idx] - ev.t0
    near = int(idx[np.argmin(np.abs(t))])
    los = los_unit(ev.ra[near], ev.dec[near])
    reach = max(5.0, 2.0 * float(np.abs(t).min()) + 1.0)
    use = idx[np.abs(t) <= reach]
    if np.ptp(ev.times_tdb[use]) < 0.5:
        use = idx                                   # a single night there: the whole window
    rel, tt = _relative(ev, planet, use), ev.times_tdb[use] - ev.t0
    coef = np.linalg.lstsq(np.column_stack([np.ones(len(tt)), tt]), rel, rcond=None)[0]
    across = np.eye(3) - np.outer(los, los)
    return los, pc.planet_helio_state(planet, ev.t0), across @ coef[0], across @ coef[1]


def prior_rows(los, P, sz, sv, z=0.0, vz=0.0):
    """Evaluator.prior rows holding the offset along ``los`` at z +- sz and its rate at vz +- sv."""
    A = np.zeros((2, 6))
    A[0, :3], A[1, 3:] = los / sz, los / sv
    return A, np.array([(los @ P[:3] + z) / sz, (los @ P[3:] + vz) / sv])


def _widths(planet, t0, r):
    """The prior's widths: a third of the Hill radius, and the circular speed at the offset."""
    hill = pc.hill_radius_au(planet, t0)
    d = min(max(float(np.linalg.norm(r)), 0.01 * hill), hill)
    return HOLD_Z_HILL * hill, math.sqrt(pc.search_gm(planet) / d)


def _starts(ev, planet, idx, frame):
    """Starting states on the (z, vz) grid of the bound region."""
    los, P, r, v = frame
    gm, hill = pc.search_gm(planet), pc.hill_radius_au(planet, ev.t0)
    rp, vp2 = max(float(np.linalg.norm(r)), 1e-5), float(v @ v)
    # bound out to the distance whose escape speed is the measured transverse speed
    dmax = min(hill, 2.0 * gm / vp2 if vp2 > 0 else hill)
    zmax = math.sqrt(max(dmax ** 2 - rp ** 2, 0.0))
    for fz in (Z_NODES if zmax > 0 else (0.0,)):
        z = fz * zmax
        vmax = math.sqrt(max(2.0 * gm / math.hypot(rp, z) - vp2, 0.0))
        for fv in (V_NODES if vmax > 0 else (0.0,)):
            yield P + np.concatenate([r + z * los, v + fv * vmax * los]), z, fv * vmax


def cost(ev, state, mask):
    """Summed squared sigmas over ``mask``, each observation capped at CLIP, so one bad
    observation cannot outvote an orbit."""
    dra, ddec = ev.resid_subset(state, mask)
    idx = np.flatnonzero(mask)
    s = np.nan_to_num(np.hypot(dra / ev.sig_ra[idx], ddec / ev.sig_dec[idx]), nan=1e9, posinf=1e9)
    return float(np.sum(np.minimum(s, CLIP) ** 2)), s


def is_bound(state, t0, planet):
    """Trial screen for a bound start within the Hill sphere, using the grid scale."""
    d = pc.planetocentric_elements(state, t0, planet, for_search=True)
    return d["bound"] and d["e"] < 1.0 and \
        d["planetocentric_range_au"] < pc.hill_radius_au(planet, t0)


def _solve(ev, planet, state, mask):
    """``(cost, state)`` corrected on ``mask``, once more without its worst outliers when there
    are any; None when the orbit left the planet or the solve failed."""
    try:
        st, _ = ev.fit(state, mask, max_nfev=40)
        c, s = cost(ev, st, mask)
        bad = s > max(CLIP, 5.0 * float(np.median(s)))
        if bad.any() and (~bad).sum() >= 4:
            m2 = mask.copy()
            m2[np.flatnonzero(mask)[bad]] = False
            st2, _ = ev.fit(st, m2, max_nfev=40)
            c2, _ = cost(ev, st2, mask)
            if c2 < c:
                c, st = c2, st2
        return (c, st) if is_bound(st, ev.t0, planet) else None
    except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError):
        return None


def _keep(found):
    """The BEAM best distinct orbits."""
    out = []
    for c, st in sorted(found, key=lambda x: x[0]):
        if all(np.linalg.norm(st[:3] - o[:3]) > 1e-5 or np.linalg.norm(st[3:] - o[3:]) > 1e-7
               for _, o in out):
            out.append((c, st))
        if len(out) == BEAM:
            break
    return out


def _cloud(ev, planet, state, mask, wider):
    """Starting orbits across a gap: draws from the covariance ``state`` has on ``mask``, the
    CLOUD_TRY that come nearest the observations of ``wider``."""
    J = ev.evaluate(state, mask).jac
    d = np.linalg.norm(J, axis=0)
    d[d == 0] = 1.0
    try:
        w, V = np.linalg.eigh((J / d).T @ (J / d))
    except np.linalg.LinAlgError:
        return []
    root = V / np.sqrt(np.maximum(w, 1e-14 * w.max()))
    draws = np.random.default_rng(0).normal(size=(CLOUD, 6)) @ root.T / d
    near = []
    for st in state + draws:
        try:
            if is_bound(st, ev.t0, planet):
                dra, ddec = ev.resid_subset(st, wider)
                near.append((float(np.median(np.nan_to_num(np.hypot(dra, ddec)[~mask[wider]],
                                                           nan=1e9))), st))
        except (ValueError, ArithmeticError, RuntimeError):
            continue
    near.sort(key=lambda x: x[0])
    return [st for _, st in near[:CLOUD_TRY]]


def fit(evaluator_at, planet, times):
    """``(built, state, mask)`` from the starting window whose orbit fits best, stopping at the
    first that fits. ``evaluator_at(t0)`` returns the ``built`` pair (evaluator, context)."""
    best = None
    for t0, window in anchors(times):
        built = evaluator_at(t0)
        ev = built[0]
        state, mask = search(ev, planet, window)
        c = cost(ev, state, np.ones(ev.n, bool))[0] / ev.n
        if best is None or c < best[0]:
            best = (c, built, state, mask)
        if c < POOR:
            break
    return best[1:]


def search(ev, planet, window):
    """``(state, mask)``: the best orbit about ``planet`` and the observations it fits, searched
    outward from ``window`` (indices, from :func:`anchors`; ``ev`` is anchored at its middle).
    The evaluator is left carrying the prior; :func:`hold` settles whether it stays."""
    frame = _frame(ev, planet, window)
    los, P, r, _v = frame
    sz, sv = _widths(planet, ev.t0, r)
    weak = prior_rows(los, P, sz, sv)
    mask = np.zeros(ev.n, bool)
    mask[window] = True
    found = []
    for state, z, vz in _starts(ev, planet, window, frame):
        ev.prior = prior_rows(los, P, 0.02 * sz, 0.02 * sv, z, vz)   # first only across the sky
        try:
            state, _ = ev.fit(state, mask, max_nfev=15)
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError):
            continue
        ev.prior = weak
        got = _solve(ev, planet, state, mask)
        if got is not None:
            found.append(got)
    ev.prior = weak
    if not found:
        # nothing bound goes through this window: the least energetic orbit, for the record
        st, _ = ev.fit(P + np.concatenate([frame[2], frame[3]]), mask)
        return st, mask
    beam = _keep(found)
    dt = np.abs(ev.times_tdb - ev.t0)
    span = max(float(dt[window].max()), 5.0)
    while not mask.all():
        span = max(span * STEP, float(dt[~mask].min()) + RUN_DAYS)
        wider = dt <= span
        got = [g for g in (_solve(ev, planet, st, wider) for _, st in beam) if g is not None]
        if not got or min(c for c, _ in got) > POOR * wider.sum():
            for _, st in beam[:3]:
                got += [g for g in (_solve(ev, planet, s, wider)
                                    for s in _cloud(ev, planet, st, mask, wider)) if g is not None]
        if not got or min(c for c, _ in got) > POOR * wider.sum():
            break                            # this window's orbit does not reach further
        beam = _keep(got)
        mask = wider
    state = beam[0][1]
    good = cost(ev, state, np.ones(ev.n, bool))[1] <= CLIP
    if good.sum() >= max(3, 0.3 * ev.n):
        mask = good
    return state, mask


def hold(ev, planet, state, mask):
    """Drop the evaluator's prior when the observations measure z and vz on their own; True when
    it stays (the orbit is then held to the planet)."""
    if ev.prior is None:
        return False
    A, prior = ev.prior[0], ev.prior
    ev.prior = None
    J = ev.evaluate(state, mask).jac
    d = np.linalg.norm(J, axis=0)
    d[d == 0] = 1.0
    try:
        cov = np.linalg.inv((J / d).T @ (J / d)) / np.outer(d, d)
        ratio = np.sqrt(np.diag(A @ cov @ A.T))
        free = bool(np.all(np.isfinite(ratio)) and ratio.max() < HOLD_RATIO)
    except np.linalg.LinAlgError:
        free = False
    if not free:
        ev.prior = prior
    return not free
