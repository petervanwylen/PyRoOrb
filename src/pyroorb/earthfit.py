"""Opt-in angles-only Earth start for ground-based arcs.

Placing a satellite at the planet's distance (satfit._relative) puts it only
one station radius away here. Instead solve for topocentric range with
iod.gauss_iod, subtracting the geocentre from each observer at its own time.
Only the start is geocentric. Corrections use the ordinary n-body evaluator.
"""
from itertools import islice

import numpy as np

from pyroorb import iod, planetocentric as pc, satfit
from pyroorb.forward_model import los_unit
from pyroorb.products import AU_KM

# On a high-apogee arc a short triplet can be nearly straight. Try the
# widest triplets first, keeping local triples for fast motion near perigee.
MAX_SPAN = 0.09   # days
MAX_TRIALS = 8
MIN_RADIUS = 6356.0 / AU_KM   # below even the polar radius


def _triples(times):
    """Distinct epochs, a middle direction near half-time, no cadence assumption."""
    index = np.argsort(times, kind="stable")
    t = times[index]
    found = set()
    for i, ti in enumerate(t):
        first = np.searchsorted(t, ti, side="right")
        if first == len(t):
            continue
        third = np.searchsorted(t, t[first], side="right")
        end = np.searchsorted(t, ti + MAX_SPAN, side="right") - 1
        if third > end:
            continue
        for k in (third, end):
            mid = (ti + t[k]) / 2
            j = min(k - 1, t.searchsorted(mid))
            if j > first and mid - t[j-1] <= t[j] - mid:
                j -= 1
            found.add(tuple(index[[i, j, k]]))
    return sorted(found, key=lambda p: (times[p[0]] - times[p[2]], p))


def _seeds(geom, earth):
    t = geom["times_tdb"]
    stations = np.asarray(geom["Robs"]) - earth[:, :3]
    rays = np.array([los_unit(a, d) for a, d in zip(geom["obs_ra"], geom["obs_dec"])])
    mu = pc.planet_gm("earth")
    for i, j, k in _triples(t):
        idx = [i, j, k]
        u = rays[idx]
        if abs(u[1] @ np.cross(u[0], u[2])) < 1e-16:
            continue
        try:
            with np.errstate(all="raise"):
                r, v = iod.gauss_iod(t[idx], u, stations[idx], mu=mu)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            continue
        radius = np.linalg.norm(r)
        if (r - stations[j]) @ u[1] <= 0 or not MIN_RADIUS < radius < 2 * pc.hill_radius_au("earth", t[j]):
            continue
        if v @ v < 2 * mu / radius:
            yield j, earth[j] + np.r_[r, v]


def _grow(ev, state, earth):
    """Resolve the local arc before crossing gaps. A wrong revolution count
    can give a good short fit and miss the next night by degrees."""
    dt = np.abs(ev.times_tdb - ev.t0)
    n = 0
    for width in (MAX_SPAN, 0.8, 1.8, 5., np.inf):
        mask = dt <= width
        if mask.sum() < 4 or mask.sum() == n:
            continue
        n = mask.sum()
        state, _ = ev.fit(state, mask, thin=False, max_nfev=36)
        if not np.all(np.isfinite(state)) or np.linalg.norm(state[:3] - earth[:3]) <= MIN_RADIUS:
            return None
        dx, dy = ev.resid_subset(state, mask)
        mse = np.mean(dx**2 + dy**2)
        if not np.isfinite(mse) or mse >= 2 * 15.0**2:
            return None
        if n == ev.n:
            return state
    return None


def search(geom, obs):
    """Best full-arc seed by capped normalized cost. Use at most MAX_TRIALS corrections."""
    from pyroorb import fit_object as fo
    earth = np.array([pc.planet_helio_state("earth", t) for t in geom["times_tdb"]])
    best = None
    mask = np.ones(len(obs), bool)
    for j, state in islice(_seeds(geom, earth), MAX_TRIALS):
        ev, ctx = fo._build_evaluator_at(geom, obs, geom["times_tdb"][j])
        try:
            state = _grow(ev, state, earth[j])
            if state is None:
                continue
            cost, _ = satfit.cost(ev, state, mask)
        except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError):
            continue
        if not np.isfinite(cost):
            continue
        if best is None or cost < best[0]:
            best = cost, (ev, ctx), state, mask
        if cost < len(obs):
            break
    return best[1:] if best else None


def check_positions(state, epoch, positions, times):
    """Test actual radii at the fitted epoch and used observations. A small
    osculating periapsis outside the observed interval is not an impact test."""
    if not len(times) or not np.all(np.isfinite(state)):
        raise ValueError("invalid geocentric state or empty observation set")
    centers = np.array([pc.planet_helio_state("earth", t)[:3] for t in times])
    radii = np.linalg.norm(positions - centers, axis=1)
    r = np.linalg.norm(state[:3] - pc.planet_helio_state("earth", epoch)[:3])
    if not (np.isfinite(r) and r > MIN_RADIUS and np.all(radii > MIN_RADIUS) and np.isfinite(radii).all()):
        raise ValueError("invalid geocentric state at the fit epoch or an observation")
    if not np.any(radii < 2*pc.hill_radius_au("earth", epoch)):
        raise ValueError("no near-Earth solution on the observed arc")
