"""Data for the planet-centered 3D view (static/satview.js): a satellite's integrated path about
its planet, and the orbits of that planet's known irregular moons."""
import math
import threading
import time

import numpy as np

TRACK_HALF_DAYS = 731              # the page's date slider reaches two years each way
TRACK_MAX_YEARS = 150.0            # how far from the fit epoch a path is integrated
RETRY_S = 600.0                    # between attempts to refresh the MPC's moon elements
_REFRESH = {"thread": None, "at": 0.0}
_LOCK = threading.Lock()


def track(fit, jd):
    """The path about ``fit.center`` (ecliptic J2000, au), daily for giant planets within
    TRACK_HALF_DAYS of ``jd``. Integrated, not a conic: the Sun moves an irregular satellite
    degrees off its osculating ellipse within a revolution or two."""
    from pyroorb import force_assist
    from pyroorb.egress import _eq_to_ecl_6x6
    from pyroorb.products import body_states
    center = getattr(fit, "center", None)
    if not center:
        raise ValueError("this orbit is not about a planet")
    if not (math.isfinite(jd) and abs(jd - fit.epoch_tdb) <= TRACK_MAX_YEARS * 365.25):
        raise ValueError("date out of range")
    if center == "earth":
        # Daily samples alias a one-day orbit to a stationary dot. Resolve a
        # revolution either side of the requested date, including any fitted SRP.
        from pyroorb import planetocentric, products
        elem = planetocentric.planetocentric_elements(fit.state(), fit.epoch_tdb, center)
        days = min(30., elem["P"] * 365.25) if elem["bound"] else 1.
        if abs(jd - fit.epoch_tdb) > max(30., 100 * days):
            raise ValueError("date too far from the geocentric fit")
        step = days / 360
        times = jd + np.arange(-360, 361) * step
        st = products.states(fit, times)
    else:
        step = 1.
        times = jd + np.arange(-TRACK_HALF_DAYS, TRACK_HALF_DAYS + 1.0)
        state = np.asarray(fit.state(), float)[:6]
        st = force_assist.helio_states_multi(fit.epoch_tdb, [state], times, asteroids=False,
                                             epsilon=force_assist.IAS15_EPSILON)[:, 0]
    rel = (st - np.asarray(body_states(center, times), float))[:, :3] @ _eq_to_ecl_6x6()[:3, :3].T
    if not np.isfinite(rel).all():
        raise ValueError("the path could not be integrated to that date")
    return {"ok": True, "center": center, "jd": jd, "t0": float(times[0]),
            "step": step, "path": np.round(rel, 11 if center == "earth" else 6).tolist()}


def moons(planet):
    """``{"moons": [[name, a, e, i, node, peri], ...], "pending"}`` from the MPC's elements
    (``skycheck.natsat``). Answers from the cached copy at once; a missing or day-old one is
    fetched in the background, never on the request."""
    from pyroorb.skycheck import natsat
    with _LOCK:
        th, path = _REFRESH["thread"], natsat.cache_path()
        stale = not path.exists() or time.time() - path.stat().st_mtime > natsat.MAX_AGE_S
        if stale and not (th and th.is_alive()) and time.time() - _REFRESH["at"] > RETRY_S:
            th = threading.Thread(target=natsat.elements, name="moon-elements", daemon=True)
            _REFRESH.update(thread=th, at=time.time())
            th.start()
    sats = [s for s in natsat.elements(refresh=False) if s["planet"] == planet and s["e"] < 1.0]
    return {"ok": True, "pending": bool(th and th.is_alive()),
            "moons": [[s["name"] or natsat.designation(s), round(s["q"] / (1.0 - s["e"]), 6),
                       s["e"], s["i"], s["node"], s["peri"]] for s in sats]}
