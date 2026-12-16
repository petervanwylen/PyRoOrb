"""Natural satellites for the sky check: the outer irregular satellites of the giant planets.

Source: the MPC's Natural Satellites Ephemeris Service (``natsats.cgi``), which gives one line
of osculating PLANETOCENTRIC elements per satellite (ecliptic J2000 angles, perihelion form,
the planet's number in the column after q). No regular moon is in it (the Galileans, Titan,
Triton, the inner moons): those are not reported as minor-planet tracklets.

A satellite is carried by the sky check as a heliocentric state: its planetocentric two-body
state at the elements' epoch plus the planet's (DE440 system barycentre), which the n-body
integrator then moves like any other object -- the giant planets are already perturbers, so the
Sun's pull on the satellite orbit is modelled; the regular moons and the planet's oblateness
are not (small this far out).

An orbit fitted to less than one revolution of observations is good near those observations
only (:func:`trusted_span`): outside that span the satellite is still listed, flagged
``orbit_uncertain``, and never given as a tracklet's identification.
"""
import math
import re
import urllib.parse
import urllib.request

import numpy as np

from pyroorb.forward_model import MU_SUN, PLANETS
from pyroorb.skycheck import conic

SERVICE_URL = "https://www.minorplanetcenter.net/cgi-bin/natsats.cgi"
#: the service's planet selector ("all outer irregular satellites of ...") per planet
PLANET_FORMS = {"jupiter": "1A", "saturn": "2A", "uranus": "3A", "neptune": "4A"}
#: the planet number the element line carries after q
PLANET_OF = {"05": "jupiter", "06": "saturn", "07": "uranus", "08": "neptune"}
TIMEOUT_S = 120.0

_LINE = re.compile(
    r"^\s*(?P<desig>\S+)\s+(?P<epoch>[IJK]\d\d[1-9A-C][1-9A-V])\s+(?P<T>\d{7}\.\d+)\s+"
    r"(?P<peri>[\d.]+)\s+(?P<node>[\d.]+)\s+(?P<incl>[\d.]+)\s+(?P<e>[\d.]+)\s+(?P<q>[\d.]+)\s+"
    r"(?P<planet>0[5-8])\s+(?P<H>-?[\d.]+)\s+(?P<arc>\d+)\s+(?P<nobs>\d+)\s+(?P<rest>.*)$")


def _unpack_epoch(s):
    from pyroorb.skycheck.catalogue import unpack_epoch
    return unpack_epoch(s)


def parse_line(ln):
    """One satellite from an element line of the service, or None for any other line."""
    m = _LINE.match(ln)
    if m is None:
        return None
    rest = m.group("rest")
    rms = re.search(r"\s(\d+\.\d+)\s+M-", rest)
    span = re.search(r"\s([IJK]\d\d[1-9A-C][1-9A-V])-([IJK]\d\d[1-9A-C][1-9A-V])\s", rest)
    name = re.search(r"\s3E\S\s+(.+?)\s*$", rest)
    return {"desig": m.group("desig"), "name": name.group(1) if name else "",
            "planet": PLANET_OF[m.group("planet")], "epoch": _unpack_epoch(m.group("epoch")),
            "T": float(m.group("T")), "peri": float(m.group("peri")),
            "node": float(m.group("node")), "i": float(m.group("incl")),
            "e": float(m.group("e")), "q": float(m.group("q")), "H": float(m.group("H")),
            "arc_days": int(m.group("arc")), "nobs": int(m.group("nobs")),
            "first": _unpack_epoch(span.group(1)) if span else None,
            "last": _unpack_epoch(span.group(2)) if span else None,
            "rms": float(rms.group(1)) if rms else math.nan}


def parse(text):
    """Every satellite in a page (or several pages joined) of the service's one-line output."""
    text = re.sub(r"<[^>]+>", "", text)
    return [s for s in (parse_line(ln) for ln in text.splitlines()) if s is not None]


def fetch(planets=tuple(PLANET_FORMS), timeout=TIMEOUT_S):
    """The service's element lines for the planets asked for, as one text."""
    pages = []
    for p in planets:
        data = urllib.parse.urlencode({"sel1": PLANET_FORMS[p], "sel4": "1", "sel9": "1"})
        req = urllib.request.Request(SERVICE_URL, data=data.encode("ascii"),
                                     headers={"User-Agent": "pyroorb-skycheck"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            pages.append(r.read().decode("utf-8", "replace"))
    return "\n".join(pages)


def planetocentric_state(sat, t):
    """Equatorial two-body state (pos, vel; au, au/day) of one satellite about its planet at
    time ``t`` (TT). The conic routines are written for the Sun's GM: an orbit about a mass
    ``m`` (in solar masses) is the same curve run at sqrt(m) of the speed."""
    s = math.sqrt(PLANETS[sat["planet"]])
    P, Q = conic.orientation([sat["i"]], [sat["node"]], [sat["peri"]])
    pos, vel = conic.state_at(np.array([sat["q"]]), np.array([sat["e"]]), np.array([0.0]),
                              P, Q, np.array([(t - sat["T"]) * s]))
    return pos[0], vel[0] * s


def heliocentric_state(sat, t=None):
    """Heliocentric equatorial state (6,) of one satellite at ``t`` (default: its epoch): the
    planetocentric two-body state on the planet's system barycentre."""
    from pyroorb.products import body_states
    t = sat["epoch"] if t is None else t
    pos, vel = planetocentric_state(sat, t)
    return np.asarray(body_states(sat["planet"], [float(t)])[0], float) + np.concatenate([pos, vel])


def daily_states(sats, t0, days):
    """Heliocentric states (len(sats), days, 6), daily from ``t0`` (TDB), by n-body integration
    from each satellite's epoch state."""
    from pyroorb import force_assist
    times = t0 + np.arange(days, dtype=float)
    out = np.empty((len(sats), days, 6))
    epochs = np.array([s["epoch"] for s in sats])
    for ep in np.unique(epochs):
        k = np.flatnonzero(epochs == ep)
        start = [heliocentric_state(sats[j]) for j in k]
        st = force_assist.helio_states_multi(float(ep), start, times,
                                             epsilon=force_assist.IAS15_EPSILON, asteroids=False)
        out[k] = np.transpose(st, (1, 0, 2))
    return out


# --------------------------------------------------------------------------- catalogue
MAX_AGE_S = 86400.0                 # the element lines are fetched again when a day old
RETRY_S = 600.0                     # after a failed fetch the service is left alone this long
WINDOW_BEFORE, WINDOW_AFTER = 400.0, 60.0   # stored daily states around today (days)
MAX_WINDOW_DAYS = 1500.0            # the longest span of times given stored days of its own
                                    # (28 MB); beyond it each time is integrated from the epoch
_CACHE = {}
_FETCH = {"failed": 0.0}


def cache_path():
    from pyroorb import datadirs
    return datadirs.cache_dir() / "skycheck_natsat_elements.txt"


def elements(refresh=True, max_age_s=MAX_AGE_S):
    """The parsed satellites from the cached element lines, fetched again when ``refresh`` and
    older than ``max_age_s``. A failed fetch keeps the last good copy; with none, an empty list."""
    import time
    from pyroorb import datadirs
    p = cache_path()
    stale = not p.exists() or time.time() - p.stat().st_mtime > max_age_s
    if refresh and stale and time.time() - _FETCH["failed"] > RETRY_S:
        try:
            text = fetch()
            if not parse(text):
                raise OSError("the service's answer held no element line")
            datadirs.write_cache(p, text)
        except Exception:                                              # noqa: BLE001
            _FETCH["failed"] = time.time()
    try:
        return parse(p.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return []


def period_days(sat):
    """The satellite's period about its planet (days), from its elements."""
    a = sat["q"] / (1.0 - sat["e"])
    return 2.0 * math.pi * math.sqrt(a ** 3 / (MU_SUN * PLANETS[sat["planet"]]))


def trusted_span(sat):
    """``(from, until)`` (JD) within which the orbit may name a tracklet. An orbit fitted to at
    least one revolution: always. A shorter arc: from one arc length before its first
    observation to one after its last -- measured on seven 63-day-arc orbits against the same
    satellites' orbits from four years of observations, the short-arc position is within 13"
    one arc length outside the arc and up to 52" at two (the matching tolerance is 30")."""
    if sat["e"] < 1.0 and sat["arc_days"] >= period_days(sat):
        return -math.inf, math.inf
    if sat.get("first") is None or sat.get("last") is None:
        return math.inf, -math.inf                       # a short arc of unknown dates: never
    reach = max(sat["last"] - sat["first"], 0.0)
    return sat["first"] - reach, sat["last"] + reach


def uncertain(cat, row, t):
    """True when satellite ``row`` of a catalogue made by :func:`as_catalogue` is outside its
    orbit's trusted span at time ``t`` (JD)."""
    lo, hi = cat.trusted[row]
    return not (lo <= t <= hi)


def designation(sat):
    """A satellite's readable designation ('Jupiter 6', 'S/2021 J 7'), the form the MPC's
    observation records carry; its packed id when the converter does not know the form."""
    from pyroorb import packing
    return packing.unpack_any(sat["desig"]) or sat["desig"]


def as_catalogue(sats, t0, days):
    """The satellites as a :class:`catalogue.Catalogue` whose every row carries stored daily
    heliocentric states from ``t0``: a satellite's path about the Sun is no conic, so the sky
    check reads it from those states (interpolated for the quick pass, integrated from the
    nearest day for the precise one). The conic columns hold the heliocentric orbit osculating
    at the elements' epoch, the integration start for a time outside the stored days."""
    from pyroorb.skycheck import catalogue
    states = daily_states(sats, t0, days)
    good = np.flatnonzero(np.isfinite(states).all(axis=(1, 2)))
    rows = []
    for j in good:
        s = sats[j]
        hs = heliocentric_state(s)
        q, e, T, P, Q = conic.elliptic_elements(hs[:3], hs[3:], s["epoch"])
        incl, node, peri = (float(np.atleast_1d(x)[0]) for x in conic.angles(P, Q))
        cols = {"q": float(q[0]), "e": float(e[0]), "i": incl, "node": node, "peri": peri,
                "T": float(T[0]), "epoch": s["epoch"], "H": s["H"], "G": 0.15,
                "U": math.nan, "nopp": math.nan}
        rows.append((designation(s), s["name"], cols, catalogue.KIND_SATELLITE))
    if not rows:
        return None
    cat = catalogue.Catalogue.from_rows(rows)
    cat.near_index = np.arange(len(rows), dtype=np.int64)
    cat.near_states = states[good]
    cat.meta = {"near_t0": float(t0), "near_days": int(days), "rows": len(rows)}
    cat.trusted = np.array([trusted_span(sats[j]) for j in good], float)
    return cat


def load(times_utc, refresh=True):
    """The satellite catalogue for ``times_utc`` (kept in memory per element set and window),
    or None when no elements could be had. Its stored days are those around today, or around
    the times when they fall outside and span no more than MAX_WINDOW_DAYS; a time outside the
    stored days is integrated from the elements' epoch (as exact, slower)."""
    import time
    sats = elements(refresh=refresh)
    if not sats:
        return None
    today = math.floor(time.time() / 86400.0 + 2440587.5) + 0.5
    t0, t1 = today - WINDOW_BEFORE, today + WINDOW_AFTER
    lo, hi = min(times_utc), max(times_utc)
    if (lo < t0 + 1 or hi > t1 - 1) and hi - lo <= MAX_WINDOW_DAYS:
        t0, t1 = math.floor(lo) - 1.5, math.floor(hi) + 2.5
    key = (len(sats), sum(s["T"] for s in sats), t0, t1)
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = as_catalogue(sats, t0, int(t1 - t0) + 1)
    return _CACHE[key]
