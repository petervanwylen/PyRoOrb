"""Browser-held observations: re-fit an expired fit from the astrometry the page kept.

A fit whose observations did not all come from the designation in the search box -- a
pasted blob, observations added to an open fit, tracklets an ITF search linked in -- lives
only in the server's session table and paste cache. Both forget (eviction, a restart), and
the only thing the page could then do was re-fit the DESIGNATION, which fetches the
published astrometry again and silently drops everything that had been added.

So the page keeps the observation set itself. While such a fit is still live it asks for a
snapshot (:func:`snapshot`, ``GET /api/obs_snapshot``) and holds the text; when the fit has
expired and the user re-fits, it posts that text back (:func:`fit_held`,
``POST /api/fit_held``) and the server fits exactly those observations -- no MPC or SBN
query, as if the whole set had been pasted.

The snapshot is the engine's own parsed-observation records (``fit._obs``, rejected ones
included), not a rendering of them: 80-column text cannot carry ADES sigmas, and one text
format cannot carry a set that mixes both sources, so any re-rendering would change the
weights and with them the orbit. The records are plain scalars and short numeric lists,
so they round-trip through JSON unchanged. Layout (version 1)::

    {"ok": true, "v": 1, "format": "ADES" | "OBS80", "n": <count>,
     "center": "auto" | "sun" | <planet>,     # what the user set the orbit to be about
     "layouts": [[key, ...], ...],            # each distinct set of keys, once
     "rows": [[layout_index, value, ...], ...]}

A row names its layout rather than padding absent keys with null, because for an
observation record "absent" and "None" are different facts (``"debiased" in o`` is what
makes debiasing idempotent).

What comes back is CLIENT input and is treated like a paste: every key and value is
type-checked, and each observation must have a time, a position and a place it was
observed from (and usable sigmas, where it carries any) before anything is fitted. A user can already paste any astrometry
with any sigmas, so the snapshot grants nothing a paste does not.

Not carried: radar delay/Doppler rows (a fit keeps only its report of them -- the same gap
"Add to current fit" has) and the interactive state (model choice, epoch, constraints);
the page re-applies the user's on/off toggles itself after the re-fit.
"""
import json
import math
import os
import re

from pyroorb import obs_sources
from pyroorb.web import engine_api
from pyroorb.web import fitcache
from pyroorb.web import loader

VERSION = 1
# Bounds on what a posted snapshot may be. Generous next to anything real (the largest
# arcs are a few tens of thousands of observations; a record has ~40 keys), tight enough
# that a hostile body cannot make the validator itself the expensive part.
MAX_OBS = int(os.environ.get("PYROORB_HELD_MAX_OBS") or 100000)
_MAX_LAYOUTS = 256
_MAX_KEYS = 96
_MAX_STR = 400
_MAX_LIST = 16
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,47}$")
_JD_RANGE = (1.5e6, 3.5e6)          # ~ -600 to +4870: anything outside is not a date


class HeldObsError(ValueError):
    """A posted snapshot that is not one of ours; the message is safe to show."""


def _encode(v):
    """``v`` as a JSON value, or raise TypeError when it has no faithful JSON form."""
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if hasattr(v, "tolist"):                       # numpy scalar or array
        return _encode(v.tolist())
    if isinstance(v, (list, tuple)):
        return [_encode(x) for x in v]
    raise TypeError(type(v).__name__)


def _format_of(obs):
    """The label for where the DATA came from: ADES once any record carries ADES
    provenance (an observation id or a reported uncertainty), else 80-column."""
    for o in obs:
        if o.get("obs_id") or o.get("uncert_src") == "ADES":
            return "ADES"
    return "OBS80"


def snapshot(session=None, fit_key=None, max_bytes=None):
    """Every observation of the open fit (rejected ones too) in the form
    :func:`fit_held` takes back, or ``{ok: False}`` when the fit is gone, holds a value
    JSON cannot carry, or would not fit in a request body (``max_bytes``) -- in which
    case the page holds nothing and re-fits by designation as before."""
    obs, err = engine_api.base_obs_for(session=session, fit_key=fit_key)
    if err:
        return {"ok": False, "expired": True,
                "error": "the fit had already expired on the server"}
    layouts, index, rows = [], {}, []
    try:
        for o in obs:
            keys = tuple(o)
            li = index.get(keys)
            if li is None:
                li = index[keys] = len(layouts)
                layouts.append(list(keys))
            rows.append([li] + [_encode(o[k]) for k in keys])
    except TypeError as ex:
        return {"ok": False, "error": f"these observations cannot be held ({ex})"}
    if (len(layouts) > _MAX_LAYOUTS or len(rows) > MAX_OBS
            or any(len(k) > _MAX_KEYS or not all(isinstance(x, str) and _KEY_RE.match(x)
                                                 for x in k) for k in layouts)):
        return {"ok": False, "error": "too many observations to hold in the browser"}
    out = {"ok": True, "v": VERSION, "format": _format_of(obs), "n": len(rows),
           "center": engine_api.center_request_of(session=session, fit_key=fit_key),
           "layouts": layouts, "rows": rows}
    if max_bytes is not None:
        size = len(json.dumps(out, allow_nan=False).encode("utf-8"))
        if size > max_bytes:
            return {"ok": False, "error": "too many observations to hold in the browser"}
    return out


def _value(v, key):
    """A posted value, checked: None, a bool, a finite number, a short string, or a
    short flat list of those."""
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        if not math.isfinite(v):
            raise HeldObsError(f"non-finite number in '{key}'")
        return v
    if isinstance(v, str):
        if len(v) > _MAX_STR:
            raise HeldObsError(f"over-long text in '{key}'")
        return v
    if isinstance(v, list):
        if len(v) > _MAX_LIST or any(isinstance(x, (list, dict)) for x in v):
            raise HeldObsError(f"unexpected list in '{key}'")
        return [_value(x, key) for x in v]
    raise HeldObsError(f"unexpected value in '{key}'")


def _number(o, key, lo=None, hi=None, positive=False):
    v = o.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise HeldObsError(f"an observation has no usable '{key}'")
    if (lo is not None and v < lo) or (hi is not None and v > hi) or (positive and v <= 0):
        raise HeldObsError(f"an observation's '{key}' is out of range")
    return float(v)


def _vector3(v):
    return (isinstance(v, list) and len(v) == 3
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v))


def decode(snap, obscodes):
    """The observation records of a posted snapshot, time-ordered. Raises
    :class:`HeldObsError` (a message for the user) on anything that is not a snapshot
    this module wrote."""
    if not isinstance(snap, dict) or snap.get("v") != VERSION:
        raise HeldObsError("not a held-observation snapshot this server understands")
    layouts, rows = snap.get("layouts"), snap.get("rows")
    if not isinstance(layouts, list) or not isinstance(rows, list) or not rows:
        raise HeldObsError("the snapshot holds no observations")
    if len(layouts) > _MAX_LAYOUTS or len(rows) > MAX_OBS:
        raise HeldObsError("the snapshot holds too many observations")
    for keys in layouts:
        if (not isinstance(keys, list) or len(keys) > _MAX_KEYS
                or len(set(map(str, keys))) != len(keys)
                or not all(isinstance(k, str) and _KEY_RE.match(k) for k in keys)):
            raise HeldObsError("the snapshot's field names are not valid")
    obs = []
    for row in rows:
        if (not isinstance(row, list) or not row or isinstance(row[0], bool)
                or not isinstance(row[0], int) or not 0 <= row[0] < len(layouts)):
            raise HeldObsError("the snapshot has a malformed row")
        keys = layouts[row[0]]
        if len(row) != len(keys) + 1:
            raise HeldObsError("the snapshot has a malformed row")
        o = {k: _value(v, k) for k, v in zip(keys, row[1:])}
        o["jd_utc"] = _number(o, "jd_utc", *_JD_RANGE)
        o["ra_deg"] = _number(o, "ra_deg", 0.0, 360.0)
        o["dec_deg"] = _number(o, "dec_deg", -90.0, 90.0)
        for k in ("sigma_ra", "sigma_dec"):      # ADES records carry their weights;
            if o.get(k) is not None:             # 80-column ones get theirs in the fit
                o[k] = _number(o, k, positive=True)
        stn = o.get("obscode")
        if not isinstance(stn, str) or not stn.strip():
            raise HeldObsError("an observation has no observatory code")
        # a place it was observed from: a known station, or the position a space-based
        # or roving record carries with it
        if (stn not in obscodes and not _vector3(o.get("sat_pos_au"))
                and not _vector3(o.get("site_itrs_au"))):
            raise HeldObsError(f"unrecognized observatory code '{stn[:8]}'")
        obs.append(o)
    obs.sort(key=lambda o: o["jd_utc"])          # the order every entry path guarantees
    return obs


def fit_held(snap, obscodes, force=False):
    """Fit the observations of a posted snapshot -- the full automatic pipeline, on
    exactly that set, with no fetch. Returns the ``run_fit`` payload shape (with a
    ``fit_key``, like every fit whose observations a designation cannot reproduce), or
    an ``{ok: False, error}`` dict the front end shows."""
    obs_sources.pop_unknown_obscodes()       # so the payload surfaces nothing stale
    try:
        obs = decode(snap, obscodes)
    except HeldObsError as ex:
        return {"ok": False, "error": f"could not re-fit the held observations: {ex}"}
    fmt = snap.get("format") if snap.get("format") in ("ADES", "OBS80") else _format_of(obs)
    meta, present = loader.paste_meta(obs, fmt)
    if snap.get("center") in engine_api.CENTERS:
        meta["center_request"] = snap["center"]
    payload = engine_api.fit_obs_list(
        obs, meta, obscodes, force=force,
        meta_extra={"format": fmt, "n_input_designations": len(present),
                    "source": "held"})
    if payload.get("ok", True):
        sid = payload.get("session")
        s = engine_api._SESSIONS.get(sid) if sid else None
        if s is not None and s.get("fit") is not None:
            payload["fit_key"] = fitcache.put(s["fit"])
    return payload
