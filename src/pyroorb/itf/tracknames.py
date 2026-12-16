"""The name a tracklet is submitted under: its ``obs_sbn`` ``trksub``, never a guess.

Columns 6-12 of an 80-column line RENDER the trkSub and can differ from it: the tracklet
``MB31384`` prints as ``M31384``, and ``H495938`` has printed as ``H495527``, which is another
tracklet's name.  The MPC identifies a tracklet by the submitted trkSub, so a document built from
lines needs the database names beside them.

:func:`name_tracklets` is the one place they are found: the names the caller already has, then the
ADES trkSub an observation of the fit carries, then the database, by station, time and position.
A tracklet none of them names keeps its printed name, and its link says so (:class:`Link`,
``linkage.build_linkage``); ``linkage.submit_linkage`` refuses such a link, so no automatic
sender can transmit one.  Only a person who has read the caution accepts the printed name
(:func:`accept_printed_names`).

The names are an attribute of the link in memory, never a key of it: the identification JSON, as
printed, saved or sent, holds the MPC's own fields only.  Whoever saves a document to send it
later saves :func:`unnamed` beside it and puts it back with :func:`restore`.
"""
import copy
import threading
import time
from datetime import datetime, timedelta

from .obs80_fields import is_companion, obs_unique_id


class Link(dict):
    """One link body of an identification document.  ``unnamed``: the tracklets it names by
    their printed name, which no JSON of it shows.  ``copy`` and ``pickle`` keep it."""
    unnamed = ()


def as_link(link, names=None):
    """A copy of ``link`` as a :class:`Link` resting on the printed ``names`` (default: those
    ``link`` already carries)."""
    out = Link(link)
    out.unnamed = tuple(getattr(link, "unnamed", ()) if names is None else names)
    return out


def restore(doc, names):
    """``doc``, read back from JSON, with the printed ``names`` saved beside it put back on the
    links that use them.  Returns ``doc``."""
    for key, link in ((doc or {}).get("links") or {}).items():
        used = {t[0] for t in link.get("trksubs") or ()}
        doc["links"][key] = as_link(link, [n for n in names or () if n in used])
    return doc


#: how far a database row may sit from the line it printed: OBS80 times round to 1e-5 d (0.9 s)
#: and positions to 0.1 s of RA (1.5")
MATCH_SEC = 1.5
MATCH_ARCSEC = 2.0

#: a lookup runs inside a page's payload, so it fails fast; a failure is not asked again for
#: RETRY_SEC, and a tracklet not found (it may reach the replica in minutes) for MISS_SEC
CONNECT_TIMEOUT_SEC = 5
QUERY_TIMEOUT_SEC = 10
RETRY_SEC = 60.0
MISS_SEC = 300.0
CACHE_MAX = 20000
QUERY_LINES = 100                  # lines asked about in one query

_LOCK = threading.Lock()
_CACHE = {}                        # obs_unique_id -> (trksub or None, expiry)
_DOWN_UNTIL = 0.0


def caution(names):
    """The sentence shown for tracklets named from their lines."""
    return ("the database name of " + ", ".join(names) + " could not be found, so the name "
            "printed on the 80-column line is used: it can be wrong, or another tracklet's")


def is_neocp_line(line):
    """A NEOCP object's line.  It is submitted under its NEOCP id; the trkSub its observations
    carry is each submitter's own."""
    return line[72:77] == "NEOCP"


def _instant(line):
    return (datetime.strptime(line[15:25], "%Y %m %d")
            + timedelta(days=float(line[25:32])))


def _position(line):
    """``(ra, dec)`` in degrees of columns 33-56."""
    ra, dec = line[32:44].split(), line[44:56].split()
    r = sum(float(v) / 60 ** i for i, v in enumerate(ra)) * 15.0
    d = sum(abs(float(v)) / 60 ** i for i, v in enumerate(dec))
    return r, -d if dec[0].startswith("-") else d


def _query(lines):
    """``{obs_unique_id: trksub}`` of ``lines`` from ``obs_sbn``.  A line is named only when
    every row at its station, time and position agrees on one trkSub.  Raises when the
    database cannot answer."""
    from dataclasses import replace

    from .config import ItfConfig
    from .dbio import connect_pub
    asked = []
    for line in lines:
        try:
            asked.append((obs_unique_id(line), line[77:80], _instant(line), _position(line)))
        except (ValueError, IndexError):
            continue
    if not asked:
        return {}
    cfg = replace(ItfConfig(), db_connect_timeout=CONNECT_TIMEOUT_SEC,
                  sweep_statement_timeout_sec=QUERY_TIMEOUT_SEC)
    out = {}
    conn = connect_pub(cfg)
    try:
        with conn.cursor() as cur:
            slack = timedelta(seconds=MATCH_SEC)
            for i in range(0, len(asked), QUERY_LINES):
                part = asked[i:i + QUERY_LINES]
                cur.execute("SELECT stn, obstime, trksub, obs80 FROM public.obs_sbn WHERE "
                            + " OR ".join(["(obstime >= %s AND obstime <= %s AND stn = %s)"]
                                          * len(part)),
                            [v for _oid, stn, t, _p in part for v in (t - slack, t + slack, stn)])
                rows = cur.fetchall()
                for oid, stn, t, (ra, dec) in part:
                    names = {str(trk or "").strip() for rstn, rt, trk, text in rows
                             if rstn == stn and abs(rt - t) <= slack
                             and _same_place(text, ra, dec)}
                    if len(names) == 1 and "" not in names:
                        out[oid] = names.pop()
    finally:
        conn.close()
    return out


def _same_place(text, ra, dec):
    import math
    try:
        r, d = _position((text or "")[:80])
    except (ValueError, IndexError):
        return False
    dra = (r - ra + 180.0) % 360.0 - 180.0
    return math.hypot(dra * math.cos(math.radians(dec)), d - dec) * 3600.0 <= MATCH_ARCSEC


def lookup_trksubs(lines, query=None):
    """``{obs_unique_id: trksub}`` for those of ``lines`` the database can name, remembered
    between calls.  An unreachable database names nothing; it never raises."""
    global _DOWN_UNTIL
    now = time.time()
    out, ask = {}, []
    with _LOCK:
        down = now < _DOWN_UNTIL
        for line in lines:
            trk, expiry = _CACHE.get(obs_unique_id(line), (None, 0.0))
            if trk:
                out[obs_unique_id(line)] = trk
            elif now >= expiry:
                ask.append(line)
    if not ask or down:
        return out
    try:
        found = (query or _query)(ask)
    except Exception:                                        # noqa: BLE001 -- no answer
        with _LOCK:
            _DOWN_UNTIL = now + RETRY_SEC
        return out
    with _LOCK:
        if len(_CACHE) > CACHE_MAX:
            _CACHE.clear()
        for line in ask:
            oid = obs_unique_id(line)
            _CACHE[oid] = (found.get(oid), now + MISS_SEC)
    return {**out, **found}


def fit_trksubs(fit):
    """``{obs_unique_id: trksub}`` of a fit's observations that carry an ADES trkSub (an ADES
    table, or the search's registry).  NEOCP observations are left out: theirs is the
    submitter's own label."""
    out = {}
    for o in getattr(fit, "_obs", None) or ():
        trk, line = str(o.get("trksub") or "").strip(), o.get("obs80_line")
        if trk and line and not o.get("neocp"):
            out[obs_unique_id(line)] = trk
    return out


def name_tracklets(astrometry, trksubs=None, known=(), fit=None, lookup=None):
    """``(trksubs, unnamed)`` for an OBS80 blob: every name found, and the printed names of the
    tracklets nothing could name.

    ``known``: ids the caller names itself (the requested designations, a NEOCP id); their
    lines need no database name, nor does a designated or a NEOCP line."""
    from .linkage import line_designation, line_identifier
    names = {**fit_trksubs(fit), **(trksubs or {})}
    known = {str(k).strip() for k in known or ()}
    missing = [ln for ln in (astrometry or "").splitlines()
               if ln.strip() and not is_companion(obs_unique_id(ln))
               and not is_neocp_line(ln) and line_designation(ln) is None
               and line_identifier(ln) and line_identifier(ln) not in known
               and obs_unique_id(ln) not in names]
    if missing:
        names.update((lookup or lookup_trksubs)(missing))
    return names, sorted({line_identifier(ln) for ln in missing
                          if obs_unique_id(ln) not in names})


def unnamed(doc):
    """The printed names a document's links rest on, [] when every name is known."""
    return sorted({n for link in (doc or {}).get("links", {}).values()
                   for n in getattr(link, "unnamed", ())})


def accept_printed_names(doc):
    """A copy of ``doc`` that may be sent with the printed names: a person has read
    :func:`caution`."""
    out = copy.deepcopy(doc)
    for link in (out or {}).get("links", {}).values():
        if getattr(link, "unnamed", ()):
            link.unnamed = ()
    return out
