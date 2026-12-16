"""The property offline queue tests cannot check: a session restored from a
coalesced fit is a genuinely PRIVATE copy that reproduces the original orbit.

Marked slow -- it runs one real fit (offline, from the frozen fixture).  The
invariant is the reason single-flight is safe: one fit may serve a hundred
viewers only if none of them can reach another's evaluator, mask or state.
"""
import os
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.slow


DESIG = "2023 QJ3"
# Relaxed station sigmas under a non-gravitational orbit: the state a restore loses first. Fitted through the same web route, from its own frozen fixture.
RICH = "2016 GW221"
FROZEN = {DESIG: "2023_QJ3", RICH: "2016_GW221"}


@pytest.fixture(scope="module", autouse=True)
def _frozen_astrometry():
    """Serve this module's designations from their frozen fixtures, never the MPC.

    The fit here goes through the whole web route (`run_fit_queued`), so the
    fetch is several layers down in `fitcache` / `engine_api` -- both of which
    reach it as an `obs_sources` attribute, so pinning it there covers both.
    Without this the module is network-dependent despite calling itself offline:
    the fetch is TTL-gated, and an unreachable MPC returns no rows, so all four
    restore tests error out in `job` with a fit that never had any astrometry.
    See _fixtures.fixture_obs.
    """
    from pyroorb import obs_sources
    from _fixtures import fixture_obs
    real = obs_sources.fetch_observations

    def _fetch(desigs, obscodes, *a, **kw):
        want = [desigs] if isinstance(desigs, str) else list(desigs)
        if len(want) == 1 and want[0] in FROZEN:
            obs, meta = fixture_obs(FROZEN[want[0]])
            return [dict(o) for o in obs], dict(meta)
        return real(desigs, obscodes, *a, **kw)

    obs_sources.fetch_observations = _fetch
    yield
    obs_sources.fetch_observations = real


@pytest.fixture(scope="module", autouse=True)
def _isolated_disk_cache(tmp_path_factory):
    """Point the disk tier at a directory of this module's own.

    Every test here needs a LIVE job with a template session behind it, and a
    disk hit deliberately produces neither -- it answers with a payload and a
    `refit`, no job id.  Sharing $TMPDIR with the real cache therefore turns the
    whole module into `wait(None)` the moment any earlier run has fitted this
    designation, which is exactly how it failed: four errors, all
    "fit never finished", all because the fit never STARTED.
    """
    from pyroorb.web import fitdisk
    prev_env = os.environ.get("PYROORB_FIT_CACHE_DIR")
    os.environ["PYROORB_FIT_CACHE_DIR"] = str(
        tmp_path_factory.mktemp("restore-fitcache"))
    fitdisk._DIR = None
    fitdisk._DISABLED_REASON = None
    yield
    if prev_env is None:
        os.environ.pop("PYROORB_FIT_CACHE_DIR", None)
    else:
        os.environ["PYROORB_FIT_CACHE_DIR"] = prev_env
    fitdisk._DIR = None
    fitdisk._DISABLED_REASON = None


def _fitted(desig):
    import pyroorb.web.engine_api as E
    import pyroorb.web.fitqueue as fq
    started = E.run_fit_queued(desig)
    assert started.get("job"), (
        "no job id -- the fit was answered from cache, so there is no template "
        f"to restore from: {started}")
    assert started.get("ok"), started
    assert fq.wait(started["job"], 900), "fit never finished"
    out = E.fit_job_status(started["job"])
    assert out["result"].get("ok"), out["result"].get("error")
    return started["job"], out["result"]


@pytest.fixture(scope="module")
def job():
    return _fitted(DESIG)


@pytest.fixture(scope="module")
def rich_job():
    return _fitted(RICH)


@pytest.fixture(params=["job", "rich_job"])
def any_job(request):
    return request.getfixturevalue(request.param)


def test_payload_carries_a_restore_token_and_no_session(job):
    _jid, payload = job
    assert "session" not in payload, "the shared session leaked to a client"
    assert payload.get("restore"), "no restore token -- interaction impossible"


def test_concurrent_requests_coalesce_to_one_job():
    import pyroorb.web.engine_api as E
    jobs = {E.run_fit_queued(DESIG)["job"] for _ in range(5)}
    assert len(jobs) == 1, f"single-flight failed: {len(jobs)} jobs"


def test_each_claim_is_a_distinct_private_session(job):
    import pyroorb.web.engine_api as E
    import pyroorb.web.fitqueue as fq
    jid, _ = job
    sids = []
    for _ in range(3):
        out = E.session_from_job(jid)
        assert out.get("ok"), out
        sids.append(out["session"])
    assert len(set(sids)) == 3
    tmpl = fq.retained(jid)
    for sid in sids:
        s = E._SESSIONS[sid]
        assert s["grav_fit"] is not tmpl["grav_fit"]
        assert s["grav_fit"]._ctx is not tmpl["grav_fit"]._ctx
        assert s["grav_fit"]._ctx["ev"] is not tmpl["grav_fit"]._ctx["ev"]
        assert s["history"] is not tmpl["history"]


def test_restored_session_reproduces_the_template_orbit(job):
    """A rebuilt evaluator is only safe if it is the SAME evaluator numerically
    -- otherwise a restored session would quietly show a different fit."""
    import pyroorb.web.engine_api as E
    import pyroorb.web.fitqueue as fq
    jid, _ = job
    tmpl = fq.retained(jid)
    s = E._SESSIONS[E.session_from_job(jid)["session"]]
    ra_t, dec_t = tmpl["grav_fit"]._ctx["ev"].resid_arcsec(tmpl["state"])
    ra_p, dec_p = s["grav_fit"]._ctx["ev"].resid_arcsec(s["state"])
    assert np.allclose(ra_t, ra_p, atol=1e-9) and np.allclose(dec_t, dec_p, atol=1e-9)


def test_a_step_in_one_session_does_not_touch_another_or_the_template(job):
    import pyroorb.web.engine_api as E
    import pyroorb.web.fitqueue as fq
    jid, _ = job
    tmpl = fq.retained(jid)
    before = np.asarray(tmpl["state"], dtype=float).copy()
    a = E.session_from_job(jid)["session"]
    b = E.session_from_job(jid)["session"]
    mask = [bool(m) for m in E._SESSIONS[a]["grav_fit"]._mask]
    mask[0] = False                                  # exclude an observation and re-solve
    out = E.full_step(a, mask, single=True)
    assert out.get("ok") is not False, out
    assert np.allclose(np.asarray(tmpl["state"], dtype=float), before), \
        "the template was mutated by a client's step"
    assert np.allclose(E._SESSIONS[b]["state"], before), \
        "one client's step changed another client's session"


def test_restored_session_keeps_the_screened_perturber_field(job, monkeypatch):
    """A fit whose screen added an extra body (352870: (471) Papagena) must keep it in a
    restored session -- both in the restored +16ast baseline and when the toggle goes to
    gravity and back. session_from_job rebuilt the baseline with the bare 16 and did not
    carry auto_field/auto_detail, so 'on' came back as the 16 alone."""
    import copy
    import pyroorb.web.engine_api as E
    import pyroorb.web.fitqueue as fq
    from pyroorb import fit_object as fo
    from pyroorb import perturbers as pt
    if pt.kernel_path() is None:
        pytest.skip("extra-perturber kernel not installed")
    jid, _ = job
    real = fq.retained(jid)
    field = pt.Field({471})
    detail = [{"number": 471, "name": "Papagena", "dchi2": 346.6}]
    pure = real["grav_pure"]
    _ev, ctx_f = fo.with_force_model(pure._ctx, field, pure)
    gfit = copy.copy(pure)
    gfit._ctx = ctx_f
    gfit.asteroids = field
    tmpl = dict(real, grav_fit=gfit, asteroids=True, auto_field=field,
                auto_detail=detail, ast_state=np.asarray(pure._state, float).copy())
    monkeypatch.setattr(fq, "retained", lambda j: tmpl if j == jid else None)
    sid = E.session_from_job(jid)["session"]
    s = E._SESSIONS[sid]
    # what INTEGRATES, not the label (the attribute was copied even when the ctx was the bare 16)
    assert s["grav_fit"]._ctx["asteroids"] == field
    assert s["auto_field"] == field and s["auto_detail"] == detail
    assert not E.set_asteroids(sid, False).get("error")
    assert not E._SESSIONS[sid]["grav_fit"].asteroids
    assert not E.set_asteroids(sid, True).get("error")
    back = E._SESSIONS[sid]["grav_fit"]
    assert back.asteroids == field and back._ctx["asteroids"] == field
    assert [e["number"] for e in back.extra_perturbers] == [471]


def test_restored_session_normalises_by_the_relaxed_sigmas(job):
    """A station relaxation lives only on the evaluator's sigma arrays; a restored
    session must carry them, or every re-solve's rms_normalized divides by the raw
    (tighter) sigmas and reads too high."""
    import pyroorb.web.engine_api as E
    import pyroorb.web.fitqueue as fq
    jid, _ = job
    tev = fq.retained(jid)["grav_fit"]._ctx["ev"]
    saved = (tev.sig_ra.copy(), tev.sig_dec.copy())
    try:
        tev.sig_ra[:5] = 3.0                          # plant a relaxation, in place
        tev.sig_dec[:5] = 3.0
        sid = E.session_from_job(jid)["session"]
        s = E._SESSIONS[sid]
        ev = s["grav_fit"]._ctx["ev"]
        assert np.allclose(ev.sig_ra, tev.sig_ra) and ev.sig_ra is not tev.sig_ra
        mask = [bool(m) for m in s["grav_fit"]._mask]
        out = E.full_step(sid, mask)
        assert out.get("ok") is not False, out
        assert np.allclose(s["fit"]._sig_ra, tev.sig_ra), \
            "a re-solve in the restored session normalised by the raw sigmas"
    finally:
        tev.sig_ra[:], tev.sig_dec[:] = saved


# ---------------------------------------------------------------------------------------
# The restore contract, for state nobody has thought of yet.
#
# A session restored from a finished fit holds, for every orbit of the template, a ctx and
# an evaluator EQUAL to the template's and SHARED with nobody. The lists below are the only
# exceptions, each with its reason; anything else -- a ctx key or an evaluator attribute
# added next year -- must pass both checks or be named here. Restores that copied state one
# named piece at a time lost, in turn, a station's widened sigmas, the screened perturber
# field, the sigmas a re-solve is normalised by, and the radar rows.
# ---------------------------------------------------------------------------------------
NOT_CARRIED = {
    "fit_base": "the session integrates on a base sim of its own",
    "base_sim": "the session integrates on a base sim of its own",
    "_resid_key": "memo of the evaluator's last sweep", "_resid_val": "same",
    "_sub_key": "memo of the evaluator's last sweep", "_sub_val": "same",
}
SHARED_ON_PURPOSE = {
    "backend": "the force model: pinned at fit time, never written to afterwards",
    "obs records": "each observation record is read-only once fetched",
}


def _cache_key(k):
    return isinstance(k, str) and k.startswith("_") and k.endswith("_cache")


def _differences(a, b, where, out):
    """Every place two values differ, numpy- and object-aware."""
    import functools
    if a is b:
        return
    if type(a) is not type(b):
        out.append(f"{where}: {type(a).__name__} became {type(b).__name__}")
    elif isinstance(a, np.ndarray):
        if a.shape != b.shape or not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
            out.append(f"{where}: array differs")
    elif isinstance(a, dict):
        for k in a.keys() | b.keys():
            if k in NOT_CARRIED or _cache_key(k):
                continue
            if k not in a or k not in b:
                out.append(f"{where}[{k!r}]: {'lost' if k in a else 'appeared'}")
            else:
                _differences(a[k], b[k], f"{where}[{k!r}]", out)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{where}: length {len(a)} became {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            _differences(x, y, f"{where}[{i}]", out)
    elif isinstance(a, functools.partial):
        _differences((a.func, a.args, a.keywords), (b.func, b.args, b.keywords),
                     where + "<partial>", out)
    elif hasattr(a, "__self__") and hasattr(a, "__func__"):           # a bound method
        if a.__func__ is not b.__func__:
            out.append(f"{where}: bound to another function")
        _differences(a.__self__, b.__self__, where + ".__self__", out)
    elif hasattr(a, "__dict__") and not callable(a):
        _differences(vars(a), vars(b), where, out)
    else:
        try:
            same = bool(a == b)
        except Exception:
            same = False
        if not same:
            out.append(f"{where}: {a!r} became {b!r}")


def _mutables(x, where, stop, found):
    """id -> path of every mutable object reachable from ``x``, not descending into ``stop``."""
    import functools
    if id(x) in stop or id(x) in found:
        return
    if isinstance(x, np.ndarray):
        found[id(x)] = where
    elif isinstance(x, dict):
        found[id(x)] = where
        for k, v in x.items():
            if k not in NOT_CARRIED:
                _mutables(v, f"{where}[{k!r}]", stop, found)
    elif isinstance(x, (list, set)):
        found[id(x)] = where
        for i, v in enumerate(x):
            _mutables(v, f"{where}[{i}]", stop, found)
    elif isinstance(x, tuple):
        for i, v in enumerate(x):
            _mutables(v, f"{where}[{i}]", stop, found)
    elif isinstance(x, functools.partial):
        _mutables((x.args, x.keywords), where + "<partial>", stop, found)
    elif hasattr(x, "__dict__") and not callable(x) and not isinstance(x, type):
        found[id(x)] = where
        _mutables(vars(x), where, stop, found)


def _contract_violations(old_fit, new_fit, name):
    out = []
    old, new = old_fit._ctx, new_fit._ctx
    if new_fit is old_fit:
        return [f"{name}: the session holds the template's own orbit"]
    _differences(old, new, f"{name}._ctx", out)
    stop = {id(old["backend"]), id(new["backend"])} | {id(o) for o in old["obs"]}
    mine, theirs = {}, {}
    _mutables(old, f"{name}._ctx", stop, theirs)
    _mutables(new, f"{name}._ctx", stop, mine)
    out += [f"{where}: shared with the template" for i, where in mine.items() if i in theirs]
    return out


def _session_fits(tmpl, s):
    """(name, template orbit, session orbit) for every orbit a session holds."""
    pairs = [(k, tmpl[k], s[k]) for k in ("grav_pure", "grav_fit", "fit")]
    pairs += [(f"ng_cache[{m}]", f, s["ng_cache"][m]) for m, f in (tmpl.get("ng_cache") or {}).items()]
    return [(n, a, b) for n, a, b in pairs if a is not None and getattr(a, "_ctx", None)]


def test_restored_session_carries_everything_and_shares_nothing(any_job):
    """The contract above, on the real template plus state planted under names no code
    knows: a ctx entry, an evaluator attribute, and the radar rows a re-solve re-applies."""
    import pyroorb.web.engine_api as E
    import pyroorb.web.fitqueue as fq
    jid, _ = any_job
    tmpl = fq.retained(jid)
    planted = []
    for _name, tfit, _ in _session_fits(tmpl, tmpl):
        ctx, ev = tfit._ctx, tfit._ctx["ev"]
        if "state_added_later" in ctx:
            continue                                   # one ctx behind two orbits
        ctx["state_added_later"] = {"rows": [np.arange(3.0)], "note": "x"}
        ctx.setdefault("radar_input", ([{"delay": 1.0}], {"253": (0.0, 0.0, 0.0)}))
        if not hasattr(ev, "state_added_later"):
            ev.state_added_later = np.arange(4.0)
        planted.append((ctx, ev))
    try:
        s = E._SESSIONS[E.session_from_job(jid)["session"]]
        problems = []
        for name, tfit, sfit in _session_fits(tmpl, s):
            problems += _contract_violations(tfit, sfit, name)
        # orbits that are one object in the template are one object in the session
        for a in ("grav_pure", "grav_fit", "fit"):
            for b in ("grav_pure", "grav_fit", "fit"):
                if (tmpl[a] is tmpl[b]) != (s[a] is s[b]):
                    problems.append(f"{a} / {b}: identity not kept")
        assert not problems, "\n".join(sorted(set(problems))[:40])
    finally:
        for ctx, ev in planted:
            ctx.pop("state_added_later", None)
            if ctx.get("radar_input", (None,))[0] == [{"delay": 1.0}]:
                ctx.pop("radar_input")
            if hasattr(ev, "state_added_later"):
                del ev.state_added_later


def test_reselecting_the_delivered_model_reproduces_its_rms(rich_job):
    """The sequence a visitor runs: the automatic fit's model, another model, the first one
    again. Each re-solve is normalised by the sigmas the fit ended with, so the first
    model reads as the automatic fit showed it (2016 GW221: 0.64, comet3 0.71, then 0.80
    for the same Yarkovsky orbit when the session normalised by the unwidened sigmas)."""
    import pyroorb.fit_object as fo
    import pyroorb.web.engine_api as E
    import pyroorb.web.fitqueue as fq
    from pyroorb import obs_sources
    jid, _ = rich_job
    tmpl = fq.retained(jid)
    shown, model = tmpl["fit"], tmpl.get("model")
    assert model and model != "none", "the fixture no longer delivers a non-gravitational orbit"
    tev = tmpl["grav_pure"]._ctx["ev"]
    raw, _ = fo._build_evaluator(list(shown._obs), obs_sources.load_obscodes(),
                                 float(tmpl["grav_pure"]._ctx["epoch_tdb"]))
    assert (~np.isclose(raw.sig_ra, tev.sig_ra)).sum() >= 10, \
        "the fixture no longer has widened station sigmas: this test checks nothing"
    want = shown.rms_normalized()
    sid = E.session_from_job(jid)["session"]
    s = E._SESSIONS[sid]
    mask = [bool(m) for m in shown._mask]
    other = "comet3" if model != "comet3" else "yarkovsky"
    for step in (other, model):
        out = E.run_nongrav(sid, step, mask)
        assert out.get("ok") is not False, out
        ev = s["fit"]._ctx["ev"]
        assert np.array_equal(ev.sig_ra, tev.sig_ra) and np.array_equal(ev.sig_dec, tev.sig_dec)
        assert np.array_equal(s["fit"]._sig_ra, tev.sig_ra), \
            f"the {step} re-solve is normalised by other sigmas than it was solved under"
    # the automatic fit also holds the radar delay, which a re-solve on the page does not: 0.007
    assert s["fit"].rms_normalized() == pytest.approx(want, abs=0.015)
