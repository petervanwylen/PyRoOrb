"""Which body an orbit is ABOUT: a natural satellite's planet, named or detected, and the fit that
follows. The search itself is satfit.py, the elements planetocentric.py; the heliocentric n-body
model is the same whatever the center."""
import os
import time

from pyroorb.arc_extend import _stadd

# Auto-detect-center thresholds. The TRIGGER is find_orb's domain test
# (find_best_fit_planet): is the object inside a giant planet's Hill sphere / sphere of influence?
# -- run on the converged position, so a satellite is caught even when its heliocentric fit is
# perfectly good (a short satellite arc fits heliocentrically). A poor heliocentric rms is a
# SECONDARY trigger (there the converged position is unreliable, so we lean on the obs-based Hill
# cone). Acceptance: the planetocentric orbit must be BOUND (find_orb's ecc<1.01 fly-by reset);
# one searched for anew must also be determined by the observations and pass the two bars below.
AUTO_CENTER_HILL_FACTOR = 1.2    # trigger if within this * Hill radius of a giant planet
AUTO_CENTER_TRIGGER_RMS = 30.0   # arcsec -- above this the heliocentric state is garbage: re-fit, don't reframe
SAT_KEEP_FRAC = 0.9              # a planet search keeping fewer is checked against the ordinary fit
AUTO_CENTER_MIN_FRAC = 0.7       # the planet re-fit must keep this share of the observations
AUTO_CENTER_MAX_SAT_RMS = 5.0    # arcsec -- absolute quality bar for the garbage-case planet re-fit


def auto_on(auto_center):
    """Whether the center is found without being asked for: the caller's choice, else on unless
    PYROORB_AUTO_CENTER=0."""
    return auto_center if auto_center is not None \
        else os.environ.get("PYROORB_AUTO_CENTER", "1") != "0"


def named_planet(obs):
    """The planet the observations' own satellite designation names, or None."""
    from pyroorb.packing import satellite_planet
    named = {satellite_planet(d) for d in {o.get("designation") for o in obs}}
    return named.pop() if len(named) == 1 else None


def set_center(fit, planet):
    """Mark ``fit`` as an orbit about ``planet``. The mark lives in the ctx, so every orbit later
    built from it -- a web step, a force-model swap, a new epoch -- is about the same planet."""
    fit.center = planet
    fit._ctx["center"] = planet
    return fit


def fit_from_planet_seed(obs, obscodes, desig, meta, verbose, center):
    """The 'told-the-center' fit: search for the orbit about the planet (satfit.search), then the
    same drop/reclaim rounds as every seeded path. The heliocentric n-body model is unchanged.
    On an arc too short to tell the distance from the planet the orbit stays held to it
    (satfit.hold; ``fit.center_held``). Earth instead uses an unheld geocentric
    Gauss start, or returns None when no trial fits the arc."""
    import pyroorb.fit_object as fo
    import pyroorb.planetocentric as _pc
    from pyroorb import satfit
    planet = _pc.resolve_planet(center)
    _ts = time.perf_counter()
    geom = fo._observer_geometry(obs, obscodes)
    if planet == "earth":
        from pyroorb import earthfit
        start = earthfit.search(geom, obs)
        if start is None:
            return None
    else:
        start = satfit.fit(lambda t0: fo._build_evaluator_at(geom, obs, t0), planet,
                           geom["times_tdb"])
    (ev, ctx), state, mask = start
    epoch_tdb = ctx["epoch_tdb"]
    _stadd("iod", _ts)                                  # accounted under the seed/IOD stage
    if planet != "earth":
        satfit.hold(ev, planet, state, mask)
    state, result = ev.fit(state, mask)
    history = [fo._hsnap({"stage": "planet-seed", "n_obs": int(mask.sum()),
                          "rms": ev.rms_arcsec(state, mask), "score": ev.rms_norm(state, mask)},
                         state, mask)]
    state, result = fo._reject_settle(ev, state, mask, result, history)
    state, result = ev.fit(state, mask, thin=False, polish=True)
    if verbose:
        print(f"planet-seed ({planet}): epoch JD {epoch_tdb:.1f}, {int(mask.sum())}/{len(obs)} obs, "
              f"rms {ev.rms_arcsec(state, mask):.3f}\""
              + ("; held to the planet (the arc alone does not fix the distance)"
                 if ev.prior is not None else ""))
    ctx.update(desig=desig, meta=meta, seed_d=0.0, method="planet:" + planet, center=planet)
    return fo._build_orbit(ctx, state, mask, result, history)


def fit_earth(obs, obscodes, desig, meta, verbose, force):
    """Earth has no planet-distance prior. Preserve the ordinary optical route
    for arcs with weak curvature or no usable triplet."""
    import pyroorb.fit_object as fo

    minimum = max(4, AUTO_CENTER_MIN_FRAC * len(obs))

    def usable(f):
        return (f is not None and f.converged and f.n_observations() >= minimum
                and f.rms_residual() < AUTO_CENTER_MAX_SAT_RMS)

    if len(obs) < 4:
        raise ValueError("an Earth orbit needs at least four optical observations")
    try:
        f = fit_from_planet_seed(obs, obscodes, desig, meta, verbose, "earth")
        if usable(f):
            return f
    except (ValueError, ArithmeticError, RuntimeError) as ex:
        if verbose:
            print(f"Earth start failed: {ex}")
    f = fo.fit_orbit(obs, obscodes, desig=desig, meta=meta, verbose=verbose, force=force,
                     auto_nongrav=False, auto_center=False)
    if not usable(f):
        raise ValueError("no reliable Earth solution on this arc")
    from pyroorb.earthfit import check_positions
    ctx = f._ctx
    times = ctx["times_tdb"][f.is_included()]
    xyz = ctx["backend"].helio_positions_batch(ctx["fit_base"], f.epoch_tdb, f.state()[:6], times)
    check_positions(f.state(), f.epoch_tdb, xyz, times)
    return set_center(f, "earth")


def or_heliocentric(f, obs, obscodes, desig, meta, verbose):
    """``f``, the orbit searched for about a planet -- or, when that search left out
    observations, the ordinary pipeline's orbit about the same planet if it keeps more."""
    import pyroorb.fit_object as fo
    from pyroorb import satfit
    if f.n_observations() >= SAT_KEEP_FRAC * len(obs):
        return f
    try:
        g = fo.fit_orbit(obs, obscodes, desig=desig, meta=meta, verbose=verbose,
                         auto_nongrav=False, auto_center=False)
        if (g.n_observations() > f.n_observations()
                and g.rms_residual() < AUTO_CENTER_MAX_SAT_RMS
                and satfit.is_bound(g.state_vector(), g.epoch_tdb, f.center)):
            return set_center(g, f.center)
    except Exception as ex:
        if verbose:
            print(f"  heliocentric alternative failed: {type(ex).__name__}: {ex}")
    return f


def autodetect_center(fit, obs, obscodes, desig="object", meta=None, verbose=False):
    """Auto-detect a natural-satellite (planetocentric) orbit. OPT-IN post-fit step
    (mirrors refine_asteroids / refine_nongrav): given a converged HELIOCENTRIC ``fit``, decide
    whether the object is actually orbiting a giant planet and, if so, return a re-fitted
    planetocentric FittedOrbit (with ``.center`` set). Otherwise returns the input fit unchanged.

    Method (find_orb ``find_best_fit_planet``): the TRIGGER is the gravitational-domain test --
    is the object inside a giant planet's Hill sphere (`planetocentric.dominating_planet`)? -- run
    on EVERY fit's converged position, so a satellite is caught even when a short arc fits
    heliocentrically fine (find_orb likewise never gates on residual). A poor heliocentric rms is a
    secondary trigger for the garbage-fit case (long, curved arcs, where the converged position is
    unreliable). The planet is then confirmed + identified from the OBSERVATIONS
    (`satellite_candidate`, an obs-based Hill-cone test that doesn't depend on the fit), we re-fit
    about it (the satfit.search of ``center=``), and ACCEPT only if the planetocentric orbit
    is BOUND (find_orb's ecc>1.01 fly-by reset); one searched for anew replaces a good heliocentric
    fit only when it keeps more observations. A Trojan / co-orbital sits ~5 au from the planet (outside the Hill sphere), so it stays
    heliocentric.
    Never raises: any failure returns the original heliocentric fit."""
    import pyroorb.fit_object as fo
    import pyroorb.planetocentric as _pc
    try:
        helio_rms = fit.rms_residual()
        near = _pc.dominating_planet(fit.state_vector(), fit.epoch_tdb,
                                     factor=AUTO_CENTER_HILL_FACTOR)
    except Exception:
        return fit
    poor = bool(helio_rms and helio_rms >= AUTO_CENTER_TRIGGER_RMS)
    if near is None and not poor:
        return fit                        # not inside any Hill sphere and fits fine -> not a satellite
    # Confirm + identify the planet from the OBSERVATIONS (robust to a garbage converged position):
    # does the object track inside a giant planet's Hill cone across the arc?
    try:
        geom = fo._observer_geometry(obs, obscodes)
        cand = _pc.satellite_candidate(geom["obs_ra"], geom["obs_dec"],
                                       geom["Robs"], geom["times_tdb"])
    except Exception as ex:
        if verbose:
            print(f"[auto-center] detection failed: {type(ex).__name__}: {ex}")
        return fit
    if cand is None:
        if verbose:
            why = f"inside {near}'s Hill sphere" if near else f"poor heliocentric fit (rms {helio_rms:.0f}\")"
            print(f"[auto-center] {why} but the arc is not inside any giant planet's Hill cone; "
                  f"staying heliocentric")
        return fit
    planet, med_sep, hill_deg = cand

    def refit():
        """The orbit searched for about the planet, or None unless it is bound, determined by
        the observations and fits most of them."""
        try:
            sat = fo.fit_orbit(obs, obscodes, desig=desig, meta=meta, verbose=verbose, center=planet)
            pel = _pc.planetocentric_elements(sat.state_vector(), sat.epoch_tdb, planet)
            ok = (pel["bound"] and not sat.center_held
                  and sat.rms_residual() < AUTO_CENTER_MAX_SAT_RMS
                  and sat.n_observations() >= AUTO_CENTER_MIN_FRAC * len(obs))
        except Exception as ex:
            if verbose:
                print(f"[auto-center] satellite re-fit failed: {type(ex).__name__}: {ex}")
            return None
        if verbose:
            print(f"[auto-center] orbit about {planet}: rms {sat.rms_residual():.3f}\", "
                  f"{sat.n_observations()}/{len(obs)} obs, a={pel['a']:.5f} au e={pel['e']:.3f} "
                  f"-> {'accepted' if ok else 'declined'}")
        return sat if ok else None
    # CASE A -- the heliocentric fit already converged (not garbage): just REFRAME it about the
    # planet (find_orb's approach -- the central body is a reporting transform, NOT a re-fit). The
    # same physical orbit, reported planetocentrically, at the same (good) rms. A bound reframe is a
    # captured satellite; an unbound one (ecc>1.01) is a hyperbolic fly-by through the Hill sphere,
    # which find_orb resets to heliocentric.
    if not poor:
        pel = _pc.planetocentric_elements(fit.state_vector(), fit.epoch_tdb, planet)
        # A heliocentric search inside a Hill sphere can settle on a wrong orbit by rejecting the
        # nights it cannot reach; one about the planet that keeps more of them replaces it.
        if fit.n_observations() < len(obs):
            sat = refit()
            if sat is not None and sat.n_observations() > fit.n_observations():
                return sat
        if pel["bound"]:
            set_center(fit, planet)
            if verbose:
                print(f"[auto-center] DETECTED satellite of {planet} (reframed the converged "
                      f"heliocentric orbit, rms {helio_rms:.3f}\"): a={pel['a']:.5f} au e={pel['e']:.3f}")
            return fit
        if verbose:
            print(f"[auto-center] inside {planet}'s Hill sphere but the orbit is unbound "
                  f"(hyperbolic fly-by, ecc={pel['e']:.2f}); staying heliocentric")
        return fit
    # CASE B -- the heliocentric fit is garbage (a long, curved satellite arc the heliocentric IOD
    # can't fit): search about the planet (satfit) to RECOVER the orbit, and accept a bound orbit
    # that actually fits (absolute quality bar; the garbage heliocentric rms is no yardstick).
    if verbose:
        print(f"[auto-center] poor heliocentric fit (rms {helio_rms:.0f}\") within {planet}'s Hill "
              f"cone; searching for the orbit about it")
    return refit() or fit
