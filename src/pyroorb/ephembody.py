"""An object that is itself a massive body of the planetary ephemeris: no orbit is fitted.

Minor planet (134340) Pluto is one of the masses of DE440, which the integrator carries as a
perturber. A test particle started on Pluto's orbit sits on top of that mass and is thrown
(measured: the catalogue orbit, 2,200 km from DE440's Pluto, integrates to 179" off after 15
days), so a fit of Pluto's astrometry in that field has no meaning. The ephemeris is the better
orbit anyway: asked for Pluto, the engine delivers DE440's own trajectory as the orbit and the
observations' residuals against it.

The trajectory is the Pluto SYSTEM BARYCENTRE's (what DE440 tabulates), 2,100 km from Pluto
towards Charon and within 0.1" of the planet -- close to the blended photocentre that
ground-based astrometry measures.

The orbit object is an ordinary ``FittedOrbit`` whose force backend is :class:`EphemerisForce`:
every prediction (residuals, ephemerides, propagation, a change of epoch) reads the ephemeris,
whatever state it is handed. Nothing is solved, so the Jacobian is zero and the orbit carries no
uncertainty; the steps that would refit it (perturber screen, non-gravitational discovery) leave
it alone (``FittedOrbit.ephemeris_body``).
"""
import numpy as np

# designation test -> the ephemeris body; the label is the delivered orbit's force model
LABEL = "DE440 ephemeris ({body} system barycentre), not fitted"
METHOD = "ephemeris"


class EphemerisForce:
    """A force backend that reads one DE440 body's trajectory and ignores the state it is
    given. It has none of the integrator's capabilities (no perturber kernel, no nongrav
    partials), so the engine treats it as it treats any backend without them."""

    def __init__(self, body):
        self._ephemeris_body = body

    def __repr__(self):
        return f"EphemerisForce({self._ephemeris_body!r})"

    def states(self, times_tdb):
        from pyroorb import products
        return products.body_states(self._ephemeris_body, np.atleast_1d(np.asarray(times_tdb,
                                                                                    float)))

    def build_base_sim(self, t0_tdb):
        return None

    def predict_radec_batch(self, base_sim, t0_tdb, state0, times_tdb, Robs_helio, **_):
        from pyroorb.forward_model import _radec_from_helio
        st = self.states(times_tdb)
        out = np.empty((len(st), 2))
        for i, R in enumerate(Robs_helio):
            out[i] = _radec_from_helio(st[i, :3], st[i, 3:], np.asarray(R, float))
        return out

    def predict_radec_jac_batch(self, base_sim, t0_tdb, state0, times_tdb, Robs_helio, **_):
        pred = self.predict_radec_batch(base_sim, t0_tdb, state0, times_tdb, Robs_helio)
        return pred, np.zeros((len(pred), 2, 6))

    def predict_state(self, base_sim, t0_tdb, state0, t1_tdb, **_):
        return self.states([t1_tdb])[0]

    def helio_positions_batch(self, base_sim, t0_tdb, state0, times_tdb, **_):
        return self.states(times_tdb)[:, :3]

    def helio_states_multi(self, t0_tdb, states, times_tdb, **_):
        st = self.states(times_tdb)
        return np.repeat(st[:, None, :], len(states), axis=1)


def body_of(backend):
    """The ephemeris body a backend reads, or None for a backend that integrates."""
    return getattr(backend, "_ephemeris_body", None)


def orbit(obs, obscodes, desig, meta, body):
    """The ``FittedOrbit`` of ephemeris body ``body`` for ``obs``: DE440's state at a mid-arc
    epoch, residuals of every observation against the ephemeris, and the observations within
    the engine's rejection limit of it marked as included (one pass: the orbit is fixed, so
    there is nothing to iterate)."""
    import pyroorb.fit_object as fo
    from pyroorb.arc_extend import REJECT_LIMIT
    if not obs:
        raise ValueError(f"no observations to compare with the ephemeris of {body}")
    backend = EphemerisForce(body)
    geom = fo._observer_geometry(obs, obscodes)
    geom.update(backend=backend, backend_name=LABEL.format(body=body.capitalize()),
                jac_fn=backend.predict_radec_jac_batch)
    epoch = float(np.floor(np.median(geom["times_tdb"])) + 0.5)
    ev, ctx = fo._build_evaluator_at(geom, obs, epoch)
    state = backend.states([epoch])[0]
    mask = np.asarray(ev.resid_sigmas(state)) <= 1.1 * REJECT_LIMIT
    if not mask.any():
        mask[:] = True
    ctx.update(desig=desig, meta=dict(meta or {}), seed_d=0.0, method=METHOD)
    return fo._build_orbit(ctx, state, mask, ev.evaluate(state, mask), [])
