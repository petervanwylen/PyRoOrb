"""The last steps on a discovered comet orbit: the observations its record holds
(ngdiscover.hold_comet_record), and what a declined or refused discovery hands back."""
import numpy as np
import pytest

import pyroorb.fit_object as fo
from pyroorb import ngdiscover
import pyroorb.nongrav as ng


class _Ev:
    times_tdb = np.concatenate([2450000.5 + 2000.0 * k + np.arange(5.0) for k in range(4)])


class Comet:
    """Four apparitions of five observations; `held` of them included."""

    def __init__(self, model="comet2", held=3, chi2=1000.0, rms_n=1.0, designation="65P"):
        self.nongrav_model, self._chi2, self._rn = model, chi2, rms_n
        self.designation, self.designations = designation, [designation]
        self.nongrav_params = {a: 1e-9 for a in (ng.model(model)["params"] if model else ())}
        self._mask = np.arange(20) < 5 * held
        self._ctx = {"ev": _Ev()}
        self.history, self.nongrav_discovery, self.radar = None, {}, None

    def rms_normalized(self):
        return self._rn

    def n_resids(self):
        return 2 * int(self._mask.sum())


@pytest.fixture
def settle(monkeypatch):
    """Script what each settle returns: {(model, from_all): orbit}."""
    table, asked = {}, []

    def fake(fit, model, from_all):
        asked.append((model, from_all))
        return table.get((model, from_all), fit)
    monkeypatch.setattr(ngdiscover, "_settle_at_own_rms", fake)
    monkeypatch.setattr(ngdiscover, "_capped_chi2", lambda f: f._chi2)
    monkeypatch.setattr(fo, "_lift_nongrav_state", lambda f, m: None)
    monkeypatch.setattr(fo, "refine_nongrav", lambda f, m, **k: f)
    return table, asked


def test_more_apparitions_win_and_fewer_never_do(settle):
    table, _ = settle
    fit = Comet(held=3)
    table["comet2", True] = more = Comet(held=4, chi2=1100.0, rms_n=1.6)
    out = ngdiscover.hold_comet_record(fit)
    assert out is more and out.nongrav_discovery["record"]["model_in"] == "comet2"
    table["comet2", True] = Comet(held=2, chi2=500.0)
    assert ngdiscover.hold_comet_record(Comet(held=3)).nongrav_model == "comet2"
    fit = Comet(held=3)
    assert ngdiscover.hold_comet_record(fit) is fit


def test_a_richer_model_must_hold_more_and_fit_better(settle):
    table, asked = settle
    fit = Comet(held=3, chi2=1000.0)
    table["comet3", True] = Comet("comet3", held=4, chi2=990.0)          # 10 for one term: no
    assert ngdiscover.hold_comet_record(fit) is fit
    table["comet3", True] = better = Comet("comet3", held=4, chi2=980.0)
    assert ngdiscover.hold_comet_record(fit) is better
    asked.clear()
    complete = Comet("comet2", held=4)
    complete._mask[0] = False                                             # every apparition held
    ngdiscover.hold_comet_record(complete)
    assert {m for m, _ in asked} == {"comet2"}


def test_only_a_comet_with_a_comet_model_is_asked(settle, monkeypatch):
    _, asked = settle
    for f in (Comet(model="yarkovsky"), Comet(model=None), Comet(designation="2003 LN6"),
              Comet(held=4)):
        assert ngdiscover.hold_comet_record(f) is f
    monkeypatch.setenv("PYROORB_COMET_RECORD", "0")
    ngdiscover.hold_comet_record(Comet())
    assert not asked


def test_a_refused_model_leaves_no_values_behind():
    rec = {"applied": True, "model": "yarkovsky", "params": {"A2": -2.2e-13}, "sigmas": {"A2": 1e-14},
           "rms": 0.5, "gate": 1}
    ngdiscover._withdraw(rec, "why")
    assert rec["model"] is None and rec["applied"] is False and rec["reason"] == "why"
    assert "params" not in rec and "sigmas" not in rec and rec["gate"] == 1
    assert rec["refused"] == {"model": "yarkovsky", "params": {"A2": -2.2e-13},
                              "sigmas": {"A2": 1e-14}, "rms": 0.5}


def test_a_declined_discovery_hands_back_the_better_gravity_orbit(monkeypatch):
    """Both paths' gravity orbits used to be dropped when no model was applied."""
    fit, comet, asteroid = (Comet(model=None, rms_n=r, designation="2001 MY7") for r in (1.0, .9, .8))
    monkeypatch.setattr(ngdiscover, "discover_comet_nongrav", lambda f, verbose=False: (comet, {}))
    monkeypatch.setattr(ngdiscover, "discover_nongrav", lambda f, verbose=False: (asteroid, {}))
    assert ngdiscover._run_nongrav_discovery(fit, True, True)[:2] == (asteroid, None)
    assert ngdiscover._run_nongrav_discovery(fit, True, False)[:2] == (comet, None)
    worse = Comet(model=None, rms_n=1.2, designation="2001 MY7")
    monkeypatch.setattr(ngdiscover, "discover_nongrav", lambda f, verbose=False: (worse, {}))
    assert ngdiscover._run_nongrav_discovery(fit, False, True)[:2] == (fit, None)
    fit.radar, fit._ctx["radar_input"] = {"applied": True}, ([], {})      # the joint solution stands
    assert ngdiscover._run_nongrav_discovery(fit, True, False)[:2] == (fit, None)


def _polished(monkeypatch, chi2):
    """_ng_reselect_comet with each model's converged chi2 given."""
    monkeypatch.setattr(fo, "_lift_nongrav_state", lambda f, m: None)
    monkeypatch.setattr(ngdiscover, "_ng_chi2", lambda f: f._chi2)
    monkeypatch.setattr(ngdiscover, "_ng_polish_rounds",
                        lambda f, m, *a: (Comet(m, held=4, chi2=chi2[m]), chi2[m], 0.0))
    return lambda m: ngdiscover._ng_reselect_comet(Comet(m, held=4, chi2=chi2[m]), False)[1]


def test_a_better_gravity_orbit_is_never_an_unbound_one_for_a_bound_one(monkeypatch):
    """The trials' gravity solve is free: two nights of 2014 HH101 came back at e = 37823, with the
    lower rms, in place of the bound orbit."""
    class Orbit:
        history = None
        _mask = np.ones(4, bool)

        def __init__(self, e, rms):
            self._e, self._rms = e, rms

        def elements(self):
            return {"e": self._e}

        def rms_normalized(self):
            return self._rms

    class Ev:
        def fit(self, st, mask, **k):
            return st, None
    ctx, sel = {"ev": Ev()}, {"grav_floor_state": np.zeros(6)}
    for was, new, taken in ((0.9999, 1.5, False), (0.9999, 0.4, True), (1.2, 1.1, True)):
        found, fit, info = Orbit(new, 0.5), Orbit(was, 1.0), {}
        monkeypatch.setattr(fo, "_build_orbit", lambda *a, **k: found)
        out = ngdiscover._keep_better_gravity(ctx, fit, sel, info)
        assert (out is found) is taken, (was, new, info)
