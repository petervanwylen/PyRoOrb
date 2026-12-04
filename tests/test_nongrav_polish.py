"""The delivery polish of a discovered nongrav orbit (fit_object.polish_nongrav_delivery): the
finished orbit re-solved with the same model on the same observations, kept only when lower.

2007 XB23's Yarkovsky delivery stopped on the LM's step test at chi2 57.1 over its 15 kept obs;
the same model on the same obs reaches ~31. The fast tests pin what must never be touched.
"""
import os

import numpy as np
import pytest

import pyroorb.fit_object as fo


class _Orbit:
    def __init__(self, model="yarkovsky", radar=False):
        self.nongrav_model = model
        self._ctx = {"radar_input": ("rows", {})} if radar else {}
        self.radar = {"applied": True} if radar else None
        self._mask = np.ones(4, bool)
        self.nongrav_discovery = {}

    def rms_normalized(self):
        return 2.0

    def n_resids(self):
        return 8


def test_no_model_and_the_switch_leave_the_orbit_alone(monkeypatch):
    called = []
    monkeypatch.setattr(fo, "refine_nongrav", lambda *a, **k: called.append(1))
    f = _Orbit(model=None)
    assert fo.polish_nongrav_delivery(f) is f
    f = _Orbit(model="none")
    assert fo.polish_nongrav_delivery(f) is f
    monkeypatch.setenv("PYROORB_NG_POLISH", "0")
    f = _Orbit()
    assert fo.polish_nongrav_delivery(f) is f
    assert not called


def test_a_radar_orbit_is_skipped_and_says_so(monkeypatch):
    # its delivered state is the joint radar + optical solution: the optical chi2 is not the
    # thing to minimise
    called = []
    monkeypatch.setattr(fo, "refine_nongrav", lambda *a, **k: called.append(1))
    monkeypatch.delenv("PYROORB_NG_POLISH", raising=False)
    f = _Orbit(radar=True)
    assert fo.polish_nongrav_delivery(f) is f
    assert not called
    assert f.nongrav_discovery["polish"]["skipped"] == "radar orbit"


@pytest.mark.slow
def test_xb23_yarkovsky_is_polished_to_its_own_minimum(monkeypatch):
    from _fixtures import load_fixture, FIX
    from pyroorb import obs_sources
    fx = load_fixture(os.path.join(FIX, "2007_XB23.json"))
    oc = obs_sources.load_obscodes()
    kw = dict(desig=fx["meta"]["designation"], meta=fx["meta"], verbose=False,
              force=fx.get("force", False), mpc_seed=fx.get("mpc_seed_state"))

    def deliver(flag):
        monkeypatch.setenv("PYROORB_NG_POLISH", flag)
        g = fo.fit_orbit(fx["obs"], oc, auto_nongrav=False, **kw)
        gf = fo.refine_perturbers(g)
        b, model = fo.discover_nongrav_after_field(gf, oc, fx["meta"].get("radar") or [])
        return b, model, float(b.rms_normalized()) ** 2 * b.n_resids()

    off, m_off, c_off = deliver("0")
    on, m_on, c_on = deliver("1")
    assert m_off == m_on == "yarkovsky"
    assert int(np.asarray(on._mask).sum()) == int(np.asarray(off._mask).sum())
    assert c_off > 50.0 and c_on < 40.0
    rec = on.nongrav_discovery["polish"]
    assert rec["kept"] and rec["model_out"] == "yarkovsky"
    assert on.nongrav_params["A2"] < 0.0
