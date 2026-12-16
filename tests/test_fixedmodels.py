"""Objects whose non-gravitational model is fixed in advance (pyroorb.fixedmodels)."""
import os

import pytest

import pyroorb.fit_object as fo
from pyroorb import ngdiscover
from _fixtures import FIX, load_fixture
from pyroorb import fixedmodels, nongrav, obs_sources
from pyroorb.packing import pack_any


def test_every_entry_is_usable():
    seen = set()
    for e in fixedmodels.FIXED_MODELS:
        if e.model != fixedmodels.GRAVITY:
            assert nongrav.model(e.model)["params"], f"{e.names}: {e.model} frees no coefficient"
        assert e.names and e.reason
        for n in e.names:
            assert pack_any(n), f"{n} is not a designation"
            assert pack_any(n) not in seen, f"{n} is listed twice"
            seen.add(pack_any(n))


def test_lookup_is_the_whole_request_or_nothing():
    assert fixedmodels.lookup(["2016 GW221"]).model == "comet3"
    assert fixedmodels.lookup(["K16GM1W"]).model == "comet3"            # packed
    assert fixedmodels.lookup(["2016 GW221", "K16GM1W"]).model == "comet3"
    assert fixedmodels.lookup(["2016 GW221", "2023 QJ3"]) is None       # an identification
    assert fixedmodels.lookup(["2016 GW22"]) is None
    assert fixedmodels.lookup([]) is None and fixedmodels.lookup(None) is None


def test_eros_is_found_under_every_name_the_fetch_gives_it():
    for names in (["433"], ["1956 PC", "433", "A898 PA"], ["1898 DQ"]):
        assert fixedmodels.lookup(names).model == fixedmodels.GRAVITY
    assert fixedmodels.lookup(["433", "2016 GW221"]) is None


@pytest.mark.slow
def test_an_object_fixed_to_gravity_is_asked_for_no_force(monkeypatch):
    """2021 LW3 earns a Yarkovsky A2; listed as gravity, neither discovery nor the 3-sigma test
    is asked, and the record says why."""
    fx = load_fixture(os.path.join(FIX, "2021_LW3.json"))
    oc = obs_sources.load_obscodes()
    entry = fixedmodels.FixedModel((fx["meta"]["designation"],), fixedmodels.GRAVITY, "a test")
    grav = fo.fit_orbit(fx["obs"], oc, desig=fx["meta"]["designation"], meta=fx["meta"],
                        auto_nongrav=False)
    monkeypatch.setattr(fixedmodels, "FIXED_MODELS", (entry,))

    def never(*a, **k):
        raise AssertionError("a force was looked for")
    monkeypatch.setattr(ngdiscover, "discover_nongrav", never)
    monkeypatch.setattr(ngdiscover.yarkovsky, "discover", never)
    fit, model = ngdiscover.discover_nongrav_after_field(grav, oc)
    assert model is None and fit.nongrav_model is None
    assert fit.nongrav_discovery["fixed"] == {"model": "gravity", "reason": "a test"}


@pytest.fixture(scope="module")
def gw221():
    fx = load_fixture(os.path.join(FIX, "2016_GW221.json"))
    return fx, obs_sources.load_obscodes()


def _gravity(gw221):
    fx, oc = gw221
    return fo.fit_orbit(fx["obs"], oc, desig=fx["meta"]["designation"], meta=fx["meta"],
                        auto_nongrav=False)


@pytest.mark.slow
def test_the_listed_model_is_delivered_and_settled(gw221):
    """The observations are judged with the force active: on gravity's own mask the fit kept 218
    of 234, and the A3 the object is listed for was 4 sigma instead of 9."""
    fx, oc = gw221
    grav = _gravity(gw221)
    assert grav.nongrav_model is None                       # gravity-only stays gravity-only
    fit, model = ngdiscover.discover_nongrav_after_field(grav, oc, fx["meta"].get("radar") or [])
    assert model == fit.nongrav_model == "comet3"
    assert fit.nongrav_discovery["fixed"]["model"] == "comet3"
    assert fit.n_observations() > grav.n_observations() + 8
    assert fit.nongrav_params["A3"] / fit.nongrav_sigmas["A3"] > 5
    assert (fit.radar or {}).get("applied")


@pytest.mark.slow
def test_the_list_is_what_fixes_it(gw221, monkeypatch):
    monkeypatch.setattr(fixedmodels, "FIXED_MODELS", ())
    fit, model = ngdiscover.discover_nongrav_after_field(_gravity(gw221), gw221[1])
    assert model == "yarkovsky" and "fixed" not in fit.nongrav_discovery


@pytest.mark.slow
def test_a_model_that_cannot_be_fitted_leaves_gravity_and_says_so(gw221, monkeypatch):
    grav = _gravity(gw221)

    def broken(*a, **k):
        raise RuntimeError("no force")
    monkeypatch.setattr(fo, "refine_nongrav", broken)
    fit, model = ngdiscover.discover_nongrav_after_field(grav, gw221[1])
    assert fit is grav and model is None
    assert "could not be fitted" in fit.nongrav_warning
