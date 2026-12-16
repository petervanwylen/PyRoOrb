"""Pluto is never fitted: its orbit is DE440's own, with residuals against that ephemeris.

Minor planet (134340) Pluto is one of the masses of the DE440 ephemeris that drives the force
model, so a particle on its orbit is thrown by the integrator's own Pluto. It is recognised in
every form a request can arrive in -- the name 'Pluto', the number 134340 (incl. its packed
forms 'D4340'/'00134340'), the discovery designation '1930 BM' (packed 'J30B00M'), and the
per-obs designation that comes back from a fetch or a paste -- and given the ephemeris as its
orbit. These tests pin those forms, the look-alikes that must fit normally, and what the
delivered orbit is on the engine, the public API and the web.
"""
import copy
import os
import sys
import warnings

import numpy as np
import pytest

import pyroorb
import pyroorb.fit_object as fo
from pyroorb import ngdiscover
from pyroorb import ephembody, guards, obs_sources, products

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fixtures import fixture_obs  # noqa: E402

# Every form a Pluto request can arrive in -- name, number, packed number, name+number,
# parenthesised number, discovery provisional designation and its packed form.
PLUTO = ["Pluto", "pluto", " PLUTO ", "134340", "00134340", "D4340",
         "134340 Pluto", "(134340)", "(134340) Pluto", "1930 BM", "J30B00M"]
# Look-alikes that must keep fitting: other objects, near-miss numbers, and a packed
# provisional that is NOT Pluto (guards against an over-broad number/regex match).
NOT_PLUTO = ["2023 QJ3", "433", "1930 BX", "13434", "1343400", "1343401",
             "Eris", "136199", "2010 LP68", "K16UL0A", "", None]
OFF = 5.0 / 3600.0                      # deg: the one observation moved off the ephemeris


def test_is_pluto_matches_every_form():
    for d in PLUTO:
        assert guards.is_pluto(d), f"{d!r} is Pluto"


def test_is_pluto_spares_lookalikes():
    for d in NOT_PLUTO:
        assert not guards.is_pluto(d), f"{d!r} is not Pluto"


def test_a_request_is_plutos_when_its_observations_say_so():
    obs = [{"designation": "2023 QJ3", "packed": "K23Q03J"},
           {"designation": "134340", "packed": "D4340"}]
    assert guards.requests_pluto(desig="2023 QJ3", obs=obs)
    assert not guards.requests_pluto(desig="2023 QJ3",
                                     meta={"designation": "2023 QJ3",
                                           "designations": ["2023 QJ3"]},
                                     obs=obs[:1])


def _pluto_observations():
    """A real object's times and stations, with the sky positions DE440 gives Pluto there --
    and one observation 5" off it."""
    records, meta = fixture_obs("2023_QJ3")
    records = copy.deepcopy(records)
    obscodes = obs_sources.load_obscodes()
    geom = fo._observer_geometry(records, obscodes)
    pred = ephembody.EphemerisForce("pluto").predict_radec_batch(
        None, 0.0, None, geom["times_tdb"], geom["Robs"])
    # the fit compares with the debiased position: put the prediction where that lands
    shift_ra = np.array([r["ra_deg"] for r in records]) - geom["obs_ra"]
    shift_dec = np.array([r["dec_deg"] for r in records]) - geom["obs_dec"]
    for k, r in enumerate(records):
        r["ra_deg"] = float(pred[k, 0] + shift_ra[k])
        r["dec_deg"] = float(pred[k, 1] + shift_dec[k])
        r["designation"], r["packed"] = "134340", "D4340"
    records[3]["dec_deg"] += OFF
    meta = {**meta, "designation": "134340", "designations": ["134340"]}
    return records, meta, obscodes


def test_the_orbit_is_the_ephemeris_and_the_residuals_are_against_it():
    records, meta, obscodes = _pluto_observations()
    fit = fo.fit_orbit(records, obscodes, desig="2023 QJ3", meta=meta)   # the obs say Pluto
    assert fit.ephemeris_body == "pluto" and "DE440 ephemeris" in fit.force_model
    truth = products.body_states("pluto", [fit.epoch_tdb])[0]
    assert np.abs(np.asarray(fit._state) - truth).max() == 0.0
    res = fit.residuals()
    assert abs(res[3]["d_dec_arcsec"] - 5.0) < 1e-3 and not res[3]["included"]
    rest = [r for k, r in enumerate(res) if k != 3]
    assert all(r["included"] for r in rest)
    assert max(max(abs(r["d_ra_arcsec"]), abs(r["d_dec_arcsec"])) for r in rest) < 1e-3
    el = fit.as_dict()
    assert 39.0 < el["a"] < 40.0 and 0.24 < el["e"] < 0.26
    assert fit.uncertainty_parameter() is None                   # not fitted: no uncertainty
    assert np.abs(fit.covariance_matrix("state")).max() == 0.0
    # nothing refits it, and a change of epoch reads the ephemeris again
    assert fo.refine_perturbers(fit) is fit
    assert ngdiscover.discover_nongrav_after_field(fit, obscodes)[0] is fit
    later = fo.reanchor_fit_to_epoch(fit, fit.epoch_tdb + 3650.0)
    assert later.ephemeris_body == "pluto"
    assert np.abs(np.asarray(later._state)
                  - products.body_states("pluto", [later.epoch_tdb])[0]).max() == 0.0
    with pytest.raises(ValueError, match="no observations"):
        fo.fit_orbit([], {}, desig="Pluto")


def test_the_public_api_delivers_it_with_its_products():
    records, meta, _ = _pluto_observations()
    obs = pyroorb.Observations(records, meta)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                   # determined; no perturbers "added"
        fit = pyroorb.fit_orbit(obs, designation="Pluto")
    assert fit.ephemeris_body == "pluto" and fit.is_determined
    t = fit.epoch_tdb + np.array([-400.0, 0.0, 900.0])
    from astropy.time import Time
    states = pyroorb.propagate(fit, Time(t, format="jd", scale="tdb"))
    assert np.abs(states - products.body_states("pluto", t)).max() < 1e-12
    rows = pyroorb.ephemeris(fit, "2026-11-01", "2026-11-03", step=1.0, site="568", full=False)
    assert len(rows) == 3


def test_the_web_shows_the_ephemeris_orbit_and_keeps_it_through_a_step(monkeypatch):
    from pyroorb.web import engine_api
    records, meta, obscodes = _pluto_observations()
    monkeypatch.setattr(fo, "fetch_mpc_seed", lambda *a, **k: 1 / 0)      # never asked
    p = engine_api.fit_obs_list(records, meta, obscodes)
    assert p["ok"] and p["ephemeris_body"] == "pluto"
    assert p["warning"] == guards.PLUTO_NOTE and p["summary"]["systematic"] is None
    assert all(r["sigma"] is None for r in p["elements"])
    assert p["summary"]["n_obs"] == len(records) - 1
    mask = [bool(r["included"]) for r in p["residuals"]]
    q = engine_api.full_step(p["session"], mask)
    assert q["ok"] and q["ephemeris_body"] == "pluto"
    assert [r["value"] for r in q["elements"]] == [r["value"] for r in p["elements"]]
