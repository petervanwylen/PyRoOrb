"""Browser-held observations (web/heldobs.py): an expired fit is re-fitted from the
observation set the page kept, so nothing that was added to it is dropped.

Pinned here:
  * the snapshot is LOSSLESS -- decode(snapshot(fit)) is the fit's own records, key for
    key (absent stays absent, None stays None), after a real JSON round-trip;
  * fit_held fits exactly that set with no fetch, and lands on the orbit the original
    fit of the same observations had;
  * a snapshot is client input: anything that is not one of ours is refused with a
    message, never fitted and never a crash;
  * a fit the server no longer holds answers `expired`, so the page holds nothing.
"""
import copy
import json
import os

import pytest

from pyroorb import obs_sources
from pyroorb.web import engine_api, heldobs

_FIX = os.path.join(os.path.dirname(__file__), "..", "obs_fixtures", "2022_KX28.json")


def _fixture():
    with open(_FIX, encoding="utf-8") as f:
        return json.load(f)


def _wire(snap):
    """What the browser posts back: the snapshot after a real trip through JSON text."""
    return json.loads(json.dumps(snap, allow_nan=False))


# ---- the codec (no fit) -----------------------------------------------------------

class _Fit:
    def __init__(self, obs):
        self._obs = obs


def _snapshot_of(obs, monkeypatch, **kw):
    monkeypatch.setitem(engine_api._SESSIONS, "held-test", {"fit": _Fit(obs)})
    return heldobs.snapshot(session="held-test", **kw)


def test_snapshot_round_trip_is_lossless(monkeypatch):
    obs = _fixture()["obs"]
    # the cases a padded table would lose: a key absent on some records and an explicit None
    obs[0].pop("debiased", None)
    obs[1]["mag"] = None
    snap = _snapshot_of(obs, monkeypatch)
    assert snap["ok"] and snap["v"] == heldobs.VERSION and snap["n"] == len(obs)
    back = heldobs.decode(_wire(snap), engine_api._obscodes())
    assert back == sorted(obs, key=lambda o: o["jd_utc"])
    assert [list(o) for o in back] == [list(o) for o in sorted(obs, key=lambda o: o["jd_utc"])]
    assert "debiased" not in back[0] or "debiased" in obs[0]
    assert any("sat_pos_au" in o for o in back) == any("sat_pos_au" in o for o in obs)


def test_snapshot_carries_numpy_and_tuples(monkeypatch):
    import numpy as np
    obs = _fixture()["obs"][:3]
    obs[0]["debias_arcsec"] = (0.01, -0.02)
    obs[1]["sat_pos_au"] = np.array([1e-5, 2e-5, 3e-5])
    obs[2]["jd_utc"] = np.float64(obs[2]["jd_utc"])
    back = heldobs.decode(_wire(_snapshot_of(obs, monkeypatch)), engine_api._obscodes())
    by_jd = {o["jd_utc"]: o for o in back}
    assert by_jd[obs[0]["jd_utc"]]["debias_arcsec"] == [0.01, -0.02]
    assert by_jd[obs[1]["jd_utc"]]["sat_pos_au"] == [1e-5, 2e-5, 3e-5]


def test_eighty_column_records_round_trip_without_sigmas(monkeypatch):
    """A record parsed from 80-column text has no sigma of its own (the fit assigns its
    weight) and carries its source line; both must come back as they went."""
    obs = [{"jd_utc": 2460000.5 + i, "ra_deg": 10.0 + i, "dec_deg": -5.0, "obscode": "F51",
            "packed": "K22K28X", "designation": "2022 KX28", "mag": None, "band": " ",
            "obs80_line": "     K22K28X  C2023 02 25.00000 00 40 00.00 -05 00 00.0" + " " * 21 + "F51"}
           for i in range(3)]
    back = heldobs.decode(_wire(_snapshot_of(obs, monkeypatch)), engine_api._obscodes())
    assert back == obs and all("sigma_ra" not in o for o in back)


def test_snapshot_refuses_what_it_cannot_carry(monkeypatch):
    obs = _fixture()["obs"][:3]
    obs[0]["handle"] = object()
    out = _snapshot_of(obs, monkeypatch)
    assert out["ok"] is False and "cannot be held" in out["error"]


def test_snapshot_refuses_one_too_large_to_post_back(monkeypatch):
    out = _snapshot_of(_fixture()["obs"], monkeypatch, max_bytes=2000)
    assert out["ok"] is False and "too many" in out["error"]


def test_snapshot_of_a_forgotten_fit_is_expired():
    out = heldobs.snapshot(session="no-such-session", fit_key="no-such-key")
    assert out["ok"] is False and out["expired"] is True


def _good(monkeypatch):
    return _wire(_snapshot_of(_fixture()["obs"][:5], monkeypatch))


def _col(snap, key):
    return snap["layouts"][snap["rows"][0][0]].index(key) + 1


@pytest.mark.parametrize("breaker,needle", [
    (lambda s: s.update(v=99), "not a held-observation snapshot"),
    (lambda s: s.update(rows=[]), "no observations"),
    (lambda s: s["rows"][0].append(1), "malformed row"),
    (lambda s: s["rows"][0].__setitem__(0, 7), "malformed row"),
    (lambda s: s["rows"][0].__setitem__(0, True), "malformed row"),
    (lambda s: s["layouts"][0].__setitem__(0, "bad key!"), "field names"),
    (lambda s: s["rows"][0].__setitem__(_col(s, "jd_utc"), "yesterday"), "jd_utc"),
    (lambda s: s["rows"][0].__setitem__(_col(s, "jd_utc"), 12.0), "jd_utc"),
    (lambda s: s["rows"][0].__setitem__(_col(s, "dec_deg"), 95.0), "dec_deg"),
    (lambda s: s["rows"][0].__setitem__(_col(s, "sigma_ra"), 0.0), "sigma_ra"),
    (lambda s: s["rows"][0].__setitem__(_col(s, "sigma_dec"), "tight"), "sigma_dec"),
    (lambda s: s["rows"][0].__setitem__(_col(s, "obscode"), "ZZZ9"), "observatory code"),
    (lambda s: s["rows"][0].__setitem__(_col(s, "mag"), {"a": 1}), "unexpected value"),
    (lambda s: s["rows"][0].__setitem__(_col(s, "mag"), [[1]]), "unexpected list"),
    (lambda s: s["rows"][0].__setitem__(_col(s, "ref"), "x" * 5000), "over-long"),
    (lambda s: s["rows"][0].__setitem__(_col(s, "mag"), float("inf")), "non-finite"),
])
def test_decode_refuses_what_is_not_a_snapshot(monkeypatch, breaker, needle):
    snap = _good(monkeypatch)
    breaker(snap)
    with pytest.raises(heldobs.HeldObsError) as ex:
        heldobs.decode(snap, engine_api._obscodes())
    assert needle in str(ex.value)


@pytest.mark.parametrize("body", [None, [], "text", 3, {"v": 1}])
def test_fit_held_answers_garbage_with_a_message(body):
    out = heldobs.fit_held(body, engine_api._obscodes())
    assert out["ok"] is False and "could not re-fit the held observations" in out["error"]


# ---- the re-fit (real fits) -------------------------------------------------------

@pytest.mark.slow
def test_fit_held_refits_the_same_set_without_fetching(monkeypatch):
    fx = _fixture()
    meta, _ = __import__("pyroorb.web.loader", fromlist=["x"]).paste_meta(fx["obs"], "ADES")
    first = engine_api.fit_obs_list(copy.deepcopy(fx["obs"]), meta, engine_api._obscodes())
    assert first.get("ok", True), first.get("error")
    snap = heldobs.snapshot(session=first["session"])
    assert snap["ok"] and snap["n"] == len(fx["obs"])

    # the server forgets the fit; from here on any observation fetch is a failure
    engine_api._SESSIONS.pop(first["session"], None)

    def _no_fetch(*a, **k):
        raise AssertionError("a held re-fit must not fetch observations")
    for name in ("fetch_observations", "fetch_combined"):
        if hasattr(obs_sources, name):
            monkeypatch.setattr(obs_sources, name, _no_fetch)
    from pyroorb import ades
    monkeypatch.setattr(ades, "fetch_combined_ades", _no_fetch)

    again = heldobs.fit_held(_wire(snap), engine_api._obscodes())
    assert again.get("ok", True), again.get("error")
    assert again["meta"]["source"] == "held" and again["fit_key"] and again["session"]
    assert len(again["residuals"]) == len(first["residuals"])
    key = lambda r: (r["obscode"], r["jd_utc"], r["ra_deg"], r["dec_deg"])
    assert sorted(map(key, again["residuals"])) == sorted(map(key, first["residuals"]))
    assert ({key(r): r["included"] for r in again["residuals"]}
            == {key(r): r["included"] for r in first["residuals"]})
    assert again["summary"]["rms_residual"] == pytest.approx(
        first["summary"]["rms_residual"], rel=1e-6)
    for a, b in zip(again["elements"], first["elements"]):
        if isinstance(a.get("value"), float):
            assert a["value"] == pytest.approx(b["value"], rel=1e-9, abs=1e-9), a
    # and the new fit can itself be snapshotted, identically (a second expiry)
    snap2 = heldobs.snapshot(session=again["session"])
    assert _wire(snap2)["rows"] == _wire(snap)["rows"]
