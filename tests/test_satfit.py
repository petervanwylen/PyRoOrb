"""An orbit about a planet the user (or the designation) names: satfit.py, and how the web page
keeps it. Synthetic Saturn satellites, offline."""
import math
import re
from pathlib import Path

import numpy as np
import pytest
from astropy.time import Time

import pyroorb.fit_object as fo
import pyroorb.planetocentric as pc
from pyroorb import constraint, egress, packing, satfit
from pyroorb.itf.linkage import orbit_section
from pyroorb.obs_sources import load_obscodes, observer_positions_batch
from pyroorb.skycheck import natsat
from pyroorb.web import engine_api, exporters, heldobs, satview

fa = pytest.importorskip("pyroorb.force_assist")
needs_de440 = pytest.mark.skipif(not Path(fa.PLANETS_PATH).exists(), reason="needs DE440")
EPOCH = 2460000.5
PHOEBE = (0.0866, 0.16, 175.0)


def _state(a, e, i_deg, node=4.2, argp=4.9, nu=0.87):
    """Heliocentric equatorial state of a Saturn satellite (ecliptic elements, radians)."""
    mu, p, i = pc.planet_gm("saturn"), a * (1 - e * e), math.radians(i_deg)
    r = p / (1 + e * math.cos(nu))
    pos = np.array([r * math.cos(nu), r * math.sin(nu), 0.0])
    vel = math.sqrt(mu / p) * np.array([-math.sin(nu), e + math.cos(nu), 0.0])

    def rz(t):
        return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])

    def rx(t):
        return np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
    Q = rx(math.radians(23.43928111)) @ rz(node) @ rx(i) @ rz(argp)
    return np.concatenate([Q @ pos, Q @ vel]) + pc.planet_helio_state("saturn", EPOCH)


def _observe(nights, desig="X1", orbit=PHOEBE):
    jd = np.array([EPOCH + d + x for d in nights for x in (0.0, 0.04, 0.08)])
    tdb, codes = Time(jd, format="jd", scale="utc").tdb.jd, load_obscodes()
    robs = list(observer_positions_batch(list(jd), ["568"] * len(jd), codes))
    sky = np.asarray(fa.predict_radec_batch(fa.build_base_sim(EPOCH), EPOCH, _state(*orbit),
                                            tdb, robs))
    noise = np.random.default_rng(1).normal(size=(len(jd), 2)) * 0.15 / 3600
    return [{"jd_utc": float(t), "ra_deg": float(s[0] + n[0] / math.cos(math.radians(s[1]))),
             "dec_deg": float(s[1] + n[1]), "obscode": "568", "packed": desig,
             "designation": desig, "mag": 24.0, "band": "r", "mag_sigma": None}
            for t, s, n in zip(jd, sky, noise)], codes


def _elements(fit):
    return pc.planetocentric_elements(fit.state_vector(), fit.epoch_tdb, "saturn")


@needs_de440
@pytest.mark.parametrize("nights", [(0,), (0, 1), (0, 1, 5)])
def test_a_short_arc_stays_with_its_planet(nights):
    obs, codes = _observe(nights)
    fit = fo.fit_orbit(obs, codes, desig="X1", center="saturn")
    el = _elements(fit)
    assert fit.center == "saturn" and fit.center_held
    assert fit.n_observations() == len(obs) and fit.rms_residual() < 0.3
    assert el["bound"] and el["planetocentric_range_au"] < 0.2
    # shown (with the page's note), never reported as determined nor sent to the MPC
    assert constraint.assess(fit) is None
    assert not fit.is_determined and "Held to Saturn" in fit.determinacy()["headline"]
    assert orbit_section(fit)[0] is None and "Held to Saturn" in orbit_section(fit)[1]


@needs_de440
@pytest.mark.parametrize("nights", [(0, 1, 30, 31, 60, 90), (0, 1, 30, 370, 400, 3000, 3030)])
def test_a_long_arc_measures_the_orbit(nights):
    obs, codes = _observe(nights)
    fit = fo.fit_orbit(obs, codes, desig="X1", center="saturn")
    el = _elements(fit)
    assert not fit.center_held and fit._ctx["ev"].prior is None
    assert fit.is_determined and orbit_section(fit)[0] is not None
    assert fit.n_observations() == len(obs) and fit.rms_residual() < 0.3
    truth = np.asarray(fa.predict_state(fa.build_base_sim(EPOCH), EPOCH, _state(*PHOEBE),
                                        fit.epoch_tdb), float)
    want = pc.planetocentric_elements(truth, fit.epoch_tdb, "saturn")
    assert abs(el["a"] / want["a"] - 1) < 0.02 and abs(el["e"] - want["e"]) < 0.02
    assert abs(el["i"] - want["i"]) < 0.5


def test_a_starting_window_measures_a_motion():
    """A lone observation starts no search; alone with another far off, the two do."""
    t = np.array([0.0, 0.04, 1.0, 1.04, 200.0])
    assert [list(i) for _t0, i in satfit.anchors(t)] == [[0, 1, 2, 3]]
    assert [list(i) for _t0, i in satfit.anchors([0.0, 300.0, 350.0])] == [[1, 2]]
    with pytest.raises(ValueError, match="two times"):
        satfit.anchors([5.0, 5.0])


@needs_de440
def test_a_lone_observation_far_off_does_not_cost_the_fit():
    """The run with the most nights is bad (30" of scatter), so the other windows are tried: the
    good run's orbit is the answer."""
    obs, codes = _observe((0, 1, 2, 3, 5, 100, 101, 110, 125, 200))
    obs = obs[:-2]                                        # one observation on night 200
    for k, o in enumerate(obs[:15]):
        o["dec_deg"] += (1 if k % 2 else -1) * 30 / 3600
    fit = fo.fit_orbit(obs, codes, desig="X1", center="saturn")
    el = _elements(fit)
    assert fit.center == "saturn" and el["bound"] and el["planetocentric_range_au"] < 0.2
    assert fit.is_included()[:27].tolist() == [False] * 15 + [True] * 12
    assert fit.rms_residual() < 0.3


@needs_de440
def test_a_satellite_designation_names_its_planet():
    obs, codes = _observe((0, 1), desig="S/2004 S 7")
    assert fo.fit_orbit(obs, codes, desig="S/2004 S 7").center == "saturn"
    assert fo.fit_orbit(obs, codes, desig="S/2004 S 7", auto_center=False).center is None


def _web_fit(nights, **meta):
    obs, codes = _observe(nights)
    return engine_api.fit_obs_list(obs, {"designation": "X1", "designations": ["X1"],
                                         "combined": False, "other_designations": [], **meta},
                                   codes), codes


@needs_de440
@pytest.mark.parametrize("nights, held", [((0, 1), True), ((0, 1, 30, 31, 60, 90), False)])
def test_every_web_re_solve_keeps_the_center(nights, held):
    p, codes = _web_fit(nights)
    p = engine_api.set_center(p["session"], "saturn")
    sid, mask = p["session"], [r["included"] for r in p["residuals"]]

    def check(q):
        assert q["ok"], q.get("error")
        s = q["planetocentric"]
        assert s["center"] == "saturn" and s["bound"] and s["held"] is held
        assert q["center_request"] == "saturn" and not q["orbit_suppressed"]
        assert q["physical"]["moid_earth_au"] is None and q["physical"]["pha"] is None
    check(p)
    check(engine_api.full_step(sid, mask, single=True))
    check(engine_api.full_step(sid, mask[:-1] + [False]))
    check(engine_api.set_asteroids(sid, False, mask))
    check(engine_api.reauto_solve(session=sid))
    check(heldobs.fit_held(heldobs.snapshot(session=sid), codes))
    if held:
        assert not engine_api.run_nongrav(sid, "srp", mask)["ok"]
        assert not engine_api.set_epoch(sid, "2024-01-01", mask)["ok"]
    else:
        check(engine_api.set_epoch(sid, "2024-01-01", mask))


@needs_de440
def test_a_cloned_session_keeps_the_center(monkeypatch):
    p, _ = _web_fit((0, 1), center_request="saturn")
    template = engine_api._SESSIONS[p["session"]]
    monkeypatch.setattr(engine_api.fitqueue, "retained", lambda job: template)
    sid = engine_api.session_from_job("job")["session"]
    q = engine_api.full_step(sid, [True] * len(p["residuals"]), single=True)
    assert q["planetocentric"]["center"] == "saturn" and q["planetocentric"]["held"]


@needs_de440
def test_the_sun_can_be_asked_for_and_nonsense_cannot():
    p, _ = _web_fit((0, 1, 30, 31, 60, 90), center_request="saturn")
    assert not engine_api.set_center(p["session"], "pluto")["ok"]
    q = engine_api.set_center(p["session"], "sun")
    assert q["planetocentric"] is None and q["center_request"] == "sun"
    assert engine_api.set_center("gone", "saturn")["expired"]


def test_satellite_names_in_the_object_box():
    parse = engine_api.parse_designations
    assert parse("Saturn IX") == ["Saturn IX"]
    assert parse("Jupiter 6, S/2003 J 2") == ["Jupiter 6", "S/2003 J 2"]
    assert parse("433 2010 VL65") == ["433", "2010 VL65"]
    for d, planet in (("S/2004 S 7", "saturn"), ("SK03J020", "jupiter"), ("N002S", "neptune"),
                      ("Uranus XVII", "uranus"), ("2004 SC7", None), ("C/2023 A3", None),
                      ("X1", None), (None, None)):
        assert packing.satellite_planet(d) == planet, d


def test_the_menu_offers_what_the_server_takes():
    html = (Path(engine_api.__file__).parent / "static" / "index.html").read_text("utf-8")
    menu = re.search(r'<select id="centerSelect">(.*?)</select>', html, re.S).group(1)
    assert tuple(re.findall(r'value="(\w+)"', menu)) == engine_api.CENTERS


@needs_de440
def test_exports_about_the_planet():
    obs, codes = _observe((0, 1, 30, 31, 60, 90), desig="S/2004 S 7")
    fit = fo.fit_orbit(obs, codes, desig="S/2004 S 7")
    fit.packed_designation = "SK04S070"
    el = _elements(fit)
    header, line = egress.to_sof(fit, about="saturn").split("\n")
    at = {seg.split()[0]: (m, m + len(seg)) for seg, m in
          zip(header.split("|"), np.cumsum([0] + [len(x) + 1 for x in header.split("|")]))}
    col = {k: line[a:b].strip() for k, (a, b) in at.items()}
    assert len(line) == len(header) and col["C"] == "6"
    assert float(col["q"]) == pytest.approx(el["q"]) and float(col["e"]) == pytest.approx(el["e"], abs=1e-6)
    assert egress.to_sof(fit).split("\n")[1][at["C"][0]:at["C"][1]].strip() == ""

    block = egress.to_eightline(fit, about="saturn")
    assert "Periapsis" in block and "# Center: Saturn system barycentre" in block
    assert float(re.search(r"/ *([\d.]+)d", block).group(1)) == pytest.approx(el["P"] * 365.25, abs=0.01)
    assert "Perihelion" in egress.to_eightline(fit) and "#" not in egress.to_eightline(fit)

    doc = egress.state_vector_document(fit, "saturn")
    assert doc["center"] == "Saturn system barycentre" and "note" not in doc
    assert list(doc["equatorial_J2000"]["state"].values()) == pytest.approx(list(el["rel_state_eq"]))
    assert "satellite of Saturn" in exporters.pseudo_mpec(fit)


@needs_de440
def test_the_satellite_line_reads_back_as_the_same_orbit():
    obs, codes = _observe((0, 1, 30, 31, 60, 90))
    fit = fo.fit_orbit(obs, codes, desig="X1", center="saturn")
    sat = natsat.parse_line(egress.to_satellite_line(fit, "saturn"))
    assert sat["planet"] == "saturn" and sat["nobs"] == len(obs) and sat["arc_days"] == 90
    here = np.asarray(fa.predict_state(fa.build_base_sim(sat["epoch"]), sat["epoch"],
                                       natsat.heliocentric_state(sat), fit.epoch_tdb), float)
    assert np.linalg.norm(here[:3] - fit.state()[:3]) < 2e-6      # au: 0.05" at Saturn


@needs_de440
def test_the_3d_path_is_the_integrated_orbit():
    obs, codes = _observe((0, 1, 30, 31, 60, 90))
    fit = fo.fit_orbit(obs, codes, desig="X1", center="saturn")
    t = satview.track(fit, fit.epoch_tdb)
    now = engine_api._planetocentric_block(fit)["orbit3d"]["position"]
    assert len(t["path"]) == 2 * satview.TRACK_HALF_DAYS + 1
    assert t["path"][satview.TRACK_HALF_DAYS] == pytest.approx(now, abs=2e-6)
    for jd in (math.nan, 1e9):
        with pytest.raises(ValueError):
            satview.track(fit, jd)
    with pytest.raises(ValueError):
        satview.track(fo.fit_orbit(obs, codes, desig="X1", auto_center=False), fit.epoch_tdb)


def test_moons_answer_without_waiting_for_the_mpc(monkeypatch, tmp_path):
    monkeypatch.setattr(natsat, "cache_path", lambda: tmp_path / "none.txt")
    monkeypatch.setattr(natsat, "fetch", lambda: (_ for _ in ()).throw(OSError("down")))
    monkeypatch.setattr(satview, "_REFRESH", {"thread": None, "at": 0.0})
    monkeypatch.setattr(natsat, "_FETCH", {"failed": 0.0})
    assert satview.moons("saturn")["moons"] == []
    satview._REFRESH["thread"].join(5)
    (tmp_path / "none.txt").write_text(
        "S009S        K2669 2461372.41926   9.79701 271.16893 172.85329 0.1737194 0.0716625 06  "
        "6.70  46698  3571 Ale MPC xxxxx I988H-K266P  0.40 M-v 3Ek Phoebe\n", encoding="utf-8")
    got = satview.moons("saturn")
    assert got["moons"][0][0] == "Phoebe" and not got["pending"]
    assert satview.moons("jupiter")["moons"] == []
