"""The sky check's natural satellites: the MPC's element lines and the planetocentric state."""
import math

import numpy as np

from pyroorb.forward_model import MU_SUN, PLANETS
from pyroorb.skycheck import natsat

HIMALIA = ("J006S        K2669 2461304.80448  49.57893  35.41308  28.49007 0.1545808 0.0649571 "
           "05  7.93  48328  4099 Ale MPC xxxxx I941Q-K265M  0.53 M-v 3Ek Himalia")
PROVISIONAL = ("    SK21N010 K243V 2457997.19874 100.79672 264.05033 134.45902 0.4408718 "
               "0.1892077 08 12.12    788    14 Ale MPC172547 K2197-K23B4  0.21 M-v 3El")


def test_parse_numbered_and_provisional_lines():
    h = natsat.parse_line(HIMALIA)
    assert (h["desig"], h["name"], h["planet"]) == ("J006S", "Himalia", "jupiter")
    assert h["epoch"] == 2461200.5 and h["e"] == 0.1545808 and h["q"] == 0.0649571
    assert h["H"] == 7.93 and h["nobs"] == 4099 and h["rms"] == 0.53
    p = natsat.parse_line(PROVISIONAL)
    assert (p["desig"], p["name"], p["planet"]) == ("SK21N010", "", "neptune")
    assert natsat.parse_line("Neptune XIII (Neso)") is None
    assert [s["desig"] for s in natsat.parse(f"<pre>\n{HIMALIA}\n\n text\n{PROVISIONAL}\n</pre>")] \
        == ["J006S", "SK21N010"]


def test_planetocentric_state_is_the_planets_two_body_orbit():
    h = natsat.parse_line(HIMALIA)
    mu = MU_SUN * PLANETS["jupiter"]
    pos, vel = natsat.planetocentric_state(h, h["T"])              # at pericentre
    assert abs(np.linalg.norm(pos) - h["q"]) < 1e-12
    assert abs(np.linalg.norm(vel) - math.sqrt(mu * (1 + h["e"]) / h["q"])) < 1e-12
    a = h["q"] / (1 - h["e"])
    period = 2 * math.pi * math.sqrt(a ** 3 / mu)                  # ~250 days
    assert 240 < period < 260
    p2, v2 = natsat.planetocentric_state(h, h["T"] + period)
    assert np.allclose(p2, pos, atol=1e-9) and np.allclose(v2, vel, atol=1e-9)
    p3, v3 = natsat.planetocentric_state(h, h["epoch"])
    energy = 0.5 * v3 @ v3 - mu / np.linalg.norm(p3)
    assert abs(energy + mu / (2 * a)) < 1e-12 * abs(mu / a)


# --------------------------------------------------------------------------- end to end
def _main_catalogue():
    """One asteroid far from Jupiter: the main catalogue the satellite checks run beside."""
    from pyroorb.skycheck import catalogue, conic
    a, e, epoch = 2.766, 0.0797, 2461200.5
    return catalogue.Catalogue.from_rows([("1", "(1) test", {
        "q": a * (1 - e), "e": e, "i": 10.588, "node": 80.249, "peri": 73.285,
        "T": float(conic.perihelion_time(a, e, 145.4, epoch)), "epoch": epoch,
        "H": 3.34, "G": 0.15, "U": 0.0, "nopp": 128.0}, catalogue.KIND_ASTEROID)])


def _truth_radec(sat, t_utc, obscode):
    """The satellite as the FITTER's prediction path places it, from its epoch state."""
    from astropy.time import Time
    from pyroorb import force_assist, obs_sources
    R = obs_sources.observer_positions_batch([t_utc], [obscode], obs_sources.load_obscodes())
    tdb = Time(t_utc, format="jd", scale="utc").tdb.jd
    out = force_assist.predict_radec_batch(None, sat["epoch"], natsat.heliocentric_state(sat),
                                           [tdb], R, asteroids=False)
    return float(out[0, 0]), float(out[0, 1])


def _cached_elements(monkeypatch, tmp_path):
    import pyroorb.skycheck as skycheck
    from pyroorb.skycheck import catalogue
    p = tmp_path / "natsat.txt"
    p.write_text(f"{HIMALIA}\n{PROVISIONAL}\n", encoding="utf-8")
    monkeypatch.setattr(natsat, "cache_path", lambda: p)
    monkeypatch.setattr(natsat, "fetch", lambda *a, **kw: 1 / 0)       # the network: never
    monkeypatch.setattr(natsat, "_CACHE", {})
    cat = _main_catalogue()
    monkeypatch.setattr(catalogue, "load", lambda **kw: cat)
    return skycheck, natsat.parse_line(HIMALIA)


def test_a_field_finds_a_satellite_where_the_fitter_puts_it(monkeypatch, tmp_path):
    skycheck, himalia = _cached_elements(monkeypatch, tmp_path)
    t = 2461150.3
    ra, dec = _truth_radec(himalia, t, "G96")
    res = skycheck.check_field(ra, dec, t, radius_arcmin=5, obscode="G96", refresh=False)
    assert [(o["designation"], o["name"], o["kind"]) for o in res.objects] \
        == [("Jupiter 6", "Himalia", "satellite")]
    assert res.objects[0]["separation"] < 0.05                     # arcsec
    assert 13 < res.objects[0]["mag"] < 17
    assert res.catalogue["satellites"] == 2
    off = skycheck.check_field(ra, dec, t, radius_arcmin=5, obscode="G96", refresh=False,
                               satellites=False)
    assert off.objects == [] and off.catalogue["satellites"] == 0


def test_a_satellite_tracklet_is_identified_also_outside_the_stored_days(monkeypatch, tmp_path):
    skycheck, himalia = _cached_elements(monkeypatch, tmp_path)
    # inside the stored days; years before (days stored around the times); and years before
    # with no stored days there (integrated from the elements' epoch)
    for t0, span in ((2461150.30, 1500.0), (2459000.30, 1500.0), (2459000.30, -1.0)):
        monkeypatch.setattr(natsat, "MAX_WINDOW_DAYS", span)
        monkeypatch.setattr(natsat, "_CACHE", {})
        recs = []
        for t in (t0, t0 + 0.02, t0 + 0.04):
            ra, dec = _truth_radec(himalia, t, "F51")
            recs.append({"jd_utc": t, "ra_deg": ra, "dec_deg": dec, "obscode": "F51",
                         "designation": "trk1"})
        res = skycheck.identify(recs, refresh=False)
        assert len(res) == 1 and res[0].identification == "Jupiter 6"
        assert res[0].candidates[0]["mean_offset"] < 0.05
        assert skycheck.identify(recs, refresh=False, satellites=False)[0].identification is None


def test_without_elements_the_check_runs_without_satellites(monkeypatch, tmp_path):
    import pyroorb.skycheck as skycheck
    calls = []
    monkeypatch.setattr(natsat, "cache_path", lambda: tmp_path / "none.txt")
    monkeypatch.setattr(natsat, "fetch", lambda *a, **kw: calls.append(1) and 1 / 0)
    monkeypatch.setattr(natsat, "_FETCH", {"failed": 0.0})
    assert skycheck._natsat_catalogue([2461150.3], True) is None
    assert skycheck._natsat_catalogue([2461150.3], True) is None
    assert len(calls) == 1                      # a failed fetch is not tried again at once
    assert skycheck._natsat_catalogue([2461150.3], True, refresh=False) is None


def test_satellites_are_checked_unless_declined():
    import inspect
    import pyroorb
    import pyroorb.skycheck as skycheck
    for f in (skycheck.check_field, skycheck.identify, pyroorb.check_field,
              pyroorb.identify_tracklets):
        assert inspect.signature(f).parameters["satellites"].default is True


SHORT_ARC = ("    SK23S360 K25BL 2460533.83283 193.14338 348.02244 164.42842 0.2764258 "
             "0.1087330 06 16.78     63     9 Ale MPC186640 K238F-K23AH  0.12 M-v 3El")


def test_a_short_arc_orbit_is_trusted_only_near_its_observations():
    long_arc, short = natsat.parse_line(HIMALIA), natsat.parse_line(SHORT_ARC)
    assert natsat.trusted_span(long_arc) == (-math.inf, math.inf)
    assert 1200 < natsat.period_days(short) < 1300 and short["arc_days"] == 63
    lo, hi = natsat.trusted_span(short)
    first, last = short["first"], short["last"]                    # 2023 Aug. 15, Oct. 17
    assert (first, last) == (2460171.5, 2460234.5)
    assert (lo, hi) == (first - 63.0, last + 63.0)
    assert natsat.trusted_span(dict(short, first=None)) == (math.inf, -math.inf)


def test_an_uncertain_satellite_is_listed_but_never_the_identification(monkeypatch, tmp_path):
    skycheck, himalia = _cached_elements(monkeypatch, tmp_path)
    t0 = 2461150.30
    recs = []
    for t in (t0, t0 + 0.02, t0 + 0.04):
        ra, dec = _truth_radec(himalia, t, "F51")
        recs.append({"jd_utc": t, "ra_deg": ra, "dec_deg": dec, "obscode": "F51",
                     "designation": "trk1"})
    monkeypatch.setattr(natsat, "trusted_span", lambda sat: (t0 - 500.0, t0 - 100.0))
    res = skycheck.identify(recs, refresh=False)[0]
    assert res.identification is None and not res.ambiguous
    best = res.candidates[0]
    assert best["designation"] == "Jupiter 6" and best["orbit_uncertain"] and not best["match"]
    assert best["mean_offset"] < 0.05 and "orbit uncertain" in res.table()
    ra, dec = _truth_radec(himalia, t0, "G96")
    field = skycheck.check_field(ra, dec, t0, radius_arcmin=5, obscode="G96", refresh=False)
    assert field.objects[0]["orbit_uncertain"] and "orbit uncertain" in field.table()
    monkeypatch.setattr(natsat, "trusted_span", lambda sat: (t0 - 500.0, t0 + 100.0))
    monkeypatch.setattr(natsat, "_CACHE", {})
    assert skycheck.identify(recs, refresh=False)[0].identification == "Jupiter 6"


def test_every_listed_form_has_a_readable_designation():
    assert natsat.designation(natsat.parse_line(HIMALIA)) == "Jupiter 6"
    assert natsat.designation(natsat.parse_line(PROVISIONAL)) == "S/2021 N 1"
