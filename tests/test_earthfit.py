"""Earth is an explicit start. All directions below are generated offline."""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.coordinates import angular_separation
from astropy.time import Time

import pyroorb
from pyroorb import constraint, earthfit, planetocentric as pc
from pyroorb.obs_sources import load_obscodes, observer_positions_batch
from pyroorb.products import AU_KM

fa = pytest.importorskip("pyroorb.force_assist")
needs_de440 = pytest.mark.skipif(not Path(fa.PLANETS_PATH).exists(), reason="needs DE440")
EPOCH = 2460000.5


def _observe(radius):
    state = pc.planet_helio_state("earth", EPOCH)
    state[0] += radius / AU_KM
    speed = math.sqrt(pc.planet_gm("earth") * AU_KM / radius)
    state[3:] += np.array([0., 0.8, 0.6]) * speed
    jd = np.array([EPOCH + d + dt for d in (0., .14, .28) for dt in (0., .007, .013, .023)])
    times = Time(jd, format="jd", scale="utc").tdb.jd
    codes = load_obscodes()
    robs = observer_positions_batch(jd, ["568"] * len(jd), codes)
    sky = np.array(fa.predict_radec_batch(fa.build_base_sim(EPOCH), EPOCH, state, times, robs))
    sky += np.random.default_rng(5).normal(0., .1/3600, sky.shape)
    return [dict(jd_utc=jd0, ra_deg=ra, dec_deg=dec, obscode="568", designation="Test",
                 packed="Test", mag=16., band="r", mag_sigma=None)
            for jd0, (ra, dec) in zip(jd, sky)], codes


def test_triples_use_three_different_epochs_and_original_indices():
    t = np.array([.02, .01, .01, .07, .3])
    triples = earthfit._triples(t)
    assert triples and all(t[i] < t[j] < t[k] and t[k] - t[i] <= earthfit.MAX_SPAN
                           for i, j, k in triples)
    assert not earthfit._triples(np.array([1., 1., 1., 1.]))


def test_inside_earth_at_a_measurement_or_epoch(monkeypatch):
    monkeypatch.setattr(pc, "planet_helio_state", lambda *a: np.zeros(6))
    monkeypatch.setattr(pc, "hill_radius_au", lambda *a: .01)
    here = np.array([42000., 0., 0., 0., 0., 0.]) / AU_KM
    points = np.array([here[:3], here[:3]])
    earthfit.check_positions(here, EPOCH, points, [EPOCH, EPOCH + .1])
    with pytest.raises(ValueError, match="geocentric"):
        earthfit.check_positions(here / 10, EPOCH, points, [EPOCH, EPOCH + .1])
    with pytest.raises(ValueError, match="geocentric"):
        earthfit.check_positions(np.r_[here[:3], np.nan, 0., 0.], EPOCH, points, [EPOCH]*2)
    with pytest.raises(ValueError, match="near-Earth"):
        earthfit.check_positions(here, EPOCH, points * 100., [EPOCH]*2)
    points[1] /= 10
    with pytest.raises(ValueError, match="geocentric"):
        earthfit.check_positions(here, EPOCH, points, [EPOCH, EPOCH + .1])


def test_scale_is_geocentric_also_with_a_seventh_parameter(monkeypatch):
    earth = np.array([1., 0., 0., 0., .017, 0.])
    monkeypatch.setattr(pc, "planet_helio_state", lambda *a: earth)
    state = np.r_[earth + np.array([.001, 0., 0., 0., .001, 0.]), 0.]
    cov = np.eye(7) * 1e-18
    fit = SimpleNamespace(center="earth", epoch_tdb=EPOCH, state=lambda: state,
                          covariance_matrix=lambda _: cov, arc_length_days=lambda: .1,
                          n_oppositions=lambda: 1)
    assert constraint.assess(fit) is None
    cov[0, 0] = 1e-6
    assert constraint.assess(fit)["s_max"] == pytest.approx(1.)


@needs_de440
@pytest.mark.parametrize("radius", [42000., 185000.])
def test_earth_start_predicts_unused_directions(radius):
    obs, codes = _observe(radius)
    f = pyroorb.fit_orbit(obs[:-4], obscodes=codes, center="earth")
    assert f.center == "earth" and f.iod_method == "planet:earth" and not f.center_held
    assert f.is_determined and f.n_observations() == 8
    assert f.rms_residual() < .3
    times = np.array([o["jd_utc"] for o in obs[-4:]])
    stations = observer_positions_batch(times, ["568"] * 4, codes)
    sky = fa.predict_radec_batch(None, f.epoch_tdb, f.state(),
                                 Time(times, format="jd", scale="utc").tdb.jd, stations)
    truth = np.array([(o["ra_deg"], o["dec_deg"]) for o in obs[-4:]])
    errors = angular_separation(*np.radians(sky).T, *np.radians(truth).T)
    assert np.max(np.degrees(errors)) * 3600 < 3.
