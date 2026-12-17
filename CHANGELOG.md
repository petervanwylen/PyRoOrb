# Changelog

PyRoOrb follows semantic versioning from 1.0.0; until then the 0.9.x releases may still
change the Python API. 0.9.1 is the first release on PyPI.

## 0.9.5 - 2026-12-17

- A comet model with a perihelion offset, `comet_dt` (A1, A2, A3 and DT in days, positive when the
  activity peaks after perihelion). It is fitted only when asked for by name (`nongrav="comet_dt"`,
  `--nongrav comet_dt`, the web page's menu), never chosen automatically.
- Comets keep more of their apparitions: the last rejection is scaled by the orbit's own rms, and
  is kept only when the orbit then holds the observations better.
- An asteroid's transverse force more than 10 times what the Yarkovsky effect can give a body of its
  size is fitted under the comet law (`comet_a2`) unless 1/r² fits better.
- More asteroids get their Yarkovsky force: the quick screen before discovery no longer keeps an
  object from the 3-sigma test when a linear version of that test predicts a detection (2013 CA88,
  2018 UX1, 523801, 523950). A detection under 4 sigma is labelled marginal.
- The extra starting points and the final polish of non-gravitational fits are gone: with the corrected
  Jacobian steps they changed nothing. `PYROORB_NG_RESCUE` and `PYROORB_NG_POLISH` no longer exist.
- Fixed: the web page could not restore the session of some comets (47P, 61P).
- A hand-kept list of objects whose non-gravitational model is fixed in advance instead of
  discovered (`pyroorb.fixedmodels`). It holds two: 2016 GW221 is fitted with
  `comet3` (A1, A2, A3), which keeps 232 of its 234 observations where the discovered
  Yarkovsky model kept 229, and (433) Eros with gravity alone. `nongrav="none"` and a named model still win.
- Sky check: a natural satellite whose orbit rests on less than one revolution of
  observations (75 of the MPC's 393) is reliable only near them. Farther than one arc length
  from its observed arc it is still listed, with `orbit_uncertain`, and is never given as a
  tracklet's identification.
- The sky check's quick-pass margin is measured on every catalogue orbit, in three classes: an
  orbit clear of the Earth and of Jupiter (94% of the catalogue) has its own, 15 times
  tighter, table out to five years from the epoch; one reaching the giant planets is measured
  to 1100 days, one reaching the Earth to 450, and each is always integrated beyond (the old
  extrapolation was not a bound).
- Fixed: the sky check could list an object at the exact antipode of a field as inside it
  (dates outside the near-Earth ephemeris window).
- Pluto is no longer refused. It is a mass of the DE440 ephemeris, so nothing is fitted:
  asked for Pluto (by name, number, `1930 BM`, or observations that carry its number),
  `fit_orbit`, the command line and the web page deliver DE440's own orbit (the Pluto system
  barycentre) with the observations' residuals against it. The orbit has no uncertainty and no
  step refits it (`FittedOrbit.ephemeris_body`, `pyroorb.ephembody`); ephemerides, propagation
  and a change of epoch read the ephemeris. `guards.PlutoBanError` is gone.
- Fixed: the sky check placed (134340) Pluto by integrating its catalogue orbit, which the
  integrator's own Pluto throws (34' off after half a year: a field on Pluto did not list
  it). Its position is now read from DE440.
- Asteroids: a transverse force A2 is also kept at 3 sigma when it is no more than the Yarkovsky
  effect can give a body of that size; one too strong for its size is not called Yarkovsky. Every
  fit uses finer Jacobian steps, so some orbits end lower than before.
- Comets: the models A1 alone and A2 alone compete, and a richer model must earn its terms over
  the best simpler one.
- An orbit about a giant planet is searched for there (`center=`, `--center`, the web page's
  "orbit about" menu, or a satellite's own designation). On an arc too short to measure it the
  orbit is held near the planet: shown with a note, not reported as determined
  (`fit.is_determined`), and left out of MPC identification documents. The web page draws a
  satellite's path about its planet, and the exports can be centred on the planet.
- ITF search: a find grown from one or two nights is judged by how many unrelated tracklets would
  fit as well by chance, instead of by the length of its arc, so more true links come without a
  chimera warning. A document names each tracklet by its database trksub, not by columns 6-12 of
  its line; one whose name is not found is never sent automatically.
- Identification checks: an identification with exceptions can be submitted for a NEO or an object
  on the NEOCP.
- The range profile of a single tracklet takes about a quarter of the time.
- Web page: the object box takes up to 25 designations; the O-C plot's range can be locked or typed;
  a restored session is a full copy of its fit (station sigmas, perturber field and radar were lost).

## 0.9.4 - 2026-12-04

- The orbit uncertainty PyRoOrb reports (covariance, element sigmas, the +/- of a
  non-gravitational coefficient, ephemeris uncertainty, exports) is computed from observation
  errors loosened where the data show them understated:
  every sigma is scaled by the fit's own rejection rate, and a comet (a comet designation, or
  an orbit with T_J < 2 or e >= 1) takes a measured photocentre term in quadrature
  (`pyroorb.delivered`). It is never smaller than the fit's own covariance; the orbit, the
  weights, the rejections and the normalised residuals are unchanged.
- The perihelion time is the passage nearest the epoch, not the last one before it.
- Web page: a multi-opposition orbit is shown at today's epoch (elements, class, MOID, U, the
  3D orbit and the orbit exports), a single opposition keeps its in-arc epoch; a fit that
  expired on the server is re-fitted from the observations the page kept, so added ones are
  not dropped; the MPC number and name label never holds a fit up.
- Fits: a discovered non-gravitational orbit is polished once at the end (same model, same
  observations, the better one kept); a fitted A3 more than 3x A1 carries an advisory; a
  comet extension anchors on its dominant apparition; a non-gravitational delivery's metadata
  comes from its re-bound force model; a refit refuses a named asteroid perturber field on a
  fit solved without ASSIST.
- Designations: one central converter handles every form (`packing.pack_any`, `unpack_any`,
  `is_packed`), old-style provisionals such as `A910 TF` included. Comet fragments (73P-C and
  the like) are found under their own designation, and a fragment the MPC answers empty for
  is reported as such.
- ITF search: one opposition passes the profile on 5 nights and then meets the chimera rule;
  a lone night that is a chi2 standout is shown past the rival count; a collapsed
  (one-variant) LOV fan always runs, so no tracklet is lost to it; LOV refinement no longer
  drops a whole batch on one off-grid candidate and reports the candidates it left unmeasured.
- Ephemeris: a minimum-elongation cut; a hidden run is marked with a gap line.
- Identification checks: a lone dropped detection is never listed as an except: line.
- The sky check names natural satellites: the outer irregular satellites of Jupiter, Saturn,
  Uranus and Neptune (about 390, from the MPC's Natural Satellites Ephemeris Service) are
  checked by default in `check_field` / `identify_tracklets`, `pyroorb-skycheck` and the web
  page (`satellites=False`, `--no-satellites` or the page's box leaves them out). The regular
  moons are not covered. The designation converter reads and writes numbered satellites
  (`Neptune 2` / `Neptune II` <-> `N002S`).
- Windows: an atomic file replace onto a file another reader or writer is busy with is
  retried for up to 2 s instead of failing with PermissionError.

## 0.9.3 - 2026-11-24

0.9.2 was prepared but never published to PyPI: 0.9.3 is the next release after 0.9.1 and
also carries everything listed under 0.9.2 below.

- New: an ITF search from a single tracklet. When the seed fixes no distance (one night, or
  an arc whose own fit leaves the distance open), statistical ranging over a bound
  (log rho, rhodot) family finds candidate tracklets, and the regular ITF search then runs
  from the linked arc. Every such link is judged by one chimera rule, by night count (a
  2-3 night guard; the link scorers at 3 nights and beyond; a 4+ night link no scorer can
  judge is reported unjudged) and shown with its warnings; the hand-off never submits by
  itself. ITF tracklets can be fetched by their trksub; an ambiguous trksub asks which one.
- New: the mislinkage (chimera) score of 3-5 night single-opposition arcs
  (`pyroorb.mislink`), also the built-in ITF link scorer. It is evaluated in numpy, so it
  works on every install, and it refuses a model file its `model.meta.json` does not describe.
- The ITF extra installs `xgboost-cpu` (the same library, without NVIDIA's ~400 MB GPU
  library) everywhere but macOS, where `xgboost` has no GPU part: about 80 MB in all, not
  about 500. `install.sh` and `install.ps1` replace a full `xgboost` already installed.
- Fits: the asteroid-perturber screen keeps radar observations, and its label names the field
  that actually ran; a refit with non-gravitational parameters keeps the requested perturbers;
  a re-anchored orbit keeps its force model; a single-apparition fit that converged in a wrong
  basin is audited and moved to a better one (`PYROORB_BASIN_AUDIT=0` turns this off); a far
  bridge that failed is not tried again within one fit; the initial-orbit re-rank judges a
  corrected basin on its fit, bound or not, and no longer refuses distant comets and TNOs; the
  fit banner flags nights that sit coherently off the orbit ("this orbit has problems").
- Identification checks judge a link only on what it adds to each body's own record: a concern
  that record already has never blocks the link, a 'y' carries no except: line and a 'y2'
  carries at least one, a body is identified by its number whatever label its lines carry, and
  when a body's own record cannot be fitted alone the verdict is 'unknown' (shown, not sent)
  only if that answer could have changed it. A web fit whose time runs out inside the check
  keeps its fit.
- The sky check's reach is the caller's: `max_days=` of `check_field` / `identify_tracklets`
  (default: no limit).

## 0.9.2 - 2026-11-15 (never published; included in 0.9.3)

- New: a sky check, MPChecker-style. `pyroorb.check_field(ra, dec, time, obscode=...)` lists
  every catalogued asteroid and comet (and, for recent times, every NEO Confirmation Page
  object) within a radius of a position, with offsets, magnitude and motion;
  `pyroorb.identify_tracklets(observations)` groups astrometry into tracklets and names the
  known object each one is, checking all of a tracklet's positions and its motion. Also
  `pyroorb-skycheck field|identify|update` and a "Sky check" web page. The orbits are the
  MPC's own files, downloaded and refreshed daily (~90 MB the first time); positions come from
  numerical integration of the orbits near the field and are best within a year of the
  catalogue's epoch. On 18,249 published tracklets from 11 stations over a year, none was
  identified as the wrong object.
- Fixed: an ASSIST built against a different REBOUND than the one installed (REBOUND already
  present in an older release when `pip` built ASSIST, a later `pip install -U rebound`, a
  cached ASSIST wheel under `uv`) made the first fit return an unchanged state and then abort
  the process with no traceback. PyRoOrb now runs a 0.3 s test integration in a child process
  once per installed pair and, on a mismatch, raises `pyroorb.abi_check.AssistMismatchError`
  with the rebuild command (docs/INSTALL.md). `PYROORB_SKIP_ABI_CHECK=1` turns it off.
- `ephemeris` raises `ValueError` for a `stop` before `start`, a non-positive `step`, and a
  station code that is not in the table (it used to answer with the geocentre, or crash with an
  `IndexError`); give `observer=` for a position that has no code. A code that is merely newer
  than the bundled table triggers one validated re-fetch of the MPC's table first, never for an
  `obscodes=` you supplied.
- The MPC's station table is now requested at most once every 4 hours per machine, across
  processes (the time of the last request, failures included, is kept beside the cached table;
  it was once per process per hour), so a script started anew for every object cannot hammer
  the MPC.
- `fetch_observations` raises `pyroorb.FetchError` (a `RuntimeError`); its progress and failure
  notes go to the `pyroorb.fetch` logger, not stdout (the `pyroorb`, `pyroorb-web` and
  `pyroorb-itf` commands still print them on stdout, as before; in a notebook or script,
  `logging.basicConfig(level="INFO")` shows them), and unclosed `HTTPError` responses no
  longer raise a `ResourceWarning`.
- Observations from before 1959-12-31 (433 Eros has thousands of plates from the 1890s) no
  longer produce ERFA's "dubious year" warning: their UTC Julian date is plain calendar
  arithmetic, bit-identical to astropy's. The same warning for dates after ~2029, where leap
  seconds are unknowable, is still shown.
- `FittedOrbit.semimajor_axis`, `eccentricity`, `state_vector` and `geocentric_range` are
  documented; `os` and `warnings` no longer appear in the `pyroorb` namespace;
  `load_obscodes` leaves `__all__` (`pyroorb.obscodes()` is the documented spelling).
- Docs: INSTALL.md, ITF_SETUP.md and the README install from PyPI; README notebook list and
  the `fit.epoch_iso()` comment corrected.
- The install scripts put the PyRoOrb commands on PATH: `pyroorb`, `pyroorb-web`,
  `pyroorb-itf` and `pyroorb-fetch-data` run from any folder in a new terminal, with no
  `activate` step (that is now needed only to use PyRoOrb from your own Python). They are
  linked (copied, on Windows) into `~/.local/bin`, the folder uv installs itself into; on
  Windows the script adds that folder to the user PATH when it is missing.
- `install.sh --uninstall` and `install.ps1 -Uninstall` remove what the script made: those
  commands (and the PATH entry it added), `.venv`, the PyRoOrb folder when the script
  downloaded it and it holds no files of yours, and the reference tables and caches
  (`--keep-data` / `-KeepData` keeps them). uv, Python, the compiler and git stay.
- docs/INSTALL.md: an Uninstall section for every install route; the Windows pip route now
  installs PyRoOrb from PyPI, after the ASSIST fork (a bare `pip install pyroorb` fails there,
  building the PyPI ASSIST).

## 0.9.1 - 2026-11-03

- Windows: PyRoOrb runs natively on 64-bit Windows with Python 3.11-3.12 (REBOUND 4 has
  Windows wheels up to 3.12), installed by `install.ps1`, the PowerShell counterpart of
  `install.sh` (docs/INSTALL.md#windows). Until an ASSIST release on PyPI builds on Windows,
  ASSIST comes from a fork with native Windows support, pinned to a commit. CI runs the offline
  suite and the installer on Windows.
- Fixed: text files were read and written in the locale's encoding, which is cp1252 on Windows,
  so a cached MPC answer, an ADES file or the web UI's page with a non-ASCII character could not
  be read there; every text file is now UTF-8. The commands' output is UTF-8 too: on Windows a
  `pyroorb` run with its output in a pipe or a file (a batch child, a log) raised
  UnicodeEncodeError on the first sigma sign, after the fit had finished.
- Fixed: the web fit cache's refusal to live on a persistent volume compared paths by a "/"
  prefix, which never matches a Windows path.

- Fixed: planetocentric elements and sigmas (`osculating_elements(center=...)`, the satellite
  detection and report) took the planet from astropy's built-in ephemeris, ~80,000 km from
  DE440 at Jupiter; they now use DE440, the ephemeris the fit integrates in (the built-in one
  remains the fallback without the DE440 file).
- `ephemeris(..., observer=[x, y, z])`: the observer's geocentric equatorial position (au)
  in place of the station's, one vector or one per epoch. This is how a space telescope is
  placed (the vector an observation carries as `sat_pos_au`); an ephemeris for C57 (TESS)
  by code alone was ~800" off.
- `body_states(body, times)`: heliocentric states of the Sun, planets, Moon, Pluto and the 16
  asteroid perturbers, from the ephemerides PyRoOrb integrates in; `close_approaches` (and an
  ensemble's) accept Pluto and those asteroids as bodies. `ref` (the publication reference) is a
  supported observation-record key. Notebooks 04, 11 and 12 now use only the public API.

- Removed `fit_orbit(force=...)` from the Python API. The experimental brute-force linker can
  drive two different objects into one clean-looking orbit, so it is not something to build
  on; the command line's `pyroorb --force` keeps it.

- Fixed: an orbit polished with the 16 asteroid perturbers (`--asteroids`, the web UI's toggle
  and its automatic main-belt polish) had its ephemeris computed with the planets only, so the
  prediction did not follow its own orbit (a polished (197) Arete: 0.08-0.38", 7-25 times its
  own 1-sigma). Every prediction now uses the force model the orbit was fitted in, whatever
  the process-wide switch says when it is called. Planets-only fits are unchanged.

- Fixed: `fit.force_model` after the automatic asteroid polish (and the perturber toggle).
  The polished orbit carried `asteroids=True` under the gravity label it started from,
  "ASSIST(DE440+GR)"; it now reads "ASSIST(DE440+GR+16ast)" (or "+15ast, excl. ..." for
  one of the 16 perturbers), and a toggle back to gravity relabels the other way.
- Fixed: the ephemeris uncertainty ellipse through a deep planetary encounter. Its Jacobian
  used the fitter's fixed step, which went non-linear at Apophis's 2029 pass (1-sigma 265"
  at closest approach, against 3.7" from 300 sampled orbits); the step is now capped at 0.01
  sigma per axis. Orbits whose uncertainty exceeds the old step are unchanged exactly.

- API reference (`docs/`, Sphinx + numpydoc): the supported functions and `FittedOrbit`
  members in stable and provisional tiers, and one page of conventions (units, frames, time
  scales: the orbit's epoch is TDB, input times UTC).
- `pyroorb.load_settings()`: load the `.env` settings file (was internal `envfile`).
- `fit_orbit(..., nongrav="auto"|"none", center=, detect_satellite=, mpc_seed=)`: the
  gravity-only comparison fit, planetary satellites, and the published-orbit start the
  command line uses. Defaults unchanged.
- `Observations.select(start, stop, stations=, exclude_stations=, radar=)`, and a documented
  set of supported observation-record keys.
- `pyroorb.digest2_scores(observations, per_tracklet=False)`: digest2 class scores with no fit.
- `FittedOrbit.covariance_matrix` refuses a `frame` other than "elements" or "state" (any
  other value used to return the state covariance).
- Forced non-gravitational models: `fit_orbit(..., nongrav="comet2" | "yarkovsky" | ...)`.
- `asteroid_perturbers()`: the 16 asteroid perturbers for every fit, or for a `with` block.
- Dynamics in the fit's own force model, with linear uncertainty: `propagate` (state and
  covariance at any time), `osculating_elements` (of any state, heliocentric or
  planetocentric), `close_approaches` (planets and the Moon: time, distance, relative speed,
  1-sigma; matches JPL's close-approach data for 2024 MK to 7 ms and 84 m).
- Radar: `radar_residuals` (any orbit against any radar list) and `radar_prediction`
  (delay and Doppler with 1-sigma, for planning).
- Ensembles: `sample_orbits(fit, n, method="covariance" | "lov" | "sr")` returns an
  `OrbitEnsemble` to propagate, turn into elements and percentiles, project onto the sky
  (`sky_positions`) and scan for close approaches; covariance clones carry their own
  non-gravitational coefficients.
- Short arcs: `range_posterior` (the range profile as a distance distribution, with or
  without the population prior) and `most_probable_orbit`; new notebook 11 measures the
  prior on 24 tracklets against JPL.
- The notebooks use the public API wherever it exists; cells that still need an internal
  module are marked.

## 0.9.0 — first public release (GitHub)

- Orbit determination from ADES or MPC 80-column astrometry: initial orbits,
  arc extension and linking across apparitions, outlier rejection, differential correction
  over REBOUND/ASSIST (DE440 + GR), EFCC18 debiasing, non-gravitational parameters,
  radar astrometry, covariance and Monte-Carlo uncertainties.
- Products: elements and covariance, ephemerides with uncertainty, MOID / class / U,
  H and G, impact and keyhole reports (experimental), exports to MPCORB, SOF, eight-line
  elements and find_orb's covar.json.
- Python API: `read_observations`, `fetch_observations`, `fit_orbit` (flags an undetermined
  orbit with `UndeterminedOrbitWarning`), `ephemeris`, `export`.
- Command line: `pyroorb`, `pyroorb-web` (the web UI), `pyroorb-itf` (ITF search; needs your
  own SBN database), `pyroorb-fetch-data`.
- The MPC station table ships with the package; downloads are cached briefly and the cache
  is capped.
