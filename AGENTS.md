# AGENTS.md — rules of the PyRoOrb engine

Guidance for anyone (person or coding agent) changing PyRoOrb. Each rule is one line naming
the symbol to read; the code beside it states the measured reason. Change a rule's behaviour
only with a measurement, and update its line here when you do.

## Layout (`src/pyroorb/`)

- `fit_object.py` — orchestration, combined objects, `FittedOrbit`; `cli.py` — the command line.
  `ephembody.py` — the orbit of an object that is a body of the ephemeris (Pluto): DE440, not a fit.
- `centering.py` — which body an orbit is about: a named or detected planet, and the fit that
  follows; `satfit.py` — the search about a planet; `ngscreen.py` — the screens before
  asteroid nongrav discovery; `ngdiscover.py` — which nongrav model, if any: comet and asteroid
  discovery, its verification, polish and comet record; `yarkovsky.py` — the second asteroid
  test (3 sigma, size-checked); `lagforce.py` — the comet force with a perihelion offset DT.
- `fixedmodels.py` — the hand-kept list of objects whose nongrav model is fixed in advance.
- `iod.py` — start-arc selection + Gauss/Väisälä/Herget IOD; `basinaudit.py` — the post-fit
  wrong-basin audit of a single-apparition fit.
- `arc_extend.py` — extension, outlier rejection, cluster activation, single-night dropping.
- `forward_model.py` / `force_assist.py` — rebound 8-planet and ASSIST (DE440+GR) propagators + batch sweeps.
  `perturbers.py` — the field (the 16 + extra bodies, `Field`) and the screen that fills it;
  `perturber_kernel.py` — its 343-body 1900-2100 kernel (the 16: 1800-2200), SHIPPED in the package
  (`perturbers.BUNDLED_KERNEL`, `src/pyroorb/data/`, SHA-256 `KERNEL_SHA256` tested; its position
  table goes to the cache, never the package), rebuilt from JPL's sb441-n373 by `build`; the comment area names
  PyRoOrb as producer of a modified, non-JPL kernel (NAIF modified-kernel rules, JPL data-use policy).
- `weights.py` / `debias.py` / `photometry.py` / `hazard.py` — σ, EFCC18 debias, H/band, MOID/class/U.
  `healpix.py` — numpy HEALPix (pixel lookup + inclusive NESTED disc), byte-identical to healpy.
- `hyperbolic.py`, `boundbridge.py`, `nightmodel.py` — the unbound-orbit gate.
- `constraint.py`, `rangescan.py`, `popprior.py`, `d2score.py` + `digest2/` — determinacy, range profile, population prior (display and where ITF looks, never a decision), digest2.
- `radar.py`, `impact.py` / `bplane.py` / `keyholes.py`, `egress.py` — radar, impact products, export formats.
- `products.py` / `ensemble.py` — the public propagation, close-approach, radar-prediction and
  orbit-ensemble products (implementations behind `__init__.py`).
- `obs_sources.py`, `ades.py`, `obs80.py`, `sbn_obs.py` — observation fetch, parsing, the fetch cache.
- `datadirs.py` — where files live (per-user cache, reference tables); `localstore.py` —
  `LOCAL_PERSISTENT_FOLDER`, the one setting for restart-surviving storage.
- `mpcorb.py` — cached MPCORB + `sample_asteroids(n, …)` filtered random sampler.
- `skycheck/` — the sky check (MPChecker-style): `catalogue.py` (MPCORB + comets in perihelion
  form, memory-mapped, versioned builds), `conic.py` (vectorised universal-variable two-body),
  `check.py` (quick pass + ASSIST precise pass), `neocp.py`, `natsat.py` (the giant planets'
  outer irregular satellites), `webaddon.py` (`/skycheck`),
  `pyroorb-skycheck`; public as `check_field` / `identify_tracklets`.
- `itf/` — ITF search (seed fit → corridor → candidates from `itf.itf_tracklets` → ML-ranked
  trial linkages → recursion → gates → MPC identification JSON, dry-run by default). Needs your
  own SBN database. `pyroorb-itf` / `python -m pyroorb.itf`; see `itf/README.md`.
- `web/` — server, fit pool, ITF jobs, static UI, add-ons (`web/README.md`).
- `__init__.py` — the supported Python API (`load_settings`, `read_observations`,
  `fetch_observations`, `Observations.select`, `fit_orbit`, `refit` (a fixed observation set and force model, no rejection: the web include/exclude re-solve), `asteroid_perturbers`, `ephemeris`,
  `export`, `digest2_scores`, and the wrappers over `products.py` -- `propagate`,
  `osculating_elements`, `close_approaches`, `radar_residuals`, `radar_prediction`: the fit's
  own force model, linear sigma from one sweep over the state AND any free A coefficients
  (`ephemerides.linear_parameters`, also the ephemeris ellipse) -- and over `ensemble.py` --
  `sample_orbits`/`OrbitEnsemble`, `range_posterior`, `most_probable_orbit`).
  `docs/api.rst` lists it with the supported `FittedOrbit` members
  (stable / provisional); `tests/test_public_api.py` fails on an exported or listed name
  without a docstring, and on a notebook cell importing an internal module unmarked.
  Everything else is internal. New public options are spellings of engine arguments whose
  defaults call the engine exactly as before under `perturbers="off"`
  (`test_fit_options_reach_the_engine_unchanged`); with the screen on (`"auto"`, `"all"`, the
  default) the engine fits gravity, `refine_perturbers` settles the field, and nongrav discovery
  runs after it (`ngdiscover.discover_nongrav_after_field`; see the order rule below).

## Testing

From the repo root (`./install.sh --extras itf,dev`, or `uv pip install -e ".[itf,dev]"`): `pytest -m "not slow"` (the fast loop),
`pytest -n 4` (everything offline: the root `conftest.py` blocks the network and uses an empty
cache; the goldens need the asteroid kernel, `pyroorb-fetch-data --asteroids`), `--live` (network / SBN database), `--benchmark`. `tests/test_regression.py` pins each
fixture's fit; re-baseline with `tests/update_goldens.py --write`, add objects with
`tests/build_fixtures.py`. Comments and docstrings state the rule and its measured reason
(`tests/test_public_code_hygiene.py`).

## ITF rules in one line each

- **Submission needs two REQUESTED ids** (`n_requested`, `linkage.requested_primaries`);
  MPC refuses a lone id and an already-accepted DES=DES. Enforced at build
  (`build_linkage`) AND send (`linkage.short_link`).
- **One link builder, one document wrapper** (`build_linkage(fit=)`,
  `linkage.submission_document`); the `orbit` block rides in every link unless
  `constraint.assess` says undetermined. **No unsigned document exists**
  (`linkage.header_problem`, `AnonymousDocument`). **The MPC took it only on a 2xx**
  (`linkage.delivered`, asked by every sender): `submit_linkage` returns sent for any answer.
  A search that transmits (`--itf-submit`) judges each document by the chimera rule first and
  logs its warnings; they never stop the send.
- **Nothing submits a 0.6 (`possible`).** Rules that demote to 0.6: seed obs fit
  worse under the link (`warn_rms_factor`); a 1.75→3 confirmation that raised any
  warning (a seed degradation the seed's own extended opposition already carries
  excepted, `search._seed_opp_holds`); a partial pickup whose leftover tracklets misfit (`itf/pickup.py`, judged by
  `itf/mpcrules.py`, not our own gates); a comet/interstellar id (`linkage.comet_refusal`,
  column-aware); the MPC night rule (`mpcrules.submittable_nights`: 12 h apart = 2 nights);
  no anchor apparition (`anchor.anchor_problem`: one apparition with 3+ tracklets, and
  3+ nights unless a NEO, `anchor.is_neo`; also asked in the web re-judge);
  a single-opposition seed's new opposition the seed cannot vouch for
  (`search._new_opposition_unpredicted`: identification penalty past chi2_6 99.7% AND a
  warm leave-out `FittedOrbit.predict_without` p < 0.01, its noise station-floored as the
  penalty's is; `tests/test_itf_negative.py`).
- **A possible stays a possible through a web step** (`engine_api._pending_verdict`):
  only a GROWN obs set passing the search's own gate (`search.opp_profile_acceptable`)
  upgrades it; sole exception the opp-profile-only refusal after a re-solve
  (`search._thin_possible`, `promotable_on_step`).
- **After a Yarkovsky latch, trial fits hold the force fixed** (`fit_under_known_nongrav`,
  `SearchContext.nongrav_ref`): warm from the rescued orbit, no rediscovery; the rescue needs 2+
  apparitions (`_yarkovsky_retry`).
- **Two answers, consumer decides** (`ItfConfig.prefer`, `search._fuller_possible`): a LINKED
  linkage and a reviewable 0.6 linking strictly more both come back (`result.alternative`);
  inside the search the linkage always leads (`_pair`), `prefer` applies once at the end (`_choose`);
  `complete` default (CLIs, harness), `submittable` for every submitter (`--submit` and any automated sender); the web asks only when there are two (`itfchoice.js`).
- **One verdict for every linkage** (`search._judge`: `_assess` -> `_extension_check`);
  alternatives (`_repaired`, `_reduced_linkage`, the child) judged the same way. All seed
  tests live in `SeedCheck` (rule V; floor read as a measurement; one offending seed
  night dropped and priced, `_drop_seed_night`). Vouching (`_vouch`) accepts a tracklet
  the orbit does not move toward. What a repair earns rides on the `Assessment`.
- **Seed retention concedes a corroborated clip** (`search._corroborated_seed_clips`,
  `ItfConfig.seed_clip_corroboration`): seed obs on ONE seed night that an earlier trial sharing no
  UT date also clipped are not counted against `recurse_seed_retention` (a short seed bends to
  absorb a bad night; every correct extension then clips it). Every other clause and the verdict's
  clip ledger still apply.
- **Residual trends are diagnostics, not gates** (`itf/residual_trend.py`; withdrawn as a gate); they ARE review warnings in batch CSVs; the two-axis walk
  (`two_axis_trend`) is a search warning. Leave-out confirmation can demote a caution
  (`itf/leaveout.py`, never on 1.75→3); on 4+ oppositions a linked-night offset < 1.5" needs
  only the leave-out miss <= 1.5" (`leaveout.wide_arc_waiver`).
- **The object's own arc is data quality, not a link doubt** (`search._extension_check`): photometry is a
  caution only on a LINKED tracklet at >= 1.0 mag (`ItfConfig.warn_mag_linked_resid`, linked tracklets
  tested on their own), an offset night only on a linked night; the rest is a diagnostic
  (`OWN_DATA_NOTE`) that still withdraws a 1.75→3 confirmation (`ExtensionCheck.withdraws`).
- **Ranker = v4 only**; harness plants must not leak labels
  (`tests/test_itf_harness_leaks.py`). Continuous LOV refine (`itf/lov_refine.py`) runs
  ONLY after the whole fan failed — acting on it mid-scan causes wrong links; there its
  'unlikely' last-resort picks stay in the field and get trialled.
- **Fits ADES, administers OBS80** (`itf/obsreg.py` `AdesRegistry`; full band matters).
  The document names a tracklet by the DB `trksub` column, not cols 6-12 (`itf/tracknames.py`,
  `name_tracklets`, run by `build_linkage` itself: the caller's map, the fit's ADES trkSub, then
  the database). One nothing can name is recorded beside the JSON, never in it
  (`tracknames.Link.unnamed`; `restore` for a document read back from a file): `submit_linkage`
  refuses it, and only a person who saw the caution accepts it (`accept_printed_names`).
  A NEOCP line keeps its NEOCP id (its trkSub is the submitter's own label).
- **Memory**: `sweep_min_free_mb` 1000 scaled by `memory.sweep_floor_mb`; concurrent
  searches derived in `web/capacity.py` (`PYROORB_ITF_MAX_RUNNING`); slots released by
  worker liveness (`_itf_reap`). Capacity messages never join `warnings`.
- **One opposition passes the profile on spans, then nights, then the chimera rule**
  (`search.opp_profile_gate`, `ItfConfig.one_opp_clear_nights` 5 calendar nights;
  `search.one_opp_chimera_pass`, asked last and only of a consistent linkage the profile alone
  refuses, also by the web re-judge): a check that cannot run or cannot score never clears.
  Measured: admitted 1 of 45 published mislinkages and 34 of 370 random one-opposition arcs the
  old clauses refused; on real ITF links the night count is no chimera evidence.
- **Corridor cap `max_uncert_deg` 40 deg** (measured; was an arbitrary 19.44); the carry pool ranks a re-swept tracklet by its fresh score (`_carried_pool`).
- **A seed at U >= 9 scans the population's orbit first** (`lov_variants.prior_variant`, `popprior.lov_weights`): one variant before the fan's union sweep; a link ends the search, a possible is kept against the fan's result, and the fan otherwise runs as it would have.
- **Flat field** (`search.flat_field`: best likely P < 0.15, linear corridor): 30 singles and barren-take backtracking at ANY depth, not only depth 0. A take reached by resuming after a barren one never restarts the no-progress clock (`TrialQueue.resumed`).
- **Terminal LOV fan** (`ItfConfig.terminal_fan`): a linear recursion ending on an orbit still at U >= `variant_corridor_U` scans the LOV fan from it, once per search, only from a take the vet calls reviewable (`_terminal_fan_due`), never inside a variant round (`SearchContext.terminal_fan_done`). A link the take's vet accepts is transmitted only if the fan does not supersede it (`_release_held`).
- **A collapsed terminal fan from a LINKED take CAN be skipped** (`ItfConfig.one_variant_fan="linked"`, `SearchContext.fan_from_linked`; default "always", every collapsed fan runs): measured, those from a LINKED take changed no verdict in 210 but added 3 tracklets, and no tracklet may be lost.
- **A single tracklet seeds the ITF by statistical ranging** (`itf/srsearch.py`, `sr_search`): seed + candidate attributable = a 2-dof test over a bound (log rho, rhodot) family, the seed's attributable from ONE night even when a short arc has two or three (`srsearch.seed_night`: a line through two nights missed by 2-40" under a 0.2"/day sigma and screened every true tracklet out; the other nights are judged by the engine fits, which pardon only what a 2+-night seed's own fit rejects, `srsearch._passes`); ranked with a vagueness term (a two-observation tracklet's loose rate fits anything) and a capped population prior (where to look only); a pair is accepted in RANKING order, never by lowest engine chi2/dof (6-8 obs vs 6 parameters fit anything), a triplet only at 6-dof chi2 <= `trip_chi2_max`; a proposal holding the seed's own detections is never fitted (`search.own_lines`, as the regular search's `own_detections`). It runs only when the seed fixes no distance (`srsearch.needs_sr`: one night, or a seed whose own fit `constraint.assess` calls unconstrained, at any length; a seed past `ROUTE_MAX_FIT_ARC_DAYS` is not fitted): on 80 real short seeds 49 already fixed one, and there the regular search linked 48/1/0 (correct/wrong/none) against SR's 43/2/4. Its link is a hypothesis: `sr_then_itf` hands it to the full ITF search (`sr_then_apparition`, bounded to the seed's apparition, is the NEOCP monitor's first step only), where the link rides in the SEED unjudged -- a sender must judge it: the web submits a find meeting the ITF-to-ITF minimums (`srsearch.itfitf_check` = `mpcrules.check`). A chimera rule warns on every linkage the ITF shows (`srsearch.chimera_warnings`, by night count, attached by the regular search to each answer, `search._attach_chimera_warnings`; a single-tracklet find or a NEOCP lead by `chimera_warnings_short_seed`, next rule, ONCE -- the search it seeds attaches none, `itf_search(chimera_check=False)`): 1-2 nights the 2-3 night chimera guard (arc caps 2 nights <= 4 d / 3 nights <= 15 d + a relaxed leave-out on every added tracklet), 3 nights the guard AND the link scorers, 4+ nights the link scorers alone; a scorer's objection to a single-tracklet find is asked again without the one seed observation the fit gains most from leaving out (`srsearch.set_aside_own`: it cleared 3 of 9 true links and none of 10 false) (`itf/linkscore.py`: optional judges found like web add-ons; a guard or scorer that cannot run, or a chimera check that fails, never objects but has not confirmed: a `srsearch.CHECK_NOT_RUN` warning on every surface, which a sender trusting links by default need not count, `srsearch.not_run`; a single-tracklet link at 4+ nights that no scorer can score and the chance count does not confirm is `srsearch.UNJUDGED`, a not-run warning). Measured on 95 hand-offs: at 4+ nights the guard kept 27/44 true linkages for one chimera the search's own gates let through. A chimera warning is a warning only: shown, acknowledged before a person submits, blocking only where any warning already blocks.
- **A find grown from a seed too short to vouch for anything is judged by the chance count**
  (`srsearch.short_seed_warnings`, `chance_matches`): each linked night, and the seed, is left out of
  the WHOLE linkage; area of the prediction ellipse through it x 20 ITF tracklets per deg2 and night x
  days searched x the fraction of ITF tracklets with as high a digest2 NEO score = the unrelated
  tracklets expected to fit as well. Under 0.1 confirms; under 1 needs the link scorers' stricter bar
  (mislinkage < 0.01); a tracklet over 5 sigma from its prediction misses. No arc cap, no arcsecond limit,
  and the first link is never judged without the tracklets found after it. At 3+ nights the scorers'
  ordinary objection stands; at 4+ nights a find no regular search grew is the scorers' alone. Measured
  on single-tracklet searches with and without the object in the index: no foreign pair counted under
  100, and none of the foreign links is cleared.
- Faint cut `ItfConfig.mag_limit` 23.5 (`--mag-limit`/`--thorough`); UI fetches defaults
  from `/api/itf_defaults`, never hard-codes them. The DEFAULT is deepened per object to
  1 mag past its brightest predicted V since 1995 (`ephem.faint_cut`); a typed cut
  (`set_mag_limit`, any surface, even 23.5) is used exactly; the web field stays empty.

## Engine invariants (one line each)
- **RMS is PER-AXIS everywhere** (find_orb/MPC/JPL convention). Per-obs only inside
  `itf.fitter.subset_rms`; convert with `itf.fitter.per_axis` at any display boundary.
- **Covariance `s2` floored at 1** (`FittedOrbit._fit_param_inverse`): a fit's residuals may
  scale σ up, never down (chi2/dof ≈ 0.15–0.2 by construction).
  High-U gates were shifted for it; study-backed gates re-derived, not shifted.
- **The delivered uncertainty loosens the observation errors, never the orbit** (`delivered.py`,
  `FittedOrbit._param_inverse`): every sigma x T/sqrt(2 ln 1/f) (f the rejected fraction, T the
  rejection limit 3.3; 1 at or below chance; f is the automatic fit's, kept by every re-solve
  on chosen observations -- `refit` and the web's interactive steps,
  `delivered.keep_rejection_counts`) and, for a comet designation or an orbit with T_J < 2 or
  e >= 1, a photocentre term 0.49/0.41/0.32" by q (< 2, 2-4, > 4 au) in quadrature.
  Measured on 1259 short arcs against later orbits: arcs with rejections 81% -> 91% inside the 95%
  region, comets with rejections 67% -> 94%; reclaiming rejected obs at the loosened sigmas made
  orbits worse (not done). Never smaller than the fit's covariance (added observation variance);
  orbit, weights, rejection and residuals unchanged. Every accessor (sigmas, the +/- of a non-gravitational coefficient, U, ephemeris
  ellipse, MC/LOV, exports) reports it; the fitting pipeline and every gate calibrated on the
  fit's own covariance run under `delivered.fit_covariance` (determinacy, ITF, mislink, hazard,
  popprior, identscan, Rubin finds, constrained/nongrav refits).
- **NEOCP object = one object** (`ades.fetch_combined_neocp`): trkSub-only rows relabelled
  to the requested id; submitter trkSub kept on `o["trksub"]`.
- **Obs fetch falls back to the SBN replica** (`sbn_obs.py`) when the MPC API returns
  nothing: family = `permid` ∪ `provid` aliases, status `P`/`p`; `PYROORB_SBN_FALLBACK=0` off.
- **The fetch cache is burst protection, not an archive** (`obs80.astrometry_ttl`: 3 h for a
  published designation, 2 min for a NEOCP/temporary id; `datadirs.trim_cache` deletes expired
  entries and holds the cache under `PYROORB_CACHE_MAX_MB`, default 2000; reference data never trimmed).
- **One copy per detection** (`obs_sources.dedup_observations`, predicate
  `orbit_common.same_detection`): station+instant+sky; published designation wins.
- **Pluto is never fitted: its orbit is DE440's** (`ephembody.orbit`, asked by
  `fit_object.fit_orbit` for any request `guards.requests_pluto` recognises): the integrator
  carries Pluto as a mass, and a particle on its orbit is thrown (the catalogue orbit, 2,200 km
  from DE440's Pluto, is 179" off after 15 days). The delivered `FittedOrbit` has the
  ephemeris as its backend (`ephembody.EphemerisForce`: the Pluto system barycentre, within
  0.1" of the planet), so residuals, ephemerides, propagation and a change of epoch all read
  DE440; observations within the rejection limit of it are the included ones, one pass.
  Nothing was solved: zero Jacobian, no sigmas, no U, no residual banner, and no step refits it
  (`FittedOrbit.ephemeris_body`). The sky check reads the same body for its row
  (`skycheck.check.EPHEMERIS_BODIES`). Measured on 11,584 observations 1914-2026: rms 0.37".
- **A perturber is never fit inside itself** (`force_assist.perturbers_off_for`,
  ContextVar): one of the 16 is EXCLUDED from the field (its GM zeroed in its own cached
  Ephem, `_masked_ephem`), the other 15 stay; `SelfExcludedForce` rides on the fit's ctx.
  The ctypes view is read only for a verified ASSIST release (`SPK_LAYOUT_VERIFIED`, matching
  the `assist` range in pyproject.toml); any other keeps the perturbers off for that object.
- **An identification fit (>= 2 designations requested) runs +16ast from the first step**,
  ungated (`fit_object.fit_orbit`, `force_assist.perturbers_on_for`; `_AsteroidForce` on the
  ctx): the gated polish starts from the gravity linker's links, too late to undo a refusal.
- **One identification verdict for every surface** (`ident_check.linkage_verdict`): the web
  UI, `--submit-linkage` and the `--ident-check` batch (`cli._ident_check_one` only renders its
  code, reason, cautions and `flags` as the classify code and the written record). A batch pair
  that gives no answer (timeout, error, a child that died) is `unknown`, never `no`; its budget
  is the joint fit's 120 s plus two `ident_check.SOLO_MAX_SEC` solo fits (`cli._pair_timeout_sec`).
- **'y' carries no except: line; 'y2' carries at least one** (`ident_check.EXCEPT_CLEAN_MAX_OBS`
  0): an except: line names a WHOLE tracklet of 2+ obs (`EXCEPT_MIN_TRACKLET_OBS`) with every obs
  > `EXCEPT_MIN_RESID_ARCSEC` off; a lone dropped detection, however far off, and anything nearer
  are bad astrometry kept with the object, and a tracklet the body's own record
  rejects too (`preexisting_exception`) is set aside where the list is built
  (`_identify_pass`), so the record, the shape and the code read one list. A 'y2' is shown,
  never sent (the document cannot say "except"), unless the object is a NEO or on the NEOCP
  (`ident_check.exceptions_sendable`): the MPC resolves by hand the document it refuses.
- **An identification is held to the ITF submission floor** (`ident_check.itf_muster_problem`,
  asked by `linkage_verdict`): the MPC night profile (`mpcrules.opp_profile_counts_ok`) and the
  anchor apparition (`anchor.anchor_problem_points`) on the kept observations, NEOs waived
  (`anchor.is_neo`). Failing it, a 'y' or a 'y2' becomes 'y-examine' (a y2's exceptions named in
  its cautions) and nothing is submittable; a real apparition plus a one-night tracklet under
  another designation otherwise read clean (`tests/test_ident_itf_muster.py`).
- **Asteroid perturbers are screened, not gated** (`perturbers.screen`,
  `fit_object.refine_perturbers`): each massive asteroid not in the field is scored by the
  linear chi2 it would remove from ALL observations, rejected ones included (on the included
  ones alone Fortuna's 2016 RM33 deflection scores 15; on all, 1159); at >= 1 it joins (at
  most 8; any pick brings the 16), the refit is warm with redemption/rejection, and kept only on
  a same-obs OPTICAL chi2 gain, optical optimum against optical optimum (a radar orbit's state
  is the joint solution: its pull read as perturber gain, 8.74 vs 0.04 for (162385)); a kept
  field gets the radar solved in again (`fit_object._reapply_radar`, rows kept on the ctx by
  `radar.refine_radar`). Passes under 0.002 au are taken as an analytic impulse (sampling scored
  a 0.00006 au pass 5 vs a refit gain of 1670). `asteroids` is False / True / `Field` (frozen
  set of extras, truthy); the kernel covers 1900-2100 (the 16 alone 1800-2200, so every
  asteroid observed since 1801 keeps them on the default install). An orbit is pinned and
  labelled with the field that covers its arc (`fit_object._field_for_arc` in
  `with_force_model`, `force_assist.covering_field`), the asked one recorded as
  `FittedOrbit.perturber_window`; `perturbers="all"` / `refit(perturbers=...)` refuse an arc
  the named field does not cover (and `refit` a fit solved without ASSIST); a product leaving the window warns on every call
  (`products.warn_if_outside_field`); a sweep outside it runs wholly in the 16 (sb441-n16,
  else the kernel's), else planets-only (`force_assist._fallback_ephem`). Re-anchoring moves
  the state in the fit's own field (`products.fit_asteroids`; an explicit True moved a
  Fortuna-screened 2016 RM33 through the bare 16, 14" off its own residuals). It
  runs after public `fit_orbit`, the CLI, the web fit and identification services'
  identification fits (`itf.fitter.refine_trial`). ITF screens the SEED once per search and,
  when the refit keeps bodies beyond the 16, every trial fit runs in that field
  (`itf.fitter.seed_perturbers`, `ItfConfig.seed_perturber_screen`; the forced field is what
  `_observer_geometry` pins -- pinning the bool dropped Fortuna under its own label); trials
  are never screened themselves. Off by `perturbers="off"`, `--perturbers off`,
  `PYROORB_PERTURBERS=off` (the web then falls back to the gated +16 polish). Cost of the
  default on 34 mixed objects: 1.52x the gravity fit's CPU (web 1.14x its old polish).
  **Every body on request** (`perturbers="all"`, `--perturbers all`, the web "+343 ast" toggle,
  `refit(perturbers="all")`; `fit_object.perturb_with_all`, `perturbers.all_field`): no screen,
  the whole kernel (343, the object itself excepted), kept whatever the chi2 says; labelled
  `+343ast` (counted, not listed), `FittedOrbit.perturbers_all`. 5-18x a solve in the 16.
  A non-gravitational orbit is solved and delivered in ONE field (`fit_object._nongrav_field`,
  asked by `refine_nongrav` and `_deliver_nongrav_orbit`): perturbers on keeps the fit's own
  screened Field -- solved in the bare 16, a fit that kept Fortuna had its A's fitted without
  the encounter they were then verified with.
- **Perturber masses: SiMDA beyond the 16, DE440 for the 16** (`perturbers.mass_table`,
  `data/perturber_masses.json`, applied in `perturbers.ephem_for` and `perturbers.gm`): SiMDA's
  compiled mass (Kretlow 2020, EPSC2020-690) for the 165 bodies outside the 16 with SiMDA rank
  A-C; the 16 and ranks D-E keep the DE440 header constant (a +16 fit is unchanged). Where an
  encounter constrains the mass strongly SiMDA fitted better in 4 of 5 (chi2 -85, -20, -11, -11;
  DE440's Laetitia made (311771) worse than none). Every extra body reports its mass and source.
  Pinned to SiMDA v1.1 (Zenodo doi:10.5281/zenodo.4039774, CC-BY-4.0); the table credits it inside
  the file (`_about`, `_credit`, `_license`, ahead of the data).
- **A fit's force model is state on its backend, fixed at fit time** (`forcemodel.PinnedForce`,
  pinned in `_observer_geometry`): the evaluator, re-anchor, LOV, range profile and every
  product integrate in it whatever the process-wide switch says later. Swap it only through
  `fit_object.with_force_model` (backend, evaluator, `fit.asteroids` and label move together);
  `forcemodel.excluded_body` is the one test for a self-exclusion. Never infer the model from
  the `force_model` label.
- **A fit's sigmas are read from its evaluator** (`arc_extend.reported_sigmas`; `_build_orbit`,
  the range profile, SR, the perturber screen): they are corrected in place during a fit, and a
  second reference kept on the ctx went stale when an evaluator got arrays of its own (2016
  GW221: a re-solve read 0.80 for the orbit its first fit showed at 0.64). The ctx holds none.
- **Published-orbit seed** for >500 obs / >5 opps (`mpc_orbit.py`,
  `fit_object._fit_from_mpc_seed`, fetched in CLI/web only). Comet fallbacks:
  `_catastrophic_seeded_alternative`, `_comet_extend_apparitions` (prefer recent apparitions;
  anchored at the dominant apparition's own epoch, a few redeemed stragglers elsewhere --
  under `COMET_EXT_ANCHOR_FRAC` of it -- set aside for the growth: left in, they held 21P's
  evaluator at a 1962 mid-arc epoch where the comet LM stalled 44 chi2 short).
- **Unbound orbits are earned, never special-cased by designation** (`hyperbolic.py`):
  bound first (`_prefer_bound_ecc`), refused only at 3σ under the measured station-night
  error model (`nightmodel.py`) plus the night bar or BIC
  refusal; long-gap arcs searched by Lambert bridges (`boundbridge.py`); unsearched cases
  labelled, never silently earned.
- **The multi-revolution bridge keeps its lowest-chi2 gluing candidate**, never the first that
  glues (`arc_extend._bridge_far_multirev`): a wrong revolution solution can glue under
  `LINK_NEW_TOL` and rejection then hides it (2008 VC46, `tests/test_multirev_best_candidate.py`).
  A bridge that failed is not run again within one `fit_orbit` call for the same input
  (`arc_extend.bridge_failure_scope`: same obs, weights, linked set and target, anchor rms and
  offset to 0.1%): recovery re-anchors re-asked it unchanged (`tests/test_bridge_failure_record.py`).
- **IOD long-window rescue** (`iod.rescue_window`): re-seed a catastrophic gap-free window
  > 230 d before extension; any length on a single apparition.
- **A single-apparition fit is audited for a wrong basin** (`basinaudit.audit`, right after the
  first fit, `PYROORB_BASIN_AUDIT=0` off): triggered by rms_n > 1.5, > 20% rejected, or (arc
  <= 90 d) a whole tracklet rejected beyond 7σ; range-spread seeds corrected under a bounded
  Cauchy loss over ALL obs; a candidate is adopted only with a strict majority of the arc and
  clearly more obs at <= 1.2x the rms_n (or over a catastrophic fit). Never a random shake:
  wrong basins of a short arc differ in range (`tests/test_basin_audit.py`).
- **The fit banner says the orbit has problems, never why** (`ident_check.residual_warning`, web O-C pane and CLI alike): `systematic_misfit`'s spread and trend arms, else nights that mostly sit coherently off the orbit (`offset_nights_misfit`: >= 2 nights and >= half the apparition's, each >= 0.25" and 5 SE off zero; a bare count of two fired on 35-50% of correct long arcs). Banner only: identification verdicts keep their own arms.
- **No nominal orbit when undetermined** (`constraint.assess`; single tracklets decided by
  the range profile `rangescan.py`, never by U or tracklet count): elements blanked,
  intervals shown, exports refused except ephemeris. "Show anyway" uses the
  population prior (`popprior.py`), which may choose where to look, never what is decided: no
  hazard, NEOCP, classification or linkage acceptance. Past one
  night it moves along the LOV, only when the delivered orbit's weight is <= 1% of the peak's
  (`LOV_W0_MAX`, two holdouts), kept if bound, e < 0.9 and within 1.5x the rms
  (`popprior.most_probable_lov_fit`); an asked-for orbit is judged by its ARC (`optin_source`, set by
  `popprior.most_probable_fit`, honoured by `constraint.assess`).
- **A range-profile node is solved along its limits, not against them** (`rangescan.profile`): the
  escape speed and q = 0.03 au are followed with a smooth penalty once a free solve crosses them
  (stopped at the edge, nodes came out up to thousands of chi2 high), and residuals and Jacobian
  share one integration (`forward_model.predict_radec_multi`). Measured on 203 fixture tracklets
  against the one-trial-at-a-time solver: 4.3x less CPU, every determined / not determined verdict
  the same, 40 nodes lower by > 0.01 and 5 higher (only one by more than 0.1).
- **Asteroid nongrav discovery gates on q < 1.4 au**, not a (`NONGRAV_Q_MAX_AU`; drift is earned at perihelion).
- **Perturbers before nongravs** (`ngdiscover.discover_nongrav_after_field`): a perturber is
  known physics with a known mass and no free parameter, so the asteroid field is settled first
  and a nongrav model must earn its place in that field -- A1/A2 found first could absorb an
  encounter the screen then never sees (it skips nongrav fits). One stage for the public
  `fit_orbit`, the CLI and the web: comet then asteroid discovery, then `post_discovery_tail`
  (radar refine, reclaim, delivered verification, radar rows passed as `_finalize` passes them).
  The internal `fit_object.fit_orbit` (goldens, ITF trials) keeps discovery inside `_finalize`.
- **A nongrav term is kept only when the data cannot do without it** (`_parsimony_choice`,
  `_comet_step_justified`: BIC margin 15 + nested F-test over the BEST smaller model accepted,
  gravity first; a level that is not justified is skipped, not a wall). Comet models: comet1
  (A1) and comet_a2 (A2) compete on chi2, then comet2, comet3; every model is fitted, each
  seeded from every smaller one (55P: comet2 from comet_a2 alone stayed at chi2 4304, from
  comet1 2358). Asteroid upgrades (srp2, srp3) clear the margin over the pick too
  (`_ng_choice._beats`). 2010 HY22 delivered A1+A2 with A1 at 1.2 sigma; now A2 alone.
- **The comet extension runs whenever its trigger holds** (`discover_comet_nongrav`: whole
  apparitions stranded by gravity, gravity catastrophic on the full arc); the whole-arc and the
  apparition-wise results are then compared by `_holds_record_better`.
- **A comet keeps its apparitions** (`_holds_record_better`, between two out-gassing orbits of a
  comet fitted to different observations): the orbit holding more apparitions (at least
  half of each one's observations) wins, with the residuals that costs; the capped chi2 over ALL
  observations (`_capped_chi2`) decides between equals; a catastrophic orbit holds none. By capped
  chi2 alone 31P went from 36 oppositions at 2.8 sigma to 15 at 1.0, 43P from 23 to 12.
- **A comet's last rejection limit is scaled by its own rms** (`ngdiscover.hold_comet_record`;
  `PYROORB_COMET_RECORD=0` off): no constant A1, A2, A3 is good to the observations' errors over many
  returns, and a limit in plain sigmas prunes whole apparitions the orbit follows at 4 sigma. The
  settle is kept only when it holds the record better; a larger model must hold more apparitions AND
  lower the capped chi2 by 15 per added term. Of 276 comets none lost an apparition it held and 38
  gained one or more (65P 42 -> 50 oppositions).
- **A perihelion offset DT is never chosen automatically** (`comet_dt`: A1, A2, A3 and DT, days, positive
  = activity peaks after perihelion, JPL's sign; `lagforce.py`): the user names it (`--nongrav
  comet_dt`, the web menu, the API). Held to the rule above it was justified on 147 of 235
  comets but did not predict: refitted without their first or last apparition, it placed that
  apparition better than comet3 in 37 of 80 cases and twice as badly in 18.
- **A discovered comet orbit must hold the record better than the orbit it replaces**
  (`_record_refusal`: by the apparitions it holds OR by its capped chi2; asked of the comet path's delivery and of an
  asteroid law delivered on a cometary designation; never of an asteroid, where it refused a
  13-sigma A2 on (363505)), else the incoming orbit stands: 273P's comet3 at 6.0" on 848 obs had
  replaced a gravity orbit at 0.64" on 1091. A refused model's values are recorded under
  `refused` (`_withdraw`), never as the orbit's; a better GRAVITY orbit met on the way is handed
  back (`_keep_better_gravity`), except for a radar orbit, and never an unbound one for a bound one.
- **A comet model on the Tisserand trigger alone answers to the asteroid path**
  (`_run_nongrav_discovery`): its A1 must be positive (`_comet_phys_ok`); where the asteroid
  path examined the object (q < 1.4 au, multi-opposition), at equal size the asteroid model
  stands unless the comet law is better by 15 in chi2 (`_cross_family_pick`), and where it
  declined, the comet model must beat its same-size asteroid law by 15
  (`_comet_beats_counterpart`). A cometary designation's comet model stands as found.
- **A listed object's nongrav model is fixed, never discovered** (`fixedmodels.FIXED_MODELS`, a
  hand-kept list; hook in `ngdiscover._run_nongrav_discovery`, so every surface): the mask is
  settled with the force active (`_fit_fixed_model`: on gravity's mask 2016 GW221 kept 218 of 234,
  settled 232), and neither the delivered verification nor the polish may change the model. Not
  under gravity-only, a named model, or a request naming a different object too. Nothing adds
  entries automatically. An entry may be `fixedmodels.GRAVITY`, no force and none looked for:
  (433) Eros passes the 3-sigma test, but its obliquity of 89 degrees leaves almost no drift. List
  every designation the fetch returns (Eros: A898 PA, 1956 PC), or the entry is missed.
- **Nongrav discovery by BIC** (`_ng_choice`, `NONGRAV_BIC_MARGIN` 15; comet models
  `_comet_step_justified`); negative A1 refused; exact 0.0 = stall; marginal models
  jackknife-verified (`nongrav_jackknife_detail`, by tracklets, never warm-started).
  A comet delivery with |A3| > 3 |A1| (`nongrav.comet_ratio_warning`,
  `COMET_A3_A1_ADVISORY_RATIO`; no published JPL comet solution exceeds it) carries an advisory
  that the fitted ratio is not trusted -- information only, never a selection rule.
- **An asteroid the strict discovery leaves in gravity is asked a second, narrower question**
  (`yarkovsky.discover`, called by `ngdiscover._ask_yarkovsky`; `PYROORB_YARKOVSKY_3SIGMA=0` off):
  A2 alone is kept at 3 sigma (a gain of 9 in the capped chi2) when |A2| is at most twice what the
  Yarkovsky effect should give a body of that H (Bennu scaled by size). An A2 its size does not
  allow, and any other model, has only the strict test (BIC margin 15, 8% raw rms). Gravity and
  Yarkovsky each choose their own observations, over the whole record, optical AND radar, each
  started from the other; an A2-only 1/r² fit (from either test) whose A2 its size does not allow is shown as a
  transverse force too strong for Yarkovsky, never as Yarkovsky (`yarkovsky.label`), and past 10 times
  its size's maximum it is delivered under the comet law instead (`yarkovsky.comet_law_instead`, the
  last step of discovery: same coefficient count, kept unless 1/r² fits better by 9; JPL's own split
  on nine such asteroids, comet law at 18 times or more, 1/r² at 8.5 or less). The sign of A2 must survive leaving out any one tracklet unless the radar is solved into the
  delivered orbit; supplied and refused, it exempts nothing. On one shared mask the observations gravity rejects are the evidence
  (2003 LN6: gain 2 on gravity's 76, 585 over all 199), and without the radar (1862)'s force gains
  1 instead of 164. A radar object is always asked. An optical object
  `ngscreen` skipped is solved only when `_Record.first_order_gain` (the same comparison, linear, one
  integration) predicts 5 or more: ngscreen's own number reads 1 to 4 where the gain is 10 to 21
  (2013 CA88, 2018 UX1, 523801, 523950), for it includes outliers, or omits what gravity rejected or
  the asteroid field. A detection under 4 sigma is labelled marginal (`yarkovsky.label`).
- **Every fitting Jacobian steps the state by `force_assist.state_steps`**, gravity,
  nongrav and radar alike, and all integrate at 1e-6: once an
  observation is more than 100 d from the epoch the step is fine (at 1.49e-8 an encounter bent it, a
  9% wrong column on 2008 NA, and solves stopped short, (5604) at chi2 1031 where 562 is the minimum,
  which read as a force); within 100 d it stays 1.49e-8, because there rounding swamps a fine step
  (two- and three-night fits ended higher on their valley). Measured against exact partials.
- **Asteroid nongrav discovery is screened twice** (`ngscreen.screen`, `stage_stops`;
  `PYROORB_NG_SCREEN=0` off): before round 1, one Jacobian with A1, A2, A3 free gives the chi2 a
  linear step would remove (`linear_gain`); under `SCREEN_GAIN` 5 on a gravity fit at
  chi2 per residual under `SCREEN_STRAIN` 1, on the FULL round-1 mask, no trial is fitted.
  Inside each evaluation the two- and three-axis models are fitted only when A1 alone or A2 alone
  gained `STAGE_DBIC` 10 over gravity. Both clauses of the first are needed (2007 XB23:
  predicted 5, found 290, at chi2 per residual 5; a subsample reads low, (35107) 1.2 against 69).
  Measured on 1212 objects (the fixtures and every object JPL lists with an A1, A2 or A3): the
  largest values losing no delivered model are 6.5 (2012 TC4 at 7) and 12 (1999 SH10 at 13); re-run
  with the screens, every delivered model and coefficient was unchanged. The gutted-apparition
  tell stands the first screen down; the comet sequence is not screened.
- **Every nongrav solve starts with its coefficients at zero, from a gravity orbit of the same
  observations** (`fit_object.refine_nongrav`), each larger model also from the smaller ones
  (`_ng_evaluate`). With the state steps above nothing more is needed: profile seeds, a bounded
  full-step descent and a polish of the finished orbit were removed after changing 1 of 178 comets,
  0 of 195 objects polished, and 1 of 174 objects solved from other starts. Only the delete-1
  jackknife still buys a profile seed (`force_seed`): its subsets can run off (2007 XB23: chi2 93
  where 4.2 is the minimum).
- **A sub-model floor compares one evaluation path** (`_floor_sub_models`): a richer trial's
  restricted orbit against the sub-model's own solution, never against the delivered chi2 (the two
  integrations differ by 0.04-0.4% on 2008 NA, which broke the nesting of the records).
- **Ephemeris sigma rides a 0.01-sigma Jacobian step** (`ephemerides._jacobian_steps`, capped,
  never larger than the fitter's 1.49e-8): the fixed step went non-linear through Apophis's
  2029 pass (ellipse 265" vs a clone cloud's 3.7"); orbits looser than the step are unchanged.
- **An orbit is predicted in the model it was fitted in** (`compute_ephemeris` passes
  `products.fit_asteroids(fit)` to every ASSIST call): read from the global switch, a polished
  (197) Arete sat 0.08-0.38" (7-25 sigma) off its own orbit.
- **Radar** joins the final correction (`radar.py`; joint state+A+radar for nongrav).
- **Egress**: `--out-format mpcorb,sof,elem,covar` / web Export (`egress.py`; `covar` is
  find_orb's own `covar.json` layout; state+covariance JSON web-only).
- Opt-in reports never touch the default fit: `--mag-audit`, `--impact`, `--impact-ip`,
  `--keyholes` (IP/keyholes CLI-only; they have not passed validation against Sentry).
- **Text is UTF-8 on every OS**: every text-mode open names `encoding="utf-8"`, and every command
  switches its streams to UTF-8 at start-up (`console.utf8_stdio`, beside `load_env_file`); the
  locale default is cp1252 on Windows (`tests/test_text_encoding.py`).
- **The sky check never misses through its quick pass** (`skycheck.check`): a two-body
  candidate test whose margin (`relative_margin`) is the measured two-body-vs-ASSIST maximum
  x 1.5 over every catalogue orbit, as a position error relative to r, divided by the distance
  from the observer. Three tables (`check.orbit_class`): orbits clear of the Earth and of
  Jupiter (q >= 1.3 and aphelion < 4.0 au, 94%) are 15x better behaved and measured to 1825
  days, those reaching the giant planets to 1100, those reaching the Earth to 450; past its
  table an orbit is always integrated, never extrapolated (a dt^2 guess was exceeded by 23
  orbits at 900 days). Orbits
  that pass within 0.2 au of the Earth carry a stored daily ASSIST ephemeris instead
  (`catalogue.NEAR_AU`), old-epoch asteroids are integrated to the main epoch at build
  (`catalogue.reosculate`). Every survivor is placed by ASSIST. A position 90 degrees or
  more from a field has no tangent-plane offset (`check.offsets_arcsec`: the projection put
  an always-integrated object at a field's antipode inside the field).
- **A tracklet is checked once, against ALL its positions** (`skycheck.identify`): match =
  mean offset <= 30" (comets 120") and motion rms <= 4" (+30% of the track for >= 10"/min);
  several matches identify only when the nearest is 3x and 2" nearer (`skycheck._choose`).
- **Natural satellites are a separate small catalogue, on by default** (`skycheck.natsat`,
  `satellites=` of `check_field` / `identify`): the MPC's Natural Satellites Ephemeris Service
  gives planetocentric elements of the outer irregular satellites only (no regular moon), each
  becomes a heliocentric state on the planet's DE440 barycentre at its epoch, and ASSIST carries
  it (daily states stored; never a heliocentric conic). Measured: median 0.5" from JPL Horizons
  over two years, 389 of 392 published satellite tracklets named, none wrongly. Without
  elements (no network, no cached copy) a check runs without them and says how many it had.
- **A short-arc satellite orbit names nothing away from its observations**
  (`natsat.trusted_span`): an orbit fitted to less than one revolution is trusted from one arc
  length before its first observation to one after its last (measured: within 13" there, up
  to 52" at two arc lengths, against a 30" tolerance); outside, the satellite is listed with
  `orbit_uncertain` and is never a tracklet's identification. 75 of the 393 orbits are such.
- **An orbit about a named planet is searched for there** (`satfit.py`; `center=`, the page's
  "orbit about" menu, or the satellite's own designation, `packing.satellite_planet`): a scan of
  the line-of-sight offset and rate on the best 40 days, widened one observing run at a time.
  An arc that measures neither is HELD by a weak prior on the two (`Evaluator.prior`,
  `fit.center_held`; unheld, one Saturn night solved 7 au away), and the page says so.
  It is shown, but never reported as determined: `fit.determinacy()` and the MPC document's orbit
  block ask `constraint.determinacy`, the page and the exports `constraint.assess`.
- **Earth is explicit** (`earthfit.py`, `center="earth"`, `--center earth` or the web menu).
  A giant-planet distance seed at Earth can converge inside the planet. Solve the ranges
  from optical triplets in the geocentric frame, with no planet-distance prior. Feed
  the seed into the usual heliocentric evaluator. Check radii on the used observations
  and fit epoch, and scale the covariance to Earth. No atmospheric drag or maneuvers.
- **The center lives in the fit's ctx** (`centering.set_center`), so every orbit rebuilt from it
  keeps it; as an attribute alone it was lost at the first web Full step. The user's choice is
  `meta["center_request"]`. The page's heliocentric / planet-centric switch drives the elements,
  the 3D scene (`web/satview.py`: an integrated path, never the osculating ellipse advanced by
  mean motion) and the exports (`egress` `about=`; MPCORB becomes the MPC's satellite line).
  No asteroid screen and no nongrav discovery for an orbit about a planet.
- **The sky check's reach is the caller's** (`max_days=` of `check_field` / `identify`, default
  no limit): beyond it a field raises `TooFarFromEpoch`, a tracklet comes back `refused` (no
  candidates, never a "no match"). Only the `/skycheck` web page caps its visitors, with
  `PYROORB_SKYCHECK_MAX_DAYS` (`skycheck.max_days`, read per request; unset = no limit, a bad
  value refuses every check); the CLI, the Python API and the server's own callers are uncapped.

## Web / ops invariants
- **A client is what the proxy adds** (`ratelimit.client_of`): `X-Real-IP`, else the LAST
  `X-Forwarded-For` hop, else the peer (`PYROORB_CLIENT_IP=peer` without a proxy); the first hop
  is the client's own text. Wrong passwords go through `web/pwguard.py` (per address + total).
- **A failed request names the request, never the server** (`web/errors.py` `describe`): database
  and OS errors reach the caller as their class only, the traceback goes to the log.
- **`Content-Length` is a plain non-negative decimal or a 400** (`addons.declared_length`):
  `int("-1")` passed the body cap and `rfile.read(-1)` read to the end of the stream.
- **`/memory` totals are summed in bytes and rounded once** (`tables_gross_mb`, `tables_combined_mb`, `overlap_mb`); summing per-table rounded figures drifts by 0.005 MB per table.
- **Optional web features are add-ons** (`web/addons.py`): routes, pages, menu links and
  start hooks registered at start-up; the server names none of them.
- **A multi-opposition orbit is shown at today's epoch** (`engine_api.display_fit`: 0h of the
  current date, elements panel and orbit exports): its fit epoch sits inside the arc, decades
  back for a long one. One opposition keeps its in-arc epoch (best-determined elements; Tp the
  passage nearest the observations); so do nongrav, planetocentric and undetermined orbits and an
  epoch the user set (`epoch_chosen` on the ctx). The fit and every re-solve keep their own epoch.
- **A restored session is a copy of the fit, never a rebuild** (`fit_object.private_ctx`,
  `Evaluator.__deepcopy__`, asked by `engine_api.session_from_job` for every orbit of the
  template): everything on a ctx and its evaluator is carried by deep copy and shared with
  nobody, except the force backend, the observation records and a fresh base sim. State added
  later is carried without being named; `tests/test_fitqueue_restore.py` compares every key and
  attribute and lists the exceptions. Rebuilding from the observations lost, one at a time, a
  station's widened sigmas, the screened field, a re-solve's sigmas and the radar rows.
- **Fits go through the bounded pool** (`web/fitqueue.py`): single-flight by content,
  `restore` tokens (never a shared session), 180 s cooperative deadline
  (`deadline.py`, web-only, `DeadlineExceeded` is a `BaseException`). Every heavy endpoint
  goes through `server._pooled`.
- **A user can stop their ITF search** (`POST /api/itf_cancel`, `static/itfcancel.js`):
  cooperative via `deadline.cancellable`; `deadline.Cancelled` must never subclass
  `DeadlineExceeded` (the trial-fit handler would eat it); slot freed only once unwound.
- **IAS15 step floor is ONE constant** (`forward_model.IAS15_MIN_DT`); in-flight sweeps
  visible via `sweepwatch.py` → `/api/memory`, `/healthz`.
- One Earth-orientation table (`eop.pin()`, no runtime download); one ephemeris
  (`force_assist.get_ephem`, locked).
- **One settings file** (`envfile.load_env_file`): every command and `python -m` entry loads
  `.env` BEFORE importing the engine (folders are read at import); a real variable wins; a
  library import reads none (`tests/test_envfile.py`).
- `/memory` (`web/webmem.py`): collects before counting, password-gated deep pass;
  `trim_allocator` returns glibc-held pages (verify with RSS).
