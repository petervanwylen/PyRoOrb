"""Automatic discovery of a non-gravitational force on a fitted orbit, and everything that judges one.

The order, on an orbit whose asteroid field is settled (discover_nongrav_after_field):

1. _run_nongrav_discovery: the comet path (discover_comet_nongrav), then the asteroid path
   (discover_nongrav); each fits its models on one mask (_ng_evaluate), chooses by BIC
   (_parsimony_choice, _ng_choice), settles the rejections with the model on and asks again.
2. post_discovery_tail: radar solved in, stale exclusions reclaimed, the delivered model verified
   against the gravity orbit it demonstrated (_delivered_verification).
3. for a comet, hold_comet_record.
4. _ask_yarkovsky: the second, 3-sigma asteroid test; _law_for_size: an A2 far too strong for the
   body's size goes to the comet law.

What each step did is on the orbit as ``nongrav_discovery``. The solve of one named model on given
observations is fit_object.refine_nongrav; this module decides which model, if any."""
import math
import os
import time as _stime

import numpy as np

import pyroorb.fit_object as fo
from pyroorb import fixedmodels, ngscreen, yarkovsky
from pyroorb.arc_extend import ACTIVATE_NFEV, FIT_MIN_OBS, _clusters
from pyroorb.delivered import fit_covariance
from pyroorb.orbit_common import night_index

def _asteroids_detection_recheck(ctx, grav_fit, final, mask, model, N):
    """The perturbed delivery's sharpest caveat, closed: on a gated (perturbed-delivery) object the DETECTION
    was decided planets-only -- and the unmodeled perturber drift inflates the gravity
    baseline's chi2, which is exactly the direction that manufactures justification. So a
    belt-crossing decade arc could "detect a nongrav" that is really the missing perturbers.
    Re-ask the ONE decisive question under the perturbed model: does the chosen model still
    clear the BIC bar against a gravity baseline REFIT under the same physics? Costs one extra
    6-state LM (the model side is the delivery fit itself, already perturbed). Returns
    (record, still_justified); the caller records the number ALWAYS -- it is what a human
    adjudicating a gated detection should read -- and reverts to gravity when it collapses,
    mirroring the settle loop's own declined-retest path."""
    import pyroorb.nongrav as ng
    from scipy.optimize import least_squares
    ev = ctx["ev"]
    backend = fo._AsteroidForce(ctx["backend"])
    t0 = ctx["epoch_tdb"]
    idx = np.flatnonzero(mask)
    tt = ev.times_tdb[idx]; Rs = [ev.Robs[i] for i in idx]
    ra, dec, cosd = ev.ra[idx], ev.dec[idx], ev.cosd[idx]
    sra, sdec = ev.fit_sig_ra[idx], ev.fit_sig_dec[idx]
    m = len(idx)
    spec = ng.model(model)
    resid, jac, _ = fo._make_ng_residual(backend, t0, tt, Rs, ra, dec, cosd, sra, sdec,
                                      spec["gr"], np.empty(0),
                                      a_of_p=lambda p: [0.0, 0.0, 0.0],
                                      free_cols=[], col_scale=np.empty(0), m=m)
    result = least_squares(resid, np.asarray(grav_fit._state, float)[:6], jac=jac,
                        method="lm", xtol=1e-10, ftol=1e-10, max_nfev=200)
    # Baseline floor: the gravity side must be the best gravity anyone demonstrated -- a
    # stalled re-fit LM would inflate chi2_grav, which is the direction that fakes
    # justification. The delivered orbit's own 6-state at A=0 is a free evaluation.
    chi2_grav = min(float(np.sum(result.fun ** 2)),
                    float(np.sum(resid(np.asarray(final._state, float)[:6]) ** 2)))
    chi2_model = float(np.sum(np.asarray(final._res.fun) ** 2))
    dp = len(spec["params"])
    dbic = _dbic(chi2_grav, chi2_model, dp, N)
    rec = {"chi2_grav": chi2_grav, "chi2_model": chi2_model, "dp": dp,
           "dbic": round(dbic, 3), "margin": NONGRAV_BIC_MARGIN}
    return rec, bool(dbic >= NONGRAV_BIC_MARGIN)


def _ng_mask_recheck(ctx, sel2, reject_mask, max_nfev, verbose=False, comet=False):
    """The settle's re-test scores gravity on the MODEL-chosen mask: the rejection round ran
    under the candidate's own residuals, so an observation kept because the model absorbs it
    (or dropped because gravity cannot) tilts the dBIC toward the model by construction. That
    tilt is not hypothetical -- 2021 LW3 delivered yarkovsky at retest dBIC 16.1 whose honest
    same-data margin is 12.4 (below the bar; one F51 obs costing gravity 12.9 chi2 but the
    model only 9.6), and 2022 OC3 claimed 34.6 riding two model-kept observations worth 23
    chi2 -- while the raw arcsec rms barely moved (0.407 vs 0.401), which is what a phantom
    looks like.

    So re-ask the ONE decisive question on data both sides accept: run the gravity-side
    rejection to ITS own fixed point (auto_reject's redeem/reject hysteresis, <=3 rounds --
    _final_reclaim's loop; verified to reproduce the pure-gravity pipeline's mask on the
    diagnosis objects), intersect with the model's settled mask, refit BOTH sides on the
    intersection, and require the same BIC margin there. Planets-only on both sides -- the
    perturbed-baseline question is _asteroids_detection_recheck's, asked separately.

    A DISPUTED observation (model mask keeps it, gravity's fixed point rejects it) is NOT
    simply excluded -- that was the first cut of this recheck, and the suite caught it
    amputating real signal: on 2003 BN4 gravity's own rejection clips 13+ observations that
    fit yarkovsky at 0.1-1.3 sigma while gravity fails them at 4-22 sigma in coherent night
    blocks (2010 VQ / 2004 JN1 / 2003 HM the same shape) -- those ARE the Yarkovsky evidence,
    and an intersection scored the model without it (BN4's honest gain collapsed to ~0.5 chi2,
    dBIC -4.8, a JPL-confirmed detection reverted). What separates that shape from the phantom
    is measurable per obs: a disputed obs COUNTS for the model iff the model actually fits it
    -- normalized residual under REDEEM_SIGMA (3.0), the redeem machinery's own "this obs
    belongs" bar. LW3's disputed obs sits at 3.05 under the MODEL TOO (absorbed junk, not
    explained signal); BN4's signal blocks sail under it. So the comparison runs on
    (model-mask AND gravity-mask) plus the disputed obs the model genuinely holds, and only
    both-sides-bad junk is left out of evidence.

    On a RADAR object the verdict is recorded but never vetoes (`veto_suppressed`): the
    optical-only trial's coefficient is provisional there -- 2003 HM's
    retest trial holds the radar-less A2 (-1.88e-14, 6x under JPL), under which the signal
    obs read ~3.1 sigma and every disputed obs looks unheld, while the delivered radar-joint
    orbit fits them at 0.1-0.4 sigma -- and the radar joint that runs next is the strongest
    same-data adjudicator there is. Vetoing pre-radar would drop the joint solve entirely,
    which would drop radar exactly when a nongrav is active.

    The mask comparison (Phase A) is skipped -- recorded, not vetoed -- when the fixed points
    are identical (the retest already measured exactly that) and, as a backstop, when the
    comparison mask still loses >20% of the model's observations. Phase B (the raw-visibility
    floor, NONGRAV_MIN_RMS_GAIN) ALWAYS runs: on the same mask, the model must improve the
    raw arcsec rms by the floor fraction -- the tell on 2021 LW3 and 2022 OC3, whose
    weighted-chi2 margins rode tracklet-correlated systematics while the raw rms moved ~1.5%
    (real detections on such arcs move it 6-42%). A leave-one-tracklet-out phase B was tried
    first and WITHDRAWN: with honest refits it taxes arc SPARSENESS, not phoniness -- it
    killed 2014 US7 (raw gain 14%, dBIC 45 on identical masks, i.e. real by every other
    light) and 19 of 37 JPL-positive controls, because deleting the strongest tracklet of a
    2-opposition arc removes a large share of one apparition's constraint no matter how real
    the force is. Costs 2-3 gravity LM fits + one model fit, on the rare detection path only.
    PYROORB_NG_MASK_RECHECK=0 disables (A/B + emergencies). Returns (record,
    still_justified); the caller records ALWAYS and reverts on collapse with `rec["why"]`
    naming which bar collapsed."""
    import pyroorb.arc_extend as ae
    import pyroorb.nongrav as ng
    if os.environ.get("PYROORB_NG_MASK_RECHECK", "1") == "0":
        return {"skipped": "env"}, True
    radar_pending = bool((ctx.get("meta") or {}).get("radar")
                         and os.environ.get("PYROORB_RADAR", "1") != "0")
    choice = sel2["choice"]
    ev = ctx["ev"]
    try:
        model_mask = np.asarray(reject_mask, bool)
        mask_g = model_mask.copy()
        state = np.asarray(sel2["grav"]._state, float)[:6].copy()
        st, _res = ev.fit(state, mask_g, thin=False, polish=True)
        state = np.asarray(st, float)[:6]
        for _ in range(3):
            m2 = mask_g.copy()
            rv = ae.auto_reject_within_arc(ev, m2, state)
            if rv <= 0 or not (m2 ^ mask_g).any():
                break
            mask_g = m2
            st, _res = ev.fit(state, mask_g, thin=False, polish=True)
            state = np.asarray(st, float)[:6]
        n_model = int(model_mask.sum())
        rec = {"n_model": n_model, "n_grav": int(mask_g.sum()),
               "margin": NONGRAV_BIC_MARGIN}
        dp = len(ng.model(choice)["params"])
        trial_fit = sel2["models"][choice]["fit"]
        trial_rows = trial_fit.residuals()

        def _msig(i, rows):
            r = rows[i]
            return float(np.hypot(r["d_ra_arcsec"] / ev.sig_ra[i],
                                  r["d_dec_arcsec"] / ev.sig_dec[i]))

        def _revert(why):
            rec["why"] = why
            if radar_pending:                  # the radar joint adjudicates; see docstring
                rec["veto_suppressed"] = "radar pending"
                return rec, True
            return rec, False

        # --- Phase A: the honest-mask comparison. Skipped (recorded) when it would only
        # repeat the retest's own numbers, or under the divergence backstop.
        both = model_mask & mask_g
        disputed = np.flatnonzero(model_mask & ~mask_g)
        kept = 0
        for i in disputed:
            # A disputed obs testifies for the model only if the model genuinely holds it
            # (normalized residual under the redeem bar); both-sides-bad junk stays out.
            # A non-finite residual (degenerate/zero sigma, a bad row) is UNMEASURABLE, not
            # a demonstrated hold -- it must not default to "kept for the model", or the
            # recheck this obs is meant to inform gets inflated evidence in exactly the
            # case it can least trust.
            ms = _msig(i, trial_rows)
            if np.isfinite(ms) and ms < ae.REDEEM_SIGMA:
                both[i] = True
                kept += 1
        if disputed.size:
            rec["disputed"] = int(disputed.size)
            rec["disputed_kept"] = kept
        n_both = int(both.sum())
        rec["n_both"] = n_both
        grav_cmp = model_cmp = None
        if not (model_mask ^ both).any():
            rec["skipped"] = ("masks agree" if not (model_mask ^ mask_g).any()
                              else "model holds every disputed obs")
            both = model_mask
        elif n_both < 0.8 * n_model:
            rec["skipped"] = "mask divergence"  # backstop; see docstring
            both = model_mask
        else:
            st_b, res_b = ev.fit(state.copy(), both, thin=False, polish=True)
            grav_cmp = fo._build_orbit(ctx, st_b, both, res_b, None)
            N2 = grav_cmp.n_resids()
            model_cmp = fo.refine_nongrav(grav_cmp, choice, mask=both, max_nfev=max_nfev,
                                       revert_if_worse=False, profile_sigmas=False,
                                       seed_state=fo._lift_nongrav_state(trial_fit, choice))
            chi2_m = model_cmp.rms_normalized() ** 2 * N2
            # Baseline floor: a stalled gravity re-fit inflates chi2_g, faking margin -- the
            # model orbit's own 6-state at A=0 is a free demonstration of what gravity can do
            chi2_g = min(grav_cmp.rms_normalized() ** 2 * N2,
                         float(ev.rms_norm(np.asarray(model_cmp._state, float)[:6], both)
                               ** 2 * N2))
            dbic = _dbic(chi2_g, chi2_m, dp, N2)
            rec.update(chi2_grav=round(chi2_g, 3), chi2_model=round(chi2_m, 3), dp=dp,
                       dbic=round(dbic, 3))
            if dbic < NONGRAV_BIC_MARGIN:
                return _revert(f"dBIC {dbic:.1f} on shared data -- the justification rode "
                               "on the model-chosen mask")

        # --- Phase B: the raw-visibility floor. BIC counts weighted chi2
        # wherever it comes from, so a tracklet-correlated systematic on a few tight-sigma
        # obs can buy the whole margin while the arc's raw rms moves ~1.5% (2021 LW3,
        # 2022 OC3) -- a real detection on these arcs moves it 6-42%. Same-mask raw gain,
        # from the Phase A refits when they ran, else from the retest's own numbers.
        if grav_cmp is not None:
            # the same baseline floor in the raw currency: gravity's rms is the best demonstrated
            rms_g = min(grav_cmp.rms_residual(),
                        float(ev.rms_arcsec(np.asarray(model_cmp._state, float)[:6], both)))
            rms_m = model_cmp.rms_residual()
        else:                                  # comparison == the retest's own mask + fits
            rms_g, rms_m = sel2["rms0"], sel2["models"][choice]["rms"]  # (baseline-floored upstream)
        gain = (rms_g - rms_m) / rms_g if rms_g and rms_g > 0 else 0.0
        rec["rms_gain"] = round(gain, 4)
        # COMET path only: the 8% floor was calibrated on seven asteroids
        # and yields to an OVERWHELMING same-data margin -- the level the jackknife leg already
        # treats as beyond overturning. On a dense comet arc the thrust bends the whole arc,
        # so the raw rms moves little while gravity has to clip the arc's ends to cope: 2I
        # gains 5.2% raw at dBIC 584, where the phantom the floor exists for (2022 OC3, an
        # asteroid) gains 5.6% riding a claimed 34.6. Phase A's shared-data dBIC when it ran,
        # else the retest's own margin.
        if comet and gain < NONGRAV_MIN_RMS_GAIN:
            shared = rec.get("dbic")
            if shared is None and sel2.get("chi2_0") and sel2.get("N"):
                shared = _dbic(sel2["chi2_0"], sel2["models"][choice]["chi2"], dp,
                               sel2["N"])
            if shared is not None and shared >= NONGRAV_JK_SKIP_FACTOR * NONGRAV_BIC_MARGIN:
                rec["rms_floor_yielded"] = round(float(shared), 3)
                return rec, True
        if gain < NONGRAV_MIN_RMS_GAIN:
            return _revert(f"raw rms gain {100 * gain:.1f}% < {100 * NONGRAV_MIN_RMS_GAIN:.0f}% "
                           f"({rms_g:.3f}\" -> {rms_m:.3f}\" on the same mask) -- the model "
                           "explains nothing visible")
        return rec, True
    except Exception as ex:                    # a recheck that cannot run must not veto
        return {"skipped": f"{type(ex).__name__}: {ex}"[:120]}, True


def _nongrav_asteroids_gate(fit):
    """Should this orbit's non-gravitational DELIVERY carry the 16 asteroid perturbers?
    True iff the arc is long enough and the aphelion belt-sampling enough for the
    planets-only divergence to matter, AND the ASSIST backend + sb441-n16 kernel are
    actually available. PYROORB_NG_ASTEROIDS=0 disables (A/B + emergencies)."""
    if os.environ.get("PYROORB_NG_ASTEROIDS", "1") == "0":
        return False
    try:
        ctx = getattr(fit, "_ctx", None) or {}
        if not hasattr(ctx.get("backend"), "helio_states_multi"):
            return False                       # rebound fallback: no perturber support
        import pyroorb.force_assist as _fa
        if not _fa.asteroids_available():
            return False
        if fit.arc_length_days() < fo.NONGRAV_ASTEROIDS_ARC_DAYS:
            return False
        Q, _sig = fit.aphelion_distance()
        return Q is not None and float(Q) > fo.NONGRAV_ASTEROIDS_Q_MIN
    except Exception:
        return False


# Perihelion gate. Yarkovsky is a transverse 1/r^2 force, so its secular along-track drift per
# unit A2 scales as 1/(a^3 (1 - e^2)) and is earned near perihelion: an eccentric NEO with a
# above 2 au drifts as fast as a circular orbit at 1.6 au (2015 KJ19, a = 2.08, q = 0.53,
# sits exactly there). A semi-major-axis cut therefore shut out real detections: of JPL's 566
# published A2 at SNR >= 3, a < 1.6 admits 507 (90%), q < 1.3 admits 565 (the one left out is
# 362P, an active object the comet path owns). 1.4 sits a little past the NEO boundary as
# margin. The bars below were calibrated inside a < 1.6; the eccentric and Amor objects this
# gate adds are judged by the same bars.
NONGRAV_Q_MAX_AU = 1.4      # perihelion gate (the drift is earned near perihelion)
NONGRAV_MIN_OPP  = 2        # multi-apparition gate (drift must accumulate across oppositions)
# Model selection works on the WEIGHTED chi2 (sum of normalized residuals^2), not the raw-arcsec
# rms. Raw rms is noise-floor dominated, so it badly understates a real drift -- 2009 OS5's
# Yarkovsky cuts chi2 nearly in half (179->92, a 49% drop) yet moves the raw rms only +9%, which
# fell under the old flat 10% raw-rms floor and stranded a clear (z=14, JPL-confirmed) detection.
# A model must clear TWO bars: (1) a nested F-test on the chi2 drop vs gravity (the added A's are
# statistically warranted) AND (2) a real EFFECT SIZE -- a >=NONGRAV_CHI2_GAIN fractional chi2
# reduction.
#
# HISTORICAL, AND ITS CONTROL WAS WRONG (superseded 2026-08-27 -- selection is BIC
# now, see NONGRAV_BIC_MARGIN; this block survives only to explain the constants the comet model sequence
# still uses). The argument was that the effect-size bar is load-bearing because with long arcs
# even a 1-2% chi2 drop is "significant" by F-test/AIC/BIC, citing control 2002 NV16 (F=132,
# p=3e-29 on a +9% chi2 / +1.7% raw drop) as significance manufacturing a nongrav on a
# gravity-only object. 2002 NV16 IS NOT GRAVITY-ONLY. JPL publishes A2 = -2.33620767306597e-14
# +/- 4.318e-15 au/day^2 for it (363305), and the BIC rule that replaced this floor fits
# -2.266e-14 +/- 3.8e-15 on the same 8226-day arc -- 0.12 sigma agreement. The floor was not
# holding back a phantom, it was suppressing a real detection, which is the same thing it did to
# 2003 HM and Bennu. Note also the direction: under the null with independent errors a spurious
# parameter buys dchi2 ~ chi2(dp) REGARDLESS of N, so it is the FRACTIONAL bar that scales wrongly
# (chi2 grows with N, so a fixed fraction demands ever more from the long arcs where a Yarkovsky
# is most detectable) -- which is exactly the population it was refusing.
# The effect-size GAP sets the bar: genuine Yarkovskys run from ~13% (2015 XF261) up
# past 49% (2009 OS5), while gravity-only objects that reach selection mostly give <=2% -- but a
# low-q IEO with strong un-modeled dynamics (163693 Atira, JPL gravity-only) can absorb up to
# ~8% into a spurious A2 on the first pass. 10% sits above that worst-case true-negative (with
# margin) and below the weakest real, so a near-FP like Atira fails the bar outright instead of
# only being caught later by the post-rejection re-test (defense in depth + it avoids paying for
# the extra rejection round on every such object). Model choice applies a physical prior: in this
# low-q multi-opposition regime the secular trend is Yarkovsky's (A2) signature, so A2-only wins
# whenever justified and the radial-SRP A1 / A1+A2 models are a fallback (see _ng_choice) -- this
# blocks the SRP<->Yarkovsky mis-attribution (e.g. 2008 DB, where a degenerate A1 would otherwise
# edge out the clean Yarkovsky).
# 0.15, not the 0.10 that the GATED regime used. Removing the systematic-trend pre-screen lets
# every a<1.6 multi-opp object reach the selection, which shifts the gravity-only control chi2
# distribution UP, so the old 0.10 leaks marginal fires. On a 150-object broad no-A2 NEA sweep:
# 0.10 -> 4.7% fire, 0.15 -> 2.0% (3/150). 0.15 trades a touch of that ~2% rate (the
# accepted ceiling) for recovering 41/46 detectable JPL Yarkovskys -- +23 over the gated 18,
# i.e. the false-negative rate on detectable objects drops 61% -> 11%. The three 0.15 "fires"
# (2022 AV4, 2014 QS295, 2012 JR4) are NOT noise: chi2-gain 18-20%, z~5, physically plausible
# A2 on well-observed multi-opp NEOs JPL happens to fit gravity-only -- most likely real
# Yarkovskys JPL simply hasn't solved for, not engine artifacts (the EXTREME low-q strong-GR
# class, where a force-model deficiency would bite, fired 0/30).
NONGRAV_CHI2_GAIN  = 0.15   # required fractional weighted-chi2 reduction (effect size)
NONGRAV_FTEST_ALPHA = 0.05  # nested F-test significance for the added nongrav parameter(s)
# Detection significance required to REPORT the nongrav -- the cut that makes our fire/no-fire
# match JPL's published Yarkovsky catalog (i.e. emulate JPL: report a nongrav iff JPL would).
# Significance is sqrt(F) from the nested F-test (the chi2-drop t-statistic), NOT |A|/sigma from
# the linearized covariance: the latter is unreliable when the Jacobian is ill-conditioned (e.g.
# 2007 XB23 cuts chi2 70% with F=76 -- sqrt(F)=8.7 -- yet its covariance gives a spurious z=0.6,
# which a raw-z cut would wrongly reject). Calibrated on the JPL a<1.6 A2 population: all real
# detections clear sqrt(F)>=5.6, while the moderate-significance objects JPL fits gravity-only --
# the ones we'd otherwise "discover" (2022 AV4, 2014 QS295, 2012 JR4) -- sit at sqrt(F) 5.0-5.2.
# A 5.5 cut separates them: drops those three (control fire rate 2.0% -> 0%) at no cost to the
# real detections. (The effect-size bar still guards the large-N significant-but-trivial case.)
NONGRAV_MIN_Z      = 5.5    # min sqrt(F) significance to report (matches JPL's detection bar)
NONGRAV_SRP2_A1_Z  = 7.0    # to UPGRADE a justified Yarkovsky (A2) to the A1+A2 model, the radial
                            # A1 must be INDEPENDENTLY significant at this marginal z in the joint
                            # fit (not just lower the joint chi2 -- a degenerate A1 can do that).
                            # Set well above the degenerate cases (2008 DB A1z~4.3, 2011 CL50 ~2.4)
                            # and below the genuine SRP+Yarkovsky 2009 BD (A1z~11). See _ng_choice.
NONGRAV_DROP_WORST = 2      # worst-residual obs masked OFF before the model comparison
NONGRAV_DISCOVER_NFEV = 40  # LM cap for the model-comparison fits DURING auto-discovery (not the
                            # direct UI refine_nongrav, which keeps the full budget). A poorly-
                            # constrained candidate (e.g. one A-term on a NEO) can grind to the old
                            # 200 cap WITHOUT converging (status=0) while contributing nothing the
                            # selection uses; the well-determined models converge in <=21 evals, so
                            # 40 leaves ample margin. 2011 CL50's discovery: ~15s -> ~5s, result
                            # unchanged; XB23-class fits (all converge in <20) are untouched.
NONGRAV_DISCOVER_TOL = 1e-7  # LM xtol/ftol for the model-COMPARISON trials only. The selection
                            # statistic (weighted-chi2 gain / sqrt(F)) settles in ~5 evals, but at
                            # the tight 1e-10 the LM keeps taking sub-decision-relevant steps to the
                            # nfev cap. Loosening to 1e-7 leaves every decision unchanged (Bennu/VD32/
                            # 2018 KL still decline; 2003 BN4 / 2011 CL50 / 2009 OS5 still fire; 2008
                            # DB still picks a clean A2-only Yarkovsky over the degenerate A1+A2) while
                            # ~halving discovery on the common decline path (Bennu 3.8s->1.7s). The cut
                            # is calibrated to 2008 DB's fine SRP<->Yarkovsky chi2 margin: 1e-6 corrupts
                            # that ranking (it declines) and 1e-4 drops BN4 outright, so 1e-7 is the
                            # loosest safe value. The CHOSEN model is re-fit at the tight default before
                            # delivery, so an APPLIED nongrav orbit keeps full precision. Selection stays
                            # ungated by systematics -- this changes only the LM budget, not the criteria.
# BIC selection. A nongrav model is justified when its Bayesian Information Criterion
# improves on gravity by NONGRAV_BIC_MARGIN -- dBIC = (chi2_grav - chi2_model) - dp*ln(N), where dp
# is the added coefficient count. This subsumes the two hand-set floors below (NONGRAV_CHI2_GAIN,
# NONGRAV_MIN_Z) with ONE principled bar and removes their N-dependence (a fractional chi2 cut means
# something different on 30 residuals than on 1200; ln(N) is exactly that correction). Margin 15 is
# "very strong" on the Kass-Raftery scale and, scored against JPL's published Yarkovskys on the gate
# population, lifts recall 67% -> 86% (recovers 2003 HM and Bennu, which the 0.15/5.5 floors refuse)
# at ~+1 real false positive. The old floors are kept as constants for the comet model sequence / reference.
NONGRAV_BIC_MARGIN = 15.0

def _dbic(chi2_ref, chi2_trial, dp, N):
    """dBIC = (chi2_ref - chi2_trial) - dp*ln(N): the evidence for a model with ``dp`` more
    parameters than the reference, on the SAME N residuals -- the one bar every
    non-gravitational selection is decided against (>= NONGRAV_BIC_MARGIN). Written ONCE
    so every deciding site shares one N floor. The floor is N >= 2 (ln 1 = 0
    would charge nothing for a parameter; N is a residual count, never below 2 on a fit
    that exists) and ``None`` for N is that floor too."""
    return (float(chi2_ref) - float(chi2_trial)) - dp * math.log(max(float(N or 2), 2.0))


# Second bar on discovery: an AUTO-DISCOVERED nongrav must also
# improve the raw arcsec rms on the same mask by this fraction -- "does it actually explain
# anything you can see". BIC keeps significance; this keeps visibility; radar overrides both
# (an optical trial's coefficient is provisional on a radar object -- 2003 HM's real signal
# needs the joint solve, and the dense mega-arcs whose real signal is raw-invisible -- 65717
# 0.0%, Ryugu 0.5% -- are all radar objects, so the suppression IS the dense exemption).
# The 8% sits where the measured distributions put seven hand-adjudicated object-level verdicts,
# all reproduced exactly: phantoms 2021 LW3 2.0% / 2022 OC3 5.6% below it; real 2003 HM
# 11.7% / 2014 US7 14.3% / 2004 JN1 43% / 2003 BN4 68% / 2010 VQ 77% above it. Any floor in
# 6-11% does that; 8% is the middle. The measured price, accepted by design: ~26
# of 42 low-dBIC-tail JPL-published positives fall below 8% -- detections that cannot be
# seen in the data we fit; their values remain reachable through the forced leg, and every
# revert records its gain. PYROORB_NG_MASK_RECHECK=0 disables the whole recheck.
NONGRAV_MIN_RMS_GAIN = 0.08

# The unified delivered verification's jackknife leg is paid only in the marginal
# band -- necessity dBIC under this multiple of the margin. 16 capped delete-1 refits cannot
# plausibly overturn dBIC >= 60 (and the concentration-carried route to a FAKE overwhelming
# margin is already closed by the shared-mask and raw-visibility bars), while in [15, 60) the jackknife is the one
# instrument that sees a tracklet-correlated systematic no likelihood quantity can.
NONGRAV_JK_SKIP_FACTOR = 4.0

# The per-model fields kept on the discovery record (`compare` / `retest`). One
# tuple so the three views cannot drift apart -- they are read side by side.
_NG_COMPARE_KEYS = ("rms", "chi2", "chi2_gain", "F", "pval", "ftest_ok", "z", "phys_ok",
                    "params", "diag")

# A1 = radial SRP (1/r^2); A2 = transverse Yarkovsky (1/r^2); A1+A2 = the two together.
_NG_TRIALS = (("srp", ("A1",)), ("yarkovsky", ("A2",)), ("srp2", ("A1", "A2")),
              ("srp3", ("A1", "A2", "A3")))

# The srp3 step is FITTED only when the best 1-2 axis trial is still sigma-strained -- its
# normalized rms above this after explaining what it can. A normal delivery sits at 0.4-0.7;
# 2009 HC's A2-only yarkovsky sat at 0.958 because the object's real signal has an
# OUT-OF-PLANE component (A3 marginal z=35, chi2 432 -> 152, rms 0.762" -> 0.407") that no
# 2-axis model can express -- systematics visible by eye in the residuals. Gating the step on
# the strain keeps the discovery cost at three trials for the ~99% of objects a 1-2 axis
# model already explains (see _srp3_continue).
NONGRAV_SRP3_STRAIN = 0.85

def _srp3_continue(out, key):
    """continue_fn for the asteroid model sequence: everything runs eagerly except the srp3 step,
    which is fitted only when the best model so far is still strained (its normalized rms
    above NONGRAV_SRP3_STRAIN -- unexplained systematics remain). Judges the SUB-models'
    strain by construction: it is consulted before srp3 is fitted, so a settle round where
    srp3 cleaned the mask still re-fits it (the 1-2 axis trials stay strained on the signal
    the mask kept).

    A radar object is judged like any other. Radar used to stand this step down, on 2003 HM:
    its optical Yarkovsky sat 6x low and an optical srp3 absorbed the misfit into an A3 at
    z = 12. That was the solver stopping short on an inaccurate Jacobian
    (force_assist.state_steps), not a limit of the optical data; converged, srp3 gains 0.3
    in chi2 there. Radar objects with a real A3 exist (2016 NJ33, 2016 GW221 in JPL's list)."""
    if key != "srp2":
        return True
    N = out.get("N") or 0
    if not N:
        return False
    best = min((d["chi2"] for d in out["models"].values() if d.get("fit") is not None),
               default=float("inf"))
    best = min(best, out.get("chi2_0", float("inf")))
    return bool(best / N > NONGRAV_SRP3_STRAIN ** 2)


def _asteroid_phys_ok(f, axes):
    """Physical-plausibility test for the asteroid Yarkovsky/SRP family: a loose flat area/mass
    ceiling on the radial A1. This is the SELECTION guard; it is deliberately generous so discovery
    still PICKS an SRP model for high-area/mass outliers (rocket bodies, dark comets).

    The transverse A2 is deliberately NOT gated here. A size-aware Yarkovsky ceiling
    is a statement about an ASSUMED diameter -- H via an assumed albedo, uncertain by a factor of a
    few -- and using it to veto a detection lets a soft size prior overrule the astrometry. 2008 NA
    is the case: A2 = -4.4e-12 against a ceiling of ~1.2e-12 at H=23.8, yet the detection is
    z=5.6 with a 22-40% chi2 gain and it takes the fit from 94/131 @ 0.951" to 117/131 @ 0.829".
    A body ~25 m rather than the assumed ~40 m clears the ceiling outright, and a genuinely
    non-thermal (outgassing / dark-comet) A2 is exactly the kind of object worth SEEING rather
    than silently declining. So it stays REPORTED and never blocks: ng.nongrav_physical_warnings
    raises "A2 exceeds the size-aware Yarkovsky ceiling for this body" on the delivered orbit --
    the same advisory treatment the sharper H-aware implied-density check on A1 already gets --
    and the user judges it. The statistical gates remain the sole arbiters of whether a term fires
    -- those are the BIC bar (NONGRAV_BIC_MARGIN) and the nested F-test, not the
    chi2-gain / NONGRAV_MIN_Z floors this sentence used to name.

    The SIGN of A1 is a different matter from its size. A negative A1 is
    a radial acceleration TOWARD the Sun, and neither mechanism the model stands for can produce
    one: solar radiation pressure pushes outward, and so does out-gassing (the Marsden A1 is the
    sunward-side sublimation recoil). A 6-sigma coefficient with an impossible sign is therefore
    not a weak detection to be reported with a caution -- it is the model absorbing something else
    (a station's catalogue bias, a timing offset, a pre-Gaia apparition), and selecting it ships a
    systematic as physics. 2008 NA is the case: once the srp2 trial CONVERGED it beat
    yarkovsky by 120 in BIC with A1 = -8.4e-11 at z=6, and the A2-ceiling tie-break picked it. So a
    negative A1 fails selection; the size test stays as loose as ever, and the delivered orbit's
    advisory (nongrav_physical_warnings) still names a negative A1 when an explicit --nongrav /
    UI fit asks for one.

    The default for _ng_evaluate (the comet path supplies _comet_phys_ok instead)."""
    import pyroorb.nongrav as ng
    if "A1" not in axes:
        return True
    a1 = f.nongrav_params.get("A1", 0.0)
    return a1 > 0.0 and ng.a1_is_plausible(a1)


def _ng_choice(models, out=None):
    """Pure model-selection rule (no fitting). `out` (the _ng_evaluate result, unused here) is
    accepted only so this shares the generic choice_fn(models, out) signature with the comet
    model sequence. `models` maps each trial key to a dict with keys:
    chi2 (weighted chi2 of the fit), chi2_gain (fractional chi2 reduction vs gravity, 0..1),
    ftest_ok (the nested F-test vs gravity is significant at NONGRAV_FTEST_ALPHA), phys_ok (all
    params physically plausible). Returns the justified model key or None. A model is justified iff its BIC improves on
    gravity by NONGRAV_BIC_MARGIN AND ftest_ok AND phys_ok. dBIC = (chi2_grav -
    chi2_model) - dp*ln(N); this ONE principled bar subsumes the old hand-set floors
    (NONGRAV_MIN_Z, and NONGRAV_CHI2_GAIN as a justification floor -- both kept as the fallback for
    a caller that passes no gravity baseline; note NONGRAV_CHI2_GAIN is NOT retired, it still
    decides the srp2 upgrade via `_beats` on every call)
    and removes their N-dependence. Scored against JPL's published Yarkovskys on the gate population
    it lifts recall 67% -> 86% (recovers 2003 HM and Bennu, refused by the floors) at ~+1 false positive.

    PHYSICAL PRIOR (this regime is q<1.4, multi-opposition asteroids): the gate-triggering signal
    is a SECULAR residual trend that accumulates over revolutions -- which is the signature of the
    transverse Yarkovsky term A2. A RADIAL SRP (A1) produces no secular semi-major-axis drift, so
    it cannot create that signal; a fitted A1 is partly degenerate with A2 and mostly just absorbs
    systematics (the SRP<->Yarkovsky mis-attribution). So whenever the A2-only model is justified
    it WINS -- UNLESS the radial A1 is *also* independently, strongly detected (a genuine
    SRP+Yarkovsky object), in which case the A1+A2 model is reported so BOTH terms are recovered.
    A1 / A1+A2 are otherwise considered only as a fallback when Yarkovsky is not justified."""
    import pyroorb.nongrav as ng_mod
    def _sig(k):                                  # sqrt(F): the chi2-drop significance (robust)
        F = models[k].get("F") or 0.0
        return math.sqrt(F) if F > 0 else 0.0
    # BIC justification: dBIC over gravity >= NONGRAV_BIC_MARGIN, and physically plausible.
    # ftest_ok kept as a mild sanity floor (a model BIC-justified but F-insignificant would be odd).
    _chi2_0 = (out or {}).get("chi2_0"); _N = (out or {}).get("N")
    def _dbic_over_gravity(k):
        if _chi2_0 is None or not _N or _N <= 0:
            return None
        dp = len(ng_mod.model(k)["params"])          # coefficients this model adds over gravity
        return _dbic(_chi2_0, models[k]["chi2"], dp, _N)
    def _justified(k):
        d = _dbic_over_gravity(k)
        if d is None:                                # no baseline available -> fall back to the floors
            return (models[k]["chi2_gain"] >= NONGRAV_CHI2_GAIN and models[k]["ftest_ok"]
                    and models[k]["phys_ok"] and _sig(k) >= NONGRAV_MIN_Z)
        return d >= NONGRAV_BIC_MARGIN and models[k]["ftest_ok"] and models[k]["phys_ok"]
    just = {k: _justified(k) for k in models}
    def _beats_frac(a, b): return (b - a) / b >= NONGRAV_CHI2_GAIN if b and b != float("inf") else False
    def _beats(a, b, dp=1):
        # A richer model replaces a simpler pick only when it ALSO clears the BIC margin over that
        # pick on the dp terms it adds -- the rule every other nongrav step obeys
        # (_parsimony_choice); the fractional gain alone let a term that bought less than its
        # BIC price in.
        if not _beats_frac(a, b):
            return False
        return _N is None or not _N or _dbic(b, a, dp, _N) >= NONGRAV_BIC_MARGIN
    # UPGRADE a justified pick to the full 3-axis model, same shape as the srp2 upgrade below
    # PLUS the raw-visibility discipline: srp3 must be BIC-justified (dp=3), decisively beat
    # the pick on chi2, carry an independently-determined NEW axis (marginal z over
    # NONGRAV_SRP2_A1_Z -- not just a joint-chi2 drop a degenerate axis could buy), AND improve
    # the PICK's raw arcsec rms by NONGRAV_MIN_RMS_GAIN on this same mask. The
    # fourth clause is the same floor _ng_mask_recheck applies to every detection, aimed at the upgrade
    # comparison: weighted chi2 and a formal marginal z are exactly the currencies a
    # tracklet-correlated systematic can buy, raw visibility is not. The step is rarely even
    # fitted (_srp3_continue); when it is, this is 2009 HC's shape -- an out-of-plane A3 at
    # z=35 no 2-axis model can express, srp3 47% visibly better than the sigma-strained
    # A2-only pick -- while 2007 EG's strained arc offered an srp3 that cleared the first
    # three clauses yet barely moved the raw rms, and upgrading it stole a solid Yarkovsky.
    def _srp3_upgrade(cur):
        m3 = models.get("srp3")
        _dp3 = len(ng_mod.model("srp3")["params"]) - len(ng_mod.model(cur)["params"])
        if not (m3 and just.get("srp3") and _beats(m3["chi2"], models[cur]["chi2"], _dp3)):
            return None
        new_axes = set(ng_mod.model("srp3")["params"]) - set(ng_mod.model(cur)["params"])
        z3 = m3.get("z") or {}
        if max((z3.get(a, 0.0) for a in new_axes), default=0.0) < NONGRAV_SRP2_A1_Z:
            return None
        rms_cur, rms_3 = models[cur].get("rms"), m3.get("rms")
        if not rms_cur or rms_3 is None or (rms_cur - rms_3) / rms_cur < NONGRAV_MIN_RMS_GAIN:
            return None
        return "srp3"
    if just["yarkovsky"]:
        # UPGRADE to A1+A2 only when the radial term is independently, strongly significant: its
        # MARGINAL z in the joint fit clears NONGRAV_SRP2_A1_Z *and* adding it decisively beats
        # A2-only on chi2. The marginal-z gate (not chi2 alone) is what separates a real SRP+Yark
        # object (2009 BD: A1 z~11, both terms recovered near JPL) from a DEGENERATE A1 that lowers
        # the joint chi2 without being independently determined (2008 DB A1 z~4.3, 2011 CL50 ~2.4).
        a1z = (models.get("srp2", {}).get("z") or {}).get("A1", 0.0)
        # The size-aware A2 ceiling no longer VETOES a Yarkovsky detection (by design: see
        # _asteroid_phys_ok -- a soft size prior must not overrule the astrometry). It still gets to
        # break a CHOICE BETWEEN TWO JUSTIFIED MODELS, which is a different question: when A2-only
        # wants a coefficient beyond what a body of this size can plausibly produce thermally, and
        # a richer model explains the SAME data decisively better, the richer model is the better
        # description whether or not its A1 is independently pinned. 2026 NA1 is the case -- A2-only
        # asks for +8.3e-12 at rms 0.886" while A1+A2 reaches 0.530" (chi2 325 -> 81), and its A1's
        # marginal z of 5.2 sits just under NONGRAV_SRP2_A1_Z, so without this the A2-only model
        # wins on the physical prior alone and we ship the worse fit. Where the A2 IS within the
        # ceiling the rule is untouched, and where no richer model is decisively better (2008 NA:
        # srp2 stalls at +0%) Yarkovsky still wins with its ceiling breach merely REPORTED.
        _a2 = abs(float((models["yarkovsky"].get("params") or {}).get("A2", 0.0)))
        _H = None
        try:
            _H = (out or {}).get("grav").absolute_magnitude()[0]
        except Exception:
            pass
        _a2_over_ceiling = bool(_a2) and not ng_mod.a2_is_plausible(_a2, H=_H)
        pick = "yarkovsky"
        if (just.get("srp2") and _beats(models["srp2"]["chi2"], models["yarkovsky"]["chi2"])
                and (a1z >= NONGRAV_SRP2_A1_Z or _a2_over_ceiling)):
            pick = "srp2"
        return _srp3_upgrade(pick) or pick
    # Yarkovsky not justified -> fall back to the radial-SRP models (rare in this gate). Take the
    # two-parameter A1+A2 only if it decisively beats A1-only, else A1 if it stands on its own.
    # srp3 stays an UPGRADE of a justified pick only -- a 3-axis model justified while no
    # sub-model stands is not a shape we deliver unseen (no case yet; revisit if one appears).
    # srp2 is held to the BIC margin over srp only when srp itself stands; otherwise its
    # comparison is with gravity, which `just` already made (1999 SH10: A1 and A2 alone miss
    # the bar, A1+A2 clears gravity by dBIC 24).
    _srp2_over_srp = (_beats(models["srp2"]["chi2"], models["srp"]["chi2"]) if just["srp"]
                      else _beats_frac(models["srp2"]["chi2"], models["srp"]["chi2"]))
    if just["srp2"] and _srp2_over_srp:
        return _srp3_upgrade("srp2") or "srp2"
    if just["srp"]:
        return _srp3_upgrade("srp") or "srp"
    return None


def _ng_eval_as(ctx, ev, mask, src, sub_key):
    """Weighted chi2 of `src`'s solution EVALUATED -- one residual sweep, no fitting --
    under the NESTED model `sub_key`: the 6-state as it stands, `sub_key`'s axes at src's
    fitted values, the extra axes zeroed. The sub-model side of the baseline floor:
    what the smaller model could achieve at the richer trial's own orbit. Uses ev.sig_ra/
    sig_dec so the number is in exactly the currency the trial chi2s (rms_norm^2 * N) are."""
    import pyroorb.nongrav as ng
    idx = np.flatnonzero(np.asarray(mask, bool))
    spec = ng.model(sub_key)
    A = [float((src.nongrav_params or {}).get(ax, 0.0)) if ax in spec["params"] else 0.0
         for ax in ("A1", "A2", "A3")]
    tt = ev.times_tdb[idx]
    Rs = [ev.Robs[i] for i in idx]
    resid, _jac, _ = fo._make_ng_residual(ctx["backend"], ctx["epoch_tdb"], tt, Rs,
                                       ev.ra[idx], ev.dec[idx], ev.cosd[idx],
                                       ev.sig_ra[idx], ev.sig_dec[idx],
                                       spec["gr"], np.empty(0),
                                       a_of_p=lambda p: A, free_cols=[],
                                       col_scale=np.empty(0), m=len(idx))
    r = resid(np.asarray(src._state, float)[:6])
    return float(np.sum(r ** 2))


def _floor_sub_models(models, eval_as):
    """Floor each fitted sub-model's chi2 by every richer trial's solution restricted to it, so
    extra axes cannot take credit in the nested comparisons. `eval_as(fit, sub_key)` is that
    restricted chi2; `models` is updated in place; returns whether any chi2 moved.

    A restricted evaluation is compared only with the sub-model's OWN solution evaluated the same
    way, and only the difference is applied. The trial chi2 comes from the delivered residual
    rebuild, `eval_as` from the variational sweep: two integrations of one orbit, and on a
    sensitive one they disagree. 2008 NA's srp2 settled exactly on the yarkovsky solution (A1 = 0,
    same A2) at chi2 227.83, and that same point evaluated at 227.75 here: compared directly, the
    gap floored yarkovsky below the model that contains it."""
    import pyroorb.nongrav as ng
    trial = {k: d["chi2"] for k, d in models.items()}
    own = {}
    moved = False
    for kM, dM in models.items():
        if dM["fit"] is None:
            continue
        pM = set(ng.model(kM)["params"])
        for kS, dS in models.items():
            if dS["fit"] is None or kS == kM:
                continue
            if not (set(ng.model(kS)["params"]) < pM
                    and ng.model(kS)["gr"] is ng.model(kM)["gr"]):
                continue
            try:
                if kS not in own:
                    own[kS] = eval_as(dS["fit"], kS)
                c = trial[kS] + (eval_as(dM["fit"], kS) - own[kS])
            except Exception:
                continue
            if c < dS["chi2"]:
                dS["chi2"] = c
                dS["chi2_floored_by"] = kM
                moved = True
    return moved


# The delivered verification's revert is a keep-the-better net, not a second verdict: it only
# refuses a CATASTROPHIC rebuild (the wrong-basin rms_n-6.0 class), not the ~1% of noise between
# two orbits that are the same orbit. See _verification_outcome.
VERIFICATION_REVERT_MAX_FACTOR = 1.05


def _verification_outcome(why, rms_n_gravity, rms_n_model):
    """What a finished delivered-verification means, as a pure decision: `why` is None for a
    clean pass, else the failing chapter's sentence; the two numbers are the normalized rms of
    the REBUILT pinned-A=0 gravity orbit and of the delivered model orbit. Returns
    (outcome, note) with outcome one of:

      "pass"        -- every chapter held; the model stands, nothing to say.
      "revert"      -- a chapter failed AND the demonstrated gravity orbit is no worse than
                       VERIFICATION_REVERT_MAX_FACTOR x the model's; deliver gravity.
      "unverified"  -- a chapter failed but the gravity orbit is materially WORSE, i.e. the
                       pinned refit landed in the wrong basin. Reverting would hand back a
                       catastrophic orbit, so the model still ships -- and must ship SAYING
                       it is unverified. The first version had no name for this state: it
                       wrote the failing verdict, fell out of the gate with `applied` still
                       True, and left the record reading "necessity: dBIC 3.2 < 15" beside
                       "applied: true" with nothing anywhere naming the refusal.

    A non-finite rms on either side is "unverified" (a rebuild that produced no number is not
    a demonstration), which is what the bare `<=` comparison did with a NaN and is kept
    deliberately: the model is delivered under caution, never replaced by nothing."""
    if why is None:
        return "pass", None
    g, m = float(rms_n_gravity), float(rms_n_model)
    if np.isfinite(g) and np.isfinite(m) and g <= m * VERIFICATION_REVERT_MAX_FACTOR:
        return "revert", f"delivered verification failed -- {why}; reverted to gravity"
    return "unverified", (f"the verification failed ({why}) but the gravity orbit it would "
                          f"deliver instead is worse ({g:.2f} vs {m:.2f} sigma) -- the model "
                          f"was kept and is UNVERIFIED; treat the coefficients as provisional")


def _delivered_verification(f, radar_rows, verbose=False):
    """The UNIFIED post-delivery verification: there are several separate ways to see that an
    orbit does not need its nongrav, so one gate consults them all. It runs at the only place
    the state is actually converged (after _final_reclaim), asking the three independent
    questions every known phantom class failed in SOME instrument while a patchwork of
    separate checks consulted another:

    1. NECESSITY -- does the model beat the gravity it demonstrated? A pinned-A=0 refit
       SEEDED FROM THE DELIVERED 6-STATE (the model's own basin -- the baseline floor's lesson: fixed-state
       evaluation reads co-adaptation, and a cold gravity LM may sit in a worse basin) must
       lose by NONGRAV_BIC_MARGIN, and by the raw-visibility floor
       (NONGRAV_MIN_RMS_GAIN) in plain arcsec.
    2. SIGNIFICANCE -- is the delivered coefficient determined? This is the SAME likelihood
       ratio restated: z_joint = sqrt(chi2_pinned - chi2_model) is the honest (profile-form)
       joint significance of the delivered axes, and the necessity margin IS the z bar
       (dBIC >= 15 with dp=1, N~100 is z_joint >= ~4.4). The LINEAR sigma is recorded next
       to it and flagged when it disagrees -- on a curved A-vs-orbit valley it lies in
       either direction (2012 VP6 read z=0.17 linear on a dBIC-31 claim; both were telling
       the truth about different questions) -- but never decides.
    3. ROBUSTNESS -- does the sign survive resampling? The delete-1-tracklet jackknife
       (otherwise computed lazily, never consulted at delivery) must not have
       every assessed axis spanning zero. Correlated per-tracklet systematics are invisible
       to ANY likelihood quantity -- this is the one leg the first two cannot cover. Paid
       only in the marginal band (necessity dBIC < NONGRAV_JK_SKIP_FACTOR x margin):
       16 capped refits cannot plausibly overturn an overwhelming margin, and the
       concentration-carried route to a fake overwhelming margin is already closed by _ng_mask_recheck.
       An UNASSESSABLE jackknife (too few tracklets) is recorded, never a veto.

    Radar adjudicates, as everywhere in this family: rows pending or applied -> the whole
    verification records "radar adjudicates" and stands down (the joint solve re-derives A
    against radar; every optical-only comparison here is the wrong currency for that orbit).
    A perturber-gated delivery runs the pinned refit under the perturbed backend. On any
    failed chapter the demonstrated gravity orbit is delivered instead, built under a
    DE-CONTAMINATED context (ev.nongrav cleared + the re-anchor meta strip -- the delivered
    ctx/ev carry the active model and would dress the gravity orbit back up as it).
    PYROORB_NG_MASK_RECHECK=0 disables the family. The record lands on the discovery record
    as `verification`, one chapter per question, for the phase-2 scorer and the human.

    TWO ways out end with the model DELIVERED UNVERIFIED, and both say so out loud -- on
    the record AND in `nongrav_warning`, the one advisory channel the CLI and the web
    panel actually render (the discovery record is a diagnostic nothing displays):
      * an EXCEPTION anywhere in the gate (`verification.error`; fail loud, never open --
        a silent swallow would let any future bug disable the whole nongrav-verification family with
        no trace), and
      * a REFUSED REVERT: the chapters failed, but the rebuilt gravity orbit is more than
        1.05x worse in normalized rms, i.e. the pinned refit landed in the wrong basin
        that net exists to catch. Delivering a catastrophic gravity orbit helps nobody,
        so the model stands -- but `verification.revert_refused` records both rms values
        and the verdict becomes "unverified", never a bare failure sitting next to
        `applied: true`."""
    if not getattr(f, "nongrav_model", None) or _fixed_model(f):
        return f                         # a model fixed in advance is not up for a verdict
    ctx = getattr(f, "_ctx", None)
    if ctx is None or os.environ.get("PYROORB_NG_MASK_RECHECK", "1") == "0":
        return f
    disc_all = getattr(f, "nongrav_discovery", None) or {}
    disc = disc_all.get("asteroid") if "asteroid" in disc_all else disc_all.get("comet")
    radar_pending = bool(radar_rows) and os.environ.get("PYROORB_RADAR", "1") != "0"
    if radar_pending or (getattr(f, "radar", None) or {}).get("applied"):
        if disc is not None:
            disc["verification"] = {"skipped": "radar adjudicates"}
        return f
    ev = ctx.get("ev")                       # hoisted so the fail-loud handler below can
    saved_ng = getattr(ev, "nongrav", None)  # always restore the model on ev (see except)
    try:
        import math
        import pyroorb.nongrav as ng
        from scipy.optimize import least_squares
        mask = np.asarray(f._mask, bool)
        idx = np.flatnonzero(mask)
        backend = (fo._AsteroidForce(ctx["backend"], ctx["asteroids"]) if ctx.get("asteroids")
                   else ctx["backend"])
        spec = ng.model(f.nongrav_model)
        resid, jac, _ = fo._make_ng_residual(backend, ctx["epoch_tdb"], ev.times_tdb[idx],
                                          [ev.Robs[i] for i in idx],
                                          ev.ra[idx], ev.dec[idx], ev.cosd[idx],
                                          ev.fit_sig_ra[idx], ev.fit_sig_dec[idx],
                                          spec["gr"], np.empty(0),
                                          a_of_p=lambda p: [0.0, 0.0, 0.0],
                                          free_cols=[], col_scale=np.empty(0), m=len(idx))
        result = least_squares(resid, np.asarray(f._state, float)[:6], jac=jac,
                            method="lm", xtol=1e-10, ftol=1e-10, max_nfev=200)
        chi2_grav = float(np.sum(result.fun ** 2))
        chi2_model = float(np.sum(np.asarray(f._res.fun) ** 2))
        dp = len(spec["params"])
        N = 2 * int(mask.sum())
        dbic = _dbic(chi2_grav, chi2_model, dp, N)
        # the pinned orbit's RAW rms, via a clean evaluation (layout-safe: never unpack fun)
        ev.nongrav = None
        try:
            rms_grav = float(ev.rms_arcsec(np.asarray(result.x, float), mask))
        finally:
            ev.nongrav = saved_ng
        rms_model = float(f.rms_residual())
        gain = (rms_grav - rms_model) / rms_grav if rms_grav > 0 else 0.0
        ver = {"margin": NONGRAV_BIC_MARGIN,
               "necessity": {"chi2_grav_refit": round(chi2_grav, 3),
                             "chi2_model": round(chi2_model, 3), "dp": dp,
                             "dbic": round(dbic, 3), "rms_grav": round(rms_grav, 4),
                             "rms_model": round(rms_model, 4), "rms_gain": round(gain, 4)}}
        why = None
        if dbic < NONGRAV_BIC_MARGIN:
            why = (f"necessity: dBIC {dbic:.1f} < {NONGRAV_BIC_MARGIN:.0f} against the "
                   "gravity orbit the model itself demonstrated")
        elif gain < NONGRAV_MIN_RMS_GAIN:
            # comet models: the floor yields to an overwhelming margin, as in _ng_mask_recheck
            if (str(f.nongrav_model).startswith("comet")
                    and dbic >= NONGRAV_JK_SKIP_FACTOR * NONGRAV_BIC_MARGIN):
                ver["necessity"]["rms_floor_yielded"] = True
            else:
                why = (f"visibility: raw rms gain {100 * gain:.1f}% < "
                       f"{100 * NONGRAV_MIN_RMS_GAIN:.0f}% over the demonstrated gravity")
        z_joint = math.sqrt(max(chi2_grav - chi2_model, 0.0))
        z_lin = {ax: (abs(v) / f.nongrav_sigmas[ax] if f.nongrav_sigmas.get(ax) else 0.0)
                 for ax, v in (f.nongrav_params or {}).items()}
        ver["significance"] = {"z_joint": round(z_joint, 2),
                               "z_linear": {a: round(z, 2) for a, z in z_lin.items()}}
        if z_lin and max(z_lin.values()) < 1.0 and dbic >= NONGRAV_BIC_MARGIN:
            ver["significance"]["linear_sigma_disagrees"] = True  # curved valley; recorded
        if why is None:
            if dbic >= NONGRAV_JK_SKIP_FACTOR * NONGRAV_BIC_MARGIN:
                ver["robustness"] = {"skipped": f"overwhelming (dBIC {dbic:.0f})"}
            else:
                jd = f.nongrav_jackknife_detail()
                assessed = {a: d for a, d in jd.items() if d.get("assessed")}
                ver["robustness"] = {a: {"z": round(float(d.get("z") or 0.0), 2),
                                         "spans_zero": bool(d.get("spans_zero"))}
                                     for a, d in assessed.items()}
                if not assessed:
                    ver["robustness"] = {"not_assessed": True}
                elif all(d.get("spans_zero") for d in assessed.values()):
                    why = ("robustness: every assessed coefficient's delete-1-tracklet "
                           "cloud spans zero -- the sign does not survive resampling")
        if disc is not None:
            ver["verdict"] = "pass" if why is None else why
            disc["verification"] = ver
        if why is None:
            return f
        # revert: deliver the demonstrated gravity orbit, decontaminated (see docstring)
        ctx_g = {k: v for k, v in ctx.items() if not k.startswith("nongrav")}
        meta_g = {**(ctx.get("meta") or {})}
        for key in ("nongrav_model", "nongrav_params", "nongrav_sigmas", "nongrav_warning",
                    "nongrav_asteroids"):
            meta_g.pop(key, None)                  # the re-anchor path's strip recipe
        ctx_g["meta"] = meta_g
        ev.nongrav = None
        try:
            orb = fo._build_orbit(ctx_g, np.asarray(result.x, float), mask, result, f.history)
        except Exception:
            ev.nongrav = saved_ng
            raise
        outcome, reason = _verification_outcome(why, orb.rms_normalized(),
                                                f.rms_normalized())
        if outcome == "revert":
            if disc is not None:
                _withdraw(disc, reason)
            orb.nongrav_discovery = disc_all
            if verbose:
                print("  discover: " + reason)
            return orb
        # THE REVERT WAS REFUSED. The chapters failed, but the gravity orbit this gate
        # would deliver instead is materially WORSE than the model -- the wrong-basin
        # class the 1.05 net exists to catch -- so the model still ships. That is the
        # right call (delivering a catastrophic gravity orbit helps nobody), but it must
        # not ship looking verified: the first version wrote the failing verdict above
        # and then fell out of the gate leaving `applied` True, so the record said
        # "necessity: dBIC 3.2 < 15" and "applied: true" side by side with nothing
        # naming the refusal. Say both things, in the record and to the user -- this is
        # the same "delivered unverified" state the except-branch below is loud about,
        # reached through a different door.
        ev.nongrav = saved_ng                      # keeping the model; re-arm its ev
        if disc is not None:
            ver["revert_refused"] = {"rms_n_gravity": round(float(orb.rms_normalized()), 4),
                                     "rms_n_model": round(float(f.rms_normalized()), 4)}
            ver["verdict"] = "unverified: " + reason
        fo._ng_warn_on(f, reason)
        if verbose:
            print("  discover: " + reason)
    except Exception as ex:
        # FAIL LOUD, never open. A bare swallow here would deliver the model UNVERIFIED
        # with no trace -- the exact failure mode this gate exists to prevent, one door
        # down: any future bug in the gate silently disables the whole nongrav-verification family.
        # The model is still delivered (an erroring instrument is not evidence against
        # the detection), but the record says the verification did not run, so the
        # phase-2 scorer and a human reviewer can see the hole instead of a clean pass.
        if ev is not None:
            ev.nongrav = saved_ng                  # whatever probe cleared it, re-arm it
        msg = f"{type(ex).__name__}: {ex}"
        if disc is not None:
            rec = disc.get("verification")
            if not isinstance(rec, dict):
                rec = disc["verification"] = {}
            rec["error"] = msg                     # keeps any chapters already recorded
            rec.setdefault("verdict",
                           "error: verification did not complete; model delivered unverified")
        # ...and SAY so on the orbit. `nongrav_discovery` is a diagnostic record no
        # surface renders; the advisory warning is the one channel the CLI and the web
        # panel both show, so an unverified delivery reaches the human who has to judge
        # the coefficients instead of only the phase-2 scorer.
        fo._ng_warn_on(f, f"the delivered-model verification did not complete ({msg}) -- the "
                       f"model was kept and is UNVERIFIED; treat the coefficients as "
                       f"provisional")
        if verbose:
            print(f"  discover: delivered verification ERRORED ({msg}); "
                  "model delivered unverified")
    return f


def _ng_delivery_sane(final, fit, sel2, info, verbose=False):
    """The last word before a discovered model is delivered: it must be an ORBIT. A model
    orbit past CATASTROPHIC_RMS_N on its own included observations, replacing a gravity
    orbit that was not, is refused with a reason -- however large its dBIC. The selection
    compares the model against the gravity BASELINE on the re-included full arc, and when
    that baseline is itself garbage (21P: the published seed cannot hold a 124-year arc
    gravity-only, 2622" on 7432 obs) every step "gains +97%" against it and comet2 is
    delivered at 491" with A1 = 7e-8 -- a hundred times any comet's -- while a clean
    1246-obs apparition orbit sat one stage upstream. The re-include-everything premise
    (the gravity exclusions were the missing force) is what fails there, and this is the
    place it can be caught without touching the selection rule. A model orbit that is
    catastrophic when the incoming fit ALSO was is left to the existing rules (the
    verification chapters, the reclaim), since refusing it would deliver nothing better."""
    try:
        rn_final = float(final.rms_normalized())
        rn_in = float(fit.rms_normalized())
    except Exception:
        return True
    if rn_final > fo.CATASTROPHIC_RMS_N and rn_in <= fo.CATASTROPHIC_RMS_N:
        info["reason"] = (f"delivered model orbit is catastrophic ({rn_final:.1f} sigma on "
                          f"{final.n_observations()} obs) where the gravity orbit was not "
                          f"({rn_in:.1f} sigma on {fit.n_observations()}); the model cannot span "
                          "the re-included arc -- reverted to gravity")
        if verbose:
            print("  discover: " + info["reason"])
        return False
    return True


def _keep_better_gravity(ctx, fit, sel, info, verbose=False):
    """The baseline floor's keep-the-better corollary: a DECLINED discovery whose trials demonstrated
    a better-converged gravity orbit (the baseline floor's `grav_floor_state`) hands that
    orbit forward instead of discarding it -- the trial found gravity evidence, not force
    evidence, and the fit should not be poorer for having looked. One seeded polish LM
    (starting AT the demonstrated minimum), guarded keep-the-better; on any failure the
    original fit stands. 2012 VP6: the pipeline's own gravity sat at 0.323\" while a trial's
    6-state held 0.249\". Never an unbound orbit in place of a bound one: the trials' gravity
    solve is free, and an unbound orbit is earned elsewhere, against the bound one (two nights of
    2014 HH101 came back at e = 37823)."""
    st = (sel or {}).get("grav_floor_state")
    if st is None:
        return fit
    try:
        ev = ctx["ev"]
        mask = np.asarray(fit._mask, bool)
        st2, result = ev.fit(np.asarray(st, float)[:6].copy(), mask, thin=False, polish=True)
        orb = fo._build_orbit(ctx, st2, mask, result, fit.history)
        if orb.elements()["e"] >= 1.0 > fit.elements()["e"]:
            info["kept_better_gravity"] = {"refused": "unbound"}
            return fit
        if orb.rms_normalized() < fit.rms_normalized():
            info["kept_better_gravity"] = {"rms_n": round(float(orb.rms_normalized()), 4),
                                           "was": round(float(fit.rms_normalized()), 4)}
            if verbose:
                print(f"  discover: declined, but kept the better gravity orbit a trial "
                      f"demonstrated (rms_n {fit.rms_normalized():.3f} -> "
                      f"{orb.rms_normalized():.3f})")
            return orb
    except Exception as ex:
        # Best-effort by design (the original fit legitimately stands), but a bare swallow
        # would also hide a real bug in the seeded polish forever -- record it on the
        # discovery info, where kept_better_gravity would have gone. No reader indexes
        # into this dict, so an error shape is safe.
        info["kept_better_gravity"] = {"error": f"{type(ex).__name__}: {ex}"}
        if verbose:
            print(f"  discover: keep-better-gravity errored ({type(ex).__name__}: {ex}); "
                  "original fit stands")
    return fit


def _ng_evaluate(ctx, seed_state, history, mask, max_nfev, verbose, warm_fits=None,
                 trials=_NG_TRIALS, phys_fn=None, choice_fn=None, continue_fn=None,
                 cold=True):
    """Fit gravity + each nongrav `trials` entry on a FIXED `mask`, score them, and return the
    justified choice. Pure comparison -- no rejection, no mask edits.

    `trials` is a sequence of (model_key, axes) pairs; `phys_fn(fit, axes)->bool` is the physical-
    plausibility test for the fitted coefficients (default: the asteroid Yarkovsky/SRP bounds);
    `choice_fn(models, out)->key|None` is the selection rule (default: _ng_choice). The comet path
    passes the comet model sequence, _comet_phys_ok and _ng_comet_choice; the asteroid path uses the
    defaults and is byte-identical to before this generalization.

    Scoring is on the WEIGHTED chi2 (sum of normalized residuals^2 over the included obs), the
    same data for gravity and every trial. Returns a dict: rms0 (gravity raw-arcsec rms, kept
    for display), chi2_0 (gravity chi2), per-model {rms, gain (raw, display), chi2, chi2_gain,
    F, pval, ftest_ok, z, phys_ok, params, sigmas, fit}, and `choice`. This function only
    MEASURES; which model (if any) is justified, and on what clauses, is _ng_choice's rule and
    is documented there -- deliberately not restated here, because the copy that used to live
    in this docstring drifted out of step with it.

    `warm_fits` ({model_key: fit}) is _ng_settle's previous-round solutions, each trial's
    second, warm LM start (see the NESTED WARM START block). `cold=False` SKIPS the from-A=0
    LM for any step that has a warm seed, and with a previous-round seed present skips the
    nested sub-model seed too (the model's own last solution is the better start of the
    two): the settle re-test after a SUBSAMPLED first round (_ng_first_round) already ran the
    cold trial on the subsample, and re-running it on the full arc is the one cost that
    round exists to avoid. A step with no seed still starts cold. Default True is the
    pre-2026-09-05 behaviour, bit for bit."""
    if continue_fn is None and trials is _NG_TRIALS:
        continue_fn = _srp3_continue          # the strain-gated srp3 step (asteroid model sequence)
    import pyroorb.nongrav as ng
    from scipy.stats import f as _f_dist
    phys_fn = phys_fn or _asteroid_phys_ok
    ev = ctx["ev"]
    st0, res0 = ev.fit(np.asarray(seed_state, float), mask, thin=False)
    grav = fo._build_orbit(ctx, st0, mask, res0, history)
    rms0 = grav.rms_residual()
    N = grav.n_resids()                                # scalar residuals = 2 * included obs
    chi2_0 = grav.rms_normalized() ** 2 * N            # weighted chi2 of the gravity fit
    out = {"rms0": rms0, "chi2_0": chi2_0, "N": N, "models": {}, "grav": grav, "choice": None}

    def _gain(rms):  return (rms0 - rms) / rms0 if rms0 > 0 else 0.0
    # SELECTION significance uses the LINEAR covariance z, while the DISPLAYED +/- is the profile-
    # likelihood interval -- two DIFFERENT questions, deliberately: the linear z (with the F-test /
    # chi2-gain, the primary gate) asks "does adding this parameter improve the fit?", the profile
    # asks "is this parameter's VALUE constrained?". For a degenerate term BOTH can hold at once --
    # the fit improves yet the value is unpinned -- so a coefficient can be SELECTED as a detection
    # and still DISPLAYED as ">±/unconstrained". That is not a contradiction, it is the honest state
    # of a degenerate model (the fit is better with the term, but the LOV direction is flat), and the
    # UI shows the ">" precisely to convey it. The weak link is that the z leans on the same fake-tight
    # linear sigma the profile was introduced to distrust; the F-test/gain is the load-bearing gate.
    def _z(f, nm):
        s = f.nongrav_sigmas.get(nm, 0.0)
        return abs(f.nongrav_params.get(nm, 0.0)) / s if s > 0 else 0.0

    def _failed(axes):
        return {"rms": float("inf"), "gain": 0.0, "chi2": float("inf"),
                "chi2_gain": 0.0, "F": 0.0, "pval": 1.0, "ftest_ok": False,
                "z": {nm: 0.0 for nm in axes}, "phys_ok": False,
                "params": {}, "sigmas": {}, "fit": None, "diag": {}}

    staged_out = False
    for key, axes in trials:
        if staged_out:
            # Not fitted (ngscreen.stage_stops): recorded as a trial that justified nothing, so the
            # choice and every later reader see the same shape a failed trial leaves.
            out["models"][key] = {**_failed(axes), "diag": {"staged_out": True}}
            continue
        # The warm seeds this step can start from (see NESTED WARM START below): its best
        # already-fitted sub-model, and the caller's `warm_fits` entry. Gathered first so a
        # cold=False caller can tell whether the cold LM is skippable for this step.
        own = set(ng.model(key)["params"])
        subs = sorted(((k2, d2) for k2, d2 in out["models"].items()
                       if (d2.get("fit") is not None and set(ng.model(k2)["params"]) < own
                           and ng.model(k2)["gr"] is ng.model(key)["gr"])),
                      key=lambda kd: kd[1]["chi2"])
        # The comet models seed from EVERY fitted sub-model, not only the lowest: comet1 and
        # comet_a2 hold different coefficients at zero, and the lower one is not always the
        # better start (55P: comet2 from comet_a2 reached chi2 4304, from comet1 2358). The
        # asteroid sequence keeps its single best seed.
        if trials is not _NG_COMET_TRIALS:
            subs = subs[:1]
        seeds = [(k2, d2["fit"]) for k2, d2 in subs]
        if warm_fits and warm_fits.get(key) is not None:
            # BOTH seeds are kept even when `cold` is False. A previous-round seed used to
            # REPLACE the nested sub-model one here ("the model's own last solution
            # suffices"), which quietly dropped the guard the NESTED WARM START block below
            # exists to provide: a step's minimum chi2 can never exceed its sub-model's, and
            # the sub-model seed is what ENFORCES that on this mask. The previous-round seed
            # cannot stand in for it -- it was fitted on a DIFFERENT mask (on a subsampled
            # accept, ~600 obs of several thousand), so it says nothing about the nesting
            # relation here, and a step left to it alone can land above its own sub-model by
            # the optimizer artefact the block documents (2008 NA round 2: cold srp2 at
            # chi2 836 against yarkovsky's 476). Cost is one extra warm LM per seeded step.
            seeds.append(("previous round", warm_fits[key]))
        f, diag = None, {}
        if cold or not seeds:
            try:
                f = fo.refine_nongrav(grav, key, mask=mask, max_nfev=max_nfev, revert_if_worse=False,
                                      tol=NONGRAV_DISCOVER_TOL,
                                      profile_sigmas=False)   # trials keep the fast linear-sigma z
            except Exception as ex:                   # a trial that won't converge can't justify itself
                if verbose:
                    print(f"  discover[{key}]: fit failed ({type(ex).__name__}: {ex})")
                out["models"][key] = _failed(axes)
                continue
            diag = dict(getattr(f, "nongrav_diag", None) or {})
            diag["chi2_trial"] = f.rms_normalized() ** 2 * N
        # NESTED WARM START. The trials are nested (srp2 = srp + yarkovsky, comet3 = comet2 + A3),
        # so a model's minimum chi2 can never exceed its sub-model's -- yet a COLD trial of the
        # larger model regularly does (2008 NA, round 2: srp2 836 against yarkovsky 476 and srp
        # 577), because the damped LM started at A=0 descends a curved 2-D valley partially and
        # runs out of evals or stalls somewhere its sub-model never had to visit. That is not the
        # data preferring the smaller model, it is an optimizer artefact, and the selection then
        # compares a converged model with an unconverged one. So the larger model ALSO starts from
        # its best already-fitted sub-model's solution (the extra axis at 0) -- one warm LM, at the
        # tol a valley-floor seed needs to hold -- and keeps whichever is lower. By construction
        # chi2(model) <= chi2(best sub-model), which is what nesting means. `warm_from` records it.
        # A second warm start, on a settle re-test: this SAME model's solution from the previous
        # round, whose mask differs by the handful of observations the rejection round moved. The
        # cold path starts every round in the gravity corner again, and only the seed on the valley
        # floor from the last round is guaranteed not to. `warm_fits` is {model: fit} from _ng_settle.
        for label, src in seeds:
            try:
                f_w = fo.refine_nongrav(grav, key, mask=mask, max_nfev=max_nfev, revert_if_worse=False,
                                     tol=fo.NONGRAV_INTERACTIVE_TOL,
                                     profile_sigmas=False, seed_state=fo._lift_nongrav_state(src, key))
                diag.setdefault("chi2_warm", {})[label] = f_w.rms_normalized() ** 2 * N
                if f is None or f_w.rms_normalized() < f.rms_normalized():
                    diag = {**diag, "warm_from": label}
                    f = f_w
            except Exception as ex:                    # the trial as it stands
                if verbose:
                    print(f"  discover[{key}]: warm start from {label} failed "
                          f"({type(ex).__name__}: {ex})")
        if f is None:                                  # warm-only step whose every seed failed
            out["models"][key] = _failed(axes)
            continue
        diag.setdefault("chi2_trial", f.rms_normalized() ** 2 * N)
        phys_ok = phys_fn(f, axes)
        chi2 = f.rms_normalized() ** 2 * N
        chi2_gain = (chi2_0 - chi2) / chi2_0 if chi2_0 > 0 else 0.0
        dp = len(axes); k = 6 + dp; dof = N - k       # nested F-test: gravity (6) vs gravity+dp A's
        F = ((chi2_0 - chi2) / dp) / (chi2 / dof) if (chi2 > 0 and dof > 0) else 0.0
        pval = float(_f_dist.sf(F, dp, dof)) if F > 0 else 1.0
        out["models"][key] = {"rms": f.rms_residual(), "gain": _gain(f.rms_residual()),
                              "chi2": chi2, "chi2_gain": chi2_gain, "F": F, "pval": pval,
                              "ftest_ok": pval < NONGRAV_FTEST_ALPHA,
                              "z": {nm: _z(f, nm) for nm in axes}, "phys_ok": phys_ok,
                              "params": dict(f.nongrav_params), "sigmas": dict(f.nongrav_sigmas),
                              "fit": f, "diag": diag}
        # Lazy model sequence: a nested model family (the comet path) stops fitting further steps once one
        # is not justified over the previous -- the selection would stop there anyway, so the extra
        # fits would be wasted (the common decline on dynamically-cometary asteroids). The asteroid
        # trials run eagerly (NOT a strict model sequence) except the final srp3 step, which
        # _srp3_continue gates on the best sub-model still being sigma-strained (2009 HC).
        if trials is _NG_TRIALS and ngscreen.stage_stops(out, key):
            staged_out = True
            continue
        if continue_fn is not None and not continue_fn(out, key):
            break

    m = out["models"]
    # BASELINE FLOOR, generalized (the old exact-zero clause was 2015 VO142's
    # special case of it). Evaluation is free, so gravity's chi2 is floored by every trial's
    # 6-state EVALUATED at A=0 -- the lowest gravity chi2 anyone demonstrated -- with rms0
    # re-derived in the same breath (the raw currency the visibility floor reads) and
    # the floor STATE kept so a declined discovery can hand a better gravity orbit forward
    # (_keep_better_gravity). The same floor runs one step down: each fitted sub-model's
    # chi2 is floored by every richer trial's solution restricted to it (shared axes at the
    # richer values, extras zeroed), so extra axes cannot take credit in the nested
    # comparisons (_beats, the srp2/srp3 upgrade clauses; _floor_sub_models). Scope, measured on 2012 VP6:
    # these TRIAL-level floors fire only when the axes are already cosmetic AT the trial --
    # a basin escape usually hides inside a CO-ADAPTED (6-state, A) pair (the A-vs-orbit
    # degeneracy: VP6's trial states evaluate to chi2 8e3-3e7 at A=0 yet 35-49 with A), and
    # only the tight-tol delivery refit walks the pair far enough to expose it. THAT case is
    # caught by _delivered_model_recheck at delivery, where the state is actually converged.
    # All gains / F / p re-derived once at the end when any floor moved.
    grav_evals = []
    for d in m.values():
        if d["fit"] is None:
            continue
        try:
            st6 = np.asarray(d["fit"]._state, float)[:6]
            if d["params"] and all(v == 0.0 for v in d["params"].values()):
                grav_evals.append((d["chi2"], st6))     # literally a gravity solution
            else:
                grav_evals.append((float(ev.rms_norm(st6, mask) ** 2 * N), st6))
        except Exception:
            pass
    floored = False
    if grav_evals:
        best_chi2, best_st = min(grav_evals, key=lambda t: t[0])
        if best_chi2 < chi2_0:
            out["chi2_0_baseline"], chi2_0 = chi2_0, float(best_chi2)
            out["chi2_0"] = chi2_0
            out["grav_floor_state"] = np.asarray(best_st, float).copy()
            try:
                out["rms0"] = rms0 = float(ev.rms_arcsec(best_st, mask))
            except Exception:
                pass
            floored = True
    floored = _floor_sub_models(m, lambda src, sub_key: _ng_eval_as(ctx, ev, mask, src, sub_key)) or floored
    if floored:
        for key, d in m.items():
            if d["fit"] is None:
                continue
            dp = len(ng.model(key)["params"]); dof = N - 6 - dp
            d["gain"] = _gain(d["rms"])
            d["chi2_gain"] = (chi2_0 - d["chi2"]) / chi2_0 if chi2_0 > 0 else 0.0
            d["F"] = ((chi2_0 - d["chi2"]) / dp) / (d["chi2"] / dof) if (d["chi2"] > 0 and dof > 0) else 0.0
            d["pval"] = float(_f_dist.sf(d["F"], dp, dof)) if d["F"] > 0 else 1.0
            d["ftest_ok"] = d["pval"] < NONGRAV_FTEST_ALPHA
    out["choice"] = (choice_fn or _ng_choice)(m, out)
    if verbose:
        print(f"  discover: gravity rms0={rms0:.3f}\" chi2={chi2_0:.1f} (N={N})")
        for k, _ in trials:
            d = m.get(k)
            if d is None:                              # lazy model sequence skipped this (and later) steps
                continue
            zt = ", ".join(f"{nm} z={d['z'][nm]:.1f}" for nm in d["z"])
            dg = d.get("diag") or {}
            tell = (f"  warm={dg['warm_from']}" if dg.get("warm_from")
                    else "  STALLED (A never moved)" if dg.get("stalled") else "")
            print(f"  discover[{k:9}]: chi2 {d['chi2']:.1f} (gain {d['chi2_gain']*100:+.0f}%, "
                  f"rms {d['rms']:.3f}\") F={d['F']:.0f} p={d['pval']:.1e} {zt}  "
                  f"ftest={d['ftest_ok']} phys={d['phys_ok']}{tell}")
        print(f"  discover: choice={out['choice']}")
    return out


COHERENT_BLOCK_FRAC    = 0.30  # >= this fraction of ONE apparition's obs rejected = a gutted apparition
COHERENT_BLOCK_MINREJ  = 5     # ... and at least this many rejected obs (ignore tiny apparitions)
COHERENT_BLOCK_NIGHTS  = 2     # ... spanning >= this many DISTINCT nights (a multi-tracklet block)
COHERENT_BLOCK_MAX_OPP = 3     # ... on a FEW-apparition arc only (see below)


def _coherent_block_nights(fit):
    """Detect a GUTTED APPARITION: the GRAVITY fit rejected a large, multi-night block of a single
    apparition. Returns the number of distinct REJECTED nights in the worst such apparition (0 if
    none qualifies). This is the structural tell that a force model (SRP / Yarkovsky) may be wanted
    -- a real out-gassing/SRP signal makes a whole apparition inconsistent under gravity, so the
    reject loop guts it across many tracklets, whereas a lone bad tracklet or a mislink loses ONE
    night (2026 NA1's 2007 apparition: 13/31 rejected over 3 nights). It keeps the cost screen from
    skipping the object (ngscreen.screen) and is the 'multiple tracklets' evidence for the delivery
    guard: a physically-implausible
    coefficient is reported when the block spans >=COHERENT_BLOCK_NIGHTS tracklets (candidate dark
    comet / lost rocket body), but reverted to gravity when it rests on a single tracklet (more likely
    bad astrometry). Gated on the REJECTION FRACTION of one apparition (>=COHERENT_BLOCK_FRAC), so a
    big arc's thin scattered rejections do not trip it.

    Restricted to FEW-apparition arcs (<=COHERENT_BLOCK_MAX_OPP): a continuous force cannot leave many
    apparitions pristine and gut exactly one, so on a long, well-observed arc a lone gutted apparition
    is an apparition-specific DATA problem (e.g. 163693 Atira: 14 clean apparitions + one 37%-rejected
    one -- SRP does not explain it). Returns 0 when unavailable."""
    jds = np.array([o["jd_utc"] for o in fit._obs], float)
    mask = np.asarray(fit._mask, bool)
    if jds.shape != mask.shape or len(jds) < 3:
        return 0
    order = np.argsort(jds)
    js, mk = jds[order], mask[order]
    app = np.zeros(len(js), int)                       # apparition id (find_orb's 238-day opposition gap)
    for i in range(1, len(js)):
        app[i] = app[i - 1] + (1 if js[i] - js[i - 1] > 238.0 else 0)
    if app[-1] + 1 > COHERENT_BLOCK_MAX_OPP:           # long, well-observed arc -> a lone gutted
        return 0                                       #   apparition is bad data, not a force model
    best = 0
    for a in range(app[-1] + 1):
        sel = app == a
        n = int(sel.sum())
        rej = ~mk[sel]
        n_rej = int(rej.sum())
        # NIGHTS: the 12-hour window anchored on each night's FIRST observation
        # (orbit_common.night_index).  round(jd - 0.5) put the boundary at noon
        # UT -- mid-night for F51/F52, T05/T08/T09, 703/G96 -- so one night of
        # rejections at those stations could count as two and clear
        # COHERENT_BLOCK_NIGHTS on its own.  Indexed over the WHOLE apparition,
        # not the rejected subset, so a window anchors on the night's true start.
        _ni = night_index(js[sel])
        rej_nights = len({ni for ni, r in zip(_ni, rej) if r})
        if (n_rej >= COHERENT_BLOCK_MINREJ and n_rej >= COHERENT_BLOCK_FRAC * n
                and rej_nights >= COHERENT_BLOCK_NIGHTS):
            best = max(best, rej_nights)
    return best


NONGRAV_SETTLE_ROUNDS = 3   # reject/re-test rounds allowed for the delivered model and its mask to agree
# SUBSAMPLED FIRST ROUND (2026-09-05). On a large arc the model-comparison trials -- three cold
# LMs plus their warm restarts, each an ASSIST sweep over every included observation -- are
# the whole cost of a seeded fit (10P: 56 of 76 s). The FIRST round only has to find each
# step's approximate solution and say whether anything is justified; so above
# NONGRAV_SUBSAMPLE_MIN_OBS included obs it runs on a stratified subsample (every night kept,
# evenly thinned within the night, then spread over apparitions to ~NONGRAV_SUBSAMPLE_TARGET
# -- the geometry the orbit needs, at a fraction of the sweeps), and the SETTLE round on the
# full arc warm-starts from it with the cold trials skipped (_ng_evaluate cold=False). The
# full-arc re-test stays the arbiter of the model, its mask and its plausibility. RECALL-SAFE
# by construction: a subsample round that declines is discarded and the full round runs as
# before, so no object justified today can be lost -- only the accepted ones get cheaper.
#
# That construction argument covers the DECLINE branch only; the ACCEPT branch was MEASURED
# (2026-09-08). Seventeen nongrav-delivering fixtures were forced down it (MIN=20 with
# NONGRAV_SUBSAMPLE_TARGET scaled per object, thinning 1.8x-8x) and compared against the
# same objects with the subsample off: NO model flip and NO sign flip anywhere, so the
# accept branch does not cost recall on this population. What it did cost, before the
# nested-seed fix in _ng_evaluate above, was a small fit-quality drift -- summed |rms -
# no-subsample| across the 17 fell 7.6x (0.0083" -> 0.0011") once the sub-model seed was
# restored, nearly all of it 2026 NA1's deep-degeneracy arc (0.0070" -> 0.00008",
# reproducible to 6 dp over two runs). Cost of the fix on that population: nil (662 vs 667
# CPU s, both ~9% under the no-subsample 730). CAVEAT: those are FORCED subsamples on
# 36-591-obs objects, not the >=2000-obs production regime -- 21P is the only regression
# fixture that subsamples for real, and it agreed to 8-9 significant figures in all arms.
NONGRAV_SUBSAMPLE_MIN_OBS = int(os.environ.get("PYROORB_NG_SUBSAMPLE_MIN", "2000"))
NONGRAV_SUBSAMPLE_TARGET = 600


def _ng_subsample_mask(ev, mask):
    """A stratified subsample of `mask` for a discovery first round, or None when the
    included set is at or below NONGRAV_SUBSAMPLE_MIN_OBS (the round then runs on `mask`).
    Every calendar night keeps >= 1 obs (evenly spread within the night, like the fitter's
    own _thin), then the evaluator's over-oppositions spread caps the total near
    NONGRAV_SUBSAMPLE_TARGET while keeping each apparition's endpoints. Deterministic --
    the fit must not depend on a random draw."""
    idx = np.flatnonzero(np.asarray(mask, bool))
    if len(idx) <= NONGRAV_SUBSAMPLE_MIN_OBS:
        return None
    days = np.floor(np.asarray(ev.times_tdb, float)[idx]).astype(np.int64)
    uniq = np.unique(days)
    per = max(1, NONGRAV_SUBSAMPLE_TARGET // len(uniq))
    keep = []
    for d in uniq:
        g = idx[days == d]
        if len(g) <= per:
            keep.append(g)
        else:
            keep.append(g[np.linspace(0, len(g) - 1, per).round().astype(int)])
    sub_idx = np.sort(np.concatenate(keep))
    sub_idx = ev._spread_over_oppositions(sub_idx, NONGRAV_SUBSAMPLE_TARGET)
    sub = np.zeros_like(np.asarray(mask, bool))
    sub[sub_idx] = True
    return sub


def _ng_first_round(ev, test_mask, evaluate, info, verbose):
    """Discovery round 1 -- `evaluate(mask) -> sel` -- on the subsample when the arc is large
    enough to warrant one (_ng_subsample_mask), falling back to the full `test_mask` when
    the subsample justifies nothing. Returns (sel, mask_used, subsampled). Records
    `info["subsample"]` = {n_sub, n_full, declined} whenever a subsample was tried."""
    sub = _ng_subsample_mask(ev, test_mask)
    if sub is None:
        return evaluate(test_mask), test_mask, False
    n_sub, n_full = int(sub.sum()), int(test_mask.sum())
    if verbose:
        print(f"  discover: round 1 on a {n_sub}-of-{n_full} stratified subsample")
    sel = evaluate(sub)
    if sel["choice"] is None:
        if verbose:
            print("  discover: the subsample justified nothing; re-running round 1 on the full arc")
        info["subsample"] = {"n_sub": n_sub, "n_full": n_full, "declined": True}
        return evaluate(test_mask), test_mask, False
    info["subsample"] = {"n_sub": n_sub, "n_full": n_full, "declined": False}
    return sel, sub, True


def _ng_settle(sel, test_mask, evaluate, max_nfev, info, verbose, reject_orig_n=None):
    """The rejection round and the model selection, iterated to a FIXED POINT: reject with the
    chosen model active, re-test on the new mask, and if the re-test prefers a DIFFERENT model,
    reject again under that one -- until the model the mask was rejected under is the model the
    re-test chooses, or NONGRAV_SETTLE_ROUNDS is spent.

    One round is not enough because the rejection depends on the model: a richer model (srp2)
    fits residuals a leaner one (yarkovsky) rejects, so the mask it leaves behind is the mask
    for ITS explanation. Delivering the leaner model on that mask -- which is what a single
    reject-then-retest does when the re-test switches -- ships a model on a set of observations
    it never got to judge (2008 NA: round 1 srp2, rejection under srp2 keeps 7 obs yarkovsky
    would drop, round 2 yarkovsky -- 124/131 @ 0.971" for what settles at 117/131 @ 0.829").

    `evaluate(seed_state, mask)` runs the path's own _ng_evaluate; the chosen model is re-fit at
    the tight tol SEEDED from its winning trial before rejecting (see discover_nongrav). Returns
    (sel2, reject_mask): the last re-test and its mask, sel2["choice"] None if a re-test declined
    (the caller reverts, as before). Records every round in info["settle"] and the totals in
    info["rejected_round"] / info["redeemed_round"].

    IF THE BUDGET RUNS OUT MID-FLIP, the fixed point was never reached: the last re-test
    prefers a model the returned mask was NOT rejected under, and returning that pair ships
    exactly the mismatch this function exists to prevent -- the caller delivers
    `sel2["choice"]` on `reject_mask` without ever noticing. So the exhausted case pays one
    final rejection under the model it is about to deliver, and records
    `info["settled"] = False`.

    What that trade buys and what it costs, stated plainly: after the final pass the mask
    HAS been judged by the delivered model (the property whose absence cost 2008 NA 0.14"
    above), but the model's justification was established on the PREVIOUS mask, since
    re-testing again is what the budget just ran out of. Both properties together need an
    unbounded loop, which is what NONGRAV_SETTLE_ROUNDS declines to run. Reverting to
    gravity instead was considered and rejected: an oscillation means every round DID
    justify some nongrav model (a `choice` of None breaks the loop immediately), so the
    disagreement is over WHICH model, and answering "no force at all" is the one answer the
    evidence rules out."""
    import pyroorb.arc_extend as ae

    def _reject_under(model_key, source_sel, mask):
        """Fit `model_key` at the tight tol on `mask` and run the rejection round under it.
        Returns the new mask. Factored out because the exhausted path must do exactly what
        every round does -- a second copy here is how the two would drift."""
        chosen = fo.refine_nongrav(source_sel["grav"], model_key, mask=mask, max_nfev=max_nfev,
                                revert_if_worse=False, profile_sigmas=False,
                                seed_state=fo._lift_nongrav_state(
                                    source_sel["models"][model_key]["fit"], model_key))
        out = mask.copy()
        ae.auto_reject_within_arc(chosen._ctx["ev"],           # nongrav-aware evaluator clone
                                  out,
                                  # _state is the 6-state + k A's; the rejector wants the 6
                                  np.asarray(chosen._state, float)[:6],
                                  orig_n=reject_orig_n)      # None = the whole-record guard
        return out

    model, mask_cur, rounds = sel["choice"], test_mask, []
    # Set at the break, never inferred afterwards: the loop's last statement advances `model`
    # to the re-test's choice, so a post-loop `model == sel2["choice"]` is True whether the
    # fixed point was reached or the budget merely ran out.
    settled = False
    for _ in range(NONGRAV_SETTLE_ROUNDS):
        reject_mask = _reject_under(model, sel, mask_cur)
        # The re-test's GRAVITY baseline is seeded from the last converged GRAVITY orbit, never from
        # the chosen model's 6-state: a nongrav solution's `a` has been traded against its A, and a
        # gravity LM started there can settle in the wrong basin -- 2008 NA's third round put the
        # gravity baseline at 11" rms on a mask a clean gravity fit holds at 1.4", and every trial
        # then "gained +100%" against garbage. The trials, conversely, DO get the last round's
        # solutions as warm starts (see _ng_evaluate).
        grav6 = np.asarray(sel["grav"]._state, float)[:6]
        sel2 = evaluate(grav6, reject_mask,
                        {k: d["fit"] for k, d in sel["models"].items() if d.get("fit") is not None})
        rounds.append({"under": model, "rejected": int((mask_cur & ~reject_mask).sum()),
                       "redeemed": int((~mask_cur & reject_mask).sum()), "choice": sel2["choice"]})
        if sel2["choice"] is None or sel2["choice"] == model:
            settled = True
            break
        if verbose:
            print(f"  discover: re-test prefers {sel2['choice']} over the {model} the mask was "
                  f"rejected under -- settling again")
        model, mask_cur, sel = sel2["choice"], reject_mask, sel2
    if not settled:
        # Budget spent with the re-test still preferring something else. Deliver its choice
        # -- but on a mask that choice has judged (see the docstring).
        if verbose:
            print(f"  discover: {NONGRAV_SETTLE_ROUNDS} settle rounds spent and the re-test "
                  f"still prefers {sel2['choice']} over {model} -- rejecting once more under "
                  f"{sel2['choice']} and delivering unsettled")
        final = _reject_under(sel2["choice"], sel2, reject_mask)
        rounds.append({"under": sel2["choice"], "rejected": int((reject_mask & ~final).sum()),
                       "redeemed": int((~reject_mask & final).sum()), "choice": None,
                       "unsettled_final": True})
        reject_mask = final
    info["settled"] = bool(settled)
    info["settle"] = rounds
    info["rejected_round"] = sum(r["rejected"] for r in rounds)
    info["redeemed_round"] = sum(r["redeemed"] for r in rounds)
    return sel2, reject_mask


def discover_nongrav(fit, max_nfev=NONGRAV_DISCOVER_NFEV, verbose=False):
    """Automatically decide whether a NON-GRAVITATIONAL model is justified for a fit whose
    gravity solution still shows a systematic residual trend, and -- if so -- return the orbit
    refit with that model after a rejection round. Returns (fit_out, info).

    Gate (physical regime only): a bound orbit with q < 1.4 au AND >= 2 oppositions (see
    NONGRAV_Q_MAX_AU for why perihelion, not semi-major axis). Within that regime the
    STATISTICAL SELECTION is the sole arbiter -- a model fires only if it clears the weighted-
    chi2 effect-size bar AND the nested F-test AND the size-aware physical-plausibility ceiling
    (see _ng_evaluate / _ng_choice). We deliberately do NOT pre-screen on a heuristic
    systematic-trend flag: a population check vs JPL showed ident_check.systematic_misfit blocks
    ~13/13 large-A2 Yarkovskys it can't see as a coherent per-night trend (e.g. 2020 GE, A2
    -1.9e-12, recovered at chi2-gain 45%/z9.7), while passing force-model-deficient low-q
    objects the selection then has to reject anyway -- it is a poor filter in both directions.
    Dropping it recovers those detections at no measured false-positive cost (0 FP across the
    very-low-q strong-GR control class, where the chi2 effect-size bar rejects the ~0-2% gains
    a force-model trend produces). The caller is expected to have already done what it can
    gravitationally (including the asteroid-perturber model).

    Procedure (find_orb-style "turn the A's on and compare"): re-include every obs, mask off
    the worst NONGRAV_DROP_WORST by sigma-residual, and hold THAT mask fixed while fitting
    A1 / A2 / A1+A2 against the gravity baseline (see _ng_evaluate for the justification
    rules). If a model is justified, switch it on, run ONE outlier-rejection round with the
    nongrav active, then RE-TEST on the post-rejection mask -- keeping the nongrav only if it
    is still justified there, else reverting to the original gravity fit.

    NB: model selection is a raw-rms-gain + per-parameter significance heuristic; a nested
    F-test / information criterion would be more principled."""
    from pyroorb import ident_check

    info = {"applied": None, "model": None, "reason": None}
    a, _ = fit.semimajor_axis()
    q, _ = fit.perihelion_distance()
    n_opp = fit.n_oppositions()
    sysdesc = ident_check.systematic_misfit(fit)     # reported for context, NOT gated on
    info["gate"] = {"a": a, "q": q, "n_opp": n_opp, "systematic": sysdesc}
    ctx = getattr(fit, "_ctx", None)
    backend = ctx["backend"] if ctx else None
    if ctx is None or not hasattr(backend, "predict_radec_jac_ng"):
        info["reason"] = "needs the ASSIST backend (no nongrav force otherwise)"
        return fit, info
    if not (a is not None and a > 0 and q is not None and 0 < q < NONGRAV_Q_MAX_AU
            and n_opp >= NONGRAV_MIN_OPP):
        info["reason"] = f"gate not met (a={a}, q={q}, n_opp={n_opp})"
        return fit, info
    if verbose:
        print(f"discover_nongrav: a={a:.3f} au, q={q:.3f} au, {n_opp} oppositions "
              f"(systematic flag: {'yes' if sysdesc else 'no'}, not gated)")

    ev = ctx["ev"]
    # Undo any phase-bridge link relaxation so the gravity baseline (rms0, worst-obs selection)
    # and every nongrav trial are compared at the obs' true weight -- the coherent far-apparition
    # offset is the signal under test here, not something to keep down-weighted. (refine_nongrav
    # also restores, defensively, for the direct UI path; both are idempotent.)
    ev.restore_link_relaxation()
    n = ev.n
    # Re-include everything, then drop the worst NONGRAV_DROP_WORST by sigma-residual.
    all_mask = np.ones(n, dtype=bool)
    st_all, _ = ev.fit(np.asarray(fit._state, float), all_mask, thin=False)
    worst = np.argsort(ev.resid_sigmas(st_all))[::-1][:NONGRAV_DROP_WORST]
    test_mask = all_mask.copy()
    test_mask[worst] = False
    info["dropped"] = [int(i) for i in worst]

    screen = ngscreen.screen(ctx, fit, st_all, test_mask)
    if screen is not None:
        info["screen"] = screen
        if screen["skip"]:
            if verbose:
                print(f"  discover: screened out -- a linear step would remove chi2 "
                      f"{screen['gain']:.1f} (< {ngscreen.SCREEN_GAIN:g}) from a gravity fit at "
                      f"chi2/residual {screen['strain']:.2f}; no trial fitted")
            info["reason"] = "screened out: no nongrav model could be justified"
            return fit, info

    sel, _mask1, subsampled = _ng_first_round(
        ev, test_mask,
        lambda m: _ng_evaluate(ctx, st_all, fit.history, m, max_nfev, verbose), info, verbose)
    # Gravity gutting a coherent multi-night block of one apparition is the evidence that the signal
    # rests on several tracklets: the delivery guard below asks it of an unusual radial A1.
    block_nights = _coherent_block_nights(fit)
    info["block_nights"] = block_nights
    info["compare"] = {k: {kk: v[kk] for kk in _NG_COMPARE_KEYS}
                       for k, v in sel["models"].items()}
    info["rms0"] = sel["rms0"]
    info["compare_base"] = {"chi2_0": sel["chi2_0"], "N": sel["N"], "rms0": sel["rms0"]}
    if sel["choice"] is None:
        info["reason"] = "no nongrav model justified"
        return _keep_better_gravity(ctx, fit, sel, info, verbose), info

    # Justified on the frozen mask -> run a rejection round with the chosen model active,
    # then re-test: rejecting obs changes the included set, rms, and significance, which can
    # invalidate the selection (decision: re-test, keep only if still justified).
    # Re-fit the chosen model at the TIGHT tol first: the comparison trial that picked it ran at
    # the loose NONGRAV_DISCOVER_TOL, but the rejection round keys off this orbit's per-obs
    # residuals, so it must be fully converged or it would reject a slightly different obs set
    # (2007 XB23 is sensitive to exactly this). Only the rare detection path pays this fit.
    # SEEDED FROM THE TRIAL THAT WON, not cold from gravity: the trial already found the valley
    # floor, and a cold tight-tol re-fit can land somewhere else -- 2008 NA's delivery once
    # stalled at A2 = 1.7e-15 on a mask where the trial had reached A2 z = 9.5, and shipped a 1.49" orbit for a 0.83" one.
    # The seeded LM starts AT the minimum and only polishes it at the tight tol.
    def _evaluate(seed6, mask, warm_fits):
        return _ng_evaluate(ctx, seed6, fit.history, mask, max_nfev, verbose, warm_fits=warm_fits,
                            cold=not subsampled)      # the subsample already ran the cold trials
    sel2, reject_mask = _ng_settle(sel, test_mask, _evaluate, max_nfev, info, verbose)
    info["retest"] = {k: {kk: v[kk] for kk in _NG_COMPARE_KEYS}
                      for k, v in sel2["models"].items()}
    info["retest_base"] = {"chi2_0": sel2["chi2_0"], "N": sel2["N"], "rms0": sel2["rms0"]}
    if sel2["choice"] is None:
        info["reason"] = "nongrav not justified after rejection round; reverted to gravity"
        return _keep_better_gravity(ctx, fit, sel2, info, verbose), info

    _mrec, _mstill = _ng_mask_recheck(ctx, sel2, reject_mask, max_nfev, verbose)
    info["mask_recheck"] = _mrec
    if not _mstill:
        # `_mrec["why"]` already names its own bar and numbers (dBIC vs NONGRAV_BIC_MARGIN
        # for Phase A, raw rms gain vs NONGRAV_MIN_RMS_GAIN for Phase B) -- appending a fixed
        # "(margin N)" here used to cite the BIC margin even when Phase B's unrelated
        # raw-visibility floor was what actually collapsed, which reads as if the dBIC bar
        # failed when it was never evaluated.
        info["reason"] = (f"same-data re-check: {_mrec.get('why', 'collapsed')}; "
                          "reverted to gravity")
        if verbose:
            print("  discover: " + info["reason"])
        return _keep_better_gravity(ctx, fit, sel2, info, verbose), info

    # The comparison trials ran at the loose NONGRAV_DISCOVER_TOL (decision only). Re-fit the
    # chosen model at the tight default so the DELIVERED orbit is fully converged (same precision
    # as before this speedup -- the loose tol is confined to the throwaway comparison fits).
    # Seeded from the re-test's winning trial, for the reason given at `chosen`.
    _ast = _nongrav_asteroids_gate(fit)
    info["asteroids"] = bool(_ast)
    final = fo.refine_nongrav(sel2["grav"], sel2["choice"], mask=reject_mask,
                           max_nfev=max_nfev, revert_if_worse=False, asteroids=_ast,
                           seed_state=fo._lift_nongrav_state(sel2["models"][sel2["choice"]]["fit"],
                                                          sel2["choice"]))
    if _ast:
        _rec, _still = _asteroids_detection_recheck(ctx, sel2["grav"], final, reject_mask,
                                                    sel2["choice"], sel2["N"])
        info["asteroids_recheck"] = _rec
        if not _still:
            info["reason"] = (f"perturbed re-check: dBIC {_rec['dbic']:.1f} < "
                              f"{NONGRAV_BIC_MARGIN:.0f} -- the planets-only justification was "
                              "absorbing the missing asteroid perturbers; reverted to gravity")
            if verbose:
                print("  discover: " + info["reason"])
            return _keep_better_gravity(ctx, fit, sel2, info, verbose), info
    # Delivery guard. This is a DATA-CONFIDENCE gate, NOT a physics test -- the
    # tracklet count does not change the implied density (that is fixed by A1 and H); it changes how
    # much we trust the DETECTION IS REAL vs. an artifact. An implausible density already tells us the
    # body is not a normal rock; the question the gate answers is whether that odd A1 is a genuine
    # signal or junk. If it is carried by a coherent systematic across MULTIPLE tracklets it is a real
    # object with unusual properties (candidate dark comet / lost rocket body) worth flagging even
    # though the numbers are odd; if it rests on a SINGLE tracklet it is far more likely bad astrometry
    # or a mislink, so default back to gravity (dropping that tracklet). So YES -- the same A1 can be a
    # detection on a well-covered arc and noise on a one-night one; that is correct (a coefficient
    # pinned by one bad night is genuinely less trustworthy), and it is a confidence call, not a claim
    # about the physics. A physically REASONABLE coefficient is always reported (no tracklet gate). See
    # _coherent_block_nights.
    # The guard reads the WARNING KINDS, not the warning: it is a rule about a RADIAL A1
    # whose implied density is off (or whose sign is), resting on too little data. The A2 size
    # ceiling became advisory on 2026-08-25 and its note joined the same warning string -- which
    # made this guard silently veto every over-ceiling Yarkovsky on a <2-block arc (2011 TB4 lost
    # a z=3.9 A2 that way while the trace said "choice=yarkovsky" twice). Advisory means advisory.
    _H = None
    try:
        _H = final.absolute_magnitude()[0]
    except Exception:
        pass
    import pyroorb.nongrav as _ng
    _, _kinds = _ng.nongrav_physical_warnings(final.nongrav_params, _H, with_kinds=True)
    if (_kinds & {"a1_negative", "a1_density"}) and block_nights < COHERENT_BLOCK_NIGHTS:
        info["model"] = None
        info["reason"] = (f"nongrav physically implausible and supported by <{COHERENT_BLOCK_NIGHTS} "
                          f"tracklets ({block_nights}); reverted to gravity")
        return _keep_better_gravity(ctx, fit, sel2, info, verbose), info
    if not _ng_delivery_sane(final, fit, sel2, info, verbose):
        return _keep_better_gravity(ctx, fit, sel2, info, verbose), info
    info["applied"] = True
    info["model"] = sel2["choice"]
    info["rms"] = final.rms_residual()
    info["params"] = dict(final.nongrav_params)
    info["sigmas"] = dict(final.nongrav_sigmas)
    if verbose:
        ps = "  ".join(f"{nm}={final.nongrav_params[nm]:+.3e}±{final.nongrav_sigmas[nm]:.1e}"
                       for nm in final.nongrav_params)
        print(f"discover_nongrav: applied {sel2['choice']}  rms={info['rms']:.3f}\"  {ps}")
    return final, info


# --- automatic COMET out-gassing discovery (the parallel system) -------------------------
# The comet analogue of discover_nongrav. Comet non-gravs are PHYSICALLY different from the
# asteroid Yarkovsky/SRP family: they are driven by water-ice sublimation, so they use the
# Marsden-Sekanina-Yeomans g(r) law (steep roll-off past ~2.8 au, nongrav.COMET_GR) rather than
# 1/r^2, the RADIAL term A1 is expected to dominate, and -- crucially -- the signal is detectable
# within a SINGLE perihelion passage rather than as a secular multi-revolution drift. So this path
# does NOT inherit the asteroid gate (q<1.4 au, >=2 oppositions); it triggers on a cometary
# designation (C//P//D//I/) OR a dynamically-cometary Tisserand parameter (T_J <= COMET_TJ_MAX),
# with no apparition requirement, and selects via a NESTED model sequence (radial A1 -> +transverse
# A2 -> +normal A3) keeping the most complex step whose added term is statistically justified over
# the previous one. The STATISTICS remain the sole arbiter inside the gate -- same chi2 effect-size
# + nested-F-test + plausibility philosophy as the asteroid path. ON by default
# (PYROORB_AUTO_COMET_NONGRAV=0 to disable); when it fires it WINS the overlap (the asteroid discovery
# is skipped for that object -- see the _finalize wiring).
COMET_TJ_MAX = 3.01         # Tisserand-vs-Jupiter trigger: at/below this the orbit is dynamically
                            # cometary (the Jupiter-family regime is 2<T_J<3); 3.01 leaves a thin
                            # margin for transition objects. A C//P//D//I/ designation triggers
                            # regardless.
COMET_MIN_OBS = 10          # need enough astrometry to meaningfully fit up to 3 out-gassing terms
COMET_Q_MAX = 4.0           # perihelion floor on the T_J trigger: the model is the Marsden WATER-ICE
                            # g(r) (scale r0=2.808 au, steep roll-off beyond), so an object whose
                            # perihelion never gets within ~3 au of the Sun cannot sublimate detectably
                            # -- at q=4 au g(r) is ~3e-5 of its 1-au value, so the comet fit can only
                            # ever DECLINE. Skipping it there is a pure speed win with no behavior
                            # change (e.g. Jupiter Trojans like 33822, q=4.34, T_J=2.88 -- dynamically
                            # cometary but never warm). A C//P//D//I/ designation still triggers
                            # regardless of q. The highest-q object we must still CHECK is the
                            # retrograde Jupiter co-orbital 514107 BZ509 (q=3.18), well under the floor.
# Each step is judged on its INCREMENTAL improvement over the previous one (see _ng_comet_choice):
# the added A-terms must clear the asteroid path's BIC bar (NONGRAV_BIC_MARGIN) AND a
# nested F-test, with every coefficient physically plausible. The hand-set effect-size floor
# (COMET_CHI2_GAIN) and z cut (COMET_MIN_Z) were retired from selection 2026-09-14 for the reason
# BIC selection retired the asteroid ones -- a FRACTIONAL chi2 bar demands ever more from exactly the dense
# long arcs where a force is most detectable: on 2I an A1-only comet model cut chi2 8322 -> 7697 over 6696
# residuals (8%, dBIC 616, z 28) and was refused, so the fit clipped the arc's ends to cope. Kept
# as constants for reference only.
COMET_CHI2_GAIN   = 0.15    # RETIRED from selection (see above)
COMET_FTEST_ALPHA = 0.05    # nested F-test significance for each added term
COMET_MIN_Z       = 5.5     # RETIRED from selection (see above)

# Comet out-gassing models, all on the COMET_GR sublimation law: two one-term models, the radial A1
# and the transverse A2, then A1+A2, then A1+A2+A3. Both one-term models are fitted and compete:
# the transverse A2 is the term a multi-apparition comet's data usually detect first (it changes
# the period, so its signature grows from one perihelion to the next, while a lone radial A1 is
# largely absorbed by the semimajor axis), but a radial-only signal exists too -- JPL's comet
# solutions carry A2 alone on 81 of 361 and A1 alone on 6. Each model also seeds the larger ones
# (see the NESTED WARM START in _ng_evaluate): comet2 started only from comet_a2 (A1 = 0) stayed in
# its minimum on 55P (chi2 4304 against 2358 from comet1's A1).
_NG_COMET_TRIALS = (("comet1", ("A1",)),
                    ("comet_a2", ("A2",)),
                    ("comet2", ("A1", "A2")),
                    ("comet3", ("A1", "A2", "A3")))
COMET_MODEL_SEQUENCE = tuple(k for k, _ in _NG_COMET_TRIALS)   # the one place the fit order lives
# comet_dt (a perihelion offset DT besides A1-A3) is fitted only when named. Held to the same bar it
# was justified on 147 of 235 comets, but did not predict: on 103 comets refitted without their
# first or last apparition, it placed the apparition left out better than comet3 in 37 of 80 cases
# and worse by a factor of two in 18 (better by two in 11), at no bar better than even, where the
# A1 step was better in 56 of 93 and the A3 step in 39 of 65.
                                             # defunct/lost, interstellar)


def _comet_phys_ok(f, axes):
    """Physical-plausibility test for the comet out-gassing family: a generous magnitude ceiling on
    every fitted A coefficient (nongrav.comet_a_is_plausible), since comet nongravs run orders of
    magnitude larger than asteroid Yarkovsky and the chi2/F-test bars do the real discrimination.
    On an object with no cometary designation (reached on the Tisserand trigger alone) the radial
    A1 must also be positive, as on the asteroid path (_asteroid_phys_ok): out-gassing pushes
    away from the Sun, and nothing says this object out-gasses at all -- 2002 XE84 (a = 2.6 au)
    took comet3 with A1 = -3.3e-9 and no coefficient past one sigma."""
    import pyroorb.nongrav as ng
    if not all(ng.comet_a_is_plausible(f.nongrav_params.get(nm, 0.0)) for nm in axes):
        return False
    return ("A1" not in axes or f.nongrav_params.get("A1", 0.0) > 0.0
            or fo._is_comet_designation(f))



def _comet_step_justified(prev_chi2, prev_k, chi2, k, N):
    """Is adding the terms that take a (prev_k-6)-A model to a (k-6)-A model statistically
    warranted? The INCREMENTAL BIC, (prev_chi2 - chi2) - dp*ln(N) over the dp=k-prev_k added
    parameters, must reach NONGRAV_BIC_MARGIN AND the nested F-test must be significant at
    COMET_FTEST_ALPHA. The one test of _parsimony_choice."""
    from scipy.stats import f as _f_dist
    dp = k - prev_k
    dof = N - k
    if dof <= 0 or chi2 <= 0 or dp <= 0 or prev_chi2 <= 0:
        return False
    F_inc = ((prev_chi2 - chi2) / dp) / (chi2 / dof)
    ftest_ok = (float(_f_dist.sf(F_inc, dp, dof)) < COMET_FTEST_ALPHA) if F_inc > 0 else False
    return _dbic(prev_chi2, chi2, dp, N) >= NONGRAV_BIC_MARGIN and ftest_ok


def _comet_n_params(key):
    """Number of free coefficients of comet model `key`."""
    import pyroorb.nongrav as ng
    return len(ng.model(key)["params"])


def _parsimony_choice(models, chi2_0, N, n_params, ok=None):
    """The model with the fewest parameters that the data cannot do without. Models are grouped by
    their number of free coefficients; within a group the lowest chi2 among the eligible ones
    (`ok(m)`, default: physically plausible with a finite chi2) speaks for the group -- equal
    parameter counts are compared on chi2 alone. Climbing the groups, a group's best is accepted
    only when it is justified (_comet_step_justified: incremental BIC >= NONGRAV_BIC_MARGIN and
    the nested F-test) over the best model accepted so far, gravity at the start, with dp = the
    parameters it adds over that model. A group that is not justified is skipped, not a wall: a
    comet whose signal needs A1 and A2 together gains nothing from either alone (1I, 4P, 123P,
    441P, C/2019 T2 lost a justified model when the climb stopped at the first unjustified step).
    Returns the accepted key, or None."""
    ok = ok or (lambda m: m.get("phys_ok") and np.isfinite(m.get("chi2", float("inf"))))
    best = {}
    for key, m in models.items():
        if m is None or not ok(m):
            continue
        n = n_params(key)
        if n not in best or m["chi2"] < models[best[n]]["chi2"]:
            best[n] = key
    chosen, ref_chi2, ref_k = None, chi2_0, 6
    for n in sorted(best):
        key = best[n]
        if _comet_step_justified(ref_chi2, ref_k, models[key]["chi2"], 6 + n, N):
            chosen, ref_chi2, ref_k = key, models[key]["chi2"], 6 + n
    return chosen


def _ng_comet_choice(models, out):
    """Selection for the comet out-gassing models: _parsimony_choice over the fitted ones."""
    return _parsimony_choice(models, out["chi2_0"], out["N"], _comet_n_params)


def _comet_tisserand(fit):
    """Tisserand parameter vs Jupiter from the fitted a/e/i, computed CHEAPLY (no MOID, unlike
    FittedOrbit.tisserand_jupiter -> orbit_classification). Returns None if a/e/i are unavailable."""
    from pyroorb import hazard
    try:
        a, e, i = fit._val("a"), fit._val("e"), fit._val("i")
        if a is None or e is None or i is None:
            return None
        return hazard.tisserand_jupiter(a, e, i)
    except Exception:
        return None


# Apparition-wise extension under the comet model (see _comet_extend_apparitions). The
# acceptance bars are the ones the gravity linker already applies to an apparition it has
# just joined: its INCLUDED obs must sit at a sane median normalized residual after one
# rejection round (DISCORDANT_SIGMA), it must keep at least this fraction of its obs
# (an apparition the rejection guts is one the model does not fit, however low the
# survivors' median), and the whole fit's normalized rms must not blow up on joining.
#
# WHY NOT A BIC / LIKELIHOOD-RATIO BAR, like _comet_step_justified and NONGRAV_BIC_MARGIN?
# Because those answer a structurally DIFFERENT question. A model sequence step adds PARAMETERS to a
# FIXED dataset: chi2 can only fall, the models are nested, and dp*ln(N) is exactly the price
# of the extra freedom. A join adds OBSERVATIONS at a FIXED parameter count (comet3, 9
# parameters throughout): chi2 can only RISE, the two fits are densities over different sample
# spaces, and there is no dp to charge. "Does chi2 grow by less than ln(N) per added obs" is
# not a model-selection statement -- it is a goodness-of-fit statement about the new data, and
# it can be made to answer "join everything" or "join nothing" by choice of constant. The
# right instrument for "do these obs come from this orbit?" is a GOF test on the added
# residuals, and that is what these bars are -- a deliberately ROBUST one, because the
# alternative hypothesis is contamination (junk astrometry, a mislinked night), not a shifted
# mean, and a chi2 SUM is destroyed by the handful of blunders every real apparition carries.
#
# WHAT EACH BAR IS WORTH, measured on the one validation object (21P, full trace of the seven
# join trials, engine at 2788b05, seed rms_n 0.896 so the rms bar stood at 1.5):
#   obs[7416..7422]   7 obs 2020   kept 3/7    med 4.43  rn 0.91  refused -- median AND fraction
#   obs[7423..7433]  11 obs 2024   kept 11/11  med 2.42  rn 0.90  refused -- MEDIAN ALONE
#   obs[3200..3218]  19 obs 2012   kept 17/19  med 1.08  rn 0.87  JOINED
#   obs[2735..3199] 465 obs 2011   kept 415/465 med 1.55 rn 0.90  JOINED
#   obs[2364..2734] 371 obs 2005   rejection removed the whole apparition (no threshold reached)
#   obs[1573..2359] 787 obs 1997   kept 202/787 med 2.00 rn 1.01  refused -- FRACTION ALONE
#   obs[311..1564] 1254 obs 1985   rejection removed the whole apparition (no threshold reached)
# So only two of the seven verdicts were decided by a threshold at all, each by a DIFFERENT
# one, and 1997 is precisely the case the fraction bar exists for: rejection deleting 74% of an
# apparition to bring the survivors' median to the bar. A GOF test on post-rejection survivors
# would have taken it -- that test is circular, which is why the fraction clause is not
# redundant with the median clause. WHAT WOULD FALSIFY THIS: an object where an apparition the
# MPC's own solution includes is refused on the fraction bar while its survivors fit cleanly and
# the excluded obs are demonstrably a separate contaminant tracklet (then the bar wants to be
# per-tracklet, not per-apparition).
#
# Two of the three constants are NOT new to this path -- that is the point of reusing them:
# DISCORDANT_SIGMA (2.0) is the engine-wide discordant-apparition bar (_has_discordant_opposition)
# and COMET_EXT_KEEP_FRAC (0.5) is the gravity linker's own `survivors >= max(3, ncl//2)`
# (arc_extend._activate_clusters). COMET_EXT_RMS_N_FACTOR is the genuinely new one, and the
# trace above says plainly what it is worth on 21P: NOTHING. Every trial's rn landed in
# 0.87-1.01 against a 1.5 bar, so any factor >= ~1.13 gives 21P the same answer. Treat it as an
# UNCALIBRATED SAFETY NET against a join that bends the orbit to absorb a contaminant (the
# relative analogue of arc_extend.ACTIVATE_KEEP_NORM, relative because a comet's seed apparition
# sits near 1 sigma, not far below it) -- not as a tuned threshold. It cannot be calibrated from
# this object; doing so needs a second comet on this path.
COMET_EXT_KEEP_FRAC = 0.5
COMET_EXT_ANCHOR_FRAC = 0.25    # a clean apparition must carry this fraction of the richest clean
                                # one's obs to be preferred as the (most recent) anchor
COMET_EXT_RMS_N_FACTOR = 1.5
COMET_EXT_MODEL = "comet3"      # the step the extension is judged under: the FULL Marsden set,
                                # the most the model family can express, so an apparition is
                                # refused only when NO comet model holds it. The model sequence then
                                # re-decides the comet models on the final mask. Measured on 21P: 2011
                                # joins the 2018+2024 arc at median 1.41 sigma (399/465 kept)
                                # under comet3 and sits at 2.05 sigma (303/465) under comet2 --
                                # the same LM to the same tolerance, so not convergence.


# --- the extension's PURE decisions -----------------------------------------------------
# Everything below is arithmetic that used to sit inline in _comet_extend_apparitions,
# lifted out UNCHANGED (same expressions, same order, same short-circuits) so the
# orchestration rules -- which apparition seeds the growth, what order the rest are tried
# in, which side of the arc a refusal blocks, what counts as a join, which refusals get a
# second look -- can be unit-tested offline. Before the split the only thing that exercised
# any of them was the 21P benchmark fixture, which the routine suite does not run.


def _ext_seed_candidates(t, clusters, richest, hi0):
    """The apparitions eligible to RE-SEED the growth, most recent first: later than
    everything currently included (t[cs] > hi0) and rich enough to seed a comet fit --
    at least COMET_EXT_ANCHOR_FRAC of the richest included apparition's obs, so an 11-obs
    2024 fragment does not outrank 4197 obs from 2018. The caller tries them in this order
    and takes the first that actually fits (rms_n <= CATASTROPHIC_RMS_N)."""
    out = []
    for (cs, ce) in sorted(clusters, key=lambda c: -t[c[0]]):
        if t[cs] <= hi0 or ce - cs + 1 < max(FIT_MIN_OBS, COMET_EXT_ANCHOR_FRAC * richest):
            continue
        out.append((cs, ce))
    return out


class _ExtBlocks:
    """The refusal ledger: a refused apparition BLOCKS its side of the arc for every
    apparition beyond it that is no richer than itself. If the model cannot hold 1985's
    1254 obs it has no business claiming 1984's four beyond them -- a handful of loose old
    positions cannot refute the model, so they must not be allowed to extend it past an
    apparition that did. Two deliberate escapes: a RICHER apparition beyond a refusal is
    still tried (2011's 465 obs behind the refused 19-obs tail of its own apparition), and
    a refusal of fewer than COMET_MIN_OBS blocks nothing (too little astrometry to have
    said anything about the model).

    A block is judged against the arc AS IT STANDS (`blocked` takes the current lo/hi): a
    refusal bounds how far the model may be carried PAST it, so once a richer apparition has
    joined beyond it -- the arc went around it on the strength of that join -- it bounds
    nothing any more, and a poorer apparition further out gets its hearing. The hearing is
    the full trial (fit, rejection round, _ext_join_ok), so a sparse far apparition that IS
    a mislinkage is still refused on its own residuals; what the stale block denied was the
    trial, not the verdict. (Refusals are recorded when the apparition sits at the arc's
    edge -- the growth order never tries an interior one -- so this has to be decided at
    query time, not at `add`.)"""

    def __init__(self, t):
        self._t = np.asarray(t, float)
        self.blocks = []             # (side, time, n_obs) of each refusal

    def add(self, cs, ce, lo):
        """Record the refusal of obs[cs..ce] against an arc whose earliest included time is
        `lo`: the side is 'lo' when the apparition sits before the arc, 'hi' otherwise."""
        t = self._t
        self.blocks.append(("lo" if t[ce] < lo else "hi",
                            float(t[ce] if t[ce] < lo else t[cs]), ce - cs + 1))

    def blocked(self, cs, ce, lo, hi):
        """Is obs[cs..ce] foreclosed, given an arc currently spanning [lo, hi]? A block the
        arc has since grown around (a 'hi' refusal at or before `hi`, a 'lo' one at or after
        `lo`) is stale and counts for nothing."""
        t = self._t
        n_c = ce - cs + 1
        for side, tb, nb in self.blocks:
            if nb < COMET_MIN_OBS or nb < n_c:
                continue
            if side == "lo" and tb < lo and t[ce] < tb:
                return True
            if side == "hi" and tb > hi and t[cs] > tb:
                return True
        return False


def _ext_next_apparition(todo, t, hi):
    """Which of the remaining apparitions to try next: forward in time first (the nearest
    one later than the arc's current end `hi`), backward -- latest-first among what is left
    -- only once nothing later remains. By design: the apparitions being observed now are
    the ones the orbit is for."""
    later = [c for c in todo if t[c[0]] > hi]
    return (min(later, key=lambda c: t[c[0]]) if later
            else max(todo, key=lambda c: t[c[1]]))


def _ext_join_ok(rn, rn0, med, frac):
    """The join verdict for a trialled apparition: the whole fit must still be an orbit
    (CATASTROPHIC_RMS_N) and must not have blown up on joining (COMET_EXT_RMS_N_FACTOR x the
    seed's normalized rms, floored at 1.0 so a better-than-sigma seed does not set an
    unreachably tight bar), the joined apparition's surviving obs must sit at a sane median
    normalized residual (DISCORDANT_SIGMA), and it must have SURVIVED the rejection round
    (COMET_EXT_KEEP_FRAC) -- an apparition the rejection guts is one the model does not fit,
    however low the survivors' median. These are the bars the gravity linker already applies
    to an apparition it has just joined."""
    return bool(np.isfinite(rn) and rn <= fo.CATASTROPHIC_RMS_N
                and rn <= COMET_EXT_RMS_N_FACTOR * max(rn0, 1.0)
                and med <= fo.DISCORDANT_SIGMA and frac >= COMET_EXT_KEEP_FRAC)


def _ext_interior_refusals(refused, t, lo, hi):
    """Refusals that now sit strictly INSIDE the grown arc. An apparition refused against a
    shorter arc (the 19-obs tail of 2011 at 2.2 sigma, judged from 2018 alone) is a
    different question once the arc spans it, and joining an interior gap cannot extend the
    arc anywhere -- so those, and only those, get a second look."""
    return [r for r in refused if lo < t[r["obs"][0]] and t[r["obs"][1]] < hi]


def _comet_extend_apparitions(ctx, fit, max_nfev, verbose=False):
    """Grow the included set ONE APPARITION AT A TIME under the comet out-gassing model, from
    the apparition(s) `fit` holds, forward in time first (nearest later apparition), then
    backward. For each not-yet-included
    apparition: switch it on, re-fit COMET_EXT_MODEL seeded from the current solution, run
    one rejection round under the model, re-fit, and keep it only if it survived that
    round (COMET_EXT_KEEP_FRAC of its obs, median <= DISCORDANT_SIGMA) without inflating the
    whole fit's normalized rms past COMET_EXT_RMS_N_FACTOR x. Returns (ctx, fit, mask,
    warm_fits, record) -- the (possibly re-anchored) ctx and seed fit the extension ran on,
    the extended mask, the last converged comet fits keyed by model for the model sequence's warm
    start, and a record of what joined and what was refused -- or None if nothing joined.

    Why this exists: discover_comet_nongrav's premise is "re-include EVERYTHING; the gravity
    exclusions were the missing force". That is right when one A1/A2 spans the arc (10P,
    103P) and wrong when it does not: 21P's out-gassing has changed between apparitions
    (Sekanina 1993, Krolikowska 2001), so no constant Marsden set holds its 1900-2024 arc,
    the full-arc model sequence delivers a 491" orbit, _ng_delivery_sane refuses it, and the
    engine falls back to ONE apparition -- while the MPC's own published orbit fits three
    (2011-2024, A1+A2, 4322 of 4698 obs at rms_n 0.92). This is the middle answer: the
    LARGEST arc the model actually holds, decided apparition by apparition on the same
    residual bars the gravity linker uses, with the model sequence, its rejection settle and
    _ng_delivery_sane still the last word on the mask it hands back.

    Epoch: the seed apparition is re-anchored ONCE at its own mid-epoch
    (_reanchor_apparition) and the evaluator then stays there through the growth, like the
    MPC's own solution, whose epoch sits years outside its arc. Re-anchoring at each accepted
    join was considered and not done: it rebuilds the evaluator per step for an LM that
    converges as it is."""
    import pyroorb.arc_extend as ae
    ev = ctx["ev"]
    n = ev.n
    base_mask = np.asarray(fit._mask, bool).copy()
    clusters = _clusters(ev.times_tdb)
    if all(base_mask[cs:ce + 1].any() for (cs, ce) in clusters):
        return None
    t = np.asarray(ev.times_tdb, float)
    # THE SEED APPARITION: the most recent clean one that is well enough observed to seed a
    # comet fit -- at least COMET_EXT_ANCHOR_FRAC of the richest included apparition's obs, so
    # an 11-obs 2024 fragment does not outrank 4197 obs from 2018 -- rather than the richest
    # one the catastrophic stage handed over. By design: when the arc cannot
    # be held whole, the orbit that matters is the one for the apparitions being observed
    # NOW, not a good orbit for 1897; the growth order below is forward in time first for
    # the same reason.
    # REGRESSION NOTE: if comets on this path start delivering a poorer orbit that traces
    # back to a weak or badly placed seed apparition, A/B this choice first (richest vs
    # most-recent, and COMET_EXT_ANCHOR_FRAC) against the commit that introduced it before
    # looking elsewhere. The everything-mask path (10P, 103P) never comes through here.
    richest = max(int(base_mask[cs:ce + 1].sum()) for (cs, ce) in clusters)
    hi0 = float(t[base_mask].max())
    for (cs, ce) in _ext_seed_candidates(t, clusters, richest, hi0):
        try:
            m = np.zeros(n, dtype=bool); m[cs:ce + 1] = True
            st, result = ev.fit(np.asarray(fit._state, float)[:6], m, max_nfev=ACTIVATE_NFEV)
            if float(ev.rms_norm(st, m)) <= fo.CATASTROPHIC_RMS_N:
                st, result = ev.fit(st, m, thin=False)
                cand = fo._build_orbit(ctx, st, m, result, fit.history)
                if cand.rms_normalized() <= fo.CATASTROPHIC_RMS_N:
                    if verbose:
                        print(f"  extend: seeding from the most recent well-observed clean "
                              f"apparition obs[{cs}..{ce}] ({ce - cs + 1} obs) instead of the "
                              f"richest ({richest})")
                    fit, base_mask = cand, m
                    break
        except Exception:
            continue
    # ... re-anchored at ITS epoch (the full-arc evaluator can sit decades away), when the
    # included set is one apparition and the ctx can rebuild the evaluator.
    inc_apps = [(cs, ce) for (cs, ce) in clusters if base_mask[cs:ce + 1].any()]
    if len(inc_apps) > 1:
        # A few STRAGGLERS -- included apparitions holding under COMET_EXT_ANCHOR_FRAC of the
        # richest one's included obs -- do not make a multi-apparition arc: they are what a
        # redemption round leaves behind, not an apparition the orbit holds. Left in, they
        # kept the evaluator at the full arc's mid-epoch, where the comet LM cannot converge:
        # 21P's perturber refit redeemed 5 of 153 obs of a 1900s apparition, the evaluator
        # stayed at 1962 fifty-six years from the data, and the extension stalled 44 chi2 above
        # what the same obs and model reach at the seed apparition's own epoch. So anchor on
        # the dominant apparition alone; the stragglers' apparitions join the growth queue and
        # get the full join trial like any other. Kept only when that re-anchor succeeds.
        counts = [int(base_mask[cs:ce + 1].sum()) for (cs, ce) in inc_apps]
        top = int(np.argmax(counts))
        rest = [k for k in range(len(inc_apps))
                if k != top and counts[k] >= COMET_EXT_ANCHOR_FRAC * counts[top]]
        if not rest:
            cs, ce = inc_apps[top]
            m = np.zeros(n, dtype=bool)
            m[cs:ce + 1] = base_mask[cs:ce + 1]
            try:
                st, result = ev.fit(np.asarray(fit._state, float)[:6], m, thin=False)
                narrowed = fo._build_orbit(ctx, st, m, result, fit.history)
                re = fo._reanchor_apparition(narrowed, cs, ce, verbose)
            except Exception:
                re = None
            if re is not None:
                if verbose:
                    print(f"  extend: {sum(counts) - counts[top]} straggler obs in "
                          f"{len(inc_apps) - 1} other apparition(s) set aside for the growth")
                fit = re
                ctx = fit._ctx
                ev = ctx["ev"]
                base_mask = np.asarray(fit._mask, bool).copy()
                inc_apps = [(cs, ce)]
    elif len(inc_apps) == 1:
        re = fo._reanchor_apparition(fit, inc_apps[0][0], inc_apps[0][1], verbose)
        if re is not None:
            fit = re
            ctx = fit._ctx
            ev = ctx["ev"]
            base_mask = np.asarray(fit._mask, bool).copy()
    todo = [(cs, ce) for (cs, ce) in clusters if not base_mask[cs:ce + 1].any()]
    try:
        cur = fo.refine_nongrav(fit, COMET_EXT_MODEL, mask=base_mask, max_nfev=max_nfev,
                             revert_if_worse=False, profile_sigmas=False,
                             tol=NONGRAV_DISCOVER_TOL)
    except Exception as ex:
        if verbose:
            print(f"  extend: seed {COMET_EXT_MODEL} fit failed ({type(ex).__name__}: {ex})")
        return None
    # Settle the seed apparition UNDER THE MODEL before judging anyone against it: the
    # gravity fit it arrives on could not reject (an out-gassing comet's single apparition
    # is misfit by gravity end to end, so nothing stands out) and every later join would be
    # measured against residuals inflated by that junk. One rejection round + re-fit, the
    # same treatment each joining apparition gets. `orig_n` on every rejection here: the
    # masks are subsets of the record (see auto_reject).
    cur_mask = base_mask.copy()
    try:
        ae.auto_reject_within_arc(cur._ctx["ev"], cur_mask, np.asarray(cur._state, float)[:6],
                                  orig_n=int(cur_mask.sum()))
        if cur_mask.sum() != base_mask.sum():
            cur = fo.refine_nongrav(fit, COMET_EXT_MODEL, mask=cur_mask, max_nfev=max_nfev,
                                 revert_if_worse=False, profile_sigmas=False,
                                 tol=NONGRAV_DISCOVER_TOL,
                                 seed_state=fo._lift_nongrav_state(cur, COMET_EXT_MODEL))
    except Exception:
        cur_mask = base_mask.copy()
    rn0 = float(cur.rms_normalized())
    if not np.isfinite(rn0):
        return None
    if verbose:
        print(f"  extend: seed {COMET_EXT_MODEL} on {int(cur_mask.sum())} obs "
              f"({int(base_mask.sum())} in, one rejection round): rms_n {rn0:.2f}, growing "
              "apparition by apparition")
    joined, refused = [], []

    def _try(cs, ce, cur, cur_mask):
        """Join apparition obs[cs..ce] to `cur_mask` under the model: fit, one rejection
        round, re-fit, judge. Returns (ok, rec, cand, trial); on an exception ok is False
        and cand/trial are None."""
        trial = cur_mask.copy()
        trial[cs:ce + 1] = True
        tag = f"obs[{cs}..{ce}] ({ce - cs + 1} obs, JD {t[cs]:.0f})"
        try:
            cand = fo.refine_nongrav(fit, COMET_EXT_MODEL, mask=trial, max_nfev=max_nfev,
                                  revert_if_worse=False, profile_sigmas=False,
                                  tol=NONGRAV_DISCOVER_TOL,
                                  seed_state=fo._lift_nongrav_state(cur, COMET_EXT_MODEL))
            ae.auto_reject_within_arc(cand._ctx["ev"], trial, np.asarray(cand._state, float)[:6],
                                      orig_n=int(trial.sum()))
            if not trial[cs:ce + 1].any():
                raise ValueError("rejection removed the whole apparition")
            cand = fo.refine_nongrav(fit, COMET_EXT_MODEL, mask=trial, max_nfev=max_nfev,
                                  revert_if_worse=False, profile_sigmas=False,
                                  tol=NONGRAV_DISCOVER_TOL,
                                  seed_state=fo._lift_nongrav_state(cand, COMET_EXT_MODEL))
            rs = cand._ctx["ev"].resid_sigmas(np.asarray(cand._state, float)[:6])
            kept = trial[cs:ce + 1]
            med = float(np.median(rs[cs:ce + 1][kept]))
            frac = float(kept.sum()) / float(ce - cs + 1)
            rn = float(cand.rms_normalized())
        except Exception as ex:
            if verbose:
                print(f"  extend: {tag} refused ({type(ex).__name__}: {ex})")
            return False, {"obs": [cs, ce], "of": int(ce - cs + 1),
                           "why": f"{type(ex).__name__}: {ex}"}, None, None
        ok = _ext_join_ok(rn, rn0, med, frac)
        rec = {"obs": [cs, ce], "kept": int(kept.sum()), "of": int(ce - cs + 1),
               "median_sigma": round(med, 2), "rms_n": round(rn, 3)}
        if verbose:
            print(f"  extend: {tag}: kept {rec['kept']}/{rec['of']}, median {med:.2f} sigma, "
                  f"fit rms_n {rn:.2f} -> {'JOINED' if ok else 'refused'}")
        return ok, rec, cand, trial

    blocks = _ExtBlocks(t)           # the refusal ledger (see _ExtBlocks)
    while todo:
        lo = float(t[cur_mask].min()); hi = float(t[cur_mask].max())
        # Judged afresh each round, never culled: a block can go stale when a richer
        # apparition joins past it (see _ExtBlocks.blocked), and the apparition it held
        # back is only foreclosed for as long as the block stands.
        open_ = [c for c in todo if not blocks.blocked(*c, lo, hi)]
        if not open_:
            break
        cs, ce = _ext_next_apparition(open_, t, hi)   # forward in time first
        todo.remove((cs, ce))
        ok, rec, cand, trial = _try(cs, ce, cur, cur_mask)
        if ok:
            joined.append(rec)
            cur, cur_mask = cand, trial
        else:
            refused.append(rec)
            blocks.add(cs, ce, lo)
    # Second look at refusals now INSIDE the arc (see _ext_interior_refusals).
    if joined:
        lo = float(t[cur_mask].min()); hi = float(t[cur_mask].max())
        for rec in _ext_interior_refusals(refused, t, lo, hi):
            cs, ce = rec["obs"]
            ok, rec2, cand, trial = _try(cs, ce, cur, cur_mask)
            if ok:
                refused.remove(rec)
                rec2["retried"] = True
                joined.append(rec2)
                cur, cur_mask = cand, trial
    if not joined:
        return None
    warm = {COMET_EXT_MODEL: cur}
    # the one-term models' warm seeds too: a cold one-term LM from the gravity baseline on a
    # multi-apparition comet arc (which gravity cannot hold) may never converge, and the larger
    # models start from them.
    for first in (k for k in COMET_MODEL_SEQUENCE if _comet_n_params(k) == 1):
        try:
            warm[first] = fo.refine_nongrav(fit, first, mask=cur_mask, max_nfev=max_nfev,
                                         revert_if_worse=False, profile_sigmas=False,
                                         tol=NONGRAV_DISCOVER_TOL,
                                         seed_state=fo._lift_nongrav_state(cur, first))
        except Exception:
            pass
    return ctx, fit, cur_mask, warm, {"joined": joined, "refused": refused,
                                      "seed_obs": ([int(inc_apps[0][0]), int(inc_apps[0][1])]
                                                   if len(inc_apps) == 1 else None),
                                      "epoch_tdb": float(ctx["epoch_tdb"]),
                                      "seed_rms_n": round(rn0, 3),
                                      "n_included": int(cur_mask.sum())}


def discover_comet_nongrav(fit, max_nfev=NONGRAV_DISCOVER_NFEV, verbose=False):
    """The comet discovery (_discover_comet_nongrav_inner), its delivery held to one last test: the
    comet orbit must hold the whole record better than the orbit it replaces, by the apparitions it
    holds or by its capped chi2 (_record_refusal). A model whose fit is lower on its own
    observations can still hold the record worse -- 147P comet3 at 1.02" on 213 obs over 0.69" on
    205 (capped 1211 against 1151) -- and then the incoming orbit stands. See
    _discover_comet_nongrav_inner for the discovery itself."""
    out, info = _discover_comet_nongrav_inner(fit, max_nfev=max_nfev, verbose=verbose)
    if out is fit or not info.get("applied"):
        return out, info
    reason = _record_refusal(out, fit, info.get("model"), info)
    if reason is None:
        return out, info
    _withdraw(info, reason)
    if verbose:
        print("  discover: " + reason)
    return fit, info


def _withdraw(record, reason):
    """Mark a discovery record's model refused after it was chosen: no model, no coefficients, the
    reason in their place. The refused model and its values stay readable under "refused"."""
    record["refused"] = {k: record.pop(k) for k in ("rms", "params", "sigmas") if k in record}
    record["refused"]["model"] = record.get("model")
    record["applied"], record["model"], record["reason"] = False, None, reason


def _record_refusal(new, old, model, record):
    """None when orbit `new` (non-gravitational `model`) may replace the orbit `old` it came from,
    else the reason it may not: it holds no more apparitions AND has no lower capped chi2. Either
    one is enough, because a comet out-gasses: 31P's force holds 32 apparitions loosely where
    gravity holds a few tightly, and 130P's holds 14 against 15 at 7081 against 7854. The figures,
    [new, old], are left on `record["against_incoming"]`. A comparison that cannot be made refuses
    nothing."""
    try:
        figures = _record_figures(new, old)
    except Exception:
        return None
    record["against_incoming"] = figures
    held, score = figures["apparitions_held"], figures["capped_chi2"]
    if held[0] > held[1] or score[0] < score[1]:
        return None
    return (f"{model} holds the record worse than the incoming orbit ({held[0]} apparitions "
            f"against {held[1]}, capped chi2 {score[0]:.1f} against {score[1]:.1f}); kept the "
            "incoming orbit")


def _discover_comet_nongrav_inner(fit, max_nfev=NONGRAV_DISCOVER_NFEV, verbose=False):
    """Automatically decide whether a COMET OUT-GASSING model (Marsden A1/A2/A3 on the water-ice
    g(r)) is justified, and -- if so -- return the orbit refit with that model after a rejection
    round. The comet analogue of discover_nongrav. Returns (fit_out, info).

    Gate (trigger only -- see the module comment above): a C//P//D//I/ designation OR a Tisserand-
    vs-Jupiter <= COMET_TJ_MAX. There is NO multi-apparition requirement: comet out-gassing is
    detectable within a single perihelion passage, so a long-period one-apparition comet (e.g.
    C/2002 X5) qualifies. Within the gate the STATISTICAL SELECTION is the sole arbiter: of the
    comet models (comet1, comet_a2, comet2, comet3) the one with the fewest terms the data cannot
    do without, each added term justified by BIC and a nested F-test over the best smaller model,
    within the plausibility ceiling (see _ng_comet_choice, _parsimony_choice).

    Procedure mirrors discover_nongrav: re-include EVERY obs, mask off the worst NONGRAV_DROP_WORST
    by sigma-residual, hold that mask fixed while fitting the model sequence, and -- if a model is justified
    -- switch it on, run ONE outlier-rejection round with the model active, then re-test on the
    post-rejection mask, keeping the model only if it is still justified there, else reverting to
    the gravity fit. The final delivered orbit is re-fit at the tight tol."""

    info = {"applied": None, "model": None, "reason": None}
    a, _ = fit.semimajor_axis()
    tj = _comet_tisserand(fit)
    is_comet_desig = fo._is_comet_designation(fit)
    info["gate"] = {"a": a, "tisserand_jupiter": tj, "comet_designation": is_comet_desig}
    ctx = getattr(fit, "_ctx", None)
    backend = ctx["backend"] if ctx else None
    if ctx is None or not hasattr(backend, "predict_radec_jac_ng"):
        info["reason"] = "needs the ASSIST backend (no nongrav force otherwise)"
        return fit, info
    q, _ = fit.perihelion_distance()
    # A large-perihelion object on a cometary T_J (a Jupiter Trojan/co-orbital) never warms enough to
    # out-gas water ice, so the Marsden model can only decline -- skip the (~1 s) comet fit there. The
    # q-floor only EXCLUDES when q is known and clearly large; a comet designation always overrides.
    tj_trigger = (tj is not None and tj <= COMET_TJ_MAX
                  and not (q is not None and q > COMET_Q_MAX))
    triggered = is_comet_desig or tj_trigger
    if not triggered:
        info["reason"] = f"gate not met (comet_desig={is_comet_desig}, T_J={tj}, q={q})"
        return fit, info

    ev = ctx["ev"]
    # Restore any phase-bridge link relaxation: the coherent far-apparition offset is the signal
    # the comet model exists to fit, not something to keep down-weighted (see discover_nongrav).
    ev.restore_link_relaxation()
    n = ev.n
    if n < COMET_MIN_OBS:
        info["reason"] = f"too few obs for a comet fit (n={n} < {COMET_MIN_OBS})"
        return fit, info
    if verbose:
        print(f"discover_comet_nongrav: a={a if a is None else f'{a:.3f}'} au, "
              f"T_J={tj if tj is None else f'{tj:.3f}'}, comet_desig={is_comet_desig}")

    # Re-include everything, then drop the worst NONGRAV_DROP_WORST by sigma-residual (ranked at the
    # reactivated full-arc gravity solution, like discover_nongrav -- this gives a STABLE obs
    # selection; ranking at the clean-mask state instead destabilised which obs were dropped).
    all_mask = np.ones(n, dtype=bool)
    st_all, _ = ev.fit(np.asarray(fit._state, float), all_mask, thin=False)
    worst = np.argsort(ev.resid_sigmas(st_all))[::-1][:NONGRAV_DROP_WORST]
    test_mask = all_mask.copy()
    test_mask[worst] = False
    info["dropped"] = [int(i) for i in worst]

    final, sel_last = _comet_nested_models(ctx, fit, st_all, test_mask, info, max_nfev, verbose)

    # The whole-arc premise is in doubt when the incoming fit holds whole apparitions EXCLUDED and
    # gravity cannot hold the everything-mask either: the exclusions may never have been a
    # judgement about those apparitions, only a gravity-only fit's inability to reach them. Then
    # the arc is also grown under the model, apparition by apparition, and the same model
    # sequence judges THAT mask (_comet_extend_apparitions). Gated on both conditions so a comet
    # whose gravity fit legitimately rejected a contaminant apparition is left as it was. It runs
    # whether or not the whole-arc attempt delivered: a whole-arc model can hold the arc badly
    # without being catastrophic (72P: comet3 at 2.95" on 62 obs, where the grown arc gives
    # comet2 at 1.44" on 68); _holds_record_better picks between the two.
    own_mask = np.asarray(fit._mask, bool)
    stranded = any(not own_mask[cs:ce + 1].any() for (cs, ce) in _clusters(ev.times_tdb))
    try:
        rn_all = float(ev.rms_norm(st_all, all_mask))
    except Exception:
        rn_all = float("nan")
    if not (stranded and (not np.isfinite(rn_all) or rn_all > fo.CATASTROPHIC_RMS_N)):
        if final is not None:
            return final, info
        return _keep_better_gravity(ctx, fit, sel_last, info, verbose), info
    first_reason = info.get("reason")
    ext = _comet_extend_apparitions(ctx, fit, max_nfev, verbose)
    if ext is None:
        if verbose:
            print("  extend: no apparition joined under the comet model")
        if final is not None:
            return final, info
        return _keep_better_gravity(ctx, fit, sel_last, info, verbose), info
    ctx_e, fit_e, ext_mask, warm, rec = ext
    info["extension"] = rec
    info["extension"]["full_arc_reason"] = first_reason
    info["extension"]["full_arc_rms_n"] = round(rn_all, 2) if np.isfinite(rn_all) else None
    if verbose:
        print(f"  extend: model sequence on the extended {int(ext_mask.sum())}-obs mask"
              + (f" (full arc: {first_reason})" if final is None else
                 f" (full arc delivered {info.get('model')})"))
    ext_info = {}
    # The extended mask is a SUBSET of the record, so the settle's rejection guard is
    # measured against it (reject_orig_n).
    final_e, sel_ext = _comet_nested_models(ctx_e, fit_e, np.asarray(fit_e._state, float)[:6],
                                            ext_mask, ext_info, max_nfev, verbose,
                                            warm_fits=warm, reject_orig_n=int(ext_mask.sum()))
    info["extension"]["ladder"] = ext_info
    if final_e is not None and final is not None:
        extended_better, figures = _holds_record_better(final_e, final)
        info["extension"]["against_full_arc"] = figures          # [extended, full arc]
        if verbose:
            print(f"  extend: extended {ext_info.get('model')} against full arc {info.get('model')}: "
                  f"apparitions held {figures['apparitions_held']}, capped chi2 "
                  f"{figures['capped_chi2']} -> {'extended' if extended_better else 'full arc'}")
        if not extended_better:
            return final, info
    if final_e is not None:
        for k in ("applied", "model", "rms", "params", "sigmas", "reason"):
            if k in ext_info:
                info[k] = ext_info[k]
        info["reason"] = None
        return final_e, info
    if final is not None:
        return final, info
    info["reason"] = (f"{first_reason}; apparition-wise extension joined "
                      f"{len(rec['joined'])} apparition(s) but the model sequence then "
                      f"declined ({ext_info.get('reason')})")
    if verbose:
        print("  discover: " + info["reason"])
    return _keep_better_gravity(ctx, fit, sel_last, info, verbose), info


def _apparitions_held(f):
    """How many apparitions orbit `f` includes at least COMET_EXT_KEEP_FRAC of."""
    mask = np.asarray(f._mask, bool)
    return sum(bool(mask[cs:ce + 1].mean() >= COMET_EXT_KEEP_FRAC)
               for cs, ce in _clusters(f._ctx["ev"].times_tdb))


def _record_figures(a, b):
    """{"apparitions_held": [a, b], "capped_chi2": [a, b]} of two orbits of one comet fitted to
    different observations. A catastrophic orbit holds nothing: at 21P's 491" the apparitions are
    included, not fitted."""
    return {"apparitions_held": [_apparitions_held(f) if float(f.rms_normalized())
                                 <= fo.CATASTROPHIC_RMS_N else 0 for f in (a, b)],
            "capped_chi2": [round(_capped_chi2(f), 1) for f in (a, b)]}


def _holds_record_better(a, b):
    """(better, figures): does out-gassing orbit `a` of a comet hold its record better than
    out-gassing orbit `b`? The one that holds more apparitions wins, with the residuals that
    costs; the capped chi2 decides between equals. By capped chi2 alone a tight orbit on part of
    the record beat a loose one on all of it: 31P went from 36 oppositions at 2.8 sigma to 15 at
    1.0, 43P from 23 to 12."""
    figures = _record_figures(a, b)
    held, score = figures["apparitions_held"], figures["capped_chi2"]
    return (held[0] > held[1] if held[0] != held[1] else score[0] < score[1]), figures


def _capped_chi2(f):
    """Chi2 of orbit `f` over ALL its observations, rejected ones included, each observation's
    term capped at the rejection limit squared (arc_extend.REJECT_LIMIT x 1.1 = 3.3 sigma, as the
    delivered uncertainty reads it). Two orbits of one object fitted to different observation
    sets are compared on it: an orbit pays for every observation it fits badly and, at the cap,
    for every one it leaves out, so neither fitting fewer observations nor holding more of them
    loosely comes free."""
    import pyroorb.arc_extend as ae
    cap = (ae.REJECT_LIMIT * 1.1) ** 2
    s = np.array([r.get("resid_sigmas", np.nan) for r in f.residuals()], float)
    return float(np.sum(np.where(np.isfinite(s), np.minimum(s * s, cap), cap)))


def _comet_nested_models(ctx, fit, st_seed, test_mask, info, max_nfev, verbose, warm_fits=None,
                  reject_orig_n=None):
    """The comet discovery proper on ONE frozen `test_mask`: model sequence round 1 (subsampled on
    a large arc), the reject/re-test settle, the same-data re-check, the tight delivery
    re-fit, the asteroid-perturber re-check and _ng_delivery_sane. Returns (final, sel) --
    `final` the delivered model orbit, or None with `info["reason"]` set and `sel` the last
    selection (for the caller's _keep_better_gravity). `st_seed` seeds the gravity baseline;
    `warm_fits` ({model_key: fit}) warm-starts round 1's steps (the apparition-wise
    extension hands its converged solutions in this way). Factored out of
    discover_comet_nongrav (2026-09-06) so the everything-mask attempt and the extended-mask
    attempt run the identical procedure; behavior-neutral for the former."""
    ev = ctx["ev"]
    # The accumulative choice: a step that does not earn its term is skipped, not a wall. With A2
    # first, a comet whose signal is mostly radial (a single-apparition long-period comet, 1I) gains
    # nothing from A2 alone, and a strict sequence would stop there and deliver gravity although
    # A1+A2 is overwhelming; measured on 77 comets with JPL solutions, the strict sequence lost a
    # justified model on 7 (1I, 4P, 123P, 441P, C/2019 T2 to gravity; 290P, 325P stopped at A2
    # beside a far better comet3), the accumulative choice on none.
    # Every comet model is fitted (no continue_fn): stopping early is what hid comet3 on 55P
    # (2271 against 2358 for comet2) and on 354P.
    _keys = ("rms", "chi2", "chi2_gain", "F", "pval", "ftest_ok", "z", "phys_ok", "params", "diag")
    # NOT warm-started from a published orbit's A's: tried and measured a null (see
    # _fit_from_mpc_seed) -- the model sequence's cold trials plus the nested / previous-round warm
    # starts are what decide, on this arc as on every other.
    sel, _mask1, subsampled = _ng_first_round(
        ev, test_mask,
        lambda m: _ng_evaluate(ctx, st_seed, fit.history, m, max_nfev, verbose,
                               warm_fits=warm_fits,
                               trials=_NG_COMET_TRIALS, phys_fn=_comet_phys_ok,
                               choice_fn=_ng_comet_choice),
        info, verbose)
    info["compare"] = {k: {kk: v[kk] for kk in _keys} for k, v in sel["models"].items()}
    info["rms0"] = sel["rms0"]
    info["compare_base"] = {"chi2_0": sel["chi2_0"], "N": sel["N"], "rms0": sel["rms0"]}
    if sel["choice"] is None:
        info["reason"] = "no comet model justified"
        return None, sel

    # Justified on the frozen mask -> re-fit the chosen model at the TIGHT tol (the comparison
    # trials ran loose), run ONE rejection round with it active, then re-test on the new mask.
    # Seeded from the winning trial's solution (see discover_nongrav's `chosen`).
    def _evaluate(seed6, mask, warm_fits):
        return _ng_evaluate(ctx, seed6, fit.history, mask, max_nfev, verbose, warm_fits=warm_fits,
                            trials=_NG_COMET_TRIALS, phys_fn=_comet_phys_ok,
                            choice_fn=_ng_comet_choice,
                            cold=not subsampled)      # the subsample already ran the cold trials
    sel2, reject_mask = _ng_settle(sel, test_mask, _evaluate, max_nfev, info, verbose,
                                   reject_orig_n=reject_orig_n)
    info["retest"] = {k: {kk: v[kk] for kk in _keys} for k, v in sel2["models"].items()}
    info["retest_base"] = {"chi2_0": sel2["chi2_0"], "N": sel2["N"], "rms0": sel2["rms0"]}
    if sel2["choice"] is None:
        info["reason"] = "comet model not justified after rejection round; reverted to gravity"
        return None, sel2

    _mrec, _mstill = _ng_mask_recheck(ctx, sel2, reject_mask, max_nfev, verbose, comet=True)
    info["mask_recheck"] = _mrec
    if not _mstill:
        # `_mrec["why"]` already names its own bar and numbers (dBIC vs NONGRAV_BIC_MARGIN
        # for Phase A, raw rms gain vs NONGRAV_MIN_RMS_GAIN for Phase B) -- appending a fixed
        # "(margin N)" here used to cite the BIC margin even when Phase B's unrelated
        # raw-visibility floor was what actually collapsed, which reads as if the dBIC bar
        # failed when it was never evaluated.
        info["reason"] = (f"same-data re-check: {_mrec.get('why', 'collapsed')}; "
                          "reverted to gravity")
        if verbose:
            print("  discover: " + info["reason"])
        return None, sel2

    # Re-fit the chosen model at the tight default for delivery (full precision), seeded from the
    # re-test's winning trial (see discover_nongrav's `chosen`).
    _ast = _nongrav_asteroids_gate(fit)
    info["asteroids"] = bool(_ast)
    final = fo.refine_nongrav(sel2["grav"], sel2["choice"], mask=reject_mask,
                           max_nfev=max_nfev, revert_if_worse=False, asteroids=_ast,
                           seed_state=fo._lift_nongrav_state(sel2["models"][sel2["choice"]]["fit"],
                                                          sel2["choice"]))
    if _ast:
        _rec, _still = _asteroids_detection_recheck(ctx, sel2["grav"], final, reject_mask,
                                                    sel2["choice"], sel2["N"])
        info["asteroids_recheck"] = _rec
        if not _still:
            info["reason"] = (f"perturbed re-check: dBIC {_rec['dbic']:.1f} < "
                              f"{NONGRAV_BIC_MARGIN:.0f} -- the planets-only justification was "
                              "absorbing the missing asteroid perturbers; reverted to gravity")
            if verbose:
                print("  discover: " + info["reason"])
            return None, sel2
    if not _ng_delivery_sane(final, fit, sel2, info, verbose):
        return None, sel2
    info["applied"] = True
    info["model"] = sel2["choice"]
    info["rms"] = final.rms_residual()
    info["params"] = dict(final.nongrav_params)
    info["sigmas"] = dict(final.nongrav_sigmas)
    if verbose:
        ps = "  ".join(f"{nm}={final.nongrav_params[nm]:+.3e}±{final.nongrav_sigmas[nm]:.1e}"
                       for nm in final.nongrav_params)
        print(f"discover_comet_nongrav: applied {sel2['choice']}  rms={info['rms']:.3f}\"  {ps}")
    return final, sel2


@fit_covariance
def post_discovery_tail(f, obscodes, radar_rows=(), verbose=False, moved=False):
    """_finalize's POST-DISCOVERY tail for an orbit whose nongrav model was discovered on a
    FINISHED fit (discover_nongrav_after_field): the radar refine, the final stale-exclusion
    reclaim and the delivered verification, with the radar rows exactly as _finalize passes
    them. Returns ``(f, model)`` -- the orbit and the model it actually carries.

    The radar rows matter: without them the discovered orbit stayed optical-only and the
    verification judged it optically where _finalize lets radar adjudicate. Measured on the
    radar fixtures with a nongrav model: Bennu's Yarkovsky was reverted (optical dBIC 11.4 <
    15, where the radar solve gives A2 -4.40e-14) and 2003 HM kept A2 -2.6e-14 at 0.71" where
    the radar solve gives -1.17e-13 at 0.50".

    ONE try per step, none of them silent: a blanket ``except Exception: pass`` put back the
    swallow _delivered_verification is emphatic about ("fail loud, never open"), and left the
    reported model holding the PRE-tail model whenever a step raised. Each failure lands on
    ``nongrav_warning``, the advisory channel the CLI and the web panel render, and the model
    is re-read from the delivered orbit unconditionally."""
    radar_rows = list(radar_rows or [])
    if radar_rows and os.environ.get("PYROORB_RADAR", "1") != "0":
        try:
            import pyroorb.radar as _radar
            f = _radar.refine_radar(f, radar_rows, obscodes, verbose=verbose)
        except Exception as ex:
            fo._ng_warn_on(f, f"the radar refine of the discovered orbit did not complete "
                           f"({type(ex).__name__}: {ex}) -- this orbit is optical only")
    try:
        f = fo._final_reclaim(f, radar_rows, obscodes, moved=moved)
    except Exception as ex:
        fo._ng_warn_on(f, f"the post-delivery reclaim did not complete "
                       f"({type(ex).__name__}: {ex}) -- this is the pre-reclaim orbit")
    try:
        f = _delivered_verification(f, radar_rows)
    except Exception as ex:
        fo._ng_warn_on(f, f"the delivered-model verification did not complete "
                       f"({type(ex).__name__}: {ex}) -- the model was kept and is "
                       f"UNVERIFIED; treat the coefficients as provisional")
    return f, getattr(f, "nongrav_model", None)


def _ng_chi2(f):
    return float(f.rms_normalized()) ** 2 * f.n_resids()


COMET_SETTLE_ROUNDS = 14       # rejection rounds of one _settle_at_own_rms
COMET_SETTLE_START = 30.0      # the first round's limit when starting from the whole record


def _settle_at_own_rms(fit, model, from_all):
    """Comet `fit` re-solved under `model` with the rejection limit scaled by the orbit's own
    normalized rms (never under 1), round after round until the observations settle; from the
    whole record (less what is grossly off) or from the fit's own observations."""
    import pyroorb.arc_extend as ae
    limit = ae.REJECT_LIMIT * 1.1
    cur, mask = fit, np.asarray(fit._mask, bool)
    for k in range(COMET_SETTLE_ROUNDS):
        s = np.array([r.get("resid_sigmas", np.nan) for r in cur.residuals()], float)
        scale = max(1.0, float(np.sqrt(np.mean(s[mask] ** 2) / 2.0)))
        new = np.isfinite(s) & (s <= (COMET_SETTLE_START if from_all and k == 0 else limit) * scale)
        if k and np.mean(new != mask) < 5e-4:
            break
        mask = new
        cur = fo.refine_nongrav(cur, model, mask=mask, revert_if_worse=False,
                             profile_sigmas=False, seed_state=fo._lift_nongrav_state(cur, model),
                             asteroids=getattr(fit, "asteroids", False) or False)
    return cur


def hold_comet_record(fit, verbose=False):
    """The last word on a comet's observations: does another rejection settle keep more of its
    apparitions? A rejection at a fixed number of sigma assumes a force model good to the
    observations' errors. No constant A1/A2/A3 is, over many returns, so the fixed limit prunes
    whole apparitions that the orbit follows at 4 sigma and tightens on the rest: 65P ended on 42 of
    its oppositions where the same model holds 50 at a lower capped chi2. The limit is scaled by the
    orbit's own rms instead (_settle_at_own_rms), from the whole record and from the delivered
    observations, and the result replaces the orbit only when it holds the record better
    (_holds_record_better; 43P, 57P and 118P would lose apparitions and stay as they were).

    Where apparitions are still missing, each richer comet model is settled the same way. It must
    hold more of them and lower the capped chi2 by NONGRAV_BIC_MARGIN per added term: the model
    selection never saw the apparitions its own rejection had removed (51P-D: A2 alone holds 3, A1-A3
    hold 4, capped chi2 46 lower). PYROORB_COMET_RECORD=0 off."""
    import pyroorb.nongrav as ng
    model = getattr(fit, "nongrav_model", None)
    if (os.environ.get("PYROORB_COMET_RECORD", "1") == "0"
            or model not in COMET_MODEL_SEQUENCE or not fo._is_comet_designation(fit) or fo._radar_input(fit) is not None):
        return fit
    n_apparitions = len(_clusters(fit._ctx["ev"].times_tdb))
    if n_apparitions < 2 or np.asarray(fit._mask, bool).all():
        return fit
    best, rec = fit, {"model_in": model, "tried": []}

    def consider(new_model, from_all, per_term):
        nonlocal best
        try:
            cand = _settle_at_own_rms(best, new_model, from_all)
        except Exception as ex:
            rec["tried"].append({"model": new_model, "error": f"{type(ex).__name__}: {ex}"})
            return
        better, figures = _holds_record_better(cand, best)
        if per_term:
            held, score = figures["apparitions_held"], figures["capped_chi2"]
            better = held[0] > held[1] and score[1] - score[0] >= per_term
        better = (better and float(cand.rms_normalized()) <= fo.CATASTROPHIC_RMS_N
                  and _comet_phys_ok(cand, ng.model(new_model)["params"]))
        rec["tried"].append({"model": new_model, "from_all": from_all, "kept": better, **figures})
        if verbose:
            print(f"  record: {new_model} from {'all' if from_all else 'own'} observations: "
                  f"apparitions held {figures['apparitions_held']}, capped chi2 "
                  f"{figures['capped_chi2']} -> {'kept' if better else 'not kept'}")
        if better:
            best = cand

    consider(model, True, 0.0)
    if best is fit:             # after a better whole-record settle this one gained at most 0.7% of the
        consider(model, False, 0.0)     # capped chi2 and never an apparition (99 comets)
    if not _fixed_model(fit):
        for richer in COMET_MODEL_SEQUENCE:
            added = _comet_n_params(richer) - _comet_n_params(best.nongrav_model)
            if added > 0 and _apparitions_held(best) < n_apparitions:
                consider(richer, True, NONGRAV_BIC_MARGIN * added)
    out = fit
    if best is not fit:
        out = fo.refine_nongrav(best, best.nongrav_model, mask=np.asarray(best._mask, bool),
                             revert_if_worse=False,
                             seed_state=fo._lift_nongrav_state(best, best.nongrav_model),
                             asteroids=getattr(fit, "asteroids", False) or False)
        fo._carry_records(fit, out)
    out.nongrav_discovery = {**(getattr(fit, "nongrav_discovery", None) or {}),
                             "record": {**rec, "model_out": out.nongrav_model}}
    return out


def _cross_family_pick(f_c, f_a, verbose=False):
    """A comet model reached on the Tisserand trigger alone against the asteroid path's model for
    the same object: both re-solved on the observations both kept, then the parsimony rule
    decides -- more parameters win only by NONGRAV_BIC_MARGIN in BIC over fewer, and at equal
    parameter counts the asteroid model stands unless the comet model is better by
    NONGRAV_BIC_MARGIN in chi2: an object with no cometary designation is an asteroid until the
    data say otherwise (452639, 385268 and 2003 RM fitted the two laws within 2-10 chi2, which is
    evidence for neither). Returns ("comet" | "asteroid", record). 2010 HY22 (T_J 2.25,
    q 1.0) is the case: the comet path delivered A1+A2 while the asteroid path's A2 alone fitted
    the same observations as well, and the asteroid path was never asked."""
    import pyroorb.nongrav as ng
    rec = {"comet_model": f_c.nongrav_model, "asteroid_model": f_a.nongrav_model}
    m_c, m_a = np.asarray(f_c._mask, bool), np.asarray(f_a._mask, bool)
    if m_c.shape != m_a.shape:
        rec["skipped"] = "different observation lists"
        return "comet", rec
    common = m_c & m_a
    chi2, N = {}, None
    for tag, f in (("comet", f_c), ("asteroid", f_a)):
        model = f.nongrav_model
        g = fo.refine_nongrav(f, model, mask=common, revert_if_worse=False, profile_sigmas=False,
                           seed_state=fo._lift_nongrav_state(f, model),
                           asteroids=getattr(f, "asteroids", False) or False)
        chi2[tag] = _ng_chi2(g)
        N = g.n_resids()
    k = {"comet": len(ng.model(f_c.nongrav_model)["params"]),
         "asteroid": len(ng.model(f_a.nongrav_model)["params"])}
    rec.update(n_common=int(common.sum()), chi2={t: round(c, 3) for t, c in chi2.items()},
               n_params=k)
    if not all(np.isfinite(c) for c in chi2.values()):
        rec["skipped"] = "a re-solve on the common observations failed"
        return "comet", rec
    if k["comet"] == k["asteroid"]:
        pick = ("comet" if chi2["asteroid"] - chi2["comet"] >= NONGRAV_BIC_MARGIN
                else "asteroid")
    else:
        simple, rich = sorted(("comet", "asteroid"), key=lambda t: k[t])
        dp = k[rich] - k[simple]
        rec["dbic"] = round(_dbic(chi2[simple], chi2[rich], dp, N), 3)
        pick = rich if _comet_step_justified(chi2[simple], 6 + k[simple], chi2[rich],
                                             6 + k[rich], N) else simple
    rec["pick"] = pick
    if verbose:
        print(f"  cross-family: comet {f_c.nongrav_model} chi2 {chi2['comet']:.1f} vs asteroid "
              f"{f_a.nongrav_model} chi2 {chi2['asteroid']:.1f} on {int(common.sum())} obs -> {pick}")
    return pick, rec


# The asteroid law of the same size as each comet model (_comet_beats_counterpart).
_COMET_COUNTERPART = {"comet1": "srp", "comet_a2": "yarkovsky", "comet2": "srp2", "comet3": "srp3"}


def _asteroid_gate_met(ainfo):
    """Did discover_nongrav examine the object (q < NONGRAV_Q_MAX_AU, multi-opposition)?"""
    g = (ainfo or {}).get("gate") or {}
    a, q, n_opp = g.get("a"), g.get("q"), g.get("n_opp")
    return (a is not None and a > 0 and q is not None and 0 < q < NONGRAV_Q_MAX_AU
            and n_opp is not None and n_opp >= NONGRAV_MIN_OPP)


def _comet_beats_counterpart(f_c, verbose=False):
    """A comet model reached on the Tisserand trigger alone, for an object the asteroid path
    examined and declined: the asteroid law with the same coefficients is solved on the comet
    model's observations, and the comet model stands only when it fits better by
    NONGRAV_BIC_MARGIN in chi2 -- the equal-size rule of _cross_family_pick. Otherwise the asteroid
    path's verdict stands. The two laws differ only in g(r), and on an asteroid's arc they fit
    alike: 2019 PA's comet_a2 matched yarkovsky's chi2 exactly, and the comet model was delivered
    only because the comet path does not ask the asteroid path's raw-rms floor that refused the
    yarkovsky. Returns (keep, record)."""
    model = f_c.nongrav_model
    twin = _COMET_COUNTERPART.get(model)
    rec = {"comet_model": model, "counterpart": twin}
    if twin is None:
        return True, rec
    mask = np.asarray(f_c._mask, bool)
    g = fo.refine_nongrav(f_c, twin, mask=mask, revert_if_worse=False, profile_sigmas=False,
                       seed_state=fo._lift_nongrav_state(f_c, twin),
                       asteroids=getattr(f_c, "asteroids", False) or False)
    c_c, c_t = _ng_chi2(f_c), _ng_chi2(g)
    # a counterpart that cannot be solved cannot overrule the comet model
    keep = (not np.isfinite(c_t)) or c_t - c_c >= NONGRAV_BIC_MARGIN
    rec.update(chi2={"comet": round(c_c, 3), "counterpart": round(c_t, 3)},
               pick="comet" if keep else "asteroid verdict")
    if verbose:
        print(f"  cross-family: comet {model} chi2 {c_c:.1f} vs {twin} {c_t:.1f} -> "
              f"{rec['pick']}")
    return keep, rec


def _fixed_model(f):
    """The record of the model fixed in advance for this orbit ({"model", "reason"}), or None."""
    return (getattr(f, "nongrav_discovery", None) or {}).get("fixed")


def _fit_fixed_model(fit, entry, verbose=False):
    """`fit` given its listed model, kept whether or not it earns its parameters; returns what
    _run_nongrav_discovery does. The observations are re-judged with the force active, as
    discovery does (_ng_settle): gravity rejects the very ones the force explains. A solve that
    cannot run (no ASSIST) leaves the gravity orbit and says so: discovery is not a substitute
    for a fixed model."""
    import pyroorb.arc_extend as ae
    record = {"fixed": {"model": entry.model, "reason": entry.reason}}
    ast = getattr(fit, "asteroids", False) or False
    mask = np.asarray(fit._mask, bool).copy()

    def solve(seed=None):
        return fo.refine_nongrav(fit, entry.model, mask=mask, revert_if_worse=False, profile_sigmas=False, seed_state=seed,
                              asteroids=ast)
    try:
        found = solve()
        for _ in range(NONGRAV_SETTLE_ROUNDS):
            judged = mask.copy()
            ae.auto_reject_within_arc(found._ctx["ev"], judged,
                                      np.asarray(found._state, float)[:6])
            if (judged == mask).all():
                break
            mask = judged
            found = solve(fo._lift_nongrav_state(found, entry.model))
    except Exception as ex:
        record["fixed"]["error"] = f"{type(ex).__name__}: {ex}"
        fo._ng_warn_on(fit, f"the {entry.model} model fixed for this object could not be fitted "
                         f"({type(ex).__name__}: {ex}) -- this is the gravity-only orbit")
        return fit, None, record
    if verbose:
        print(f"  fixed model {entry.model}: {found.n_observations()} obs, "
              f"rms {found.rms_residual():.3f}\"")
    return found, entry.model, record


def _run_nongrav_discovery(fit, do_comet, do_auto, verbose=False):
    """The comet path, then the asteroid path, on `fit`; returns (found, model, record). With
    neither model applied the model is None and `found` is `fit`, or the better gravity orbit a
    path's trials came across (_keep_better_gravity). A comet model on a C//P//D//I/ designation stands (the
    object is known to out-gas). A comet model reached on the Tisserand trigger alone must also
    beat whatever the asteroid path finds for the same object (_cross_family_pick); a comet path
    that triggers but declines leaves the asteroid path its chance, as before. Shared by _finalize
    and discover_nongrav_after_field so the two deliver the same choice.

    An object with a model fixed in advance (fixedmodels.FIXED_MODELS) is given that model
    instead, and the steps after this one leave the choice alone (_fixed_model)."""
    if do_comet or do_auto:
        entry = fixedmodels.lookup(fit.designations)
        if entry is not None and entry.model == fixedmodels.GRAVITY:
            return fit, None, {"fixed": {"model": entry.model, "reason": entry.reason}}
        if entry is not None:
            return _fit_fixed_model(fit, entry, verbose)
    record, model, found, f_a = {}, None, fit, None
    gravity = fit                              # the best gravity orbit either path hands back
    def _better_gravity(f):
        return f if f is not fit and f.rms_normalized() < gravity.rms_normalized() else gravity
    if do_comet:
        try:
            f_c, cinfo = discover_comet_nongrav(fit, verbose=verbose)
            record["comet"] = cinfo
            if cinfo.get("applied"):
                model, found = cinfo["model"], f_c
            else:
                gravity = _better_gravity(f_c)
        except Exception as ex:
            if verbose:
                print(f"  discover_comet_nongrav skipped: {type(ex).__name__}: {ex}")
    comet_by_desig = bool(((record.get("comet") or {}).get("gate") or {}).get("comet_designation"))
    if do_auto and (model is None or not comet_by_desig):
        try:
            f_a, ainfo = discover_nongrav(fit, verbose=verbose)
            record["asteroid"] = ainfo
            if not ainfo.get("applied"):
                gravity = _better_gravity(f_a)
            if model is not None and not ainfo.get("applied") and _asteroid_gate_met(ainfo):
                try:
                    keep, xrec = _comet_beats_counterpart(found, verbose)
                except Exception as ex:
                    keep, xrec = True, {"error": f"{type(ex).__name__}: {ex}"}
                record["cross_family"] = xrec
                if not keep:
                    model, found = None, fit
            elif ainfo.get("applied"):
                if model is None:
                    model, found = ainfo["model"], f_a
                else:
                    try:
                        pick, xrec = _cross_family_pick(found, f_a, verbose)
                    except Exception as ex:
                        pick, xrec = "comet", {"error": f"{type(ex).__name__}: {ex}"}
                    record["cross_family"] = xrec
                    if pick == "asteroid":
                        model, found = ainfo["model"], f_a
        except Exception as ex:
            if verbose:
                print(f"  discover_nongrav skipped: {type(ex).__name__}: {ex}")
    # An asteroid law delivered on a cometary designation answers to the same record test as the
    # comet path's delivery (discover_comet_nongrav): with its comet model refused, 55P took a
    # Yarkovsky orbit at capped chi2 3677 over a gravity orbit at 1690, and 218P one at 5334
    # over 3325. Not asked of an asteroid: its orbit is well held either way, the two figures
    # sit within a few per cent, and the test refused a 13-sigma A2 on (363505) (1251 against
    # 1209) -- 1 of 90 detections JPL also lists.
    if comet_by_desig and model is not None and found is f_a:
        reason = _record_refusal(found, fit, model, record["asteroid"])
        if reason is not None:
            _withdraw(record["asteroid"], reason)
            if verbose:
                print("  discover: " + reason)
            model, found = None, fit
    if model is None and fo._radar_input(fit) is None:      # a radar orbit is the joint solution
        found = gravity
    return found, model, record


@fit_covariance
def discover_nongrav_after_field(fit, obscodes, radar_rows=(), auto_nongrav=None,
                                 verbose=False):
    """Non-gravitational discovery on a FINISHED fit whose asteroid field is already settled
    (the perturber screen has run), then the post-discovery tail. Returns ``(fit, model)``.

    The order is the rule: a perturber is known physics with a known mass and no free
    parameter, so the field is settled first and a nongrav model must then earn its place
    in it -- never the reverse, where A1/A2 can absorb an unmodelled encounter and the
    screen, skipping a nongrav fit, never sees it. Every surface that screens perturbers
    (the public fit_orbit, the CLI, the web fit) discovers through here, so they deliver the
    same orbit.

    The same two systems as _finalize, under the same switches (`auto_nongrav`, else
    PYROORB_AUTO_COMET_NONGRAV / PYROORB_AUTO_NONGRAV): the comet path runs first and wins
    the overlap; a comet path that triggers but declines leaves the asteroid path its chance.
    A planetocentric orbit is never given one. The discovery record lands on the delivered
    orbit as ``nongrav_discovery``, as _finalize does."""
    if getattr(fit, "center", None) is not None or fit.ephemeris_body:
        return fit, getattr(fit, "nongrav_model", None)
    do_comet = (auto_nongrav if auto_nongrav is not None
                else os.environ.get("PYROORB_AUTO_COMET_NONGRAV", "1") != "0")
    do_auto = (auto_nongrav if auto_nongrav is not None
               else os.environ.get("PYROORB_AUTO_NONGRAV", "1") != "0")
    found, model, record = _run_nongrav_discovery(fit, do_comet, do_auto, verbose)
    if record:
        found.nongrav_discovery = record
    if found is not fit:
        fo._carry_records(fit, found)
        found, model = post_discovery_tail(found, obscodes, radar_rows, verbose=verbose, moved=True)
    if model is not None:
        found = hold_comet_record(found, verbose=verbose)
    found = _ask_yarkovsky(found, obscodes, radar_rows, do_auto, verbose)
    found = _law_for_size(found, obscodes, radar_rows, do_auto, verbose)
    return found, getattr(found, "nongrav_model", None)


def _ask_yarkovsky(f, obscodes, radar_rows, do_auto, verbose=False):
    """The second asteroid test (yarkovsky.discover: 3 sigma with an A2 its size allows), on an
    orbit the strict discovery left in gravity, whether it found nothing or its model was refused
    on the way out. Asked only of an object that discovery examined (_asteroid_gate_met) and that
    has no cometary designation. An object ngscreen skipped is asked by its first-order
    gain first (``_Record.first_order_gain``): ngscreen reads the observations a strict trial would
    start from, where a few outliers or the observations gravity rejected hide the force (2013
    CA88: 1 in chi2 there, 21 here). A radar object is always asked: the force can live in the
    radar ((1862): 1 in chi2 optically, 164 with radar). The record is
    ``nongrav_discovery["yarkovsky"]``."""
    record = getattr(f, "nongrav_discovery", None) or {}
    strict = record.get("asteroid") or {}
    has_radar = bool(radar_rows) and os.environ.get("PYROORB_RADAR", "1") != "0"
    if (not do_auto or getattr(f, "nongrav_model", None) or not yarkovsky.enabled()
            or _fixed_model(f) or not _asteroid_gate_met(strict) or fo._is_comet_designation(f)):
        return f
    screened = bool((strict.get("screen") or {}).get("skip")) and not has_radar
    try:
        out, rec = yarkovsky.discover(f, obscodes, radar_rows, verbose, screened=screened)
    except Exception as ex:                     # the gravity orbit stands, and the record says why
        out, rec = f, {"applied": False, "model": None, "reason": f"{type(ex).__name__}: {ex}"}
    out.nongrav_discovery = {**record, "yarkovsky": rec}
    return out


def _law_for_size(f, obscodes, radar_rows, do_auto, verbose=False):
    """A discovered Yarkovsky orbit far too strong for its size, under the comet law instead
    (yarkovsky.comet_law_instead); the record is ``nongrav_discovery["law"]``. Last, so that every
    test before it was asked of the law it was calibrated on."""
    if not do_auto or _fixed_model(f):
        return f
    try:
        out, rec = yarkovsky.comet_law_instead(f, obscodes, radar_rows, verbose)
    except Exception as ex:
        out, rec = f, {"applied": False, "error": f"{type(ex).__name__}: {ex}"}
    if rec is not None:
        record = getattr(f, "nongrav_discovery", None) or {}
        out.nongrav_discovery = {**record, "law": rec}
    return out
