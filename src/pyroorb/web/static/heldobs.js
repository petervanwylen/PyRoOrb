"use strict";
// PyRoOrb web UI — observations the page holds, so an expired fit can be re-fitted WITH
// everything that was added to it. Vanilla JS, no build step. Loaded after app.js.
//
// A fit's observations normally live only on the server (the session table, the paste
// cache), and both forget. Re-fitting then meant re-fitting the DESIGNATION in the search
// box, which fetches the published astrometry again -- so a pasted set, observations
// added through the paste window, or tracklets an ITF search linked in were silently
// dropped at the moment the user was told to "re-fit".
//
// Whenever the fit on screen holds observations the designation cannot reproduce, this
// module asks the server for a snapshot of ALL of them (GET /api/obs_snapshot, the
// engine's own records -- see web/heldobs.py) and keeps the text in memory. The re-fit an
// expired-session prompt offers (app.js reFit(), which every such prompt calls) then posts
// that text back (POST /api/fit_held): the server fits exactly those observations, with
// no MPC or SBN query, as if the whole set had been pasted. The user's on/off toggles are
// put back afterwards with one Multi-step.
//
//   * "Holds extras" is read off the payload: a `fit_key` is handed out for exactly the
//     fits a designation cannot reproduce (paste, add, ITF linkage, re-auto-solve), and
//     `meta.source` names the paste routes. A step / model / epoch answer
//     (`meta.interactive`) is the same observation set, so the hold stands; any other
//     payload is a fresh designation fit and drops it.
//   * The Fit button and Enter in the search box are NOT routed here: they always fetch
//     the designation fresh, which is how a user deliberately drops the extras.
//   * Held in memory only -- a page reload starts clean.
//   * Toggles are the DIFFERENCE between the screen and the automatic fit the snapshot
//     was taken with, re-applied on top of the fresh automatic fit; observations are
//     matched by station + time + position, never by index.
//   * Not kept: the model choice, epoch and constraints (the re-fit runs the automatic
//     pipeline), radar rows, and an ITF linkage's submit handle.
(function () {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => (typeof escHtml === "function" ? escHtml(s) : String(s));
  const flash = (m, k) => { if (typeof flashBanner === "function") flashBanner(m, k); };

  let held = null;        // { text, n, base } -- base: the automatic fit's inclusion flags
  let pending = null;     // a snapshot request in flight
  let lostWhy = null;     // extras are on screen but could not be held: why
  let seq = 0;            // newest capture wins
  let skipRender = false; // refit() renders its own result and sets the hold itself

  const keyOf = (r) => `${r.obscode}|${r.jd_utc}|${r.ra_deg}|${r.dec_deg}`;

  // key -> inclusion flags in row order (a list, because two records can share a key)
  function flagsOf(rows, included) {
    const m = new Map();
    for (const r of rows || []) {
      const k = keyOf(r);
      if (!m.has(k)) m.set(k, []);
      m.get(k).push(!!included(r));
    }
    return m;
  }

  function hasExtras(p) {
    return !!(p && (p.fit_key ||
      (p.meta && /^(pasted|added|held)$/.test(p.meta.source || ""))));
  }

  function drop() { seq++; held = null; pending = null; lostWhy = null; }

  function capture(p) {
    const my = ++seq;
    const q = [];
    if (p.session) q.push(`session=${encodeURIComponent(p.session)}`);
    if (p.fit_key) q.push(`fit_key=${encodeURIComponent(p.fit_key)}`);
    held = null; lostWhy = null;
    if (!q.length) { lostWhy = "the fit has no handle to read them back with"; return; }
    const base = flagsOf(p.residuals, (r) => r.included);
    const job = (async () => {
      let text, snap;
      try {
        text = await (await fetch(`/api/obs_snapshot?${q.join("&")}`)).text();
        snap = JSON.parse(text);
      } catch (e) {
        snap = { ok: false, error: "the server did not return them" };
      }
      if (my !== seq) return;                  // a newer fit is on screen
      pending = null;
      if (snap && snap.ok && snap.rows) held = { text: text, n: snap.n, base: base };
      else lostWhy = (snap && snap.error) || "the server did not return them";
    })();
    pending = job;
  }

  document.addEventListener("pyroorb:render", (ev) => {
    const p = ev.detail;
    if (skipRender) { skipRender = false; return; }
    if (!p || (p.meta && p.meta.interactive)) return;   // same observation set
    if (hasExtras(p)) capture(p); else drop();
  });

  // Is the fit on screen one a designation re-fit would lose observations from?
  function wants() { return !!(held || pending || lostWhy); }

  // The user's toggles: where the screen differs from the automatic fit the hold was
  // taken with. key -> list (row order) of true / false / undefined (untouched).
  function toggles(base) {
    const out = new Map(), seen = new Map();
    let n = 0;
    if (typeof CURRENT === "undefined" || !CURRENT || !CURRENT.residuals) return { out, n };
    const mask = typeof currentMask === "function" ? currentMask() : null;
    for (const r of CURRENT.residuals) {
      const k = keyOf(r), i = seen.get(k) || 0;
      seen.set(k, i + 1);
      const now = mask ? !!mask[r.i] : !!r.included;
      const was = (base.get(k) || [])[i];
      if (!out.has(k)) out.set(k, []);
      if (was !== undefined && was !== now) { out.get(k)[i] = now; n++; }
    }
    return { out, n };
  }

  async function post(url, body, what, onProgress) {
    const r = await fetch(url, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: body,
    });
    const p = typeof jsonBody === "function" ? await jsonBody(r, what) : await r.json();
    return FitJob.settle(p, onProgress);
  }

  let running = false;
  async function refit() {
    if (running) return;
    running = true;
    try {
      if (pending) await pending;
      if (!held) {
        // Extras on screen that could not be held: say so rather than drop them silently.
        if (lostWhy) {
          flash("The observations added to this fit could not be kept for a re-fit (" +
                lostWhy + ") — re-fitting the designation only.", "warn");
        }
        drop();
        return runFit();
      }
      const mine = held;
      const want = toggles(mine.base);
      const hadRadar = !!(CURRENT && CURRENT.radar && CURRENT.radar.n);
      const label = `re-fitting the ${mine.n} observations on screen`;
      const say = (t) => {
        $("msg").innerHTML = `<span class="loading">${esc(label)}${t ? " — " + esc(t) : "…"}</span>`;
      };
      if (typeof _ga === "function") _ga("fit_object", { source: "held" });
      $("fitBtn").disabled = true;
      say("");
      let p = await post("/api/fit_held?force=0", mine.text, "Re-fit", say);
      if (!p.ok) {
        $("msg").innerHTML = `<b>Could not re-fit the observations on screen.</b> ` +
          `${esc(p.error || "")} <a href="#" onclick="reFit();return false">try again</a>`;
        return;
      }
      const base = flagsOf(p.residuals, (r) => r.included);
      // Put the toggles back on top of the fresh automatic fit, then re-solve once.
      let nBack = 0, stepFailed = false;
      if (want.n && p.session) {
        const mask = [], seen = new Map();
        for (const r of p.residuals) {
          const k = keyOf(r), i = seen.get(k) || 0;
          seen.set(k, i + 1);
          const t = (want.out.get(k) || [])[i];
          mask[r.i] = t === undefined ? r.included : t;
          if (mask[r.i] !== r.included) nBack++;
        }
        if (nBack) {
          say("re-applying your on/off changes");
          let p2 = null;
          try {
            p2 = await post("/api/fullstep",
              JSON.stringify({ session: p.session, mask: mask, single: false }),
              "Multi-step", say);
          } catch (e) { p2 = null; }
          if (p2 && p2.ok) p = p2; else stepFailed = true;
        }
      }
      held = { text: mine.text, n: mine.n, base: base };
      $("msg").innerHTML = "";
      obsAdded = true;                 // the set is not the designation's: offer Re-auto-solve
      CURRENT = p;
      skipRender = true;
      render(p);
      skipRender = false;
      $("workspace").hidden = false;
      if (typeof clearObjectUrl === "function") clearObjectUrl();
      flash(`Re-fitted from the ${mine.n} observations held in this browser — nothing ` +
            `was re-fetched, so everything you added is still in the fit.` +
            (nBack && !stepFailed
              ? ` Your ${nBack} on/off change${nBack === 1 ? "" : "s"} ` +
                `${nBack === 1 ? "was" : "were"} re-applied.` : ""), "info");
      if (stepFailed) {
        flash("Your on/off changes could not be re-applied — the fit shown is the " +
              "automatic one.", "warn");
      }
      if (hadRadar) {
        flash("The radar measurements were not kept by this re-fit; fit the designation " +
              "again to bring them back.", "warn");
      }
    } catch (e) {
      $("msg").innerHTML = `<b>Re-fit failed.</b> ${esc(e.message || String(e))} ` +
        `<a href="#" onclick="reFit();return false">try again</a>`;
    } finally {
      running = false;
      $("fitBtn").disabled = false;
    }
  }

  window.HeldObs = { wants: wants, refit: refit,
                     count: () => (held ? held.n : 0) };
})();
