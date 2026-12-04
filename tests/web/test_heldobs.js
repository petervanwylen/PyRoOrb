// jsdom test for heldobs.js: an expired fit that holds more than its designation is
// re-fitted from the observations the PAGE kept, not from a fresh designation fetch.
//
//   * a pasted fit (a `fit_key` payload) makes the page fetch /api/obs_snapshot;
//   * a step on the dead session raises the expired prompt, and its Re-fit posts the
//     snapshot text VERBATIM to /api/fit_held -- /api/fit_start (the designation fetch
//     that used to drop the pasted observations) is never called;
//   * the observation the user had switched off is switched off again with one
//     Multi-step on the new session, matched by station/time/position, not by index
//     (the re-fit answers with the rows in a different order);
//   * a step answer (meta.interactive) keeps the hold; a plain designation fit drops it,
//     and then Re-fit is the designation fit again;
//   * the Fit button itself is never routed to the held copy;
//   * a snapshot the server could not give says so and falls back to the designation.
//
// Drives real runPaste / runStep / runFit calls through a stubbed fetch, so an app.js
// that stopped dispatching "pyroorb:render" or stopped calling reFit() fails here.
//
//     npm i jsdom && node tests/web/test_heldobs.js
//
// Skips (exit 0) when jsdom is not installed.
const fs = require("fs");
const nodePath = require("path");
let JSDOM;
try { ({ JSDOM } = require("jsdom")); }
catch { console.log("SKIP: jsdom not installed (npm i jsdom to run this test)"); process.exit(0); }

const ROOT = nodePath.join(__dirname, "..", "..", "src", "pyroorb", "web", "static");
const html = fs.readFileSync(nodePath.join(ROOT, "index.html"), "utf8");
const srcs = ["fitjob.js", "app.js", "noticelog.js", "expirednote.js", "heldobs.js"]
  .map((f) => fs.readFileSync(nodePath.join(ROOT, f), "utf8"));

if (!/<script src="\/static\/heldobs\.js">/.test(html)) {
  console.error("FAIL: index.html does not load heldobs.js"); process.exit(1);
}

// A fit payload shaped like serialise_fit's output (see dom_smoke.test.js). `order` is
// the order the rows come back in; `off` the row ids (by RA) the fit itself rejected.
function payload(session, extra, order = [0, 1, 2, 3], off = []) {
  return Object.assign({
    ok: true, object: "TEST 1", combined: false, designations: ["TEST 1"], mp_names: [],
    other_designations: [], force_model: "assist", iod_method: "gauss",
    summary: { rms_residual: 0.5, rms_normalized: 0.7, n_obs: 4, n_obs_total: 4,
               n_excluded: 0, n_oppositions: 1, arc_days: 30, obs_codes: 1, systematic: null },
    epoch: { jd: 2461000.5, iso: "2026-01-01T00:00:00" },
    nongrav: { model: null, params: {}, sigmas: {} },
    constraints: {}, asteroids: false,
    physical: { class: "MBA", pha: false, moid_earth_au: 1.0, tisserand_jupiter: 3.5,
                U: 1, H: 20, H_sigma: 0.1, G: 0.15, n_mags: 5, frame: "J2000" },
    elements: [], planetocentric: null,
    residuals: order.map((id, i) => ({
      i, jd_utc: 2460990.5 + id, obscode: "F51", designation: "TEST 1",
      ra_deg: 10 + id, dec_deg: 5, mag: 20, band: "G", computed_mag: 20, dmag: 0,
      r_au: 2.5, delta_au: 1.6, d_ra_arcsec: 0.1, d_dec_arcsec: -0.1,
      sigma_ra: 0.5, sigma_dec: 0.5, resid_sigmas: 0.3, included: !off.includes(id),
      obs_id: null, trksub: null, ades_rms_ra: null, ades_rms_dec: null,
      mag_sigma: null, log_snr: null, obs80: " ".repeat(80),
    })),
    observatories: [{ obscode: "F51", name: "Pan-STARRS", n: 4, n_used: 4, median_resid: 0.14 }],
    history: [], orbit3d: { a: 2.5, e: 0.1, i: 5, node: 10, peri: 20, M: 30,
      epoch_jd: 2461000.5, n_deg_per_day: 0.25, q: 2.25, Q: 2.75, path: null, position: null },
    stage_residuals: [], session: session, meta: {},
  }, extra || {});
}

const SNAPSHOT = JSON.stringify({ ok: true, v: 1, format: "OBS80", n: 4,
  layouts: [["jd_utc", "ra_deg", "dec_deg", "obscode", "sigma_ra", "sigma_dec"]],
  rows: [0, 1, 2, 3].map((i) => [0, 2460990.5 + i, 10 + i, 5, "F51", 0.5, 0.5]) });

const dom = new JSDOM(html.replace(/<script[^>]*src=[^>]*><\/script>/g, ""),
                      { url: "http://localhost/", runScripts: "dangerously", pretendToBeVisual: true });
const w = dom.window;
w.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
w.matchMedia = () => ({ matches: true, addEventListener() {}, removeEventListener() {} });
w.requestAnimationFrame = (f) => setTimeout(f, 0);
w.HTMLCanvasElement.prototype.getContext = () => new Proxy({}, {
  get: (t, k) => (k === "measureText" ? () => ({ width: 1 }) : () => {}) });

const calls = [];                    // { url, body }
let snapshotAnswer = SNAPSHOT;
let liveSessions = new Set(["s1"]);
w.fetch = async (url, opts) => {
  const u = String(url);
  calls.push({ url: u, body: opts && opts.body });
  let body = { ok: true };
  if (u.startsWith("/api/fit_text")) {
    body = payload("s1", { fit_key: "k1", meta: { source: "pasted" } });
  } else if (u.startsWith("/api/obs_snapshot")) {
    return { status: 200, text: async () => snapshotAnswer };
  } else if (u.startsWith("/api/fit_held")) {
    liveSessions.add("s2");
    // the fresh automatic fit: rows in another order, and it rejects row 3 on its own
    body = payload("s2", { fit_key: "k2", meta: { source: "held" } }, [3, 2, 1, 0], [3]);
  } else if (u.startsWith("/api/fullstep")) {
    const req = JSON.parse(opts.body);
    if (!liveSessions.has(req.session)) {
      body = { ok: false, error: "session expired -- re-fit the object", expired: true };
    } else {
      body = payload(req.session, { meta: { interactive: true } },
                     req.session === "s2" ? [3, 2, 1, 0] : [0, 1, 2, 3]);
      body.residuals.forEach((r) => { r.included = !!req.mask[r.i]; });
    }
  } else if (u.startsWith("/api/fit_start")) {
    liveSessions.add("s9");
    body = { ok: true, job: "job1", state: "done", done: true, result: payload("s9") };
  } else if (u.startsWith("/api/session")) {
    body = { ok: true, session: "s9" };
  }
  const text = JSON.stringify(body);
  return { status: 200, text: async () => text, json: async () => JSON.parse(text) };
};

for (const src of srcs) {
  const scr = w.document.createElement("script");
  scr.textContent = src;
  w.document.body.appendChild(scr);
}
const tick = (ms = 40) => new Promise((r) => setTimeout(r, ms));

let failures = 0;
function check(name, cond) {
  console.log(`  ${cond ? "PASS" : "FAIL"}  ${name}`);
  if (!cond) failures++;
}
const $ = (id) => w.document.getElementById(id);
const count = (prefix) => calls.filter((c) => c.url.startsWith(prefix)).length;
const last = (prefix) => calls.filter((c) => c.url.startsWith(prefix)).pop();
const banner = () => ($("flashHost") || w.document.body).querySelector(".flash.expired");
const includedByRa = () => {
  const out = {};
  w.eval("CURRENT.residuals").forEach((r) => { out[r.ra_deg - 10] = r.included; });
  return out;
};

async function paste() {
  $("pasteText").value = "four pasted lines";
  w.eval('runPaste("/api/fit_text", document.getElementById("pasteFit"), "fitting")');
  await tick();
}

(async () => {
  await tick();   // let jsdom arm noticelog's MutationObserver

  // ---- a pasted fit is snapshotted; nothing is held for a designation fit ----------
  check("nothing is held before any fit", !w.HeldObs.wants());
  await paste();
  check("a pasted fit makes the page ask for its observations",
        count("/api/obs_snapshot") === 1
        && /session=s1/.test(last("/api/obs_snapshot").url)
        && /fit_key=k1/.test(last("/api/obs_snapshot").url));
  check("the page now holds them", w.HeldObs.wants() && w.HeldObs.count() === 4);

  // ---- a live step keeps the hold and does not re-snapshot -------------------------
  w.eval("workingMask[1] = false");                // the user switches row 1 off
  w.eval("runStep(false)"); await tick();
  check("a Multi-step on the live session re-solves", w.eval("CURRENT.residuals[1].included") === false);
  check("a step answer keeps the hold without another snapshot",
        w.HeldObs.wants() && count("/api/obs_snapshot") === 1);

  // ---- the session dies: Re-fit goes to the held copy ------------------------------
  liveSessions = new Set();
  w.eval("runStep(true)"); await tick();
  check("a step on the dead session raises the expired banner", !!banner());
  check("the #msg re-fit link calls reFit()", /reFit\(\)/.test($("msg").innerHTML));
  const before = calls.length;
  banner().querySelector(".flash-act").click(); await tick(120);
  const after = calls.slice(before);
  check("Re-fit posts to /api/fit_held", after.some((c) => c.url.startsWith("/api/fit_held")));
  check("...the snapshot text, verbatim", last("/api/fit_held").body === SNAPSHOT);
  check("...and never fetches the designation",
        !after.some((c) => c.url.startsWith("/api/fit_start") || c.url.startsWith("/api/fit?")));
  const step = after.filter((c) => c.url.startsWith("/api/fullstep")).pop();
  const req = step ? JSON.parse(step.body) : null;
  // new order is [3,2,1,0]: row 1 sits at index 2; the fit itself rejected row 3 (index 0)
  check("the toggle is re-applied with one Multi-step on the NEW session",
        !!req && req.session === "s2" && req.single === false);
  check("...matched by observation, not by index (row 1 is now index 2)",
        !!req && JSON.stringify(req.mask) === JSON.stringify([false, true, false, true]));
  const inc = includedByRa();
  check("the screen shows row 1 off again, and keeps the new fit's own rejection of row 3",
        inc[1] === false && inc[3] === false && inc[0] === true && inc[2] === true);
  check("the fit on screen is the new live session", w.eval("CURRENT.session") === "s2");
  check("the page still holds the observations for the next expiry",
        w.HeldObs.wants() && w.HeldObs.count() === 4);
  check("no second snapshot was needed", count("/api/obs_snapshot") === 1);
  check("the user is told nothing was re-fetched",
        /held in this browser/.test(($("flashHost") || w.document.body).textContent));
  check("the workspace is showing and the message line is clear",
        !$("workspace").hidden && $("msg").textContent === "");

  // ---- a second expiry, no further toggles: only the earlier toggle is re-applied --
  liveSessions = new Set();
  const n0 = count("/api/fit_held");
  w.eval("reFit()"); await tick(120);
  const req2 = JSON.parse(last("/api/fullstep").body);
  check("a second re-fit works off the same held copy", count("/api/fit_held") === n0 + 1
        && JSON.stringify(req2.mask) === JSON.stringify([false, true, false, true]));

  // ---- the Fit button always fetches the designation, and that drops the hold ------
  $("desig").value = "TEST 1";
  const b2 = calls.length;
  w.eval("runFit()"); await tick(120);
  const fitCalls = calls.slice(b2);
  check("the Fit button fetches the designation even while observations are held",
        fitCalls.some((c) => c.url.startsWith("/api/fit_start"))
        && !fitCalls.some((c) => c.url.startsWith("/api/fit_held")));
  check("a designation fit drops the hold", !w.HeldObs.wants());
  const b3 = calls.length;
  w.eval("reFit()"); await tick(120);
  check("...so Re-fit is the designation fit again",
        calls.slice(b3).some((c) => c.url.startsWith("/api/fit_start"))
        && !calls.slice(b3).some((c) => c.url.startsWith("/api/fit_held")));

  // ---- a snapshot the server could not give: say so, fall back ----------------------
  snapshotAnswer = JSON.stringify({ ok: false, error: "too many observations to hold in the browser" });
  liveSessions = new Set(["s1"]);
  await paste();
  check("extras that could not be held still route Re-fit through heldobs", w.HeldObs.wants());
  const b4 = calls.length;
  w.eval("reFit()"); await tick(120);
  check("...which says the added observations were not kept",
        /could not be kept/.test(($("flashHost") || w.document.body).textContent)
        || /could not be kept/.test(($("noticeLog") || w.document.body).textContent));
  check("...and re-fits the designation",
        calls.slice(b4).some((c) => c.url.startsWith("/api/fit_start")));

  console.log(failures ? `\n${failures} FAILED` : "\nall passed");
  process.exit(failures ? 1 : 0);
})().catch((e) => { console.error("FAIL: test crashed:", e); process.exit(1); });
