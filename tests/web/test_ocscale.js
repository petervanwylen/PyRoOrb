// jsdom test for the O−C scale lock (ocscale.js): auto-scaling follows each fit; a lock holds
// the range across a model switch of the same object, a typed value sets it, the lock keeps
// one value per unit, and loading another object returns to auto.
//
// Drives REAL fits through a stubbed fetch (runFit()), so renderOCPlot's call into
// ocScaleRange is exercised, not simulated.
//
//     NODE_PATH=…/node_modules node tests/web/test_ocscale.js
//
// Skips (exit 0) when jsdom is not installed.
const fs = require("fs");
const path = require("path");
let JSDOM;
try { ({ JSDOM } = require("jsdom")); }
catch { console.log("SKIP: jsdom not installed (npm i jsdom to run this test)"); process.exit(0); }

const ROOT = path.join(__dirname, "..", "..", "src", "pyroorb", "web", "static");
const html = fs.readFileSync(path.join(ROOT, "index.html"), "utf8");
const appjs = // fitjob.js first: app.js's runFit drives the fit through FitJob (the
// queued /api/fit_start + /api/fit_result path), so the browser global it
// defines has to exist before any fit runs.
fs.readFileSync(path.join(ROOT, "fitjob.js"), "utf8") + "\n" +
  fs.readFileSync(path.join(ROOT, "app.js"), "utf8");
const ocjs = fs.readFileSync(path.join(ROOT, "ocscale.js"), "utf8");

// Minimal fit payload shaped like serialise_fit's output (see dom_smoke.test.js).
const PAYLOAD = {
  ok: true, object: "TEST 1", combined: false, designations: ["TEST 1"], mp_names: [],
  other_designations: [], force_model: "assist", iod_method: "gauss",
  summary: { rms_residual: 0.5, rms_normalized: 0.7, n_obs: 8, n_obs_total: 10,
             n_excluded: 2, n_oppositions: 1, arc_days: 30, obs_codes: 1, systematic: null },
  epoch: { jd: 2461000.5, iso: "2026-01-01T00:00:00" },
  nongrav: { model: null, params: {}, sigmas: {} },
  constraints: {}, asteroids: false,
  physical: { class: "MBA", pha: false, moid_earth_au: 1.0, tisserand_jupiter: 3.5,
              U: 1, H: 20, H_sigma: 0.1, G: 0.15, n_mags: 5, frame: "J2000" },
  elements: [], planetocentric: null,
  residuals: Array.from({ length: 10 }, (_, i) => ({
    i, jd_utc: 2460990.5 + i, obscode: "F51", designation: "TEST 1",
    ra_deg: 10 + i, dec_deg: 5, mag: 20, band: "G", computed_mag: 20, dmag: 0,
    r_au: 2.5, delta_au: 1.6, d_ra_arcsec: 0.1, d_dec_arcsec: -0.1,
    sigma_ra: 0.5, sigma_dec: 0.5, resid_sigmas: 0.3, included: i < 8,
    obs_id: null, trksub: null, ades_rms_ra: null, ades_rms_dec: null,
    mag_sigma: null, log_snr: null, obs80: " ".repeat(80),
  })),
  observatories: [{ obscode: "F51", name: "Pan-STARRS", n: 10, n_used: 8, median_resid: 0.14 }],
  history: [], orbit3d: { a: 2.5, e: 0.1, i: 5, node: 10, peri: 20, M: 30, epoch_jd: 2461000.5,
    n_deg_per_day: 0.25, q: 2.25, Q: 2.75, path: null, position: null },
  stage_residuals: [], session: "s1", meta: {},
};

const dom = new JSDOM(html.replace(/<script[^>]*src=[^>]*><\/script>/g, ""),
                      { url: "http://localhost/", runScripts: "dangerously",
                        pretendToBeVisual: true });
const w = dom.window;
w.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
w.matchMedia = () => ({ matches: true, addEventListener() {}, removeEventListener() {} });
w.requestAnimationFrame = (f) => setTimeout(f, 0);
w.HTMLCanvasElement.prototype.getContext = () => new Proxy({}, {
  get: (t, k) => (k === "measureText" ? () => ({ width: 1 }) : () => {}) });

let shape = null;                    // mutates the next payload
w.fetch = async (url) => {
  if (String(url).startsWith("/api/export/")) return { text: async () => "" };
  const p = JSON.parse(JSON.stringify(PAYLOAD));
  if (shape) shape(p);
  return { json: async () => p };
};

// Queued fitting: runFit goes through FitJob, which POSTs /api/fit_start and reads
// the payload off the finished job.  Wrap the stub rather than short-circuit it, so
// whatever this test's own stub does to the payload still applies.
w.fetch = ((f) => async (url, opts) => {
  const u = String(url);
  if (u.startsWith("/api/session")) {
    const body = { ok: true, session: "s1" };
    return { json: async () => body, text: async () => JSON.stringify(body) };
  }
  if (!u.startsWith("/api/fit_start")) return f(url, opts);
  const inner = await f("/api/fit", opts);
  const job = { ok: true, job: "job1", state: "done", done: true,
                result: await inner.json() };
  return { json: async () => job, text: async () => JSON.stringify(job) };
})(w.fetch);


// app.js reads every response body as TEXT and parses it (so a proxy answering
// a request it gave up on with a non-JSON page yields a readable message
// instead of "Unexpected token 'u'"). Give these mocks a text() for free.
w.fetch = ((f) => async (...a) => {
  const r = await f(...a);
  return r.text ? r : { ...r, text: async () => JSON.stringify(await r.json()) };
})(w.fetch);

for (const src of [appjs, ocjs]) {
  const scr = w.document.createElement("script");
  scr.textContent = src;
  w.document.body.appendChild(scr);
}

let failures = 0;
function check(name, cond) {
  console.log(`  ${cond ? "PASS" : "FAIL"}  ${name}`);
  if (!cond) failures++;
}

// residual amplitude per fit: the largest included RA miss is `amp` arcsec
const withAmp = (amp, obj) => (p) => {
  if (obj) { p.object = obj; p.designations = [obj]; }
  p.residuals.forEach((r, i) => { r.d_ra_arcsec = i === 3 ? amp : 0.1; r.d_dec_arcsec = -0.1; });
};

async function fit(mod) {
  shape = mod;
  w.document.getElementById("desig").value = "TEST 1";
  await w.eval("runFit()");
  await new Promise((r) => setTimeout(r, 20));
}

const topTick = () => {
  const t = [...w.document.querySelectorAll("#ocBody svg text")].map((e) => e.textContent);
  return t[0];                                     // the -amax label is drawn first
};
const $ = (id) => w.document.getElementById(id);

(async () => {
  await new Promise((r) => setTimeout(r, 0));
  check("control sits in the O−C header", !!$("ocScale") && $("ocHead").contains($("ocScale")));

  await fit(withAmp(3.7));
  check("auto: range follows the gravity fit (±3.7)", topTick() === "-3.7″");
  check("auto: no value box shown", $("ocScaleEdit").hidden);

  await fit(withAmp(2.4));
  check("auto: range follows the A2 fit (±2.4)", topTick() === "-2.4″");

  await fit(withAmp(3.7));
  $("ocScaleLock").click();
  check("lock: value box shown with the current range", !$("ocScaleEdit").hidden && $("ocScaleVal").value === "3.7");
  await fit(withAmp(2.4));
  check("lock: model switch keeps ±3.7", topTick() === "-3.7″");

  $("ocScaleVal").value = "5";
  $("ocScaleVal").dispatchEvent(new w.Event("change"));
  check("typed value sets the range (±5)", topTick() === "-5″");
  $("ocScaleVal").value = "0.25";
  $("ocScaleVal").dispatchEvent(new w.Event("change"));
  check("small typed value keeps its precision (±0.25)", topTick() === "-0.25″");
  $("ocScaleVal").value = "-3";
  $("ocScaleVal").dispatchEvent(new w.Event("change"));
  check("a non-positive value is ignored", topTick() === "-0.25″");

  w.document.querySelector('#ocUnitToggle [data-unit="sigma"]').click();
  check("σ unit gets its own range, unit label switches",
        $("ocScaleUnit").textContent === "σ" && /σ$/.test(topTick()));
  w.document.querySelector('#ocUnitToggle [data-unit="arcsec"]').click();
  check("arcsec range remembered", topTick() === "-0.25″");

  $("ocScaleLock").click();
  check("unlock: back to auto", topTick() === "-2.4″" && $("ocScaleEdit").hidden);

  $("ocScaleLock").click();
  await fit(withAmp(1.2, "OTHER 9"));
  check("another object releases the lock", topTick() === "-1.2″" && $("ocScaleEdit").hidden);

  console.log(failures ? `${failures} FAILED` : "all passed");
  process.exit(failures ? 1 : 0);
})();
