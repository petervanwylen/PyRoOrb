// jsdom test of the planet-centered 3D scene and exports (satview.js), on a recording canvas.
// Run:  node tests/web/test_satview.js
const fs = require("fs");
const path = require("path");
let JSDOM;
try { ({ JSDOM } = require("jsdom")); }
catch (e) { console.log("SKIP: jsdom not installed"); process.exit(0); }
const ROOT = path.join(__dirname, "..", "..", "src", "pyroorb", "web", "static");
const read = (f) => fs.readFileSync(path.join(ROOT, f), "utf8");
const dom = new JSDOM(read("index.html"), { runScripts: "dangerously", pretendToBeVisual: true, url: "http://localhost/" });
const { window } = dom;
const urls = [];
const JD = 2460000.5;
const track = (jd, x) => ({ ok: true, center: "saturn", jd, t0: jd - 731, path: Array.from({ length: 1463 }, () => [x, 0, 0.01]) });
let trackX = 0.05;
window.fetch = (url) => {
  urls.push(url);
  const u = new URL(url, "http://localhost");
  const d = u.pathname === "/api/moons" ? { ok: true, pending: false, moons: [["Phoebe", 0.0866, 0.16, 175, 1, 2], ["Siarnaq", 0.12, 0.3, 46, 3, 4]] }
    : u.pathname === "/api/sat_track" ? track(Number(u.searchParams.get("jd")), trackX) : { models: [], elements: [] };
  return Promise.resolve({ ok: true, json: () => Promise.resolve(d), text: () => Promise.resolve("") });
};
window.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
window.requestAnimationFrame = () => 0;
window.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
const arcs = [];
const ctx = new Proxy({}, { get: (t, k) => (k in t ? t[k] : (...a) => { if (k === "arc") arcs.push(a); }), set: (t, k, v) => { t[k] = v; return true; } });
window.HTMLCanvasElement.prototype.getContext = () => ctx;
for (const k of ["clientWidth", "clientHeight"]) Object.defineProperty(window.HTMLElement.prototype, k, { get: () => 400 });
const run = (js) => { const s = window.document.createElement("script"); s.textContent = js; window.document.body.appendChild(s); };
for (const f of ["fitjob.js", "app.js", "orbitfan.js", "satview.js"]) run(read(f));
run(`window.render = function (p) { CURRENT = p; renderElements(p);
  if (orbit3d) orbit3d.setData(p.orbit3d); else orbit3d = new Orbit3D($("orbitCanvas"), p.orbit3d, $("legend"));
  document.dispatchEvent(new CustomEvent("pyroorb:render", { detail: p })); };`);

const ell = (a, e) => ({ a, e, i: 10, node: 0, peri: 0, M: 0, epoch_jd: JD, n_deg_per_day: 0.65, q: a * (1 - e), Q: a * (1 + e),
  path: [[a, 0, 0.001], [0, a, -0.001], [-a, 0, 0.001]], position: [a, 0, 0], closed: true });
const row = (v) => [{ name: "a", label: "a", unit: "au", value: v, sigma: 0.1 }];
const helio = { ok: true, object: "<b>A", session: "s1", epoch: { jd: JD, iso: "2023-02-25T00:00:00" }, constraint: null,
  residuals: [], elements: row(9.5), orbit3d: ell(9.5, 0.1), planetocentric: null };
const sat = { ...helio, object: "S/2004 S 7", planetocentric: { center: "saturn", center_label: "Saturn", class: "x", bound: true,
  held: false, range_au: 0.08, hill_au: 0.43, hill_fraction: 0.18, frame: "f", elements: row(0.0866), orbit3d: ell(0.0866, 0.16) } };

const $ = (id) => window.document.getElementById(id);
const get = (js) => window.eval(js);
const tick = () => new Promise((r) => setTimeout(r, 30));
const draw = () => { arcs.length = 0; get("orbit3d.draw()"); return arcs.slice(); };
let fail = 0;
const check = (name, ok) => { console.log(ok ? "PASS" : "FAIL", name); if (!ok) fail++; };

(async () => {
  get("window.render")(helio);
  const span = get("orbit3d.span");
  check("an asteroid keeps the heliocentric scene", /^Heliocentric/.test($("orbitTitle").textContent) && !urls.some((u) => /moons|sat_track/.test(u)));
  check("and heliocentric exports", !/about/.test(get("exportUrl('sof')")));

  get("window.render")(sat); await tick();
  check("a satellite opens about its planet", /^Orbit about Saturn/.test($("orbitTitle").textContent) && /Saturn at origin/.test($("orbitHint").textContent));
  check("framed on its own orbit", Math.abs(get("orbit3d.span") - 0.0866 * 1.16 * 1.2) < 1e-9);
  check("moons and path asked for", urls.some((u) => /moons\?planet=saturn/.test(u)) && urls.some((u) => /sat_track\?session=s1&jd=2460000\.5/.test(u)));
  check("legend counts the known moons", /1 prograde/.test($("legend").textContent) && /1 retrograde/.test($("legend").textContent));
  const a1 = draw(), scale = 200 / get("orbit3d.span") * 0.9;
  check("Hill sphere drawn to scale", a1.some((a) => Math.abs(a[2] - 0.43 * scale) < 1e-6));
  const want = get("orbit3d.project([0.05, 0, 0.01])").map((x, k) => 200 + (k ? -x : x) * scale);
  check("the body sits on the integrated path", a1.some((a) => a[2] === 3.5 && Math.hypot(a[0] - want[0], a[1] - want[1]) < 1e-6));

  const n = urls.filter((u) => /sat_track/.test(u)).length;
  get("orbit3d._anchor(2461000.5)"); await tick();
  check("a new date fetches its own path", urls.filter((u) => /sat_track/.test(u)).length === n + 1 && get("orbit3d.sat.track.jd") === 2461000.5);

  check("exports follow", /about=planet/.test(get("exportUrl('sof')")) && !/about/.test(get("exportUrl('covar')")) &&
    /MPC satellite line, Saturn-centric/.test($("exportMenu").textContent));
  window.document.querySelector('#satToggle [data-ev="helio"]').click();
  check("the switch returns to the Sun", /^Heliocentric/.test($("orbitTitle").textContent) && get("orbit3d.span") === span &&
    !/about/.test(get("exportUrl('sof')")) && /MPCORB line/.test($("exportMenu").textContent));
  window.document.querySelector('#satToggle [data-ev="planeto"]').click();
  get("window.render")(helio);
  check("the next asteroid is heliocentric again", !get("orbit3d.sat") && get("orbit3d.span") === span && !/<b>/.test($("orbitTitle").innerHTML));
  process.exit(fail ? 1 : 0);
})();
