// jsdom test of the "orbit about" menu (centerpick.js): choosing a planet posts /api/center and
// shows the planet-centric elements, a refusal puts the menu back, and the notes and satellite
// figures follow the payload.   Run:  node tests/web/test_centerpick.js
const fs = require("fs");
const path = require("path");
let JSDOM;
try { ({ JSDOM } = require("jsdom")); }
catch (e) { console.log("SKIP: jsdom not installed"); process.exit(0); }
const ROOT = path.join(__dirname, "..", "..", "src", "pyroorb", "web", "static");
const read = (f) => fs.readFileSync(path.join(ROOT, f), "utf8");
const dom = new JSDOM(read("index.html"), { runScripts: "dangerously", pretendToBeVisual: true, url: "http://localhost/" });
const { window } = dom;
let answer = null;
const posts = [];
window.fetch = (url, opt) => {
  if (url === "/api/center") {
    posts.push(JSON.parse(opt.body));
    return Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve(answer), text: () => Promise.resolve(JSON.stringify(answer)), headers: { get: () => "application/json" } });
  }
  return Promise.resolve({ ok: true, json: () => Promise.resolve({ models: [], elements: [] }) });
};
window.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
window.requestAnimationFrame = () => 0;
window.cancelAnimationFrame = () => {};
window.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
const run = (js) => { const s = window.document.createElement("script"); s.textContent = js; window.document.body.appendChild(s); };
run(read("fitjob.js")); run(read("app.js")); run(read("centerpick.js"));
// the panels under test only; the rest of render() needs a full payload
run(`window.render = function (p) { renderStatus(p); renderElements(p); renderPhysical(p);
  document.dispatchEvent(new CustomEvent("pyroorb:render", { detail: p })); };`);

const helio = {
  ok: true, object: "X1", session: "s1", center_request: "auto", combined: false, mp_names: [],
  summary: { rms_residual: 0.1, rms_normalized: 0.5, n_obs: 6, n_obs_total: 6, arc_days: 1, n_oppositions: 1 },
  physical: { class: "TNO", pha: false, moid_earth_au: 8.1, tisserand_jupiter: 3, U: 9, H: 14, H_sigma: 0.1, frame: "J2000" },
  force_model: "ASSIST", epoch: { jd: 2460000.5, iso: "2023-02-25T00:00:00" }, constraint: null, residuals: [],
  elements: [{ name: "a", label: "a", unit: "au", value: 9.5, sigma: 0.1 }], planetocentric: null,
};
const sat = JSON.parse(JSON.stringify(helio));
Object.assign(sat, { session: "s2", center_request: "saturn", planetocentric: {
  center: "saturn", center_label: "Saturn", class: "retrograde satellite of Saturn", bound: true, held: true,
  range_au: 0.08, hill_fraction: 0.18, frame: "J2000 ecliptic (Saturn system barycentre)",
  elements: [{ name: "a", label: "a", unit: "au", value: 0.0866, sigma: 0.01 }, { name: "P", label: "P", unit: "yr", value: 1.5, sigma: 0.1 }] } });

const $ = (id) => window.document.getElementById(id);
const tick = () => new Promise((r) => setTimeout(r, 30));
let fail = 0;
const check = (name, ok) => { console.log(ok ? "PASS" : "FAIL", name); if (!ok) fail++; };
const pick = async (v) => { $("centerSelect").value = v; $("centerSelect").dispatchEvent(new window.Event("change")); await tick(); };

(async () => {
  run(`CURRENT = ${JSON.stringify(helio)}; window.render(CURRENT);`);
  check("menu shown, on automatic", !$("centerCtl").hidden && $("centerSelect").value === "auto");
  check("no note; hazard figures shown", $("centerNote").hidden && /MOID/.test($("physBody").textContent));

  answer = sat; await pick("saturn");
  check("the choice was posted", posts.length === 1 && posts[0].center === "saturn" && posts[0].session === "s1");
  check("same object switches to planet-centric elements", $("elemBody").textContent.includes("0.0866"));
  check("held note shown", !$("centerNote").hidden && /^Held to Saturn/.test($("centerNote").textContent));
  check("satellite figures replace hazard ones", /from Saturn/.test($("physBody").textContent) &&
    /547\.9 d/.test($("physBody").textContent) && !/MOID/.test($("physBody").textContent));

  answer = { ok: false, error: "no <b>luck</b>" }; await pick("jupiter");
  check("a refusal says why (escaped) and puts the menu back",
    /no &lt;b&gt;luck/.test($("msg").innerHTML) && $("centerSelect").value === "saturn" && !$("centerSelect").disabled);

  sat.planetocentric.bound = false;
  run(`CURRENT = ${JSON.stringify(sat)}; window.render(CURRENT);`);
  check("unbound says so", /do not give a bound orbit about Saturn/.test($("centerNote").textContent));
  process.exit(fail ? 1 : 0);
})();
