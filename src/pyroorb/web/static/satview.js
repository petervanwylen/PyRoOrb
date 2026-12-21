"use strict";
// A satellite's orbit about its planet: the planet-centered 3D scene, and planet-centered
// exports. Both follow the Orbital elements panel's heliocentric / planet-centric switch
// (app.js elemView), so the picture, the elements and an export are one orbit.
//
// The scene: the integrated path (GET /api/sat_track, daily at giant planets and
// subdaily at Earth, with the osculating ellipse until it arrives), the planet's
// other known irregular moons as faint orbits (GET /api/moons), the Hill sphere and the
// direction to the Sun. Loaded after app.js and orbitfan.js.
(function () {
  if (typeof Orbit3D === "undefined") return;
  const el = (id) => document.getElementById(id);
  const PRO = "#7ee787", RETRO = "#d2a8ff", HILL = "#6e7681", SUN = "#ffd33d";
  const moons = {};                 // planet -> { pro: [path], retro: [path] }
  const asked = {};                 // planet -> requests made
  let shown = null;                 // the payload on screen
  const HELIO = { title: el("orbitTitle").textContent, hint: el("orbitHint").textContent };

  const usingPlanet = () => !!(shown && shown.planetocentric && elemView === "planeto");

  // ---- exports ----
  const LABELS = { elements: "Orbital elements (8-line)", mpcorb: "MPC satellite line",
                   sof: "SOF record", state: "State vector + covariance (JSON)" };
  window.exportAbout = (kind) => (usingPlanet() && LABELS[kind] ? "&about=planet" : "");
  window.exportLabel = (kind) => (usingPlanet() && LABELS[kind]
    ? `${LABELS[kind]}, ${shown.planetocentric.center_label}-centric` : null);
  const menuText = {};
  function labelMenu() {
    document.querySelectorAll("#exportMenu button[data-export]").forEach((b) => {
      const k = b.dataset.export;
      if (!(k in menuText)) menuText[k] = b.textContent;
      b.textContent = window.exportLabel(k) || menuText[k];
    });
  }

  // ---- data ----
  async function loadMoons(planet) {
    if (moons[planet] || (asked[planet] || 0) >= 4) return;
    asked[planet] = (asked[planet] || 0) + 1;
    try {
      const d = await (await fetch(`/api/moons?planet=${planet}`)).json();
      if (d.moons && d.moons.length) {
        const m = { pro: [], retro: [] };
        for (const [, a, e, i, node, peri] of d.moons) {
          const path = [];
          for (let k = 0; k <= 90; k++) {           // even in E, so the periapsis end is smooth
            const E = k * Math.PI / 45;
            path.push(keplerXYZ(a, e, i, node, peri, (E - e * Math.sin(E)) * 180 / Math.PI));
          }
          (i > 90 ? m.retro : m.pro).push(path);
        }
        moons[planet] = m;
        if (orbit3d) orbit3d.draw();
      } else if (d.pending) setTimeout(() => loadMoons(planet), 15000);
    } catch (e) { /* the scene is complete without them */ }
  }

  async function loadTrack(v) {
    const s = v.sat, jd = v.anchorJd;
    if (!s || s.wanted === jd) return;
    s.wanted = jd;
    try {
      const d = await (await fetch(`/api/sat_track?${_ephemHandle()}&jd=${jd}`)).json();
      if (v.sat !== s || s.wanted !== jd) return;       // another orbit or date since
      s.track = d.ok ? d : null;
      v.draw();
    } catch (e) { /* the osculating ellipse stays */ }
  }

  // ---- scene ----
  const inTrack = (t, jd) => !!t && jd >= t.t0 && jd <= t.t0 + (t.path.length - 1) * (t.step || 1);
  function trackAt(t, jd) {
    const x = (jd - t.t0) / (t.step || 1), k = Math.min(Math.floor(x), t.path.length - 2), f = x - k;
    return t.path[k].map((c, j) => c + (t.path[k + 1][j] - c) * f);
  }

  function setView(p) {
    shown = p;
    const on = usingPlanet() && !!p.planetocentric.orbit3d, v = orbit3d;
    labelMenu();
    el("orbitTitle").textContent = on
      ? HELIO.title.replace("Heliocentric orbit", `Orbit about ${p.planetocentric.center_label}`) : HELIO.title;
    el("orbitHint").textContent = on ? `ecliptic J2000 · ${p.planetocentric.center_label} at origin` : HELIO.hint;
    if (!v) return;
    if (on) {
      const s = p.planetocentric, o = s.orbit3d;
      if (!v.sat) { v.helioSpan = v.span; v.helioZoom = v.zoom; v.zoom = 1; }
      v.sat = { s, o, track: null, wanted: null };
      const reach = s.bound && o.Q ? o.Q : s.range_au * 1.5;
      if (s.center === "earth") {
        v.span = Math.min(reach, 3 * s.range_au) * 1.2;
      } else {
        v.span = Math.max(reach, 0.002) * 1.2;
        loadMoons(s.center);
      }
      loadTrack(v);
    } else if (v.sat) {
      v.sat = null; v.span = v.helioSpan; v.zoom = v.helioZoom;
    }
    v.draw();
  }

  const P = Orbit3D.prototype, draw0 = P.draw, anchor0 = P._anchor, setData0 = P.setData;
  // a new fit: back to the heliocentric scene until the render event says otherwise
  P.setData = function (d) {
    if (this.sat) { this.sat = null; this.zoom = this.helioZoom; }
    setData0.call(this, d);
  };
  P._anchor = function (jd) { anchor0.call(this, jd); loadTrack(this); };
  P.draw = function () { return this.sat ? drawSat(this) : draw0.call(this); };

  function drawSat(v) {
    const f = v._frame();
    if (!f) return;
    const { ctx, S, stroke, cx, cy, scale } = f, { s, o, track } = v.sat, m = moons[s.center];
    const planet = PLANETS.find((q) => q.name === s.center_label);
    ctx.lineWidth = 1;

    if (m) {
      const n = m.pro.length + m.retro.length;
      ctx.globalAlpha = Math.max(0.1, Math.min(0.35, 12 / n));
      ctx.strokeStyle = PRO; m.pro.forEach(stroke);
      ctx.strokeStyle = RETRO; m.retro.forEach(stroke);
      ctx.globalAlpha = 1;
    }
    ctx.strokeStyle = HILL; ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.arc(cx, cy, s.hill_au * scale, 0, 7); ctx.stroke();
    ctx.setLineDash([]);

    const sun = planetXYZ(planet, v.jd).map((x) => -x), r = Math.hypot(...sun);
    const tip = S(sun.map((x) => x / r * v.span * 0.45 / v.zoom));
    ctx.strokeStyle = SUN; ctx.globalAlpha = 0.7;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(tip[0], tip[1]); ctx.stroke();
    ctx.globalAlpha = 1; ctx.fillStyle = SUN; ctx.font = "12px sans-serif";
    ctx.fillText("☉", tip[0] + 3, tip[1] + 4);

    // the revolution around the chosen date bright, the rest of the path faint
    let path = o.path, closed = o.closed, pos = objPosAt(o, v.jd);
    if (inTrack(track, v.jd)) {
      const step = track.step || 1;
      const half = s.bound && o.n_deg_per_day ? 180 / (o.n_deg_per_day * step) : track.path.length;
      const k = Math.round((v.jd - track.t0) / step);
      ctx.strokeStyle = ORBIT_COLOR; ctx.globalAlpha = 0.25; stroke(track.path); ctx.globalAlpha = 1;
      path = track.path.slice(Math.max(0, Math.floor(k - half)), Math.ceil(k + half) + 1);
      closed = false;
      pos = trackAt(track, v.jd);
    }
    if (path) {
      ctx.lineWidth = 1.8;
      for (const seg of splitOrbitByEcliptic(path, closed).segments) {
        ctx.strokeStyle = seg.above ? ORBIT_COLOR : ORBIT_COLOR_BELOW; stroke(seg.pts);
      }
    }
    ctx.fillStyle = planet.color; ctx.beginPath(); ctx.arc(cx, cy, 5, 0, 7); ctx.fill();
    if (pos) {
      const q = S(pos);
      ctx.fillStyle = "#ffffff"; ctx.beginPath(); ctx.arc(q[0], q[1], 3.5, 0, 7); ctx.fill();
      ctx.strokeStyle = ORBIT_COLOR; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(q[0], q[1], 6, 0, 7); ctx.stroke();
    }

    if (v.legend) {
      const row = (c, t) => `<div><i style="background:${c}"></i> ${escHtml(t)}</div>`;
      v.legend.innerHTML = row(ORBIT_COLOR, shown.object) + row(planet.color, s.center_label) +
        (m && m.pro.length ? row(PRO, `${m.pro.length} prograde irregular moons`) : "") +
        (m && m.retro.length ? row(RETRO, `${m.retro.length} retrograde irregular moons`) : "") +
        row(HILL, "Hill sphere");
    }
  }

  document.addEventListener("pyroorb:render", (e) => { if (e.detail) setView(e.detail); });
  document.addEventListener("pyroorb:elemview", (e) => { if (e.detail) setView(e.detail); });
})();
