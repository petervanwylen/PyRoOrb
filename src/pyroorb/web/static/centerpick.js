"use strict";
// Satellites on the fit page: the "orbit about" menu (automatic / the Sun / Earth / a giant
// planet -- POST /api/center, engine_api.set_center), the note on a short arc whose orbit is
// held to its planet, and the satellite figures of the Physical panel. Loaded after app.js;
// renders off the pyroorb:render hook.
(function () {
  const AU_KM = 1.495978707e8;
  const el = (id) => document.getElementById(id);

  // "12.9 million km" / "421,800 km"
  function km(au) {
    if (typeof au !== "number" || !isFinite(au)) return "—";
    const d = au * AU_KM;
    return d >= 1e6 ? `${(d / 1e6).toFixed(2)} million km`
                    : `${Math.round(d).toLocaleString("en-US")} km`;
  }

  // Physical-panel cells for a satellite, in place of MOID / Tisserand / U.
  window.satelliteCells = function (p, cell) {
    const s = p.planetocentric;
    const val = (n) => ((s.elements || []).find((e) => e.name === n) || {}).value;
    const P = val("P"), a = val("a");
    const days = s.bound && typeof P === "number" && isFinite(P) ? P * 365.25 : null;
    if (s.center === "earth") {
      if (p.orbit_suppressed) return "";
      return cell("from Earth", km(s.range_au)) + cell("perigee radius", km(val("q"))) +
        cell("apogee radius", s.bound ? km(val("Q")) : "—") +
        cell("period", days === null ? "—" : days.toFixed(4) + " d");
    }
    return cell(`from ${s.center_label}`, km(s.range_au)) +
      cell("semi-major axis", s.bound && a > 0 ? km(a) : "—") +
      cell("period", days === null ? "—" : `${days.toFixed(days < 100 ? 2 : 1)} d`) +
      cell("Hill sphere", typeof s.hill_fraction === "number"
        ? `${(100 * s.hill_fraction).toFixed(0)}% out` : "—");
  };

  function render(p) {
    const ctl = el("centerCtl"), note = el("centerNote"), s = p.planetocentric;
    if (!ctl || !note) return;
    ctl.hidden = !!p.ephemeris_body || !(p.session || p.restore || p.refit);
    el("centerSelect").value = p.center_request || "auto";
    let text = "";
    if (s && s.center === "earth") {
      const q = s.elements.find(e => e.name === "q")?.value;
      if (p.orbit_suppressed) text = "The geocentric orbit is uncertain.";
      else if (q != null && q * AU_KM < 6378.137) text = "Osculating perigee below Earth’s equatorial radius. This alone cannot establish an impact.";
      else if (!s.bound) text = "Unbound relative to Earth at this epoch.";
      else if (s.hill_fraction > 1) text = "Outside Earth’s Hill sphere. Binding is uncertain.";
      else text = "Experimental Earth fit. Atmospheric drag and maneuvers are not modeled.";
    } else if (s && !s.bound) {
      text = `These observations do not give a bound orbit about ${s.center_label}.`;
    } else if (s && s.held) {
      text = `Held to ${s.center_label}: this arc does not measure how far in front of or behind ` +
        `${s.center_label} the object is, so it is kept close by. The orbit shown is one that ` +
        `fits, not a measured one.`;
    }
    note.hidden = !text;
    note.textContent = text;
  }

  async function choose(center) {
    if (!CURRENT || !(await ensureLive())) {
      if (CURRENT) el("centerSelect").value = CURRENT.center_request || "auto";
      return;
    }
    const sel = el("centerSelect"), msg = el("msg");
    const say = (t) => { msg.innerHTML = `<span class="loading">${escHtml(t)}</span>`; };
    sel.disabled = true;
    say("fitting the orbit again…");
    let done = false;
    try {
      const r = await fetch("/api/center", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session: CURRENT.session, center }),
      });
      const p = await FitJob.settle(await jsonBody(r, "Orbit about"), say);
      if (!p.ok) {
        msg.innerHTML = `<b>Could not fit that orbit.</b> ${escHtml(p.error || "")}` +
          (p.expired ? ` <a href="#" onclick="reFit();return false">re-fit</a>` : "");
        return;
      }
      msg.innerHTML = "";
      done = true;
      CURRENT = p;
      window.render(p);
    } catch (e) {
      msg.textContent = "request failed: " + e.message;
    } finally {
      sel.disabled = false;
      if (!done) sel.value = CURRENT.center_request || "auto";
    }
  }

  document.addEventListener("pyroorb:render", (ev) => { if (ev.detail) render(ev.detail); });
  const sel = el("centerSelect");
  if (sel) sel.addEventListener("change", () => choose(sel.value));
  // Start a pasted arc directly about Earth even if an automatic fit would fail.
  const paste = el("pasteCenter");
  if (paste && sel) paste.replaceChildren(...Array.from(sel.options, opt => opt.cloneNode(true)));
})();
