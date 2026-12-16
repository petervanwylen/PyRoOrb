// O−C plot y-scale lock. By default the plot scales itself to each fit's own included
// residuals, so switching force models (gravity <-> A2, +16 ast, ...) rescales the axis and a
// better fit LOOKS no tighter than a worse one. The lock holds the range across those
// switches: one click freezes the current ±range, the number beside it can be typed over,
// and a second click returns to auto. The plot is symmetric about zero, so one value (the
// edge, ±) is the whole range; residuals beyond it are drawn clamped to the edge, as
// excluded observations already are.
//
// A range is kept per unit (arcsec and σ are different numbers), and a lock is released
// when a different object is loaded -- a range chosen for one object is meaningless for the
// next. app.js asks ocScaleRange() for the range inside renderOCPlot.
(function () {
  const S = { locked: false, val: { arcsec: null, sigma: null }, obj: null, unit: "arcsec" };

  const objectKey = (p) => ((p && p.designations) || []).join("=") || (p && p.object) || "";
  const unitLabel = (u) => (u === "sigma" ? "σ" : "″");

  function build() {
    const host = document.querySelector("#ocHead .ochd-right");
    if (!host || document.getElementById("ocScale")) return;
    const box = document.createElement("span");
    box.id = "ocScale";
    box.className = "ocscale";
    box.innerHTML =
      '<button id="ocScaleLock" class="ocscale-btn" type="button"></button>' +
      '<span id="ocScaleEdit" class="ocscale-edit" hidden>±<input id="ocScaleVal" ' +
      'type="number" min="0.01" step="0.1" inputmode="decimal" aria-label="O−C plot range (±)">' +
      '<span id="ocScaleUnit"></span></span>';
    host.appendChild(box);
    document.getElementById("ocScaleLock").addEventListener("click", () => {
      S.locked = !S.locked;
      if (S.locked) {
        S.obj = objectKey(typeof CURRENT !== "undefined" ? CURRENT : null);
        S.val = { arcsec: null, sigma: null };   // filled from the range now on screen
      }
      redraw();
    });
    const inp = document.getElementById("ocScaleVal");
    inp.addEventListener("change", () => {
      const v = parseFloat(inp.value);
      if (Number.isFinite(v) && v > 0) S.val[S.unit] = v;
      redraw();
    });
    inp.addEventListener("keydown", (e) => { if (e.key === "Enter") inp.blur(); });
    sync();
  }

  function redraw() {
    if (typeof CURRENT !== "undefined" && CURRENT && typeof renderOCPlot === "function")
      renderOCPlot(CURRENT);
    else sync();
  }

  function sync() {
    const btn = document.getElementById("ocScaleLock");
    if (!btn) return;
    btn.textContent = S.locked ? "🔒 fixed" : "auto";
    btn.classList.toggle("active", S.locked);
    btn.title = S.locked
      ? "The y-range is held across model switches. Edit the ± value to set it; click to return to auto-scaling."
      : "Auto-scaled to this fit's residuals. Click to hold the current range while you switch models.";
    document.getElementById("ocScaleEdit").hidden = !S.locked;
    document.getElementById("ocScaleUnit").textContent = unitLabel(S.unit);
    const inp = document.getElementById("ocScaleVal");
    const v = S.val[S.unit];
    if (S.locked && v != null && document.activeElement !== inp)
      inp.value = String(+v.toFixed(3));
  }

  // The range renderOCPlot draws: `auto` (its own choice) unless a lock holds one.
  window.ocScaleRange = function (auto, unit, p) {
    S.unit = unit;
    if (S.locked && objectKey(p) !== S.obj) S.locked = false;   // a new object: back to auto
    let out = auto;
    if (S.locked) {
      if (S.val[unit] == null) S.val[unit] = auto;   // first draw under the lock in this unit
      out = S.val[unit];
    }
    sync();
    return out;
  };

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build);
  else build();
})();
