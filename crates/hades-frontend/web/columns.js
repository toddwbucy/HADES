/* The columns: drag the gap beside one to change its width, double-click the gap to
   put it back, and press the button in the gap to fold the column away or open it. */
(function () {
  "use strict";
  const KEY = "hades.viewer.columns", STEP = 24;
  const root = document.body, $ = id => document.getElementById(id);
  let kept = {};
  try { kept = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (_) { /* as it comes */ }
  const keep = () => { try { localStorage.setItem(KEY, JSON.stringify(kept)); } catch (_) { /* this page only */ } };
  const size = (name, value, unit) => {
    if (Number.isFinite(value)) { kept[name] = value; root.style.setProperty(`--${name}`, value + unit); }
    else { delete kept[name]; root.style.removeProperty(`--${name}`); }
  };
  const within = (value, low, high) => Math.round(Math.max(low, Math.min(value, high)));

  /// One gap. `move` takes where the pointer is, and `nudge` an arrow key's direction.
  function gap(id, name, unit, move, nudge) {
    const bar = $(id);
    bar.onpointerdown = event => {
      if (event.target !== bar || event.button) return;
      // How far from the edge of the gap it was taken, so that it does not jump.
      const r = bar.getBoundingClientRect();
      const held = {x:event.clientX - r.left, y:event.clientY - r.top, right:r.right - event.clientX};
      event.preventDefault(); bar.focus();
      // The whole window is listened to until the button is let go. The class keeps the
      // map from taking the drag for its own.
      root.classList.toggle("dragging", true);
      const drag = moved => {
        // The button was let go outside the window.
        if (!moved.buttons) { end(); return; }
        size(name, move(moved, held), unit);
      };
      const end = () => {
        removeEventListener("pointermove", drag); removeEventListener("pointerup", end); removeEventListener("pointercancel", end);
        root.classList.toggle("dragging", false); keep();
      };
      addEventListener("pointermove", drag); addEventListener("pointerup", end); addEventListener("pointercancel", end);
    };
    bar.ondblclick = event => { if (event.target === bar) { size(name, NaN); keep(); } };
    bar.onkeydown = event => {
      const way = {ArrowLeft:-1, ArrowUp:-1, ArrowRight:1, ArrowDown:1}[event.key];
      if (event.target !== bar || !way) return;
      event.preventDefault(); size(name, nudge(way), unit); keep();
    };
    size(name, kept[name], unit);
  }

  const widest = () => innerWidth * 0.45;
  const wide = id => $(id).getBoundingClientRect().width;
  gap("gap-left", "left", "px", (event, held) => within(event.clientX - held.x, 200, widest()),
    way => within(wide("controls") + way * STEP, 200, widest()));
  gap("gap-right", "right", "px", (event, held) => within(innerWidth - event.clientX - held.right, 200, widest()),
    way => within(wide("inspector") - way * STEP, 200, widest()));
  // The reader and the map stand side by side or one above the other.
  const share = (event, held, box = $("stage-content").getBoundingClientRect(), bar = $("gap-map")) =>
    bar.offsetHeight > bar.offsetWidth ? (event.clientX - held.x - box.left) / box.width : (event.clientY - held.y - box.top) / box.height;
  // Where the gap is now, which a layout and not a kept share can have set.
  const standing = (r = $("gap-map").getBoundingClientRect()) => share({clientX:r.left, clientY:r.top}, {x:0, y:0}) * 100;
  gap("gap-map", "split", "%", (event, held) => within(share(event, held) * 100, 15, 85),
    way => within(standing() + way * 4, 15, 85));

  for (const [side, name, arrows] of [["left", "left column", "‹›"], ["right", "right column", "›‹"]]) {
    const button = $(`fold-${side}`), fold = `fold-${side}`;
    const show = () => {
      root.classList.toggle(fold, !!kept[fold]);
      button.textContent = arrows[kept[fold] ? 1 : 0];
      button.setAttribute("aria-label", `${kept[fold] ? "Open" : "Fold"} the ${name}`);
      button.setAttribute("title", `${kept[fold] ? "Open" : "Fold"} the ${name}`);
    };
    button.onclick = () => { kept[fold] = !kept[fold]; show(); keep(); };
    show();
  }
  // The map fills the room that it gets.
  if (window.ResizeObserver) {
    new ResizeObserver(() => { if ($("canvas").offsetWidth && renderer) { renderer.resize(); renderer.refresh(); } }).observe($("canvas"));
  }
})();
