/* Light or dark, for every page. It runs before the page is painted, and it says
   when the theme changes so that the map can draw itself again. */
(function () {
  "use strict";
  const KEY = "hades.viewer.theme";
  const root = document.documentElement, button = document.getElementById("theme");
  const told = [];
  // Light comes first: dots and lines are easiest to see on white.
  let name = "light";
  try { if (localStorage.getItem(KEY) === "dark") name = "dark"; } catch (_) { /* light */ }
  function show() {
    root.classList.toggle("light", name === "light");
    button.textContent = name === "light" ? "Dark" : "Light";
  }
  button.onclick = () => {
    name = name === "light" ? "dark" : "light";
    try { localStorage.setItem(KEY, name); } catch (_) { /* this page only */ }
    show();
    for (const run of told) run();
  };
  show();
  window.HadesTheme = { name: () => name, onChange: run => told.push(run) };
})();
