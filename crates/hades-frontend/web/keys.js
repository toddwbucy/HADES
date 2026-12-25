/* What a key press means on the document page (g10 step 4). The page acts; this only names. */
(function (root) {
  const steps = new Map([["n", "next"], ["p", "previous"]]);
  const decisions = new Map([["c", "commit"], ["e", "edit"], ["d", "decline"]]);

  function action({key, ctrl, alt, meta, repeat, composing, field, card, form}) {
    // A held key must not decide twice, and a composing press belongs to the input method.
    // Alt and Meta chords are the browser's own.
    if (repeat || composing || alt || meta) return null;
    // These two work from inside a field, which is where a form is typed.
    if (form && ctrl && key === "Enter") return "save";
    if (form && !ctrl && key === "Escape") return "cancel";
    if (ctrl || field) return null;
    return steps.get(key) ?? (card ? decisions.get(key) : undefined) ?? null;
  }

  const api = { action };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.hadesKeys = api;
})(typeof window === "undefined" ? globalThis : window);
