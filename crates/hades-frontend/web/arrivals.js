/* Which marks another party brought since the person opened this document (g10 step 4). */
(function (root) {
  // `place(mark)` is a byte position in the text, or null when the mark has none.
  function create(place) {
    let scope, before, arrived;

    // `marks` is one checked read. `name` identifies the workspace and the document.
    function read(name, marks) {
      // A first read is the base: what was there on opening is not news.
      const base = !before || scope !== name;
      if (base) { scope = name; arrived = new Map(); }
      const now = new Map();
      for (const mark of marks) {
        const held = mark.held_proposal;
        const proposal = held?.id ?? null;
        now.set(mark.id, proposal);
        let entry = arrived.get(mark.id);
        if (!base) {
          let from = null;
          if (!before.has(mark.id)) {
            // The person's role means this person, in this tab or another.
            if (mark.added_by.role === "agent") from = mark.added_by.name;
          } else if (proposal !== null && proposal !== before.get(mark.id) && held.proposed_by.role === "agent") {
            // An agent answers a question the person marked by proposing on it.
            from = held.proposed_by.name;
          }
          if (from !== null) entry = {name: from, seen: false};
        }
        if (entry) arrived.set(mark.id, {...entry, mark});
      }
      // Only the read just before counts, so a mark that went away and came back appeared anew.
      for (const id of arrived.keys()) if (!now.has(id)) arrived.delete(id);
      before = now;
    }

    function unseen() {
      const counts = new Map();
      for (const {name, seen} of arrived?.values() ?? []) {
        if (!seen) counts.set(name, (counts.get(name) || 0) + 1);
      }
      return Array.from(counts, ([name, count]) => ({name, count}))
        .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
    }

    const isNew = id => arrived?.get(id)?.seen === false;

    function seen(id) {
      const entry = arrived?.get(id);
      if (entry) entry.seen = true;
    }

    // Every arrived mark in document order, seen or not, so a step back finds one again.
    function ordered() {
      return Array.from(arrived ?? [], ([id, {mark}]) => ({id, at: place(mark) ?? Infinity}))
        .sort((a, b) => (a.at === b.at ? 0 : a.at < b.at ? -1 : 1) || a.id.localeCompare(b.id))
        .map(row => row.id);
    }

    function next(id) {
      const ids = ordered();
      return ids.length ? ids[(ids.indexOf(id) + 1) % ids.length] : null;
    }

    function previous(id) {
      const ids = ordered();
      if (!ids.length) return null;
      const at = ids.indexOf(id);
      return ids[(at < 0 ? ids.length : at) - 1] ?? ids[ids.length - 1];
    }

    return {read, unseen, isNew, seen, next, previous};
  }

  const api = { create };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.hadesArrivals = api;
})(typeof window === "undefined" ? globalThis : window);
