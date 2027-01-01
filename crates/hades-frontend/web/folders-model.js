/* What the marks of the folder screen mean. Pure: no page and no network.
 *
 * A place is a path below the home folder, with `/` and no leading slash. The
 * nearest entry at or above it decides, for Map and for Embed on their own,
 * and Embed is on only where Map is. */
(function (root) {
  const LISTS = {map:['mapped', 'not_mapped'], embed:['embedded', 'not_embedded']};
  const ALL = [...LISTS.map, ...LISTS.embed];
  const below = (place, top) => place.startsWith(`${top}/`);
  const parentOf = place => place.includes('/') ? place.slice(0, place.lastIndexOf('/')) : null;
  const hiddenName = name => name.startsWith('.');

  /// What the entries say. A hidden folder takes nothing from above, so the
  /// search stops at the deepest hidden folder on the way.
  function chain(marks, place, kind, hidden) {
    const parts = place.split('/');
    const deepest = hidden ? parts.length - 1 : parts.findLastIndex(hiddenName);
    const [on, off] = LISTS[kind];
    for (let n = parts.length; n > Math.max(deepest, 0); n--) {
      const at = parts.slice(0, n).join('/');
      if (marks[off].includes(at)) return false;
      if (marks[on].includes(at)) return true;
    }
    return false;
  }

  function effective(marks, place, hidden = false) {
    const map = chain(marks, place, 'map', hidden);
    return {map, embed:map && chain(marks, place, 'embed', hidden), own:ALL.some(list => marks[list].includes(place))};
  }

  const copy = marks => Object.fromEntries(ALL.map(list => [list, [...marks[list]]]));

  /// What the place takes from above when it has no entry of its own.
  function above(marks, place, kind) {
    const parent = parentOf(place);
    const hidden = hiddenName(place.slice((parent?.length ?? -1) + 1));
    return parent !== null && !hidden && chain(marks, parent, kind, false);
  }

  /// The entry of the place itself, and none when the place above says the same.
  function enter(marks, place, kind, on) {
    const [yes, no] = LISTS[kind];
    for (const list of LISTS[kind]) marks[list] = marks[list].filter(at => at !== place);
    if (above(marks, place, kind) !== on) marks[on ? yes : no].push(place);
  }

  /// Takes out the entries below the place. A mark on a hidden folder, or below
  /// one, does not come from above: it goes only when the place is turned off.
  /// `keep` holds the places whose choice the page must not change.
  function clear(marks, place, kind, on, keep) {
    const depth = place.split('/').length;
    const apart = at => at.split('/').slice(depth).some(hiddenName);
    for (const list of LISTS[kind]) {
      marks[list] = marks[list].filter(at => !below(at, place) || keep.includes(at) || (on && apart(at)));
    }
  }

  function setMark(marks, place, kind, on, keep = []) {
    const next = copy(marks);
    // A choice by type is left as it is by an Embed mark above it. Map off takes
    // all of it, as no trace of the folder may stay.
    const kept = kind === 'embed' ? keep : [];
    const set = (which, value) => { clear(next, place, which, value, kept); enter(next, place, which, value); };
    if (kind === 'map') {
      const was = effective(marks, place).map;
      set('map', on);
      if (!on) {
        clear(next, place, 'embed', false, kept);
        for (const list of LISTS.embed) next[list] = next[list].filter(at => at !== place);
      } else if (!was && !keep.includes(place)) {
        // A folder that comes on from under one without a mark gets its names
        // only. Nobody asked for its files to be read.
        const parent = parentOf(place);
        if (parent === null || !effective(next, parent).map) enter(next, place, 'embed', false);
      }
    } else {
      if (on && !effective(next, place).map) set('map', true);
      set('embed', on);
    }
    return next;
  }

  /// Every entry of the place and below it, for a folder that is not there.
  function dropMarks(marks, place) {
    return Object.fromEntries(ALL.map(list => [list, marks[list].filter(at => at !== place && !below(at, place))]));
  }

  /// A folder without a mark whose name goes in, because of a mark below it.
  function isWay(marks, place) {
    return !effective(marks, place).map && marks.mapped.some(at => below(at, place) && effective(marks, at).map);
  }

  const same = (a, b) => ALL.every(list =>
    JSON.stringify([...a[list]].sort()) === JSON.stringify([...b[list]].sort()));

  const count = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

  function size(bytes) {
    for (const [unit, name] of [[1e9, 'GB'], [1e6, 'MB'], [1e3, 'KB']]) {
      if (bytes >= unit) return `${Math.round(bytes / unit)} ${name}`;
    }
    return count(bytes, 'byte');
  }

  const removed = plan => plan.remove.unmapped + plan.remove.not_embedded;
  const hasWork = plan => !!(plan.map.add || plan.map.take_off || plan.embed.files || removed(plan));

  /// `changed`: the marks of the page differ from the saved ones.
  function todo(plan, changed) {
    if (!hasWork(plan)) return changed ? 'To do: save your marks. Nothing else changes.' : 'Nothing to do.';
    const parts = [
      plan.map.add ? `map ${count(plan.map.add, 'folder')}` : '',
      plan.map.take_off ? `take ${count(plan.map.take_off, 'folder')} off the map` : '',
      plan.embed.files ? `embed up to ${count(plan.embed.files, 'file')} (${size(plan.embed.bytes)})` : 'embed nothing',
      removed(plan) ? `remove what was read of ${count(removed(plan), 'file')}` : 'remove nothing',
    ];
    return `To do: ${parts.filter(Boolean).join(', ')}`;
  }

  const api = {effective, setMark, dropMarks, isWay, same, count, removed, hasWork, todo, parentOf};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.HadesFoldersModel = api;
})(typeof window === 'undefined' ? globalThis : window);
