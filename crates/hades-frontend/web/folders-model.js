/* What the marks of the folder screen mean. Pure: no page and no network.
 *
 * A place is a path below the home folder, with `/` and no leading slash. The
 * nearest entry at or above it decides, for Map and for Embed on their own,
 * and Embed is on only where Map is. A hidden folder and one on another disk
 * take nothing from above. `apart` names the folders on another disk; a hidden
 * one shows by its name. */
(function (root) {
  const LISTS = {map:['mapped', 'not_mapped'], embed:['embedded', 'not_embedded']};
  const ALL = [...LISTS.map, ...LISTS.embed];
  const below = (place, top) => place.startsWith(`${top}/`);
  const parentOf = place => place.includes('/') ? place.slice(0, place.lastIndexOf('/')) : null;
  const hiddenName = name => name.startsWith('.');

  /// Whether the last folder of the place takes nothing from above.
  const own = (place, apart) => hiddenName(place.slice(place.lastIndexOf('/') + 1)) || apart.includes(place);

  /// What the entries say. The search stops at the deepest folder on the way
  /// that takes nothing from above.
  function chain(marks, place, kind, apart) {
    const [on, off] = LISTS[kind];
    for (let at = place; at !== null; at = own(at, apart) ? null : parentOf(at)) {
      if (marks[off].includes(at)) return false;
      if (marks[on].includes(at)) return true;
    }
    return false;
  }

  function effective(marks, place, apart = []) {
    const map = chain(marks, place, 'map', apart);
    return {map, embed:map && chain(marks, place, 'embed', apart), own:ALL.some(list => marks[list].includes(place))};
  }

  const copy = marks => Object.fromEntries(ALL.map(list => [list, [...marks[list]]]));

  /// What the place takes from above when it has no entry of its own.
  function above(marks, place, kind, apart) {
    const parent = parentOf(place);
    return parent !== null && !own(place, apart) && chain(marks, parent, kind, apart);
  }

  /// The entry of the place itself, and none when it says what comes from above.
  function enter(marks, place, kind, on, apart) {
    const [yes, no] = LISTS[kind];
    for (const list of LISTS[kind]) marks[list] = marks[list].filter(at => at !== place);
    if (above(marks, place, kind, apart) !== on) marks[on ? yes : no].push(place);
  }

  /// Takes out the entries below the place. A mark on a folder that takes
  /// nothing from above, or below one, goes only when the place is turned off.
  function clear(marks, place, kind, on, apart) {
    const separate = at => {
      for (let up = at; up !== place; up = parentOf(up)) if (own(up, apart)) return true;
      return false;
    };
    for (const list of LISTS[kind]) {
      marks[list] = marks[list].filter(at => !below(at, place) || (on && separate(at)));
    }
  }

  /// `typed`: folders with a choice by type. They get no entry in the embed lists.
  function setMark(marks, place, kind, on, {typed = [], apart = []} = {}) {
    const next = copy(marks);
    const set = (which, value) => { clear(next, place, which, value, apart); enter(next, place, which, value, apart); };
    if (kind === 'map') {
      const was = effective(marks, place, apart).map;
      set('map', on);
      if (!on) {
        clear(next, place, 'embed', false, apart);
        for (const list of LISTS.embed) next[list] = next[list].filter(at => at !== place);
      } else if (!was && !typed.includes(place)) {
        // A folder that comes on from under one without a mark gets its names
        // only. Nobody asked for its files to be read.
        const parent = parentOf(place);
        if (parent === null || own(place, apart) || !effective(next, parent, apart).map) {
          enter(next, place, 'embed', false, apart);
        }
      }
    } else {
      if (on && !effective(next, place, apart).map) set('map', true);
      set('embed', on);
    }
    return next;
  }

  /// Every entry of the place and below it, for a folder that is not there.
  function dropMarks(marks, place) {
    return Object.fromEntries(ALL.map(list => [list, marks[list].filter(at => at !== place && !below(at, place))]));
  }

  /// A folder without a mark whose name goes in, because of a mark below it.
  function isWay(marks, place, apart = []) {
    return !effective(marks, place, apart).map
      && marks.mapped.some(at => below(at, place) && effective(marks, at, apart).map);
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
  const hasWork = plan => {
    const {add, take_off, files, files_off, other} = plan.map;
    return !!(add || take_off || files || files_off || other || plan.save || plan.embed.files || removed(plan));
  };

  /// `changed`: the marks of the page differ from the saved ones.
  function todo(plan, changed) {
    if (!hasWork(plan)) return changed ? 'To do: save your marks. Nothing else changes.' : 'Nothing to do.';
    const {add, take_off, files, files_off, other} = plan.map;
    const both = (folders, names) => [folders, names].filter(Boolean).join(' and ');
    const on = both(add ? count(add, 'folder') : '', files ? count(files, add ? 'file' : 'new file') : '');
    const off = both(take_off ? count(take_off, 'folder') : '', files_off ? count(files_off, 'file') : '');
    const parts = [
      on ? `map ${on}` : '',
      off ? `take ${off} off the map` : '',
      !on && !off && other ? 'update the map' : '',
      !on && !off && !other && plan.save ? 'save your marks' : '',
      plan.embed.files ? `embed up to ${count(plan.embed.files, 'file')} (${size(plan.embed.bytes)})` : 'embed nothing',
      removed(plan) ? `remove what was read of ${count(removed(plan), 'file')}` : 'remove nothing',
    ];
    return `To do: ${parts.filter(Boolean).join(', ')}`;
  }

  const api = {effective, setMark, dropMarks, isWay, same, count, removed, hasWork, todo, parentOf};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.HadesFoldersModel = api;
})(typeof window === 'undefined' ? globalThis : window);
