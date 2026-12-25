/* A made-up home folder and its graph, for the page tests (g11, s57).

   `world().answer` stands for the viewer's routes. It is built from numbers, and no name in it is from a real home.
   The shapes are those of `graph_overview` and `graph_around` (the plans of s55 and s56) and of `/api/start` and
   `/api/node` (`src/calls.rs`). Every count and every link in a reply is worked out from the same rows that the
   pages list, so a test may compare any two replies. */
const {createHash} = require('node:crypto');

const DATABASE = 'laptop_kb', PAGE = 100, LINKS = 200, EDGES = 50, BESIDE = 24, BADGE = 100;
const HOSTILE = '<img src=x onerror=alert(1)>', LONG = `Long ${'name '.repeat(50)}`.trimEnd().padEnd(255, '.');
const STATES = ['mapped', 'current', 'drifted', 'gone'], ROUTES = ['code', 'document', 'unrouted'];
const [CALLS, IMPORTS, DEFINES, NOTES] = ['codebase_calls_edges', 'codebase_imports_edges', 'codebase_defines_edges', 'notes_edges'];
// The two ends of each relation, as the named graphs of the database define them.
const RELATIONS = {
  [CALLS]: {from: ['codebase_symbols'], to: ['codebase_symbols']},
  [DEFINES]: {from: ['codebase_files'], to: ['codebase_symbols']},
  [IMPORTS]: {from: ['codebase_files'], to: ['codebase_files', 'codebase_symbols']},
  [NOTES]: {from: ['documents', 'notes_nodes'], to: ['codebase_symbols', 'documents', 'notes_nodes']},
};
// The parts of a group in the order of its page.
const PARTS = ['folder', 'file', 'collection', 'symbol', 'passage', 'figure', 'row'];

const collator = new Intl.Collator('en');
const plain = (a, b) => a < b ? -1 : a > b ? 1 : 0;
const collection = id => id.split('/')[0], keyOf = id => id.slice(id.indexOf('/') + 1);
const pack = value => Buffer.from(JSON.stringify(value)).toString('base64url');
const unpack = text => { try { return JSON.parse(Buffer.from(text, 'base64url')); } catch { return null; } };

/// A refusal, as the viewer passes it on.
class Refused extends Error {
  constructor(status, code, message) { super(message); Object.assign(this, {status, code}); }
}
const invalid = (name, text) => new Refused(400, 'INVALID_PARAMS', `invalid parameter '${name}': ${text}`);
const notFound = id => new Refused(404, 'NOT_FOUND', `node not found: ${id}`);

/// All rows and edges. `rows` maps an id to `{id, kind, name, fields, ...}`. A folder or file has `parent`, a file that
/// was read has `reading`, and every row that lies inside a file has `file`.
function build(files) {
  const rows = new Map(), edges = [], ids = new Map();
  const put = row => { rows.set(row.id, row); return row.id; };

  function folder(path, more = {}) {
    const at = path.lastIndexOf('/'), id = `home_folders/${createHash('sha256').update(path).digest('hex').slice(0, 32)}`;
    ids.set(path, id);
    return put({id, kind: 'folder', name: path.slice(at + 1), parent: at < 0 ? 'top' : ids.get(path.slice(0, at)), ...more});
  }
  /// `read` is null for a file that is only mapped, else what was made of it: `{symbols}` or `{passages, figures}`.
  function file(path, state, read = null) {
    const at = path.lastIndexOf('/'), name = path.slice(at + 1), key = createHash('sha256').update(path).digest('hex').slice(0, 32);
    const id = `home_files/${key}`, code = /\.(rs|py)$/.test(name);
    const reading = read && `${read.symbols ? 'codebase_files' : 'documents'}/${key}`;
    ids.set(path, id);
    put({id, kind: 'file', name, parent: at < 0 ? 'top' : ids.get(path.slice(0, at)), state, reading,
      route: code ? 'code' : /\.(md|pdf)$/.test(name) ? 'document' : 'unrouted',
      size: 1000 + 37 * name.length, mtime: '2026-12-01T08:00:00Z'});
    if (read?.symbols) {
      put({id: reading, kind: 'row', name, file: id, fields: {path, language: 'rust', symbol_count: read.symbols.length}});
      read.symbols.forEach(([symbol, label], i) => {
        put({id: `codebase_symbols/${symbol}`, kind: 'symbol', name: label, file: id, line: 10 + 20 * i,
          fields: {name: label, qualified_name: `crate::${label}`, kind: 'function', file_key: key, start_line: 10 + 20 * i, end_line: 25 + 20 * i}});
        edges.push({id: `${DEFINES}/${symbol}`, relation: DEFINES, from: reading, to: `codebase_symbols/${symbol}`});
      });
      put({id: `codebase_chunks/${key}_chunk_0`, kind: 'passage', index: 0, file: id, fields: {file_key: key, chunk_index: 0}});
    } else if (read) {
      const {passages, figures = 0} = read;
      put({id: reading, kind: 'row', name, file: id, fields: {title: name, source_rel: path, chunk_count: passages, status: 'PROCESSED'}});
      for (let i = 0; i < passages; i++) put({id: `chunks/${key}_chunk_${i}`, kind: 'passage', index: i, file: id, fields: {parent_key: key, chunk_index: i}});
      for (let i = 0; i < figures; i++) put({id: `figures/${key}_figure_${i}`, kind: 'figure', name: `Figure ${i + 1}`, page: i + 1, file: id,
        fields: {parent_key: key, caption: `Figure ${i + 1}`, page_no: i + 1}});
    }
    return id;
  }
  const readingOf = path => rows.get(ids.get(path)).reading;
  let serial = 0;
  const symbols = n => Array.from({length: n}, () => { const name = `helper_${String(++serial).padStart(3, '0')}`; return [name, name]; });
  const link = (relation, from, to) => edges.push({id: `${relation}/${String(edges.length).padStart(5, '0')}`, relation, from, to});
  /// A few files in a folder that no test looks into. With `read`, one is code, one a document, and one has drifted.
  function fill(path, n, read) {
    for (let i = 0; i < n; i++) {
      if (read && i === 0) file(`${path}/main.rs`, 'current', {symbols: symbols(2)});
      else if (read && i === 1) file(`${path}/notes.md`, 'current', {passages: 3});
      else if (read && i === 2) file(`${path}/plan.md`, 'drifted', {passages: 2});
      else file(`${path}/item-${String(i).padStart(2, '0')}.txt`, 'mapped');
    }
  }

  // The top: 25 folders, 3 files, and the notes.
  ['Projects', 'Downloads'].forEach(name => folder(name));
  folder('.config', {closed: 'hidden'});
  folder('Old laptop', {present: false});
  file('Old laptop/letter.txt', 'gone');
  const read = ['Archive', 'Books', 'Courses', 'Documents', 'garden', 'git', 'Letters', 'Recipes', 'Research', 'Talks', HOSTILE];
  const mapped = ['Camera', 'Desktop', 'Fonts', 'Games', 'Maps', 'Music', 'Pictures', 'Templates', 'Videos', LONG];
  read.forEach((name, i) => { folder(name); fill(name, 3 + i, true); });
  mapped.forEach((name, i) => { folder(name); fill(name, 2 + 3 * i, false); });
  file('about.md', 'current', {passages: 4});
  file('budget.md', 'drifted', {passages: 2});
  file('todo.txt', 'mapped');
  for (let i = 1; i <= files; i++) file(`Downloads/file-${String(i).padStart(4, '0')}.pdf`, 'mapped');

  // Projects: 40 folders. HADES: 12 folders and 8 files.
  folder('Projects/HADES');
  for (let i = 1; i < 40; i++) { const path = `Projects/project-${String(i).padStart(2, '0')}`; folder(path); fill(path, 1 + i % 5, i % 3 > 0); }
  for (const name of ['server', 'src']) folder(`Projects/HADES/${name}`);
  for (let i = 1; i <= 10; i++) { const path = `Projects/HADES/part-${String(i).padStart(2, '0')}`; folder(path); fill(path, 1 + i % 4, i % 2 > 0); }
  file('Projects/HADES/README.md', 'current', {passages: 6, figures: 1});
  file('Projects/HADES/CHANGES.md', 'drifted', {passages: 9});
  for (const name of ['LICENSE', 'build.toml', 'clippy.toml', 'lock.txt', 'rustfmt.toml', 'toolchain.toml']) file(`Projects/HADES/${name}`, 'mapped');

  // `dispatch.rs` holds 40 symbols: dispatch, 30 that call it, and 9 more.
  const own = Array.from({length: 30}, (_, i) => `own_caller_${String(i + 1).padStart(2, '0')}`);
  const service = ['handle_request', ...Array.from({length: 79}, (_, i) => `service_caller_${String(i + 1).padStart(2, '0')}`)];
  const more = symbols(9), pair = name => [name, name], src = 'Projects/HADES/src';
  file(`${src}/dispatch.rs`, 'current', {symbols: [pair('dispatch'), ...own.map(pair), ...more]});
  file(`${src}/guide.md`, 'current', {passages: 14, figures: 1});
  for (let i = 1; i <= 60; i++) file(`${src}/table-${String(i).padStart(2, '0')}.csv`, 'mapped');
  file('Projects/HADES/server/service.rs', 'current', {symbols: service.map(pair)});

  // 12 notes. Nine are about `dispatch`.
  const note = i => `notes_nodes/note_${String(i).padStart(2, '0')}`, dispatch = 'codebase_symbols/dispatch';
  for (let i = 1; i <= 12; i++) put({id: note(i), kind: 'row', name: `Note ${i}`, fields: {name: `Note ${i}`, type: 'note'}});

  // The callers of `dispatch`, mixed, so that the first page has some from its own file and some from `service.rs`.
  // `gone_caller` has an edge and no row.
  const callers = [], [mine, others] = [[...own], [...service]];
  for (let i = 0; i < 110; i++) callers.push([1, 4, 7].includes(i % 11) ? mine.shift() : others.shift());
  callers.splice(60, 0, 'gone_caller');
  for (const name of callers) link(CALLS, `codebase_symbols/${name}`, dispatch);
  for (let i = 1; i < more.length; i++) link(CALLS, `codebase_symbols/${more[i - 1][0]}`, `codebase_symbols/${more[i][0]}`);
  for (let i = 1; i <= 9; i++) link(NOTES, note(i), dispatch);
  link(NOTES, note(1), note(2));
  link(NOTES, note(10), readingOf(`${src}/guide.md`));
  link(NOTES, note(11), readingOf('Documents/notes.md'));
  // A link that ends at a folder which holds its other end too.
  link(NOTES, readingOf('Projects/HADES/README.md'), ids.get('Projects/HADES'));
  // Imports, for the lines between folders at each level.
  const imports = [['Projects/HADES/server/service.rs', `${src}/dispatch.rs`], [`${src}/dispatch.rs`, 'Projects/HADES/part-01/main.rs'],
    ['Projects/HADES/part-01/main.rs', 'Projects/HADES/part-03/main.rs'], [`${src}/dispatch.rs`, 'Projects/project-01/main.rs'],
    ['Projects/project-01/main.rs', 'Projects/project-02/main.rs'], ['Projects/project-02/main.rs', 'git/main.rs'],
    ['Projects/project-04/main.rs', 'git/main.rs'], ['git/main.rs', 'Research/main.rs'], ['Research/main.rs', 'Documents/main.rs']];
  for (const [from, to] of imports) link(IMPORTS, readingOf(from), readingOf(to));
  return {rows, edges, ids};
}

/// `map: false` is a database without a home map, `files` the number in Downloads, `stale` a summary that is older than
/// the rows, and `missing` one that was never made.
function world({map = true, files = 1200, revision = 43, stale = false, missing = false} = {}) {
  const {rows, edges, ids} = build(files);
  if (!map) for (const id of [...rows.keys()]) if (id.startsWith('home_')) rows.delete(id);

  // --- places ---

  const parents = row => { const ids = []; for (let id = row.parent; id && id !== 'top'; id = rows.get(id).parent) ids.unshift(id); return ['top', ...ids]; };
  /// The groups above a row, top first.
  function placeOf(id) {
    const row = rows.get(id), file = row.file && rows.get(row.file);
    if (row.parent) return parents(row);
    return file ? [...parents(file), file.id] : ['top', collection(id)];
  }
  /// The groups that hold a row, where a folder and a file hold themselves. A link is counted along these.
  const holders = id => rows.get(id).parent ? [...placeOf(id), id] : placeOf(id);
  const nameOf = id => id === 'top' ? DATABASE : rows.get(id)?.name ?? id;
  const inside = id => [...rows.values()].filter(row => row.parent === id);
  const inFile = (id, kind) => [...rows.values()].filter(row => row.file === id && row.kind === kind);

  // --- the summary: what one pass counted, which later changes do not touch ---

  let summary, held;
  function count(id, counts, out) {
    const all = {folders: 0, files: 0, bytes: 0, closed: 0, state: Object.fromEntries(STATES.map(s => [s, 0])), route: Object.fromEntries(ROUTES.map(r => [r, 0])),
      documents: 0, code_files: 0, passages: 0, symbols: 0, figures: 0};
    for (const row of held.get(id) || []) {
      if (row.kind === 'folder') {
        if (row.present !== false) { all.folders++; if (row.closed) all.closed++; }
        if (row.closed) continue;
        const below = count(row.id, counts, out);
        for (const field in all) if (typeof all[field] === 'number') all[field] += below[field]; else for (const one in all[field]) all[field][one] += below[field][one];
      } else {
        all.files++; all.bytes += row.size; all.state[row.state]++; all.route[row.route]++;
        if (row.reading) all[row.reading.startsWith('documents/') ? 'documents' : 'code_files']++;
        const own = held.get(`in ${row.id}`) || {};
        for (const [field, kind] of [['passages', 'passage'], ['symbols', 'symbol'], ['figures', 'figure']]) all[field] += own[kind] || 0;
      }
    }
    counts.set(id, {...all, links_out: out.get(id) || 0});
    return all;
  }
  function summarize() {
    const pairs = new Map(), out = new Map(), counts = new Map();
    for (const {relation, from, to} of edges) {
      if (relation === DEFINES || !rows.has(from) || !rows.has(to)) continue;
      const [a, b] = [holders(from), holders(to)];
      let same = 0;
      while (same < a.length && a[same] === b[same]) same++;
      if (same === a.length && same === b.length) continue;   // inside one file or one collection: read live
      for (const id of [...a.slice(same), ...b.slice(same)]) out.set(id, (out.get(id) || 0) + 1);
      // An end that is the common folder itself stands for itself.
      const group = a[same - 1], key = JSON.stringify([relation, a[same] ?? group, b[same] ?? group]);
      if (!pairs.has(group)) pairs.set(group, new Map());
      pairs.get(group).set(key, (pairs.get(group).get(key) || 0) + 1);
    }
    held = new Map();
    for (const row of rows.values()) {
      if (row.parent) { if (!held.has(row.parent)) held.set(row.parent, []); held.get(row.parent).push(row); }
      else if (row.file) { const own = held.get(`in ${row.file}`) || {}; own[row.kind] = (own[row.kind] || 0) + 1; held.set(`in ${row.file}`, own); }
    }
    count('top', counts, out);
    held = null;
    summary = {counts, out, links: new Map([...pairs].map(([group, all]) => [group, entries(all)]))};
  }
  /// Counted links in the order of the endpoint: the most first, then by relation and ends.
  const entries = counted => [...counted].map(([key, count]) => { const [relation, from, to] = JSON.parse(key); return {from, to, relation, count}; })
    .sort((a, b) => b.count - a.count || plain(a.relation, b.relation) || plain(a.from, b.from) || plain(a.to, b.to));
  if (map) summarize();

  /// What lies beside a group, from the links of the level above, with both directions added up.
  function besideOf(id, parent) {
    const sums = new Map();
    for (const {from, to, relation, count} of summary.links.get(parent) || []) {
      const other = from === id ? to : to === id ? from : null;
      if (!other || other === id || other === parent) continue;
      const key = JSON.stringify([relation, other]);
      sums.set(key, (sums.get(key) || 0) + count);
    }
    return [...sums].map(([key, count]) => { const [relation, group] = JSON.parse(key); return {group, relation, count}; })
      .sort((a, b) => b.count - a.count || plain(a.relation, b.relation) || plain(a.group, b.group));
  }

  // --- /api/overview ---

  /// A row as a child of a page, with the value that orders it.
  function childOf(row) {
    const {id, kind, name} = row;
    if (kind === 'folder') {
      const child = {id, kind, name};
      if (row.present === false) child.present = false;
      if (row.closed) child.closed = row.closed;
      else if (!missing && summary.counts.has(id)) child.counts = summary.counts.get(id);
      return {at: name, child};
    }
    if (kind === 'file') {
      const child = {id, kind, name, state: row.state, route: row.route, size: row.size, mtime: row.mtime};
      if (row.reading) Object.assign(child, {reading: row.reading, counts: fileCounts(row)});
      return {at: name, child};
    }
    if (kind === 'symbol') return {at: row.line, child: {id, kind, name, symbol_kind: row.fields.kind, line: row.line}};
    if (kind === 'passage') return {at: row.index, child: {id, kind, index: row.index}};
    return {at: row.page, child: {id, kind, name, page: row.page}};
  }
  function fileCounts(row) {
    const [passages, last] = [inFile(row.id, 'passage').length, missing ? {} : {links: summary.out.get(row.id) || 0}];
    if (row.reading.startsWith('codebase_files/')) return {symbols: inFile(row.id, 'symbol').length, passages, ...last};
    return {passages, figures: inFile(row.id, 'figure').length, ...last};
  }
  const rowsOf = name => [...rows.values()].filter(row => collection(row.id) === name);
  const collections = () => [...new Set([...rows.keys()].map(collection))].filter(name => !name.startsWith('home_'))
    // On a map the rows that were read from a file are found through that file.
    .map(name => ({name, rows: rowsOf(name).filter(row => !map || !row.file).length})).filter(c => c.rows > 0);

  /// The group, all its children, and the words for their order.
  function read(id) {
    if (id === 'top' || id === 'home_folders/root') {
      const groups = collections().map(({name, rows}) => ({at: name, child: {id: name, kind: 'collection', name, counts: {rows}}}));
      return {group: {id: 'top', kind: 'folder', name: DATABASE, place: []}, stored: true,
        list: map ? [...inside('top').map(childOf), ...groups] : groups,
        order: map ? 'folders, then files, then collections, each by name' : 'collections by name'};
    }
    if (!id.includes('/')) {
      const found = collections().find(c => c.name === id);
      if (!found) throw invalid('group', 'this database shows no group of that name. A group is a folder, a file that was read, or a collection');
      return {group: {id, kind: 'collection', name: id, place: ['top'], counts: {rows: found.rows}}, live: map, order: 'rows by key',
        list: rowsOf(id).filter(row => !map || !row.file).map(row => ({at: keyOf(row.id), child: {id: row.id, kind: 'row', name: labelOf(row).slice(0, 200)}}))};
    }
    if (!/^home_(folders|files)\/[^/]+$/.test(id)) throw invalid('group', 'a group is home_folders/KEY, home_files/KEY or a collection name');
    const row = rows.get(id);
    if (!row) throw notFound(id);
    const group = {id, kind: row.kind, name: row.name, place: placeOf(id)};
    if (row.kind === 'folder') {
      if (row.closed) group.closed = row.closed;
      return {group, stored: true, list: row.closed ? [] : inside(id).map(childOf), order: 'folders, then files, each by name'};
    }
    if (!row.reading) throw invalid('group', `${id} is mapped and was not read, so it holds nothing`);
    group.counts = fileCounts(row);
    if (row.reading.startsWith('codebase_files/')) return {group, live: true, list: inFile(id, 'symbol').map(childOf), order: 'symbols by line'};
    return {group, list: [...inFile(id, 'passage'), ...inFile(id, 'figure')].map(childOf), order: 'passages in order, then figures by page'};
  }

  function overview({group: asked, after}) {
    const {group, list, order, stored, live} = read(asked || 'top'), {id, place} = group;
    const byKey = (a, b) => plain(keyOf(a.id), keyOf(b.id));
    const compare = (a, b) => PARTS.indexOf(a.child.kind) - PARTS.indexOf(b.child.kind)
      || (typeof a.at === 'number' ? a.at - b.at : a.child.kind === 'row' ? 0 : collator.compare(a.at, b.at)) || byKey(a.child, b.child);
    list.sort(compare);
    let rest = list;
    if (after) {
      const cursor = unpack(after);
      if (!Array.isArray(cursor) || cursor[0] !== 1 || cursor[1] !== id) throw invalid('after', 'the cursor was not given for this group');
      const [, , kind, at, last] = cursor;
      rest = list.filter(entry => compare(entry, {at, child: {id: last, kind}}) > 0);
    }
    const page = rest.slice(0, PAGE), end = page.at(-1), children = page.map(entry => entry.child);
    const reply = {database: DATABASE, grouping: map ? 'map' : 'collection'};
    if (map) reply.summary = missing ? {missing: true} : {revision, computed_at: computedAt(), stale};
    if (map && stored && !group.closed && !missing && summary.counts.has(id)) group.counts = summary.counts.get(id);
    Object.assign(reply, {group, groups: Object.fromEntries(place.map(p => [p, {name: nameOf(p)}])), children, children_total: list.length, order,
      more: rest.length > PAGE ? pack([1, id, end.child.kind, end.at, end.child.id]) : null});
    if (!map) { if (id === 'top') relationsOf(reply); return reply; }

    if (stored && !missing) withLinks(reply, summary.links.get(id) || []);
    if (live) {
      const here = new Set(children.map(c => c.id)), found = new Map();
      for (const {relation, from, to} of edges) if (here.has(from) && here.has(to)) {
        const key = JSON.stringify([relation, from, to]);
        found.set(key, (found.get(key) || 0) + 1);
      }
      withLinks(reply, entries(found));
    }
    if (id !== 'top' && !missing) {
      const beside = besideOf(id, place.at(-1));
      Object.assign(reply, {beside: beside.slice(0, BESIDE), beside_total: beside.length, links_out: summary.out.get(id) || 0});
    }
    // The groups that the links name and that the page does not show.
    const shown = new Set([...place, ...children.map(c => c.id)]);
    for (const other of [...(reply.links || []).flatMap(l => [l.from, l.to]), ...(reply.beside || []).map(b => b.group)]) {
      if (!shown.has(other)) reply.groups[other] = {name: nameOf(other).slice(0, 64)};
    }
    return reply;
  }
  const withLinks = (reply, links) => Object.assign(reply, {links: links.slice(0, LINKS), links_total: links.length});
  /// Without a map there is one entry for each relation, and all counts are live.
  function relationsOf(reply) {
    const links = Object.entries(RELATIONS).map(([relation, {from, to}]) => ({relation, from_groups: from, to_groups: to,
      count: edgesHere().filter(e => e.relation === relation).length}));
    withLinks(reply, links.sort((a, b) => b.count - a.count || plain(a.relation, b.relation)));
  }
  // A link to a folder cannot be there without a map. One to a row that is gone can.
  const edgesHere = () => map ? edges : edges.filter(e => !e.to.startsWith('home_'));
  /// Later for a newer revision, so that the time in the header changes too.
  const computedAt = () => new Date(Date.UTC(2026, 11, 24, 18, 3, 11) + (revision - 43) * 60000).toISOString().replace('.000Z', 'Z');

  // --- /api/around and /api/node ---

  const labelOf = row => String(row.fields?.name || row.fields?.title || row.fields?.label || row.fields?.caption || row.name || keyOf(row.id));
  const fieldsOf = row => row.fields || Object.fromEntries(['parent', 'name', 'closed', 'state', 'route', 'size', 'mtime'].filter(f => row[f] !== undefined)
    .map(f => [f, f === 'parent' ? (row.parent === 'top' ? 'root' : keyOf(row.parent)) : row[f]]).concat([['present', row.present !== false]]));
  // Containment shows as the place of a row and is not a link.
  const linksAt = id => edgesHere().filter(e => e.relation !== DEFINES && (e.from === id || e.to === id));

  /// How many edges each side gives: equal parts, and what a side cannot fill goes to the others.
  function share(left, room) {
    const given = left.map(() => 0);
    for (let open; room > 0 && (open = left.map((n, i) => i).filter(i => given[i] < left[i])).length; ) {
      const part = Math.floor(room / open.length);
      for (const i of open) { const n = Math.min(part || 1, left[i] - given[i], room); given[i] += n; room -= n; }
    }
    return given;
  }

  function around({node: id, depth, after}) {
    if (!/^[^/]+\/[^/]+$/.test(id || '')) throw invalid('node', 'a node is a row id, as collection/key');
    if (depth !== undefined && depth !== '0') throw invalid('depth', 'the depth is 0 or is left out');
    if (after && depth === '0') throw invalid('after', 'a cursor continues a call at depth 1');
    if (!rows.has(id)) throw notFound(id);
    const cursor = after ? unpack(after) : [1, id, {}];
    if (!Array.isArray(cursor) || cursor[0] !== 1 || cursor[1] !== id) {
      throw invalid('after', 'the cursor was not given for this node, these relations and this direction');
    }
    const sides = [], positions = {...cursor[2]};
    for (const relation of Object.keys(RELATIONS).sort()) for (const direction of ['inbound', 'outbound']) {
      const all = linksAt(id).filter(e => e.relation === relation && e[direction === 'inbound' ? 'to' : 'from'] === id).sort((a, b) => plain(a.id, b.id));
      const name = `${relation} ${direction}`;
      if (all.length) sides.push({name, relation, direction, all, left: all.filter(e => plain(e.id, positions[name] || '') > 0)});
    }
    const given = share(sides.map(s => s.left.length), depth === '0' ? 0 : EDGES);
    sides.forEach((side, i) => { side.page = side.left.slice(0, given[i]); if (given[i]) positions[side.name] = side.page.at(-1).id; });
    const page = sides.flatMap(s => s.page).sort((a, b) => plain(a.relation, b.relation) || plain(a.id, b.id));

    const groups = {}, place = row => {
      const ids = placeOf(row);
      for (const g of ids) groups[g] = {name: nameOf(g), ...rows.get(g)?.reading && {reading: rows.get(g).reading}};
      return ids;
    };
    const node = {id, label: labelOf(rows.get(id)).slice(0, 200), fields: fieldsOf(rows.get(id)), place: place(id)};
    const nodes = [...new Set(page.map(e => e.from === id ? e.to : e.from))].map(other => rows.has(other)
      ? {id: other, label: labelOf(rows.get(other)).slice(0, 200), depth: 1, links: Math.min(BADGE, linksAt(other).length), place: place(other)}
      : {id: other, depth: 1, missing: true});
    return {node, relations: sides.map(({relation, direction, all, page}) => ({relation, direction, total: all.length, returned: page.length})),
      nodes, edges: page.map(({id, from, to, relation}) => ({id, from, to, relation})), groups, order: 'depth, then relation, then edge key',
      more: depth !== '0' && sides.some(s => s.left.length > s.page.length) ? pack([1, id, positions]) : null, unexpanded: []};
  }

  function node({id}) {
    if (!/^[^/]+\/[^/]+$/.test(id || '')) throw new Refused(400, 'INVALID_PARAMS', 'the id must be collection/key');
    const row = rows.get(id);
    if (!row) throw new Refused(404, 'NOT_FOUND', `document not found: ${id}`);
    const attrs = fieldsOf(row);
    return {id, collection: collection(id), label: attrs.name || attrs.title || attrs.path || keyOf(id), degree: 0, attrs};
  }

  function start() {
    const counts = new Map();
    for (const id of rows.keys()) counts.set(collection(id), (counts.get(collection(id)) || 0) + 1);
    const all = [...counts].map(([name, count]) => ({name, type: 'document', count}))
      .concat(Object.keys(RELATIONS).map(name => ({name, type: 'edge', count: edgesHere().filter(e => e.relation === name).length})));
    return {database: DATABASE, graphs: ['codebase_graph', ...map ? ['home_map'] : [], 'notes'].map(name => ({name})),
      collections: all.sort((a, b) => plain(a.name, b.name))};
  }

  // --- the routes, and what a test does to them ---

  const routes = {'/api/start': start, '/api/overview': overview, '/api/around': around, '/api/node': node};
  const failing = new Map(), holding = new Map();

  /// Undefined for a path that this world does not know. The driver then answers 404 and notes it.
  async function answer({path, params}) {
    if (!Object.hasOwn(routes, path)) return undefined;
    let reply = failing.get(path);
    if (!reply) try { reply = {status: 200, json: routes[path](params)}; } catch (e) {
      if (!(e instanceof Refused)) throw e;
      reply = {status: e.status, json: {code: e.code, error: e.message}};
    }
    // Made before the wait and copied, since a late reply tells how things were when it was asked for.
    reply = structuredClone(reply);
    await holding.get(path)?.shift();
    return reply;
  }

  return {
    answer,
    /// The id of a folder or a file, by its path: `id('Projects/HADES')`.
    id(path) {
      if (!ids.has(path)) throw Error(`the world has no ${path}`);
      return ids.get(path);
    },
    /// Takes a row away with all that lies in it. The counts stay as they were and the summary is stale, until
    /// `setRevision` makes a new one. Edges stay, so a neighbor can be missing.
    remove(id) {
      if (!rows.has(id)) throw Error(`the world has no ${id}`);
      const go = [id];
      for (const one of go) for (const row of rows.values()) if (row.parent === one || row.file === one) go.push(row.id);
      for (const one of go) rows.delete(one);
      stale = true;
    },
    /// A new summary of the rows as they are now.
    setRevision(n) {
      [revision, stale, missing] = [n, false, false];
      if (map) summarize();
    },
    /// Every request to `path` gets this answer, until the function that is returned is called.
    fail(path, status, json) {
      failing.set(path, {status, json});
      return () => { failing.delete(path); };
    },
    /// Holds the next request to `path`, and that one alone, until the function that is returned is called.
    hold(path) {
      let release;
      if (!holding.has(path)) holding.set(path, []);
      holding.get(path).push(new Promise(done => { release = done; }));
      return release;
    },
  };
}

module.exports = {world, DATABASE, HOSTILE, LONG};
