/* What the map holds: the levels, the limit, and the words (g11, s57).

   Every node of the page is added by `Held` and by nothing else. A limit that each caller checks for
   itself holds only until one of them forgets, and there are many ways in: a dive, a jump, another page,
   an expansion, the rim. So each of them works out the whole result first, asks `#room` for it, and only
   then changes anything. A refused call leaves the page as it was.

   This script asks the network for nothing and knows nothing of the page. */
(function (root) {
  const LIMIT = 600, PAGE = 100, RIM = 24;
  // An id of the endpoint is a collection name or `collection/key`. Neither starts with a colon.
  const MORE = ":more";
  // A Map and own properties only: a collection may be named `constructor`.
  const KINDS = new Map([["home_folders", "folder"], ["home_files", "file"], ["codebase_symbols", "symbol"],
    ["chunks", "passage"], ["codebase_chunks", "passage"], ["figures", "figure"]]);
  const groupIn = (groups, id) => groups && Object.hasOwn(groups, id) ? groups[id] : null;

  // Written out and not left to the locale of the machine, so that the texts are the same everywhere.
  const number = n => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  const time = iso => {
    const d = new Date(iso), two = n => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}`;
  };
  // The texts of the plan's table "The words" that hold a number or a name.
  const words = {
    files: n => `${number(n)} files`,
    read: n => `${number(n)} read`,
    drifted: n => `${number(n)} drifted`,
    symbols: n => `${number(n)} symbols`,
    rows: n => `${number(n)} rows`,
    collections: n => `${number(n)} collections`,
    counted: at => `Counted ${time(at)}`,
    countedStale: at => `Counted ${time(at)}. Changes since then are not in the counts yet.`,
    linksElsewhere: n => `Links to elsewhere: ${number(n)}`,
    folderRow: (files, read) => `${number(files)} files, ${number(read)} read`,
    closedRow: reason => `closed: ${reason}`,
    symbolRow: (kind, line) => `${kind}, line ${number(line)}`,
    elsewhereRow: place => place ? `in ${place}` : "no place on the map",
    more: n => n === null ? "More" : `${number(n)} more`,
    hidden: n => `${number(n)} hidden`,
    opening: name => `Opening ${name}...`,
    added: n => `${number(n)} nodes added.`,
    goneRows: n => `${number(n)} linked rows are gone.`,
    unindexed: relation => `${relation} was not read. Its index is missing.`,
    ownLinks: n => `${number(n)} links end at this folder itself.`,
    noLine: n => `${number(n)} link counts have no line here.`,
    partial: () => "Some rows have more than 200 links. Not all are drawn.",
    full: () => `This page holds at most ${LIMIT} nodes. Nothing was added.`,
    nextOnly: () => `Show the next ${PAGE} only`,
    closedGroup: (name, reason) => `${name} is closed: ${reason}`,
    goneGroup: name => `${name} is not there any more.`,
    // `least`: the endpoint stopped counting, so the number is not the whole of it.
    badge: (n, least) => least ? "(100 or more links)" : `(+${number(n)})`,
  };

  const collection = id => id.split("/")[0];
  const isFile = id => collection(id) === "home_files";
  const plain = (a, b) => a < b ? -1 : a > b ? 1 : 0;
  // One fixed language: the rim is in the same order on every machine.
  const collator = new Intl.Collator("en");

  // `rowOf` and `opens` take a child of a reply, and also the node that the page made of it.
  const rowOf = child => child.reading || child.id;
  function opens(child) {
    if (typeof child.elsewhere === "string") return false;   // a double-click there is a jump, not a dive
    if (child.kind === "folder") return !child.closed;
    if (child.kind === "collection") return true;
    return child.kind === "file" && collection(rowOf(child)) === "codebase_files";
  }

  /// The group to open for a row and the node to select in it. Null for a row without a place.
  /// Callers hand over `groups` as well, but the ids alone say what each place is.
  function target(node) {
    if (node.id === "home_folders/root") return {group: "top", select: null};
    const place = node.place || [], last = place.at(-1);
    if (!last) return null;
    const own = collection(node.id);
    if (own === "home_folders" || own === "home_files" || own === last) return {group: last, select: node.id};
    if (isFile(last)) {
      if (own === "codebase_symbols") return {group: last, select: node.id};
      return place.length > 1 ? {group: place.at(-2), select: last} : null;
    }
    // A passage or a symbol whose file was read from outside the map: that file is a row of the collection.
    const key = node.fields?.parent_key || node.fields?.file_key;
    return {group: last, select: key ? `${last}/${key}` : null};
  }

  function radius(child) {
    const scaled = n => Math.min(28, 8 + 1.25 * Math.log2(1 + (n || 0)));
    if (child.kind === "folder") return scaled(child.counts?.files);
    if (child.kind === "collection") return scaled(child.counts?.rows);
    if (child.kind === "file") return child.reading || child.state === "current" || child.state === "drifted" ? 7 : 3;
    return 6;
  }

  /// The shares of a folder's ring. They are taken of the sum of the states, so they always fill it.
  function ring(counts) {
    const states = [["read", "current"], ["drifted", "drifted"], ["mapped", "mapped"], ["gone", "gone"]]
      .map(([state, field]) => ({state, n: counts?.state?.[field] || 0})).filter(s => s.n > 0);
    const all = states.reduce((sum, s) => sum + s.n, 0);
    return states.map(({state, n}) => ({state, share: n / all}));
  }

  // `elsewhere` is null for a member. It is "" for a neighbor that has no place on the map.
  // `badge` is a number or null, and `least` says that it is only a lower bound.
  const blank = {counts: null, state: null, closed: null, gone: false, elsewhere: null, badge: null, least: false,
    reading: null, symbol_kind: null, line: null, x: null, y: null};
  // What a page says about a row. Places on the picture and the badge are not among it.
  const described = child => ({id: child.id, row: rowOf(child), name: child.name || child.id, kind: child.kind,
    counts: child.counts || null, state: child.state || null, closed: child.closed || null,
    gone: child.present === false || child.state === "gone", elsewhere: null, reading: child.reading || null,
    symbol_kind: child.symbol_kind || null, line: child.line ?? null});

  /// The id on the page for a row of `graph_around`. A document, a passage and a figure are shown by their file,
  /// or by their document when no mapped file was read into it, so it can be another than the row's.
  const shownAs = row => target(row)?.select || row.id;
  /// The new node for such a row. Null for a passage or a figure whose file and document the reply does not name:
  /// those are never nodes of this view (design 5.5). Null too for a row that poses as the "more" node.
  function standing(row, groups, open) {
    const at = target(row), id = shownAs(row), kind = KINDS.get(collection(id)) || "row";
    if (id === MORE || kind === "passage" || kind === "figure") return null;
    const reading = isFile(id) ? groupIn(groups, id)?.reading || (["documents", "codebase_files"].includes(collection(row.id)) ? row.id : null) : null;
    const name = id === row.id ? row.label : groupIn(groups, id)?.name || id.slice(id.indexOf("/") + 1);
    const place = (row.place || []).filter(p => p !== id).at(-1);
    return {...blank, id, row: reading || id, reading, name: name || id, kind,
      elsewhere: at?.group === open ? null : at && place ? groupIn(groups, place)?.name || place : ""};
  }

  const sizeOf = level => level.forgotten ? 0 : level.nodes.size + level.rim.length;
  // How many rows stand before a forgotten level's first page. The Forgotten itself is a plain object
  // with only the agreed fields, so this is kept beside it.
  const before = new WeakMap();
  function forgotten(id, name, start = null, pages = 1, rows = 0) {
    const it = {id, name, start, pages, forgotten: true};
    before.set(it, rows);
    return it;
  }
  const forget = level => level.forgotten ? level : forgotten(level.id, level.name, level.start, level.pages, level.source.before);

  // A child with the id of the "more" node would take its place, or stand on the page uncounted.
  const childrenOf = reply => new Map((reply.children || []).map(child => [child.id, child]).filter(([id]) => id !== MORE));
  /// The nodes in the order of the list: members, then the "more" node, then neighbors from elsewhere.
  /// A node whose id is in `joining` counts as a member, wherever it stood until now.
  /// `seen` is the number of rows up to the end of the page, or null when it is not known.
  function arrange(nodes, more, total, seen, joining = new Map()) {
    const given = [...nodes], all = given.filter(n => n.id !== MORE), out = new Map();
    const member = n => n.elsewhere === null || joining.has(n.id);
    for (const n of all) if (member(n)) out.set(n.id, n);
    if (more !== null) {
      const old = given.find(n => n.id === MORE), left = total === null || seen === null ? 0 : total - seen;
      out.set(MORE, {...blank, id: MORE, row: null, kind: "more", name: words.more(left > 0 ? left : null), x: old?.x ?? null, y: old?.y ?? null});
    }
    for (const n of all) if (!member(n)) out.set(n.id, n);
    return out;
  }

  // What the lines and badges are made from.
  const source = (rows, seen) => ({before: rows, seen, partial: false, links: new Map(), edges: new Map(), known: new Map()});
  /// The link counts of a reply, by relation and ends. It is read whole before a level is changed, so a reply
  /// that cannot be read throws while the page is still as it was.
  const linksOf = reply => new Map([...(reply.links || [])].map(({relation, from, to, from_groups, to_groups, count}) =>
    [JSON.stringify([relation, from ?? from_groups, to ?? to_groups]),
      {relation, froms: [...(from_groups || [from])], tos: [...(to_groups || [to])], count}]));
  // The page of a folder repeats the counts of the whole folder, so an entry that comes again replaces
  // itself and is not added up.
  function takeLinks(level, links, reply) {
    for (const [key, entry] of links) level.source.links.set(key, entry);
    if (reply.links_partial) level.source.partial = true;
  }

  /// Makes lines, notes and badges new from everything that is held. They are never patched, so they
  /// cannot disagree with the nodes.
  function redraw(level) {
    const {links, edges, known, partial} = level.source, {nodes} = level;
    const lines = new Map();
    function join(relation, from, to) {
      const [a, b] = [from, to].sort(plain), key = JSON.stringify([a, b]);
      if (!lines.has(key)) lines.set(key, {a, b, relations: [], count: 0});
      const all = lines.get(key).relations;
      let one = all.find(r => r.relation === relation && r.from === from && r.to === to);
      if (!one) all.push(one = {relation, from, to, count: 0, rows: []});
      return one;
    }
    let own = 0, absent = 0;
    for (const entry of links.values()) {
      if (entry.froms.includes(level.id) || entry.tos.includes(level.id)) { own += entry.count; continue; }
      const drawn = new Set();
      let away = false;
      for (const from of entry.froms) for (const to of entry.tos) {
        if (!nodes.has(from) || !nodes.has(to)) { away = true; continue; }
        // With both groups on both sides the same edges would be counted once for each direction.
        const pair = JSON.stringify([from, to].sort(plain));
        if (from === to || drawn.has(pair)) continue;
        drawn.add(pair);
        join(entry.relation, from, to).count = entry.count;
      }
      if (away && !drawn.size) absent++;
    }
    // Counted by row: an edge of a passage draws at its file, and is not one of the file's own links.
    const touching = new Map();
    for (const {id, relation, from, to, rows} of edges.values()) {
      for (const end of new Set(rows)) touching.set(end, (touching.get(end) || 0) + 1);
      if (from !== to && nodes.has(from) && nodes.has(to)) join(relation, from, to).rows.push(id);
    }
    for (const line of lines.values()) {
      // The count of a summary can be older than the edges that were read since.
      for (const r of line.relations) line.count += r.count = Math.max(r.count, r.rows.length);
    }
    for (const node of nodes.values()) {
      const links = known.get(node.id), left = links ? links.total - (touching.get(node.row) || 0) : 0;
      node.badge = left > 0 ? left : null;
      node.least = left > 0 && links.least;
    }
    level.lines = lines;
    level.notes = [partial && words.partial(), absent > 0 && words.noLine(absent), own > 0 && words.ownLinks(own)].filter(Boolean);
  }

  /// The groups beside a new level: those it has links with, then the parent's other groups by name.
  function rimOf(id, reply, parent) {
    const linked = new Map();
    for (const {group, count} of reply.beside || []) linked.set(group, (linked.get(group) || 0) + count);
    const known = parent && !parent.forgotten ? parent.nodes : new Map();
    const byName = (a, b) => collator.compare(a.name, b.name) || plain(a.id, b.id);
    const first = [...linked].filter(([group]) => !known.has(group) || opens(known.get(group)))
      // The parent's name first: `groups` cuts the names of linked groups to 64 characters.
      .map(([group, links]) => ({id: group, name: known.get(group)?.name || groupIn(reply.groups, group)?.name || group, links}))
      .sort((a, b) => b.links - a.links || byName(a, b));
    const rest = [...known.values()].filter(n => opens(n) && !linked.has(n.id)).map(n => ({id: n.id, name: n.name, links: 0})).sort(byName);
    return [...first, ...rest].filter(entry => entry.id !== id).slice(0, RIM);
  }

  class Held {
    constructor(limit = LIMIT) {
      this.limit = Math.min(limit, LIMIT);   // a test may ask for less, and nobody for more
      this.levels = [];
      this.peak = 0;
    }

    // Added up at each call and stored nowhere, so it cannot drift from what the levels hold.
    get count() { return this.levels.reduce((sum, level) => sum + sizeOf(level), 0); }
    get open() { const last = this.levels.at(-1); return last && !last.forgotten ? last : null; }

    /// Would `n` more nodes fit in the open level, if every level above it were forgotten? Forgets nothing.
    fits(n) { return (this.open ? sizeOf(this.open) : 0) + n <= this.limit; }

    /// The levels above, with as many forgotten from the top down as an open level of `size` nodes needs.
    /// Null when it does not fit even alone. Changes nothing itself.
    #room(above, size) {
      if (!(size <= this.limit)) return null;
      const kept = [...above];
      let sum = kept.reduce((all, level) => all + sizeOf(level), size);
      for (let i = 0; sum > this.limit; i++) { sum -= sizeOf(kept[i]); kept[i] = forget(kept[i]); }
      return kept;
    }

    /// The one place where the page grows. `change` runs only when the result fits. It is not given `nodes` to
    /// add to, and it reads nothing of a reply that could throw.
    #commit(above, level, nodes, change) {
      const kept = this.#room(above, nodes.size + level.rim.length);
      if (!kept) return false;
      change?.();
      level.nodes = nodes;
      redraw(level);
      this.levels = [...kept, level];
      this.peak = Math.max(this.peak, this.count);
      return true;
    }

    /// Opens a group and returns its Level. A reply that does not fit on an empty page, with its rim, is
    /// refused whole: the answer is null and the levels stay as they were. The routes ask for 100 rows, so
    /// that is a fault of the endpoint, and a part of such a reply would pass for the whole group.
    enter(reply) {
      const {group} = reply, ids = group.place || [], parent = ids.at(-1);
      const nameOf = id => groupIn(reply.groups, id)?.name || id;
      let above = this.levels, start = null, rows = 0;
      const last = above.at(-1);
      if (last?.id === group.id) {
        // The open group read again. A Forgotten was read from its own cursor.
        above = above.slice(0, -1);
        if (last.forgotten) { start = last.start; rows = before.get(last) ?? null; }
      }
      const cut = above.at(-1)?.id === parent ? above : above.at(-2)?.id === parent ? above.slice(0, -1) : null;
      // A folder that was moved into one of its own neighbors must not stand in the crumbs twice.
      above = parent && cut && !cut.some(l => l.id === group.id) ? cut : ids.map(id => forgotten(id, nameOf(id)));

      const children = childrenOf(reply), total = reply.children_total ?? null, more = reply.more ?? null;
      const seen = rows === null ? null : rows + children.size;
      const level = {id: group.id, name: group.name || nameOf(group.id), kind: group.kind, grouping: reply.grouping,
        place: ids.map(id => ({id, name: nameOf(id)})), counts: group.counts || null, summary: reply.summary || null,
        total, more, start, pages: 1, nodes: new Map(), lines: new Map(), rim: rimOf(group.id, reply, above.at(-1)),
        linksOut: reply.links_out ?? null, notes: [], camera: null, reach: null, source: source(rows, seen)};
      takeLinks(level, linksOf(reply), reply);
      const nodes = arrange([...children.values()].map(child => ({...blank, ...described(child)})), more, total, seen);
      return this.#commit(above, level, nodes) ? level : null;
    }

    /// Adds the next page to the open level. False, and nothing changed, when it does not fit. A row that an
    /// expansion or a jump brought before its page stays the same node where it is, and takes what the page says.
    /// The level keeps its first page's summary: a newer one here does not make the older counts new.
    addPage(reply) {
      const level = this.open;
      if (!level) return false;
      const children = childrenOf(reply), total = reply.children_total ?? null, more = reply.more ?? null;
      const seen = level.source.seen === null ? null : level.source.seen + children.size;
      const page = [...children.values()].map(child => [level.nodes.get(child.id), described(child)]), links = linksOf(reply);
      const nodes = arrange([...[...level.nodes.values()].filter(n => !children.has(n.id)),
        ...page.map(([old, now]) => old || {...blank, ...now})], more, total, seen, children);
      return this.#commit(this.levels.slice(0, -1), level, nodes, () => {
        for (const [old, now] of page) if (old) Object.assign(old, now);
        Object.assign(level, {total, more, pages: level.pages + 1});
        level.source.seen = seen;
        takeLinks(level, links, reply);
      });
    }

    /// Shows this page alone in the open level: the rows before it and all neighbors go. `start` is the cursor
    /// that gave it, or null for the first page. The rim stays. False, and nothing changed, when it does not fit.
    replaceWith(reply, start) {
      const level = this.open;
      if (!level) return false;
      const children = childrenOf(reply), total = reply.children_total ?? null, more = reply.more ?? null;
      const rows = start === null ? 0 : start === level.more ? level.source.seen : start === level.start ? level.source.before : null;
      const seen = rows === null ? null : rows + children.size, links = linksOf(reply);
      const nodes = arrange([...children.values()].map(child => ({...blank, ...described(child)})), more, total, seen);
      return this.#commit(this.levels.slice(0, -1), level, nodes, () => {
        Object.assign(level, {total, more, start, pages: 1, counts: reply.group?.counts || level.counts, summary: reply.summary || level.summary});
        level.source = source(rows, seen);
        takeLinks(level, links, reply);
      });
    }

    /// Adds the neighbors of the node whose `row` was asked for, and the edges to them. `nodes` in the answer is
    /// the number added. Null, and nothing changed, when they do not fit or the node is not on the page.
    /// A passage or a figure that nothing stands for is left out, and its edge with it. So the badge of the node
    /// still counts that link as one that is not on the page.
    addAround(row, reply) {
      const level = this.open, asked = level && [...level.nodes.values()].find(n => n.id !== MORE && n.row === row);
      if (!asked) return null;
      // From here on an edge names nodes of the page: a file and its reading are one node.
      const ids = new Map([...level.nodes.values()].map(n => [n.row, n.id]));
      const next = new Map(level.nodes), links = new Map(), gone = new Set(), left = new Set();
      for (const neighbor of reply.nodes || []) {
        if (neighbor.missing) { gone.add(neighbor.id); continue; }
        const id = shownAs(neighbor), node = id !== MORE && next.get(id) || standing(neighbor, reply.groups, level.id);
        if (!node) { left.add(neighbor.id); continue; }
        ids.set(neighbor.id, node.id);
        // The number is the row's own. A passage's links are not those of the file that stands for it.
        if (neighbor.links !== undefined && node.row === neighbor.id) links.set(node.id, {total: neighbor.links, least: neighbor.links >= 100, asked: false});
        next.set(node.id, node);
      }
      const relations = reply.relations || [], unindexed = relations.filter(r => r.unindexed).map(r => r.relation);
      const totals = {total: relations.reduce((sum, r) => sum + (r.total || 0), 0), least: relations.some(r => r.total_is_least === true), asked: true};
      const found = [...(reply.edges || [])].filter(e => !left.has(e.from) && !left.has(e.to))
        .map(e => ({id: e.id, relation: e.relation, from: ids.get(e.from) || e.from, to: ids.get(e.to) || e.to, rows: [e.from, e.to]}));
      const nodes = arrange(next.values(), level.more, level.total, level.source.seen), added = nodes.size - level.nodes.size;
      const fit = this.#commit(this.levels.slice(0, -1), level, nodes, () => {
        const {known, edges} = level.source;
        // The totals of a node that was asked about are exact. The number on a neighbor stops at 100.
        for (const [id, capped] of links) if (!known.get(id)?.asked) known.set(id, capped);
        known.set(asked.id, totals);
        for (const e of found) edges.set(e.id, e);
      });
      return fit ? {nodes: added, gone: gone.size, unindexed, more: reply.more ?? null} : null;
    }

    /// Adds the node of a jump that is past the open level's page, and returns it. The node that is there already
    /// is returned as it is. Null, and nothing changed, when it does not fit, belongs in another group, or is a
    /// passage or a figure that nothing stands for.
    addMember(row, groups) {
      const level = this.open, at = target(row);
      if (!level || !at?.select || at.select === MORE || at.group !== level.id) return null;
      if (level.nodes.has(at.select)) return level.nodes.get(at.select);
      const node = standing(row, groups, level.id);
      if (!node) return null;
      const nodes = arrange([...level.nodes.values(), node], level.more, level.total, level.source.seen);
      return this.#commit(this.levels.slice(0, -1), level, nodes) ? node : null;
    }

    /// Drops every level below `id` and returns what is there: the Level as it was left, or the Forgotten, which
    /// has to be read again. Null, and nothing dropped, when no level has that id.
    up(id) {
      const at = this.levels.findIndex(level => level.id === id);
      if (at < 0) return null;
      this.levels = this.levels.slice(0, at + 1);
      return this.levels[at];
    }
  }

  const api = {LIMIT, PAGE, RIM, opens, rowOf, target, radius, ring, words, Held};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.HadesMapModel = api;
})(typeof window === "undefined" ? globalThis : window);
