/* Where the map's nodes stand (g11, s57).

   The person finds their way by where things are. So a place comes from names and from a fixed number of
   layout passes, then a fixed search that gives each node its room: the same names give the same picture, and
   a node that is placed once stays.

   Names and not ids, because a map's ids are random: a fresh map of the same home would give another
   picture. Among a level's own nodes an id is used only to tell equal names apart, since two nodes with one
   seed would start on one point and the layout cannot push those apart. `outside`, for a neighbor from
   elsewhere, goes by the id.

   Only `id`, `kind` and `name` are read, and x and y of a node that is placed. A count or a size that
   changes on the server therefore moves nothing.

   It takes graphology and ForceAtlas2 from the global object, as the page's vendored scripts leave them.
   The layout runs on the caller's thread: the picture is complete when it is first drawn, and nothing
   moves on it afterwards. */
(function (root) {
  const PASSES = 200, SLOTS = 48, SIDE = SLOTS / 4;
  const SETTINGS = {adjustSizes: true, barnesHutOptimize: false, gravity: 1, scalingRatio: 10, slowDown: 1};

  // FNV-1a, 32 bits, over the UTF-8 bytes. Written out: the browser has no hash that answers at once.
  const bytes = new TextEncoder();
  const hash = text => bytes.encode(text).reduce((h, byte) => Math.imul(h ^ byte, 0x01000193) >>> 0, 0x811c9dc5);

  // By code units and never by locale: every machine takes the nodes in the same order.
  const plain = (a, b) => a < b ? -1 : a > b ? 1 : 0;

  // The radius of the room a node takes, for the passes and for the search after them. It goes by the kind
  // alone, and never by the drawn radius, which follows the counts. It is the largest that the page draws: a
  // folder is drawn with up to 28, any other node with less than 10.
  const size = node => node.kind === "folder" || node.kind === "collection" ? 28 : 10;

  /// Gives each node of `loose` its room, inside the square. Two nodes need the sum of their radii between
  /// their middles, so that neither covers the other: 56 for two folders, 20 for two files, 38 for a folder
  /// and a file. The nodes of `taken` do not move. The loose
  /// ones are taken in turn, and one that stands too close to a node before it goes to the nearest free point
  /// on rings round its place. It then stays, so it is never pushed back.
  ///
  /// The passes and the cut to the square are not enough alone. The passes spread a crowded level wider than
  /// its square, and the cut then presses the outer nodes onto its sides and corners, some almost on one
  /// point. No setting of the passes keeps every list of names apart. Pushing pairs apart is not enough
  /// either: a settled node does not give way, and can hold a new one against a side.
  function separate(loose, taken, side) {
    const placed = [...taken];
    for (const node of loose) {
      const free = (x, y) => placed.every(other => {
        const dx = other.x - x, dy = other.y - y, need = other.size + node.size;
        return dx * dx + dy * dy >= need * need;
      });
      if (!free(node.x, node.y)) {
        // The rings are a quarter of the node's radius apart, with about that between their points, and the
        // last one reaches across the square. With no free point at all the node stays where it is.
        const step = node.size / 4, rings = Math.ceil(2 * Math.SQRT2 * side / step);
        search: for (let ring = 1; ring <= rings; ring++) {
          const points = Math.ceil(2 * Math.PI * ring);
          for (let i = 0; i < points; i++) {
            const angle = 2 * Math.PI * i / points;
            const x = node.x + ring * step * Math.cos(angle), y = node.y + ring * step * Math.sin(angle);
            if (Math.abs(x) > side || Math.abs(y) > side || !free(x, y)) continue;
            node.x = x;
            node.y = y;
            break search;
          }
        }
      }
      placed.push(node);
    }
  }

  /// Half the side of the square of a level with `total` children. It grows as the root of the total, so
  /// that the room for each node stays about the same.
  const reach = total => 40 * Math.sqrt(Math.min(500, Math.max(12, total ?? 100)));

  /// A place for each node of `fresh`, as a Map from id. `settled` are the nodes that have one, with their x
  /// and y: they push and pull, and do not move. `pull` holds pairs of ids that a link draws together. No id
  /// is in `fresh` or `settled` twice, or in both.
  function place(fresh, settled, {reach: side, pull = []}) {
    const places = new Map();
    if (!fresh.length) return places;
    // The sums of the layout depend on the order of the nodes and of the edges in the last bits, and a reply
    // has no promised order. So both are fixed here. Settled namesakes go by their places, not by their ids.
    const added = [...fresh].sort((a, b) => plain(a.name, b.name) || plain(a.id, b.id));
    const held = [...settled].sort((a, b) => plain(a.name, b.name) || a.x - b.x || a.y - b.y || plain(a.id, b.id));
    const uses = new Map();
    for (const {name} of [...added, ...held]) uses.set(name, (uses.get(name) || 0) + 1);

    const graph = new root.graphology.UndirectedGraph();
    for (const node of held) graph.addNode(node.id, {x: node.x, y: node.y, size: size(node), fixed: true});
    for (const node of added) {
      // Two hashes, one for the angle and one for the distance. The root spreads the seeds evenly over the
      // disc: without it they would crowd at the middle.
      const key = uses.get(node.name) > 1 ? `${node.name}\u0000${node.id}` : node.name;
      const angle = 2 * Math.PI * hash(key) / 2 ** 32;
      const out = side * Math.sqrt(hash(`\u0001${key}`) / 2 ** 32);
      graph.addNode(node.id, {x: out * Math.cos(angle), y: out * Math.sin(angle), size: size(node)});
    }

    const order = new Map(graph.nodes().map((id, i) => [id, i]));
    const ends = pull.filter(([a, b]) => a !== b && order.has(a) && order.has(b))
      .map(pair => [...pair].sort((a, b) => order.get(a) - order.get(b)))
      .sort((p, q) => order.get(p[0]) - order.get(q[0]) || order.get(p[1]) - order.get(q[1]));
    // A pair that is named twice, in either direction, pulls once.
    for (const [a, b] of ends) graph.mergeEdge(a, b);

    root.HadesFA2.forceAtlas2.assign(graph, {iterations: PASSES, settings: SETTINGS});

    // The camera of a level frames its square, so a node that the passes pushed past it comes back to the side.
    const cut = v => Math.min(side, Math.max(-side, v));
    const loose = added.map(node => {
      const {x, y} = graph.getNodeAttributes(node.id);
      return {id: node.id, x: cut(x), y: cut(y), size: size(node)};
    });
    // The settled ones by their places as given: the graph may have rounded them.
    separate(loose, held.map(node => ({x: node.x, y: node.y, size: size(node)})), side);
    for (const {id, x, y} of loose) places.set(id, {x, y});
    return places;
  }

  /// A place for a neighbor from elsewhere, on a square just outside the level's own. `taken` holds the slot
  /// numbers in use, and this adds one. It goes by the id and not by the name: such a node is not a child of
  /// the group, and its id is all that is sure to tell it from another.
  function outside(id, taken, side) {
    const first = hash(id) % SLOTS;
    for (let n = 0; ; n++) {
      // The slot the id names, then the next free one. A full round starts the next, a little farther out.
      const round = Math.floor(n / SLOTS), at = (first + n) % SLOTS, slot = round * SLOTS + at;
      if (taken.has(slot)) continue;
      taken.add(slot);
      const out = (1.15 + 0.1 * round) * side, along = (at % SIDE) / SIDE * 2 * out - out;
      // Twelve slots on each side, from the lower left corner and against the clock.
      const [x, y] = [[along, -out], [out, along], [-along, out], [-out, -along]][Math.floor(at / SIDE)];
      return {x, y};
    }
  }

  const api = {PASSES, reach, place, outside};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.HadesMapLayout = api;
})(typeof window === "undefined" ? globalThis : window);
