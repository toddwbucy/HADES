const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

// The page loads the two vendored bundles as scripts, and the layout takes them from the global object. They
// run in this context and not in a new one: from a new context every use of Math is many times slower, and
// the time of the last test would be that of Node's sandbox and not of the layout.
for (const file of ['graphology.min.js', 'fa2.bundle.min.js']) {
  vm.runInThisContext(fs.readFileSync(path.join(__dirname, '../vendor', file), 'utf8'));
}
const {PASSES, reach, place, outside} = require('../map-layout.js');

const HOME = ['Documents', 'Downloads', 'Desktop', 'Music', 'Pictures', 'Videos', 'Projects', 'Public', 'Templates', 'notes',
  'git', 'bin', 'src', 'work', 'papers', 'books', 'archive', 'backup', 'games', 'models', 'datasets', 'scripts', 'mail',
  'photos', 'scans'];
const node = (name, id = `home_folders/${name}`, kind = 'folder') => ({id, kind, name});
const many = (n, prefix = 'f', kind = 'file') => Array.from({length: n}, (_, i) => node(`${prefix}${i}.txt`, `home_files/${prefix}${i}`, kind));
const settle = (nodes, places) => nodes.map(n => ({...n, ...places.get(n.id)}));
const byName = (nodes, places) => Object.fromEntries(nodes.map(n => [n.name, places.get(n.id)]));
const apart = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const inside = (p, side) => Math.abs(p.x) <= side && Math.abs(p.y) <= side;
function closest(places) {
  const all = [...places];
  let least = Infinity;
  for (let i = 0; i < all.length; i++) for (let j = i + 1; j < all.length; j++) least = Math.min(least, apart(all[i], all[j]));
  return least;
}

test('the side of a level follows the total within its bounds', () => {
  assert.equal(PASSES, 200);
  assert.equal(reach(100), 400);
  assert.equal(reach(null), 400);
  assert.equal(reach(undefined), 400);
  assert.equal(reach(0), 40 * Math.sqrt(12));
  assert.equal(reach(100000), 40 * Math.sqrt(500));
});

// What the layout is given, seen on its way to the passes: a seed cannot be read from the places.
function given(run) {
  const real = globalThis.HadesFA2, seen = {};
  globalThis.HadesFA2 = {forceAtlas2: {assign(graph, options) {
    seen.nodes = Object.fromEntries(graph.nodes().map(id => [id, {...graph.getNodeAttributes(id)}]));
    Object.assign(seen, options);
    real.forceAtlas2.assign(graph, options);
  }}};
  try { run(); } finally { globalThis.HadesFA2 = real; }
  return seen;
}
// FNV-1a of 32 bits, written another way than in the script.
const fnv = text => Number([...Buffer.from(text, 'utf8')]
  .reduce((h, byte) => BigInt.asUintN(32, (h ^ BigInt(byte)) * 16777619n), 2166136261n));

test('a new node starts on a seed from its name, in a disc of the side', () => {
  const side = reach(3);
  const nodes = [node('notes', 'home_folders/1'), node('Übersicht.md', 'home_files/2', 'file'), node('tasks', 'tasks', 'collection')];
  const old = [{...node('old', 'home_files/3', 'file'), x: 5, y: -6}];
  const seen = given(() => place(nodes, old, {reach: side}));
  for (const {id, name} of nodes) {
    const angle = 2 * Math.PI * fnv(name) / 2 ** 32, out = side * Math.sqrt(fnv(`\u0001${name}`) / 2 ** 32);
    assert.ok(apart(seen.nodes[id], {x: out * Math.cos(angle), y: out * Math.sin(angle)}) < 1e-9, name);
  }
  assert.deepEqual(nodes.map(n => seen.nodes[n.id].size), [28, 10, 28]);
  assert.deepEqual(seen.nodes['home_files/3'], {x: 5, y: -6, size: 10, fixed: true});
  assert.equal(seen.iterations, 200);
  assert.deepEqual(seen.settings, {adjustSizes: true, barnesHutOptimize: false, gravity: 1, scalingRatio: 10, slowDown: 1});
});

test('the same names give the same places', () => {
  const nodes = HOME.map(name => node(name));
  // The two settled ones share a name, as two folders of one tree can. Their new ids below are in the other
  // order, so only their places put them in the same order both times.
  const old = [{...node('old', 'home_folders/a'), x: 90, y: -40}, {...node('old', 'home_folders/b'), x: -70, y: 60}];
  const pull = [[nodes[0].id, nodes[1].id], [nodes[2].id, old[0].id], [nodes[3].id, nodes[1].id]];
  const options = {reach: reach(25), pull};
  const first = place(nodes, old, options);
  assert.deepEqual(place(nodes, old, options), first);
  const turned = {reach: reach(25), pull: [...pull].reverse().map(([a, b]) => [b, a])};
  assert.deepEqual(place([...nodes].reverse(), [...old].reverse(), turned), first);
  // Another map of the same home: every id is new and the names are the same.
  const renumbered = new Map([...nodes, ...old].map((n, i) => [n.id, `home_folders/${9000 - i}`]));
  const again = list => list.map(n => ({...n, id: renumbered.get(n.id)}));
  const second = place(again(nodes), again(old), {reach: reach(25), pull: pull.map(pair => pair.map(id => renumbered.get(id)))});
  assert.deepEqual(byName(again(nodes), second), byName(nodes, first));
});

test('siblings that share a name get different places, the same ones each time', () => {
  const twins = [node('main', 'codebase_symbols/a1', 'symbol'), node('main', 'codebase_symbols/b2', 'symbol'),
    node('main', 'codebase_symbols/c3', 'symbol')];
  let first;
  const seen = given(() => { first = place(twins, [], {reach: reach(3)}); });
  // Their seeds are apart already: on one point the passes could not push them apart.
  assert.ok(closest(Object.values(seen.nodes)) > 1, `${closest(Object.values(seen.nodes))}`);
  assert.ok(closest(first.values()) >= 20, `${closest(first.values())}`);
  assert.deepEqual(place([...twins].reverse(), [], {reach: reach(3)}), first);
});

test('a name that a settled node has is told apart by the id', () => {
  const settled = [{...node('main', 'home_folders/main'), x: 50, y: 50}];
  const at = id => place([node('main', id)], settled, {reach: reach(2)}).get(id);
  assert.notDeepEqual(at('codebase_symbols/a1'), at('codebase_symbols/b2'));
  // With no namesake the id plays no part.
  const other = [{...settled[0], name: 'other'}];
  const alone = id => place([node('main', id)], other, {reach: reach(2)}).get(id);
  assert.deepEqual(alone('codebase_symbols/a1'), alone('codebase_symbols/b2'));
});

test('one more sibling is another picture, and that is allowed', () => {
  // More nodes than the square has room for, so that the passes push some past its side.
  const nodes = many(101, 'f', 'folder');
  for (const list of [nodes.slice(0, 100), nodes]) {
    const places = place(list, [], {reach: reach(12)});
    assert.equal(places.size, list.length);
    for (const p of places.values()) assert.ok(inside(p, reach(12)), `${p.x}, ${p.y}`);
  }
});

test('a square with no room left still takes every node', () => {
  // Far more folders than the square holds 56 apart: the search gives up, and they overlap inside it.
  const places = place(many(200, 'f', 'folder'), [], {reach: reach(12)});
  assert.equal(places.size, 200);
  for (const p of places.values()) assert.ok(inside(p, reach(12)), `${p.x}, ${p.y}`);
});

test('later nodes move nothing', () => {
  const side = reach(200);
  const first = many(100, 'a'), later = many(100, 'b');
  const settled = settle(first, place(first, [], {reach: side}));
  const before = structuredClone(settled);
  const places = place(later, settled, {reach: side});
  assert.deepEqual([...places.keys()].sort(), later.map(n => n.id).sort());
  assert.deepEqual(settled, before);
  // They are there for the new ones all the same: they push them.
  assert.notDeepEqual(places, place(later, [], {reach: side}));
});

test('a settled node stays where it is while the new ones are placed', () => {
  // A link to a settled node draws the new one to it. Were the settled node free, it would leave its corner.
  const side = reach(2);
  const anchor = {...node('anchor'), x: side, y: side};
  const places = place([node('new')], [anchor], {reach: side, pull: [['home_folders/new', anchor.id]]});
  assert.deepEqual([...places.keys()], ['home_folders/new']);
  // Gravity would bring a free pair to the middle: the new node ends far from it, up by the corner.
  const at = places.get('home_folders/new');
  assert.ok(at.x > side / 2 && at.y > side / 2, JSON.stringify(at));
});

test('place ignores every field but id, kind and name, and x and y of the settled', () => {
  const nodes = HOME.map(name => node(name));
  const old = [{...node('old'), x: 90, y: -40}];
  const loud = list => list.map((n, i) => ({...n, counts: {files: 1000 * i}, size: 3 + i, radius: 50, fixed: false, weight: 9}));
  const options = {reach: reach(25)};
  assert.deepEqual(place(loud(nodes), loud(old), options), place(nodes, old, options));
  // The kind does count: it gives the room a node takes.
  const files = nodes.map(n => ({...n, kind: 'file'}));
  assert.notDeepEqual(place(files, old, options), place(nodes, old, options));
  assert.deepEqual(place(nodes.map(n => ({...n, kind: 'collection'})), old, options), place(nodes, old, options));
});

test('the groups of a home folder do not overlap', t => {
  const places = place(HOME.map(name => node(name)), [], {reach: reach(HOME.length)});
  const spacing = closest(places.values());
  t.diagnostic(`smallest distance ${spacing.toFixed(1)}`);
  assert.equal(places.size, 25);
  assert.ok(spacing >= 56, `${spacing}`);
});

// The room of a node is a radius: the page draws a folder with up to 28 and a file with up to 7. So two nodes
// are clear of each other when their middles are the two radii apart.
const radius = kind => kind === 'folder' || kind === 'collection' ? 28 : 10;
// The least gap between the rims of two nodes, one of them of `fresh`. Under zero they cover each other.
function gap(fresh, others = []) {
  let least = Infinity;
  fresh.forEach((a, i) => {
    for (const b of [...fresh.slice(i + 1), ...others]) least = Math.min(least, apart(a, b) - radius(a.kind) - radius(b.kind));
  });
  return least;
}

test('a folder and a file are clear of each other too', () => {
  for (let set = 0; set < 10; set++) {
    const nodes = [...many(30, `d${set}-`, 'folder'), ...many(70, `e${set}-`)];
    const placed = settle(nodes, place(nodes, [], {reach: reach(100)}));
    assert.ok(gap(placed) >= 0, `${set}: ${gap(placed)}`);
  }
});

test('nodes are taken in the order of their names by code units, never by a locale', () => {
  const real = String.prototype.localeCompare;
  String.prototype.localeCompare = () => { throw new Error('a comparison by locale'); };
  let seen;
  try {
    // By code units: Z, then a, then É. A locale gives a, É, Z.
    const fresh = ['a', 'É', 'Z'].map(name => node(name, `home_folders/new-${name}`));
    const old = ['a', 'É', 'Z'].map((name, i) => ({...node(name, `home_folders/old-${name}`), x: 100 * i, y: 0}));
    seen = given(() => place(fresh, old, {reach: reach(6)}));
  } finally {
    String.prototype.localeCompare = real;
  }
  assert.deepEqual(Object.keys(seen.nodes), ['old-Z', 'old-a', 'old-É', 'new-Z', 'new-a', 'new-É'].map(id => `home_folders/${id}`));
});

test('a settled node that was dragged out of the square is still kept clear', () => {
  const side = reach(12);
  // One just past a corner and one far off: a person can drag a node anywhere.
  const dragged = [{...node('near'), x: side + 5, y: side + 5}, {...node('far'), x: -20 * side, y: 7 * side}];
  for (let set = 0; set < 10; set++) {
    const nodes = many(12, `d${set}-`, 'folder');
    const pull = nodes.map((n, i) => [n.id, dragged[i % 2].id]);
    const places = place(nodes, dragged, {reach: side, pull});
    const placed = settle(nodes, places);
    for (const p of places.values()) {
      assert.ok(Number.isFinite(p.x) && Number.isFinite(p.y) && inside(p, side), `${set}: ${p.x}, ${p.y}`);
    }
    assert.ok(gap(placed, dragged) >= 0, `${set}: ${gap(placed, dragged)}`);
  }
});

// One list of names says little: the same settings keep one home folder apart and pile up another. So the
// spacing is held over many lists, made from fixed seeds. Numbered siblings are the hard case, since the
// hashes of names that differ in their last character lie close together.
const SETS = 40;
function random(seed) {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}
const STYLES = {
  numbered(set, n, from) {
    const stem = ['project-', 'chapter', '20', 'IMG_', 'part '][set % 5];
    return Array.from({length: n}, (_, i) => `${stem}${100 * Math.floor(set / 5) * 10 + from + i + 1}`);
  },
  words(set, n, from) {
    const next = random(1000 * set + from + 1), names = new Set();
    const pick = text => text[Math.floor(next() * text.length)];
    while (names.size < n) {
      names.add(Array.from({length: 2 + Math.floor(next() * 3)}, () => pick('bdfgklmnprstvz') + pick('aeiou')).join(''));
    }
    return [...names];
  },
};
const level = (names, kind, from = 0) => names.map((name, i) => node(name, `${kind}/${from + i}`, kind));
// The least distance from a node of `fresh` to any other node.
function room(fresh, others) {
  let least = closest(fresh);
  for (const a of fresh) for (const b of others) least = Math.min(least, apart(a, b));
  return least;
}

for (const [kind, n, need] of [['folder', 3, 56], ['folder', 25, 56], ['folder', 40, 56], ['folder', 100, 56],
  ['file', 100, 20], ['symbol', 100, 20]]) {
  test(`${n} ${kind}s are at least ${need} apart, whatever their names`, t => {
    for (const [style, names] of Object.entries(STYLES)) {
      let least = Infinity;
      for (let set = 0; set < SETS; set++) {
        const places = [...place(level(names(set, n, 0), kind), [], {reach: reach(n)}).values()];
        assert.equal(places.length, n);
        assert.ok(places.every(p => inside(p, reach(n))), `${style} ${set} leaves the square`);
        least = Math.min(least, closest(places));
      }
      t.diagnostic(`${style}: smallest distance ${least.toFixed(1)} over ${SETS} name sets`);
      assert.ok(least >= need, `${style}: ${least}`);
    }
  });
}

test('a second page of 100 folders keeps its room beside the first', t => {
  const side = reach(200);
  for (const [style, names] of Object.entries(STYLES)) {
    let least = Infinity;
    for (let set = 0; set < SETS; set++) {
      const all = names(set, 200, 0);
      const first = level(all.slice(0, 100), 'folder'), later = level(all.slice(100), 'folder', 100);
      const settled = settle(first, place(first, [], {reach: side}));
      const places = [...place(later, settled, {reach: side}).values()];
      assert.ok(places.every(p => inside(p, side)), `${style} ${set} leaves the square`);
      least = Math.min(least, room(places, settled));
    }
    t.diagnostic(`${style}: smallest distance ${least.toFixed(1)} over ${SETS} name sets`);
    assert.ok(least >= 56, `${style}: ${least}`);
  }
});

// The page fills up a page of 100 at a time, to 600. A total of 5,000 has the square of 500, the largest.
test('six pages of 100 folders each keep their room beside those before', t => {
  for (const total of [600, 5000]) {
    const side = reach(total);
    for (const [style, names] of Object.entries(STYLES)) {
      // One list of each style: six calls with up to 500 settled nodes take seconds.
      const all = level(names(0, 600, 0), 'folder');
      let settled = [], least = Infinity;
      for (let from = 0; from < 600; from += 100) {
        const later = all.slice(from, from + 100);
        const places = place(later, settled, {reach: side});
        assert.ok([...places.values()].every(p => inside(p, side)), `${style} leaves the square`);
        least = Math.min(least, room([...places.values()], settled));
        settled = settled.concat(settle(later, places));
      }
      t.diagnostic(`total ${total}, ${style}: smallest distance ${least.toFixed(1)}`);
      assert.ok(least >= 56, `${total} ${style}: ${least}`);
    }
  }
});

test('a link pulls only when it is given', () => {
  const nodes = HOME.map(name => node(name));
  const [a, b] = [nodes[0].id, nodes[1].id];
  const side = reach(25);
  const loose = place(nodes, [], {reach: side});
  assert.deepEqual(place(nodes, [], {reach: side, pull: []}), loose);
  // An end that is not on this level, and a node with itself, pull nothing.
  assert.deepEqual(place(nodes, [], {reach: side, pull: [[a, 'home_folders/elsewhere'], [a, a]]}), loose);
  const tied = place(nodes, [], {reach: side, pull: [[a, b]]});
  assert.ok(apart(tied.get(a), tied.get(b)) < apart(loose.get(a), loose.get(b)));
  assert.deepEqual(place(nodes, [], {reach: side, pull: [[a, b], [b, a], [a, b]]}), tied);
});

test('neighbors from elsewhere are outside and apart', () => {
  const side = reach(25), taken = new Set();
  const places = Array.from({length: 120}, (_, i) => outside(`home_files/n${i}`, taken, side));
  assert.equal(taken.size, 120);
  for (const p of places) assert.ok(!inside(p, side), `${p.x}, ${p.y}`);
  assert.equal(new Set(places.map(p => `${p.x.toFixed(6)} ${p.y.toFixed(6)}`)).size, 120);
  // Three rounds: 48, 48 and the rest, each a tenth of the side farther out.
  const out = p => Number((Math.max(Math.abs(p.x), Math.abs(p.y)) / side).toFixed(6));
  assert.deepEqual([out(places[0]), out(places[47]), out(places[48]), out(places[95]), out(places[96])],
    [1.15, 1.15, 1.25, 1.25, 1.35]);
});

test('a neighbor takes the slot its id names, or the next free one', () => {
  // 100 is half the side of the slots, so a slot is 100/6 long, and slot 0 is the lower left corner.
  const side = 100 / 1.15;
  const slot = i => {
    const along = (i % 12) * 100 / 6 - 100;
    return [[along, -100], [100, along], [-along, 100], [-100, -along]][Math.floor(i / 12)];
  };
  const near = (p, q) => Math.abs(p.x - q[0]) < 1e-6 && Math.abs(p.y - q[1]) < 1e-6;
  // FNV-1a of 'a' is 0xe40c292c, which is 28 modulo 48.
  const taken = new Set();
  const first = outside('a', taken, side);
  assert.ok(near(first, slot(28)), JSON.stringify(first));
  assert.deepEqual([...taken], [28]);
  assert.ok(near(outside('a', taken, side), slot(29)));
  // Past the last slot it goes round to the first.
  const full = new Set(Array.from({length: 20}, (_, i) => 28 + i));
  assert.ok(near(outside('a', full, side), slot(0)));
});

// The time of this process and not of the clock: many builds share one machine, and a wait for the
// processor is not the work of the layout.
test('600 nodes take under two seconds', t => {
  const nodes = [...many(100, 'd', 'folder'), ...many(500, 'e')];
  const start = process.cpuUsage();
  const places = place(nodes, [], {reach: reach(600)});
  const spent = process.cpuUsage(start);
  const seconds = (spent.user + spent.system) / 1e6;
  t.diagnostic(`${seconds.toFixed(3)} s of CPU`);
  assert.equal(places.size, 600);
  assert.ok(seconds < 2, `${seconds}`);
  assert.ok(gap(settle(nodes, places)) >= 0, `${gap(settle(nodes, places))}`);
});
