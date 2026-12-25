const test = require('node:test');
const assert = require('node:assert/strict');
const M = require('../map-model.js');
const {Held, words} = M;

// Small literal replies, with the field names of graph_overview and graph_around.
let serial = 0;
const name = id => id === 'top' ? 'laptop_kb' : `name of ${id}`;
const sub = (id, more = {}) => ({id, kind: 'folder', name: name(id), counts: {files: 3}, ...more});
const mapped = (id, more = {}) => ({id, kind: 'file', name: name(id), state: 'mapped', route: 'document', ...more});
const symbol = id => ({id, kind: 'symbol', name: name(id), symbol_kind: 'function', line: 7});
const rows = n => Array.from({length: n}, () => sub(`home_folders/n${++serial}`));

function group(id, children, {parent, place = parent ? [parent] : [], total = children.length, more = null, groups = {}, ...rest} = {}) {
  const names = Object.fromEntries(place.map(p => [p, {name: name(p)}]));
  return {database: 'laptop_kb', grouping: 'map', summary: {revision: 43, computed_at: '2026-12-24T18:03:11Z', stale: false},
    group: {id, kind: 'folder', name: name(id), place, counts: {files: 9}}, groups: {...names, ...groups},
    children, children_total: total, order: 'folders, then files, each by name', more, ...rest};
}
const folder = (id, n, options = {}) => group(id, rows(n), {more: `after ${id}`, ...options});
// The rows of one more page. It names no group, since any open level may take it.
const page = (n, more = `cursor ${++serial}`) => ({children: rows(n), children_total: 1000, more});

const FILE = 'home_files/c9', OTHER = 'home_files/d2', SRC = 'home_folders/src';
const GROUPS = {top: {name: 'laptop_kb'}, [SRC]: {name: 'src'},
  [FILE]: {name: 'dispatch.rs', reading: 'codebase_files/c9'}, [OTHER]: {name: 'service.rs', reading: 'codebase_files/d2'}};
const here = (id, links = 0) => ({id, label: name(id), depth: 1, links, place: ['top', SRC, FILE]});
const there = (id, links = 0) => ({id, label: name(id), depth: 1, links, place: ['top', SRC, OTHER]});
const calls = (key, from, to) => ({id: `codebase_calls_edges/${key}`, from, to, relation: 'codebase_calls_edges'});
const around = (id, nodes, edges, {relations = [{relation: 'codebase_calls_edges', direction: 'inbound', total: edges.length, returned: edges.length}], more = null} = {}) =>
  ({node: {id, label: name(id), fields: {}, place: ['top', SRC, FILE]}, relations, nodes, edges, groups: GROUPS,
    order: 'depth, then relation, then edge key', more, unexpanded: []});
const codeFile = (children, options = {}) => group(FILE, children, {place: ['top', SRC], ...options});

// The sum from outside: it uses nothing of `Held` but the levels themselves.
const sum = held => held.levels.reduce((n, level) => n + (level.forgotten ? 0 : [...level.nodes.values()].length + level.rim.length), 0);
// All that a refused call must leave as it was.
const picture = held => structuredClone(held.levels.map(l => ({...l})));
function refused(held, call, answer) {
  const before = picture(held), {count, peak} = held;
  assert.equal(call(), answer);
  assert.deepEqual(picture(held), before);
  assert.deepEqual([held.count, held.peak], [count, peak]);
}
function within(held, limit = 600) {
  assert.equal(held.count, sum(held));
  assert.ok(held.count <= limit, `${held.count} over ${limit}`);
  assert.ok(held.peak <= limit && held.peak >= held.count);
}
const line = (level, a, b) => [...level.lines.values()].find(l => (l.a === a && l.b === b) || (l.a === b && l.b === a));

test('a node belongs where its place says', () => {
  const cases = [
    [{id: 'home_folders/root', place: []}, {group: 'top', select: null}],
    [{id: 'home_folders/a1', place: ['top', SRC]}, {group: SRC, select: 'home_folders/a1'}],
    [{id: FILE, place: ['top', SRC]}, {group: SRC, select: FILE}],
    [{id: 'home_files/x', place: ['top']}, {group: 'top', select: 'home_files/x'}],
    [{id: 'codebase_symbols/s', place: ['top', SRC, FILE]}, {group: FILE, select: 'codebase_symbols/s'}],
    [{id: 'documents/d', place: ['top', SRC, FILE]}, {group: SRC, select: FILE}],
    [{id: 'codebase_files/c9', place: ['top', SRC, FILE]}, {group: SRC, select: FILE}],
    [{id: 'chunks/p', place: ['top', SRC, FILE]}, {group: SRC, select: FILE}],
    [{id: 'figures/f', place: ['top', FILE]}, {group: 'top', select: FILE}],
    [{id: 'notes_nodes/n', place: ['top', 'notes_nodes']}, {group: 'notes_nodes', select: 'notes_nodes/n'}],
    [{id: 'chunks/p', place: ['top', 'documents'], fields: {parent_key: 'd'}}, {group: 'documents', select: 'documents/d'}],
    [{id: 'codebase_symbols/s', place: ['top', 'codebase_files'], fields: {file_key: 'c'}}, {group: 'codebase_files', select: 'codebase_files/c'}],
    [{id: 'chunks/p', place: ['top', 'documents']}, {group: 'documents', select: null}],
    [{id: 'home_files/lost', place: null}, null],
  ];
  for (const [node, expected] of cases) assert.deepEqual(M.target(node, GROUPS), expected, node.id);
});

test('what opens', () => {
  const read = reading => mapped(FILE, {state: 'current', reading});
  const cases = [
    [sub('home_folders/a'), true], [sub('home_folders/a', {closed: 'a key store'}), false],
    [{id: 'notes_nodes', kind: 'collection', name: 'notes_nodes', counts: {rows: 2}}, true],
    [read('codebase_files/c9'), true], [read('documents/c9'), false], [mapped(FILE), false],
    [symbol('codebase_symbols/s'), false],
  ];
  for (const [child, expected] of cases) assert.equal(M.opens(child), expected);
  // The same answer for the node that the page made of the child.
  const level = new Held().enter(group('top', cases.map(([child], i) => ({...child, id: `${child.id}${i}`}))));
  assert.deepEqual([...level.nodes.values()].map(M.opens), cases.map(c => c[1]));
});

test('a file and its reading are one node, and the row is the reading', () => {
  const child = mapped(FILE, {state: 'current', reading: 'codebase_files/c9'});
  assert.equal(M.rowOf(child), 'codebase_files/c9');
  assert.equal(M.rowOf(mapped(FILE)), FILE);
  const node = new Held().enter(group('top', [child])).nodes.get(FILE);
  assert.equal(node.row, 'codebase_files/c9');
  assert.equal(M.rowOf(node), 'codebase_files/c9');
});

test('sizes and rings follow the counts', () => {
  assert.equal(M.radius(sub('home_folders/a', {counts: {files: 0}})), 8);
  assert.equal(M.radius(sub('home_folders/a', {counts: {files: 1023}})), 20.5);
  assert.equal(M.radius(sub('home_folders/a', {counts: {files: 1e9}})), 28);
  assert.equal(M.radius({id: 'c', kind: 'folder', name: 'c', closed: 'a key store'}), 8);
  assert.equal(M.radius({id: 'notes', kind: 'collection', counts: {rows: 1023}}), 20.5);
  assert.equal(M.radius(mapped(FILE, {state: 'current', reading: 'documents/c9'})), 7);
  assert.equal(M.radius(mapped(FILE)), 3);
  assert.equal(M.radius(symbol('codebase_symbols/s')), 6);
  assert.equal(M.radius({id: 'notes/1', kind: 'row'}), 6);
  assert.deepEqual(M.ring({files: 8, state: {mapped: 4, current: 2, drifted: 1, gone: 1}}),
    [{state: 'read', share: 0.25}, {state: 'drifted', share: 0.125}, {state: 'mapped', share: 0.5}, {state: 'gone', share: 0.125}]);
  assert.deepEqual(M.ring({files: 2, state: {mapped: 2, current: 0, drifted: 0, gone: 0}}), [{state: 'mapped', share: 1}]);
  assert.deepEqual(M.ring({files: 0, state: {mapped: 0, current: 0, drifted: 0, gone: 0}}), []);
  assert.deepEqual(M.ring(null), []);
});

test('a dive keeps the level above as it was', () => {
  const held = new Held();
  const top = held.enter(group('top', [sub('a'), sub('b')]));
  const nodes = [...top.nodes.values()];
  nodes.forEach((n, i) => { n.x = i + 1; n.y = -i; });
  top.camera = {x: 0.5, ratio: 2};
  const a = held.enter(group('a', [mapped(FILE)], {parent: 'top'}));
  assert.equal(held.open, a);
  assert.deepEqual(a.place, [{id: 'top', name: 'laptop_kb'}]);
  within(held);
  assert.equal(held.up('top'), top);
  assert.equal(held.open, top);
  assert.deepEqual(top.camera, {x: 0.5, ratio: 2});
  const after = [...top.nodes.values()];
  assert.equal(after.length, 2);
  after.forEach((n, i) => { assert.equal(n, nodes[i]); assert.deepEqual([n.x, n.y], [i + 1, -i]); });
  within(held);
  refused(held, () => held.up('nowhere'), null);
});

test('a sideways move keeps the parent and drops the sibling', () => {
  const held = new Held();
  const top = held.enter(group('top', [sub('a'), sub('b')]));
  held.enter(group('a', [mapped(FILE)], {parent: 'top'}));
  held.enter(group('b', [mapped(OTHER)], {parent: 'top'}));
  assert.deepEqual(held.levels.map(l => l.id), ['top', 'b']);
  assert.equal(held.levels[0], top);
  within(held);
});

test('a jump leaves names in the crumbs and no nodes', () => {
  const held = new Held();
  held.enter(folder('top', 100, {total: 1000}));
  held.enter(folder('a', 50, {parent: 'top'}));
  held.enter(group('z', [mapped(FILE)], {place: ['top', 'x', 'y']}));
  const forgotten = id => ({id, name: name(id), start: null, pages: 1, forgotten: true});
  assert.deepEqual(held.levels.slice(0, 3), ['top', 'x', 'y'].map(forgotten));
  assert.equal(held.levels[3].id, 'z');
  assert.equal(held.count, 1);
  within(held);
  assert.deepEqual(held.up('y'), forgotten('y'));
  assert.equal(held.open, null);
  // Read again, the level takes the place of its Forgotten.
  held.enter(group('y', [sub('z')], {place: ['top', 'x']}));
  assert.deepEqual(held.levels.map(l => l.id), ['top', 'x', 'y']);
  assert.equal(held.open.id, 'y');
});

test('the rim takes linked groups first and stops at 24', () => {
  const two = n => String(n).padStart(2, '0');
  const siblings = Array.from({length: 30}, (_, i) => sub(`s${two(i)}`)).reverse();
  const parent = [...siblings, mapped('home_files/doc', {state: 'current', reading: 'documents/doc'}), sub('shut', {closed: 'a key store'})];
  const beside = [{group: 's28', relation: 'r1', count: 5}, {group: 's29', relation: 'r1', count: 4},
    {group: 's29', relation: 'r2', count: 3}, {group: 'home_files/doc', relation: 'r1', count: 99}, {group: 's00', relation: 'r1', count: 50}];
  const inside = options => group('s00', [], {parent: 'top', beside, links_out: 340, groups: {s28: {name: name('s28')}, s29: {name: name('s29')}}, ...options});
  const held = new Held();
  held.enter(group('top', parent));
  const level = held.enter(inside());
  assert.equal(level.rim.length, 24);
  assert.deepEqual(level.rim.slice(0, 3), [{id: 's29', name: name('s29'), links: 7}, {id: 's28', name: name('s28'), links: 5}, {id: 's01', name: name('s01'), links: 0}]);
  assert.deepEqual(level.rim.slice(2).map(r => r.id), Array.from({length: 22}, (_, i) => `s${two(i + 1)}`));
  assert.equal(level.linksOut, 340);
  within(held);
  // After a jump the parent is not held, so only the linked groups are known.
  const jumped = new Held().enter(inside());
  assert.deepEqual(jumped.rim.map(r => r.id), ['home_files/doc', 's29', 's28']);
});

test('the limit holds over all levels', () => {
  const held = new Held();
  held.enter(folder('top', 100, {total: 1000}));
  for (let i = 0; i < 3; i++) assert.equal(held.addPage(page(100)), true);
  held.enter(folder('a', 100, {parent: 'top', total: 1000}));
  assert.ok(!held.levels[0].forgotten);
  assert.equal(held.count, 401 + 101 + 24);
  assert.equal(held.addPage(page(100)), true);          // the top is forgotten to make room
  assert.deepEqual(held.levels[0], {id: 'top', name: 'laptop_kb', start: null, pages: 4, forgotten: true});
  for (let i = 0; i < 3; i++) held.addPage(page(100));
  const before = held.count;
  assert.equal(held.addPage(page(100)), false);
  assert.equal(held.count, before);
  assert.ok(held.peak <= 600);
  within(held);
});

test('no way in passes the limit', () => {
  // One place is left: 599 rows and no "more" node.
  const nearly = () => { const held = new Held(); held.enter(group('top', rows(599))); return held; };
  const two = [sub('home_folders/p'), sub('home_folders/q')];
  const member = id => ({id, label: name(id), place: ['top'], links: 0, depth: 1});
  const reply = nodes => ({...around('x', nodes, [], {relations: []}), groups: {}});
  const row = held => [...held.open.nodes.keys()][0];

  let held = nearly();
  refused(held, () => held.addPage({children: two, children_total: 601, more: null}), false);
  refused(held, () => held.addPage({children: two.slice(0, 1), children_total: 700, more: 'c'}), false);   // the "more" node counts
  assert.equal(held.addPage({children: two.slice(0, 1), children_total: 600, more: null}), true);
  assert.equal(held.count, 600);
  refused(held, () => held.addMember(member('home_folders/r'), {}), null);
  refused(held, () => held.addAround(row(held), reply([member('home_folders/r')])), null);
  refused(held, () => held.replaceWith({children: rows(601), children_total: 9000, more: null}, 'c'), false);

  held = nearly();
  refused(held, () => held.addAround(row(held), reply([member('home_folders/r'), member('home_folders/t')])), null);
  assert.equal(held.addMember(member('home_folders/r'), {}).id, 'home_folders/r');
  within(held);

  // A reply that is too long by itself, by a jump, a dive and a sideways move.
  held = new Held();
  held.enter(group('top', [sub('a'), sub('b')]));
  for (const place of [['far'], ['top']]) refused(held, () => held.enter(group('b', rows(601), {place})), null);
  held.enter(group('a', [], {parent: 'top'}));
  refused(held, () => held.enter(group('b', rows(601), {parent: 'top'})), null);
  assert.equal(held.open.id, 'a');
  // The rim counts too: 590 rows fit alone and not with 24 beside them.
  held = new Held();
  held.enter(group('top', rows(30)));
  refused(held, () => held.enter(group('a', rows(590), {parent: 'top'})), null);

  // Repeated ids are one node, in one reply and over two.
  held = new Held();
  held.enter(group('top', Array(700).fill(sub('home_folders/p'))));
  assert.equal(held.count, 1);
  assert.equal(held.addPage({children: [...two, ...two], children_total: 2, more: null}), true);
  assert.equal(held.count, 2);

  // A limit smaller than one level, and one larger than the page may have.
  held = new Held(10);
  refused(held, () => held.enter(group('top', rows(11))), null);
  assert.equal(held.enter(group('top', rows(10))).nodes.size, 10);
  within(held, 10);
  for (const [limit, n] of [[NaN, 1], [5000, 601]]) {
    held = new Held(limit);
    refused(held, () => held.enter(group('top', rows(n))), null);
  }
});

test('a page that is empty refuses every add', () => {
  const held = new Held();
  assert.equal(held.open, null);
  refused(held, () => held.addPage(page(1)), false);
  refused(held, () => held.replaceWith(page(1), null), false);
  refused(held, () => held.addAround('x', around('x', [], [])), null);
  refused(held, () => held.addMember(here('codebase_symbols/a'), GROUPS), null);
});

test('nothing is forgotten when it would not help', () => {
  const held = new Held();
  const ids = Array.from({length: 560}, (_, i) => symbol(`codebase_symbols/s${i}`));
  held.enter(group(SRC, [mapped(FILE, {state: 'current', reading: 'codebase_files/c9'}), ...Array.from({length: 29}, (_, i) => mapped(`home_files/m${i}`))], {parent: 'top'}));
  held.enter(codeFile(ids));
  assert.equal(held.count, 590);
  const fifty = Array.from({length: 50}, (_, i) => there(`codebase_symbols/t${i}`));
  refused(held, () => held.addAround('codebase_symbols/s0', around('codebase_symbols/s0', fifty, [])), null);
  assert.ok(!held.levels.at(-2).forgotten);
  // `fits` counts the room that forgetting would make, and makes none.
  assert.equal(held.fits(40), true);
  assert.equal(held.fits(41), false);
  assert.ok(!held.levels.at(-2).forgotten);
  assert.equal(held.addAround('codebase_symbols/s0', around('codebase_symbols/s0', fifty.slice(0, 40), [])).nodes, 40);
  assert.ok(held.levels.at(-2).forgotten);
  assert.equal(held.count, 600);
  within(held);
});

test('only as many levels are forgotten as are needed, from the top down', () => {
  const held = new Held();
  held.enter(group('top', [...rows(199), mapped(FILE)]));
  held.enter(group('a', [mapped(FILE), ...rows(149)], {parent: 'top'}));     // 24 on the rim
  held.enter(group('b', [mapped(FILE), ...rows(149)], {place: ['top', 'a']}));
  assert.equal(held.count, 200 + 174 + 174);
  assert.equal(held.addPage({children: rows(100), children_total: 250, more: null}), true);
  assert.deepEqual(held.levels.map(l => !!l.forgotten), [true, false, false]);
  within(held);
});

test('an expansion that does not fit changes nothing', () => {
  const held = new Held(4);
  held.enter(codeFile([symbol('codebase_symbols/a'), symbol('codebase_symbols/b')]));
  const nodes = [here('codebase_symbols/c', 3), there('codebase_symbols/d', 3), there('codebase_symbols/e', 3)];
  const edges = nodes.map((n, i) => calls(i, n.id, 'codebase_symbols/a'));
  refused(held, () => held.addAround('codebase_symbols/a', around('codebase_symbols/a', nodes, edges)), null);
  assert.equal(held.open.lines.size, 0);
  // A node that is not on the page has nothing to be joined to.
  refused(held, () => held.addAround('codebase_symbols/z', around('codebase_symbols/z', nodes.slice(0, 1), [])), null);
});

test('an expansion joins members and puts the rest elsewhere', () => {
  const held = new Held();
  const level = held.enter(codeFile([symbol('codebase_symbols/a'), symbol('codebase_symbols/b')]));
  const kept = [...level.nodes.values()];
  const reading = {id: 'codebase_files/d2', label: 'crates/src/service.rs', depth: 1, links: 2, place: ['top', SRC, OTHER]};
  const reply = around('codebase_symbols/a',
    [here('codebase_symbols/b'), here('codebase_symbols/c'), there('codebase_symbols/d'), reading,
      {id: 'notes/n', label: 'Tier rules', depth: 1, links: 1, place: null}, {id: 'codebase_symbols/gone', depth: 1, missing: true}],
    [calls(1, 'codebase_symbols/b', 'codebase_symbols/a'), calls(2, 'codebase_files/d2', 'codebase_symbols/a'), calls(3, 'codebase_symbols/gone', 'codebase_symbols/a')],
    {more: 'next', relations: [{relation: 'codebase_calls_edges', direction: 'inbound', total: 9, returned: 3}, {relation: 'cites', unindexed: true}]});
  assert.deepEqual(held.addAround('codebase_symbols/a', reply), {nodes: 4, gone: 1, unindexed: ['cites'], more: 'next'});
  assert.deepEqual([...level.nodes.values()].map(n => [n.id, n.elsewhere]), [['codebase_symbols/a', null], ['codebase_symbols/b', null],
    ['codebase_symbols/c', null], ['codebase_symbols/d', 'service.rs'], [OTHER, 'src'], ['notes/n', '']]);
  kept.forEach(n => assert.equal(level.nodes.get(n.id), n));
  const file = level.nodes.get(OTHER);
  assert.deepEqual([file.row, file.name, file.kind], ['codebase_files/d2', 'service.rs', 'file']);
  assert.equal(M.opens(file), false);                     // a double-click there is a jump
  assert.equal(line(level, OTHER, 'codebase_symbols/a').count, 1);
  assert.equal(level.lines.size, 2);
  // The same reply again adds nothing.
  assert.equal(held.addAround('codebase_symbols/a', reply).nodes, 0);
  assert.equal(line(level, OTHER, 'codebase_symbols/a').count, 1);
  within(held);
});

test('a jumped-to node joins its group, and its page takes it over', () => {
  const held = new Held();
  const level = held.enter(group(SRC, [mapped('home_files/1')], {parent: 'top', total: 3, more: 'c1'}));
  const node = {id: 'codebase_files/c9', label: 'crates/src/dispatch.rs', fields: {}, place: ['top', SRC, FILE]};
  const added = held.addMember(node, GROUPS);
  assert.deepEqual([added.id, added.row, added.name, added.elsewhere], [FILE, 'codebase_files/c9', 'dispatch.rs', null]);
  assert.equal(held.addMember(node, GROUPS), added);
  assert.deepEqual([...level.nodes.values()].map(n => n.kind), ['file', 'file', 'more']);
  added.x = 5;
  refused(held, () => held.addMember({...node, id: 'codebase_symbols/s'}, GROUPS), null);   // it belongs inside the file
  refused(held, () => held.addMember({...node, place: null}, GROUPS), null);
  held.addPage({children: [mapped('home_files/2'), mapped(FILE, {state: 'drifted', reading: 'codebase_files/c9'})], children_total: 3, more: null});
  assert.equal(level.nodes.get(FILE), added);
  assert.deepEqual([added.x, added.state], [5, 'drifted']);
  assert.deepEqual([...level.nodes.keys()], ['home_files/1', 'home_files/2', FILE]);
  within(held);
});

test('the more node says how many rows are past the page', () => {
  const held = new Held();
  const level = held.enter(group('top', rows(100), {total: 1234, more: 'c1'}));
  const more = () => [...level.nodes.values()].filter(n => n.kind === 'more').map(n => n.name);
  assert.deepEqual(more(), ['1,134 more']);
  held.addPage({children: rows(100), children_total: 1234, more: 'c2'});
  assert.deepEqual(more(), ['1,034 more']);
  assert.equal([...level.nodes.values()].at(-1).kind, 'more');
  assert.deepEqual([level.total, level.more, level.pages], [1234, 'c2', 2]);
  held.replaceWith({children: rows(100), children_total: 1234, more: 'c3'}, 'c2');
  assert.deepEqual(more(), ['934 more']);
  held.replaceWith({children: rows(100), children_total: 1234, more: 'c1'}, null);
  assert.deepEqual(more(), ['1,134 more']);
  held.addPage({children: rows(1), more: 'c2'});
  assert.deepEqual(more(), ['More']);
  held.addPage({children: rows(1), children_total: 102, more: null});
  assert.deepEqual(more(), []);
});

test('the more node stays where it is when others are added', () => {
  const held = new Held(), a = 'codebase_symbols/a';
  const level = held.enter(codeFile([symbol(a)], {total: 9, more: 'c1'}));
  const more = () => { const n = [...level.nodes.values()].find(m => m.kind === 'more'); return [n.x, n.y]; };
  Object.assign([...level.nodes.values()].at(-1), {x: 3, y: 4});
  held.addAround(a, around(a, [there('codebase_symbols/d')], []));
  assert.deepEqual(more(), [3, 4]);
  held.addMember({...here('codebase_symbols/e'), fields: {}}, GROUPS);
  assert.deepEqual(more(), [3, 4]);
  held.addPage({children: [symbol('codebase_symbols/f')], children_total: 9, more: 'c2'});
  assert.deepEqual(more(), [3, 4]);
});

test('a next page alone keeps its start', () => {
  const held = new Held(200);
  held.enter(folder('top', 100, {total: 1000}));
  const level = held.open, first = [...level.nodes.keys()][0];
  assert.equal(held.addPage(page(100)), false);
  assert.equal(held.replaceWith(page(90, 'cursor 2'), 'after top'), true);
  assert.equal(held.open, level);
  assert.equal(level.nodes.has(first), false);
  assert.deepEqual([level.nodes.size, level.start, level.more, level.pages], [91, 'after top', 'cursor 2', 1]);
  held.enter(folder('a', 100, {parent: 'top'}));
  const forgotten = {id: 'top', name: 'laptop_kb', start: 'after top', pages: 1, forgotten: true};
  assert.deepEqual(held.levels[0], forgotten);
  within(held, 200);
  // Read again from that cursor, the level knows where it starts and what is left.
  assert.deepEqual(held.up('top'), forgotten);
  const again = held.enter({...folder('top', 90, {total: 1000}), more: 'cursor 2'});
  assert.equal(again.start, 'after top');
  assert.equal([...again.nodes.values()].at(-1).name, '810 more');
});

test('two relations and two directions are one line', () => {
  const links = [{from: 'a', to: 'b', relation: 'imports', count: 57}, {from: 'b', to: 'a', relation: 'imports', count: 2}, {from: 'a', to: 'b', relation: 'calls', count: 3}];
  const held = new Held(), level = held.enter(group('top', [sub('a'), sub('b')], {links}));
  assert.equal(level.lines.size, 1);
  const [drawn] = level.lines.values();
  assert.equal(drawn.count, 62);
  assert.deepEqual(drawn.relations, links.map(l => ({...l, rows: []})));
  // A folder's page repeats the counts of the whole folder. They are not added up.
  held.addPage({children: [sub('c')], children_total: 3, more: null, links});
  assert.equal(line(level, 'a', 'b').count, 62);
});

test('an edge joins the counted line', () => {
  const [a, b] = ['codebase_symbols/a', 'codebase_symbols/b'];
  const held = new Held(), level = held.enter(codeFile([symbol(a), symbol(b)], {links: [{from: a, to: b, relation: 'codebase_calls_edges', count: 2}]}));
  held.addAround(a, around(a, [here(b)], [calls(1, a, b)]));
  assert.equal(level.lines.size, 1);
  assert.equal(line(level, a, b).count, 2);
  assert.deepEqual(line(level, a, b).relations[0].rows, ['codebase_calls_edges/1']);
  held.addAround(a, around(a, [here(b)], [calls(2, a, b), calls(3, a, b)]));
  assert.equal(line(level, a, b).count, 3);
});

test('an end that is not here is a note', () => {
  const links = [{from: 'a', to: 'c', relation: 'imports', count: 9}, {from: 'a', to: 'b', relation: 'imports', count: 1}];
  const held = new Held(), level = held.enter(group('top', [sub('a'), sub('b')], {links, total: 3, more: 'c1'}));
  assert.equal(level.lines.size, 1);
  assert.deepEqual(level.notes, ['1 link counts have no line here.']);
  held.addPage({children: [sub('c')], children_total: 3, more: null, links_partial: true});
  assert.equal(level.lines.size, 2);
  assert.deepEqual(level.notes, ['Some rows have more than 200 links. Not all are drawn.']);
});

test('a link to the folder itself is a note', () => {
  const links = [{from: 'a', to: 'f', relation: 'cites', count: 1200}, {from: 'f', to: 'a', relation: 'cites', count: 34}];
  const level = new Held().enter(group('f', [sub('a')], {parent: 'top', links}));
  assert.equal(level.lines.size, 0);
  assert.deepEqual(level.notes, ['1,234 links end at this folder itself.']);
});

test('a relation of many groups joins each pair', () => {
  const box = id => ({id, kind: 'collection', name: id, counts: {rows: 1}});
  const links = [{relation: 'r', from_groups: ['a', 'b'], to_groups: ['b', 'c'], count: 4}, {relation: 's', from_groups: ['a'], to_groups: ['a'], count: 2},
    {relation: 't', from_groups: ['a', 'b'], to_groups: ['a', 'b'], count: 10}];
  const level = new Held().enter({...group('top', [box('a'), box('b'), box('c')], {links}), grouping: 'collection'});
  assert.deepEqual([...level.lines.values()].map(l => [l.a, l.b, l.count]), [['a', 'b', 14], ['a', 'c', 4], ['b', 'c', 4]]);
  assert.deepEqual(level.notes, []);
});

test('a badge counts what is not on the page', () => {
  const [a, b, c, d, e] = ['a', 'b', 'c', 'd', 'e'].map(k => `codebase_symbols/${k}`);
  const held = new Held(), level = held.enter(codeFile([symbol(a), symbol(b)]));
  const badge = id => { const n = level.nodes.get(id); return [n.badge, n.least]; };
  const relations = [{relation: 'codebase_calls_edges', direction: 'inbound', total: 4, returned: 2}, {relation: 'x', direction: 'outbound', total: 1, returned: 0}];
  held.addAround(a, around(a, [here(c, 13), there(d, 1)], [calls(1, c, a), calls(2, d, a)], {relations}));
  assert.deepEqual([a, b, c, d].map(badge), [[3, false], [null, false], [12, false], [null, false]]);
  held.addAround(a, around(a, [there(e, 100)], [calls(3, e, a), calls(4, e, c)], {relations}));
  assert.deepEqual([a, c, e].map(badge), [[2, false], [11, false], [98, true]]);
  assert.equal(words.badge(...badge(e)), '(100 or more links)');
});

test('a passage is shown by its file and does not change the file\'s badge', () => {
  const own = {id: 'codebase_files/d2', label: 'service.rs', depth: 1, links: 5, place: ['top', SRC, OTHER]};
  const passage = {id: 'codebase_chunks/p', label: 'p', depth: 1, links: 80, place: ['top', SRC, OTHER]};
  const a = 'codebase_symbols/a';
  const held = new Held(), level = held.enter(codeFile([symbol(a)]));
  const answer = held.addAround(a, around(a, [own, passage], [calls(1, own.id, a), calls(2, passage.id, a)]));
  assert.equal(answer.nodes, 1);
  assert.equal(level.nodes.get(OTHER).badge, 4);
  assert.equal(line(level, OTHER, a).count, 2);
});

test('a row that poses as the more node is left out', () => {
  const posing = {id: ':more', kind: 'folder', name: 'posing', counts: {files: 1}};
  const held = new Held(), level = held.enter(group('top', rows(599), {total: 700, more: 'c1'}));
  assert.equal(held.count, 600);
  refused(held, () => held.addPage({children: [...rows(1), posing], children_total: 700, more: 'c2'}), false);
  assert.equal(held.addPage({children: [...rows(1), posing], children_total: 600, more: null}), true);
  assert.equal(level.nodes.has(':more'), false);
  within(held);
  // With a next page, the real one stands.
  const next = new Held(), open = next.enter(group('top', [...rows(2), posing], {total: 9, more: 'c1'}));
  next.addPage({children: [sub('a'), posing], children_total: 9, more: 'c2'});
  assert.deepEqual([open.nodes.get(':more').kind, open.nodes.get(':more').name], ['more', '6 more']);
  within(next);
  // Nor by an expansion or a jump, with a real one on the page or without.
  for (const more of ['c1', null]) {
    const a = 'codebase_symbols/a', page = new Held(), file = page.enter(codeFile([symbol(a)], {total: 5, more}));
    const before = file.nodes.size;
    assert.equal(page.addAround(a, around(a, [{...here(':more', 7), place: null}], [calls(1, ':more', a)])).nodes, 0);
    assert.equal(file.lines.size, 0);
    assert.equal(file.nodes.get(a).badge, 1);
    refused(page, () => page.addMember({...here(':more'), place: null}, GROUPS), null);
    assert.equal(file.nodes.size, before);
    refused(page, () => page.addAround(null, around(a, [here('codebase_symbols/b')], [])), null);
    within(page);
  }
  const odd = new Held();
  odd.enter(group(':more', [], {place: ['top'], more: 'c1'}));
  refused(odd, () => odd.addMember({id: ':more', place: ['top', ':more']}, {}), null);
});

test('a page takes over a node that stood elsewhere, and it stays the same node', () => {
  const [a, d] = ['codebase_symbols/a', 'codebase_symbols/d'];
  const held = new Held(), level = held.enter(codeFile([symbol(a)], {total: 2, more: 'c1'}));
  held.addAround(a, around(a, [there(d)], [calls(1, d, a)]));
  const node = level.nodes.get(d);
  Object.assign(node, {x: 3, y: 4});
  assert.equal(held.addPage({children: [symbol(d)], children_total: 3, more: 'c2'}), true);
  assert.equal(level.nodes.get(d), node);
  assert.deepEqual([node.elsewhere, node.x, node.y], [null, 3, 4]);
  assert.deepEqual([...level.nodes.keys()], [a, d, ':more']);
});

test('a passage or a figure is never a node of its own', () => {
  // Its own collection is open, and in the second case the collection of its document. Neither names a document.
  for (const [open, id] of [['chunks', 'chunks/p'], ['documents', 'chunks/p'], ['documents', 'figures/f']]) {
    const row = {id: `${open}/a`, kind: 'row', name: 'a'};
    const held = new Held(), level = held.enter(group(open, [row], {parent: 'top'}));
    const stray = {id, label: 'p', depth: 1, links: 4, place: ['top', open]};
    const reply = {...around(row.id, [stray], [calls(1, id, row.id)]), groups: {}};
    assert.deepEqual(held.addAround(row.id, reply), {nodes: 0, gone: 0, unindexed: [], more: null});
    assert.deepEqual([...level.nodes.keys()], [row.id]);
    assert.equal(level.lines.size, 0);
    assert.equal(level.nodes.get(row.id).badge, 1);        // the link is still not on the page
    refused(held, () => held.addMember(stray, {}), null);
  }
  // With the field, its document stands for it.
  const held = new Held(), level = held.enter(group('documents', [{id: 'documents/a', kind: 'row', name: 'a'}], {parent: 'top'}));
  const passage = {id: 'chunks/p', label: 'p', depth: 1, links: 4, place: ['top', 'documents'], fields: {parent_key: 'd'}};
  held.addAround('documents/a', {...around('documents/a', [passage], [calls(1, 'chunks/p', 'documents/a')]), groups: {}});
  assert.equal(level.nodes.get('documents/d').kind, 'row');
  assert.equal(line(level, 'documents/a', 'documents/d').count, 1);
  assert.equal(held.addMember(passage, {}), level.nodes.get('documents/d'));
});

test('the larger number is taken for each relation, and then added up', () => {
  const [a, b] = ['codebase_symbols/a', 'codebase_symbols/b'];
  const held = new Held(), level = held.enter(codeFile([symbol(a), symbol(b)], {links: [{from: a, to: b, relation: 'calls', count: 5}]}));
  held.addAround(a, around(a, [here(b)], [1, 2].map(k => ({id: `uses/${k}`, from: a, to: b, relation: 'uses'}))));
  assert.equal(line(level, a, b).count, 7);
});

test('a page alone drops the links and edges of the old rows', () => {
  const [a, b] = ['codebase_symbols/a', 'codebase_symbols/b'];
  const held = new Held(), level = held.enter(codeFile([symbol(a), symbol(b)], {links: [{from: a, to: b, relation: 'calls', count: 5}, {from: a, to: 'gone', relation: 'calls', count: 1}]}));
  held.addAround(a, around(a, [here(b, 9)], [calls(1, a, b)]));
  assert.equal(level.lines.size, 1);
  held.replaceWith({children: [symbol(a), symbol(b)], children_total: 2, more: null}, null);
  assert.equal(level.lines.size, 0);
  assert.deepEqual(level.notes, []);
  assert.equal(level.nodes.get(b).badge, null);
});

test('a badge keeps the exact total, says when it is a least, and counts a self-loop once', () => {
  const [a, b] = ['codebase_symbols/a', 'codebase_symbols/b'];
  const inbound = (total, more = {}) => ({relations: [{relation: 'codebase_calls_edges', direction: 'inbound', total, returned: 1, ...more}]});
  const held = new Held(), level = held.enter(codeFile([symbol(a), symbol(b)]));
  const badge = id => { const n = level.nodes.get(id); return [n.badge, n.least]; };
  held.addAround(a, around(a, [], [calls(1, a, a)], inbound(150)));
  assert.deepEqual(badge(a), [149, false]);
  assert.equal(level.lines.size, 0);
  held.addAround(b, around(b, [here(a, 100)], [calls(2, a, b)], inbound(10000, {total_is_least: true})));
  assert.deepEqual(badge(a), [148, false]);
  assert.deepEqual(badge(b), [9999, true]);
});

test('no group stands twice in the crumbs', () => {
  const held = new Held();
  held.enter(group('top', [sub('a')]));
  held.enter(group('a', [sub('b')], {parent: 'top'}));
  held.enter(group('b', [], {place: ['top', 'a']}));
  held.enter(group('a', [], {place: ['top', 'b']}));       // it was moved into the group that is open
  assert.deepEqual(held.levels.map(l => l.id), ['top', 'b', 'a']);
});

test('a next page keeps the summary and the counts of the first', () => {
  const held = new Held(), level = held.enter(folder('top', 2, {total: 9}));
  const {summary, counts} = level;
  assert.equal(held.addPage({...folder('top', 2, {total: 9}), summary: {revision: 44, stale: false}, more: null}), true);
  assert.equal(level.summary, summary);
  assert.equal(level.summary.revision, 43);
  assert.equal(level.counts, counts);
});

test('the rim shows the whole name that the parent knows', () => {
  const whole = 'n'.repeat(200), held = new Held();
  held.enter(group('top', [sub('a'), sub('b', {name: whole})]));
  const level = held.enter(group('a', [], {parent: 'top', beside: [{group: 'b', relation: 'r', count: 1}], groups: {b: {name: whole.slice(0, 64)}}}));
  assert.deepEqual(level.rim, [{id: 'b', name: whole, links: 1}]);
});

test('a bad reply throws before anything changed', () => {
  const a = 'codebase_symbols/a';
  const held = new Held();
  held.enter(codeFile([symbol(a)], {total: 5, more: 'c1'}));
  const throws = call => refused(held, () => { assert.throws(call, TypeError); return 'thrown'; }, 'thrown');
  const next = more => ({children: [symbol('codebase_symbols/z')], children_total: 5, more: 'c2', ...more});
  for (const bad of [{links: [null]}, {links: 7}, {links: [{relation: 'r', from_groups: 7, to_groups: ['a'], count: 1}]}, {children: [null]}]) {
    throws(() => held.addPage(next(bad)));
    throws(() => held.replaceWith(next(bad), 'c1'));
    throws(() => held.enter(codeFile([], bad)));
  }
  const reply = around(a, [here('codebase_symbols/b')], [calls(1, a, 'codebase_symbols/b')], {more: 'm'});
  for (const bad of [{edges: [null]}, {edges: 7}, {relations: [null]}, {nodes: [null]}]) throws(() => held.addAround(a, {...reply, ...bad}));
});

test('a collection may have the name of a built-in', () => {
  const held = new Held(), level = held.enter(group('constructor', [{id: 'constructor/1', kind: 'row', name: 'one'}], {parent: 'top'}));
  const row = (id, place) => ({id, label: 'two', depth: 1, links: 0, place});
  held.addAround('constructor/1', {...around('constructor/1', [row('constructor/2', ['top', 'constructor']), row('notes/1', ['top', 'notes'])], []), groups: {}});
  assert.equal(level.nodes.get('constructor/2').kind, 'row');
  assert.equal(level.nodes.get('notes/1').elsewhere, 'notes');
  assert.equal(new Held().enter({...group('x', [], {place: ['constructor']}), groups: {}}).place[0].name, 'constructor');
});

test('the count and the peak follow every step', () => {
  const held = new Held();
  held.enter(folder('top', 100, {total: 1000}));
  within(held);
  held.addPage(page(100));
  within(held);
  held.enter(folder('a', 100, {parent: 'top', total: 1000}));
  within(held);
  const peak = held.count;
  assert.equal(peak, 201 + 101 + 24);
  held.replaceWith(page(5, null), 'x');
  within(held);
  held.up('top');
  within(held);
  assert.deepEqual([held.count, held.peak], [201, peak]);
});

test('the texts are the table\'s', () => {
  process.env.TZ = 'Etc/GMT-2';                             // two hours ahead of UTC, so a UTC time would show
  const expected = {
    files: [[41612], '41,612 files'], read: [[3480], '3,480 read'], drifted: [[12], '12 drifted'],
    symbols: [[1000], '1,000 symbols'], rows: [[1234567], '1,234,567 rows'], collections: [[7], '7 collections'],
    counted: [['2026-12-24T16:03:11Z'], 'Counted 2026-12-24 18:03'],
    countedStale: [['2026-12-24T16:03:11Z'], 'Counted 2026-12-24 18:03. Changes since then are not in the counts yet.'],
    linksElsewhere: [[1340], 'Links to elsewhere: 1,340'],
    folderRow: [[2114, 86], '2,114 files, 86 read'], closedRow: [['a key store'], 'closed: a key store'],
    symbolRow: [['function', 1248], 'function, line 1,248'], elsewhereRow: [['service.rs'], 'in service.rs'],
    more: [[1134], '1,134 more'], hidden: [[1200], '1,200 hidden'], opening: [['src'], 'Opening src...'],
    added: [[50], '50 nodes added.'], goneRows: [[1], '1 linked rows are gone.'],
    unindexed: [['cites'], 'cites was not read. Its index is missing.'],
    ownLinks: [[1200], '1,200 links end at this folder itself.'], noLine: [[1200], '1,200 link counts have no line here.'],
    partial: [[], 'Some rows have more than 200 links. Not all are drawn.'],
    full: [[], 'This page holds at most 600 nodes. Nothing was added.'], nextOnly: [[], 'Show the next 100 only'],
    closedGroup: [['keys', 'a key store'], 'keys is closed: a key store'], goneGroup: [['src'], 'src is not there any more.'],
    badge: [[1200, false], '(+1,200)'],
  };
  assert.deepEqual(Object.keys(words).sort(), Object.keys(expected).sort());
  for (const [key, [args, text]] of Object.entries(expected)) assert.equal(words[key](...args), text, key);
  assert.equal(words.more(null), 'More');
  assert.equal(words.elsewhereRow(''), 'no place on the map');
  assert.equal(words.badge(98, true), '(100 or more links)');
});
