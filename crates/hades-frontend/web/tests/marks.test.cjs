const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const M = require('../marks.js');

const encoded = text => new TextEncoder().encode(text).length;
/** Blocks in the shape of the page's text model: in order, without a gap, with byte offsets. */
function blocksOf(...texts) {
  let at = 0;
  return texts.map(text => {
    const start = at;
    at += encoded(text);
    return {kind: 'paragraph', text, start, end: at};
  });
}
const at = (block, unit) => ({block, unit});
const FIXTURE = '\u{e9}\u{65e5}\u{1f600} the marked words, and more.';
const MIXED = ['a\u{e9}\u{1f600}b\r\n', '\u{65e5}\u{1f600}\u{1f600}\n', 'e\u{301} z'];

/** One row of the checked read. The stored offsets are wrong on purpose: only `anchor` says where the words are now. */
function mark(id, start, end, more = {}) {
  return {id, target: 'documents/d', document: 'documents/d', exact: '', start: 900, end: 901, prefix: '', suffix: '',
    content_hash: 'h', label: 'spark', palette: 'lab-notes', palette_version: 2, note: null, proposal: null,
    anchor: {result: start === null ? 'no_longer_matches' : 'in_place', start, end, target: 'documents/d', file_changed: false},
    status: 'marked', held_proposal: null, ...more};
}

// ── A selection to bytes ──

test('a selection behind wide characters gives bytes', () => {
  assert.deepEqual(M.rangeOf(blocksOf(FIXTURE), at(0, 5), at(0, 21)), {start: 10, end: 26, exact: 'the marked words'});
});

test('the bytes agree with TextEncoder', () => {
  const blocks = blocksOf(...MIXED);
  const whole = MIXED.join('');
  const places = [];
  let before = 0;
  MIXED.forEach((text, block) => {
    for (let unit = 0; unit <= text.length; unit++) {
      // Half characters have a test of their own.
      if (!/[\udc00-\udfff]/.test(text[unit] || '')) places.push({place: at(block, unit), unit: before + unit});
    }
    before += text.length;
  });
  let compared = 0;
  for (const from of places) for (const to of places) {
    const [low, high] = from.unit <= to.unit ? [from.unit, to.unit] : [to.unit, from.unit];
    const exact = whole.slice(low, high);
    const range = M.rangeOf(blocks, from.place, to.place);
    if (!exact.trim()) { assert.equal(range, null); continue; }
    assert.deepEqual(range, {start: encoded(whole.slice(0, low)), end: encoded(whole.slice(0, high)), exact});
    assert.equal(M.textAt(blocks, range.start, range.end), exact);
    compared++;
  }
  assert.ok(compared > 200, `only ${compared} pairs were compared`);
});

test('half an emoji becomes the whole one', () => {
  const blocks = blocksOf('a\u{1f600}b');
  const whole = {start: 1, end: 5, exact: '\u{1f600}'};
  assert.deepEqual(M.rangeOf(blocks, at(0, 2), at(0, 3)), whole, 'the start moves back');
  assert.deepEqual(M.rangeOf(blocks, at(0, 1), at(0, 2)), whole, 'the end moves on');
  assert.equal(M.rangeOf(blocks, at(0, 2), at(0, 2)), null, 'a caret inside it selects nothing');
});

test('a selection over two blocks keeps the line ends', () => {
  const blocks = blocksOf('one\r\n', 'two\r\n', 'three\r\n');
  assert.deepEqual(M.rangeOf(blocks, at(0, 1), at(1, 3)), {start: 1, end: 8, exact: 'ne\r\ntwo'});
  assert.deepEqual(M.rangeOf(blocks, at(0, 1), at(2, 2)), {start: 1, end: 12, exact: 'ne\r\ntwo\r\nth'});
});

test('a selection made backwards is the same range', () => {
  const blocks = blocksOf('one\r\n', 'two\r\n');
  assert.deepEqual(M.rangeOf(blocks, at(1, 2), at(0, 1)), M.rangeOf(blocks, at(0, 1), at(1, 2)));
  assert.deepEqual(M.rangeOf(blocks, at(0, 3), at(0, 1)), {start: 1, end: 3, exact: 'ne'});
});

test('a blank selection is null', () => {
  const blocks = blocksOf('a \t\r\n', '\n b');
  assert.equal(M.rangeOf(blocks, at(0, 1), at(1, 2)), null, 'white space only');
  assert.equal(M.rangeOf(blocks, at(0, 1), at(0, 1)), null, 'empty');
  assert.equal(M.rangeOf(blocks, at(0, 5), at(1, 0)), null, 'the end of one block is the start of the next');
});

test('white space around the words is kept', () => {
  assert.deepEqual(M.rangeOf(blocksOf(' a  b '), at(0, 0), at(0, 6)), {start: 0, end: 6, exact: ' a  b '});
});

// ── Colors and outlines. Both palettes are made up: a palette is data ──

const spark = {label: 'spark', shown_as: 'Spark', color: 'teal', meaning: 'm', effect: 'note', type: 'idea'};
const tie = {label: 'tie', shown_as: 'Tie', color: 'orange', meaning: 'm', effect: 'edge', relation: 'ties_to'};
const part = {label: 'part', shown_as: 'Part', color: 'green', meaning: 'm', effect: 'field', field: 'is'};
const lab1 = {palette: 'lab-notes', version: 1, kinds: [spark, tie, part, {...spark, label: 'gone', shown_as: 'Gone', color: 'red'}]};
const lab2 = {palette: 'lab-notes', version: 2, kinds: [{...spark, shown_as: 'Bright spark', color: 'purple', type: 'idea'}, tie, part]};
const field = {palette: 'field-trip', version: 7, kinds: [{...spark, shown_as: 'Seen', color: 'yellow'}]};
const palettes = [lab1, lab2, field];
const colored = (more, current = lab2) => {
  const {color, text} = M.look(mark('m', 0, 1, more), current, palettes);
  return {color, text};
};

test('each row of the gray table', () => {
  assert.deepEqual(colored({}), {color: 'purple', text: 'Bright spark'}, 'the same version');
  assert.deepEqual(colored({palette_version: 1}), {color: 'purple', text: 'Bright spark'},
    'an older version whose kind does the same takes the present color and words');
  assert.deepEqual(colored({palette_version: 1, label: 'gone'}), {color: 'gray', text: 'Gone, lab-notes v1'}, 'the kind is gone');
  for (const [label, change] of [['spark', {effect: 'nothing'}], ['spark', {type: 'claim'}], ['spark', {type: undefined}],
    ['tie', {relation: 'cuts'}], ['part', {field: 'is_not'}]]) {
    const now = {...lab2, kinds: lab1.kinds.map(k => k.label === label ? {...k, ...change} : k)};
    const shown = lab1.kinds.find(k => k.label === label).shown_as;
    assert.deepEqual(colored({palette_version: 1, label}, now), {color: 'gray', text: `${shown}, lab-notes v1`},
      `${label} now has ${JSON.stringify(change)}`);
  }
  assert.deepEqual(colored({palette: 'field-trip', palette_version: 7}), {color: 'gray', text: 'Seen, field-trip'},
    'another palette, though it holds the same label with the same effect');
});

test('an absent parameter and a null one are the same', () => {
  const now = {...lab2, kinds: [{...spark, relation: null, field: null}]};
  assert.equal(colored({palette_version: 1}, now).color, 'teal');
});

test('an unknown palette or label shows the label', () => {
  assert.deepEqual(colored({palette: 'lost', palette_version: 3, label: 'odd'}), {color: 'gray', text: 'odd, lost'});
  assert.deepEqual(colored({palette: 'field-trip', palette_version: 7, label: 'odd'}), {color: 'gray', text: 'odd, field-trip'});
  assert.deepEqual(colored({palette_version: 9}), {color: 'gray', text: 'spark, lab-notes v9'},
    'what a version that is not held did cannot be told');
  assert.deepEqual(colored({label: 'odd'}), {color: 'gray', text: 'odd, lab-notes v2'});
  assert.deepEqual(colored({}, null), {color: 'gray', text: 'Bright spark, lab-notes'});
  assert.deepEqual(M.look(mark('m', 0, 1), null, undefined), {color: 'gray', text: 'spark, lab-notes', filled: false, dashed: false, painted: true});
});

test('the script names no palette and no label', () => {
  const source = fs.readFileSync(path.join(__dirname, '../marks.js'), 'utf8');
  for (const name of ['graph-relation', 'reading-v1', 'content-kind']) assert.ok(!source.includes(name), name);
  // `node`, `is` and `is_not` are labels too, and also a draft's kind and an effect's parameter, so they cannot be told apart here.
  for (const label of ['mark', 'question', 'new', 'matches', 'conflicts', 'claim', 'definition', 'link']) {
    assert.doesNotMatch(source, new RegExp(`(["'\`])${label}\\1`), label);
  }
});

test('each row of the status table', () => {
  const outline = (status, more = {}) => {
    const {filled, dashed, painted} = M.look(mark('m', 0, 1, {status, ...more}), lab2, palettes);
    return {filled, dashed, painted};
  };
  assert.deepEqual(outline('marked'), {filled: false, dashed: false, painted: true});
  assert.deepEqual(outline('staged'), {filled: false, dashed: true, painted: true});
  assert.deepEqual(outline('committed'), {filled: true, dashed: false, painted: true});
  assert.deepEqual(outline('declined'), {filled: false, dashed: false, painted: false});
  const nowhere = {anchor: {result: 'no_longer_matches', start: null, end: null, target: null, file_changed: null}};
  for (const status of ['marked', 'staged', 'committed', 'declined']) {
    assert.equal(outline(status, nowhere).painted, false, `${status}, and the words are gone`);
  }
  const moved = {anchor: {result: 'found_elsewhere', start: 4, end: 5, target: 'documents/d', file_changed: true}};
  assert.equal(outline('staged', moved).painted, true);
});

// ── What is painted ──

const pieces = (blocks, segs) => [...segs].map(([index, list]) => [index, list.map(s => [blocks[index].text.slice(s.from, s.to), s.ids])]);

test('overlapping marks split into segments', () => {
  const blocks = blocksOf('\u{e9}\u{1f600} outer inner end\r\n', '\u{65e5} next', ' last');
  const b = text => encoded(blocks.map(x => x.text).join('').split(text)[0]);
  const marks = [mark('outer', b('outer'), b(' end')), mark('inner', b('inner'), b(' end')),
    mark('over', b('ner end'), b(' next'))];
  const segs = M.segments(blocks, marks);
  assert.deepEqual(pieces(blocks, segs), [
    [0, [['outer ', ['outer']], ['in', ['outer', 'inner']], ['ner', ['outer', 'inner', 'over']], [' end\r\n', ['over']]]],
    [1, [['\u{65e5}', ['over']]]],
  ]);
  for (const list of segs.values()) {
    list.forEach((s, i) => { assert.ok(s.from < s.to); if (i) assert.ok(list[i - 1].to <= s.from); });
  }
  for (const m of marks) {
    const joined = [...segs].flatMap(([i, list]) => list.filter(s => s.ids.includes(m.id)).map(s => blocks[i].text.slice(s.from, s.to))).join('');
    assert.equal(joined, M.textAt(blocks, m.anchor.start, m.anchor.end), m.id);
  }
});

test('a gap between two marks is no segment, and an empty block has none', () => {
  const blocks = blocksOf('one two three', '', 'four');
  const segs = M.segments(blocks, [mark('b', 8, 15), mark('a', 0, 3)]);
  assert.deepEqual(pieces(blocks, segs), [[0, [['one', ['a']], ['three', ['b']]]], [2, [['fo', ['b']]]]]);
});

test('a mark is painted where the words are now, and one that is nowhere is not', () => {
  const blocks = blocksOf('old words, new words');
  const moved = mark('moved', 11, 20, {start: 0, end: 9, exact: 'new words'});
  const gone = mark('gone', null, null, {start: 0, end: 9, exact: 'old words'});
  assert.deepEqual(pieces(blocks, M.segments(blocks, [moved, gone])), [[0, [['new words', ['moved']]]]]);
  assert.equal(M.segments(blocks, [gone]).size, 0);
});

test('a mark edge inside a character splits no character', () => {
  const blocks = blocksOf('a\u{1f600}b');
  assert.deepEqual(pieces(blocks, M.segments(blocks, [mark('m', 3, 6)])), [[0, [['\u{1f600}b', ['m']]]]]);
  assert.deepEqual(pieces(blocks, M.segments(blocks, [mark('m', 0, 2), mark('n', 2, 3)])),
    [[0, [['a', ['m']], ['\u{1f600}', ['m', 'n']]]]]);
  assert.equal(M.textAt(blocks, 3, 4), '\u{1f600}');
});

test('five hundred marks on three MiB are split', t => {
  const line = 'Wide \u{e9}\u{65e5}\u{1f600} characters in each line of this text, and words.\n';
  const lines = Math.ceil(3 * 1024 * 1024 / encoded(line)), size = encoded(line);
  const marks = Array.from({length: 500}, (_, i) => {
    const start = Math.floor(i * lines / 500) * size + 15;
    return mark(`m${i}`, start, start + 10, {exact: 'characters'});
  });
  // One block of the whole text is the worst case for turning bytes into units.
  for (const [name, blocks] of [['one block', blocksOf(line.repeat(lines))], ['a block for each line', blocksOf(...Array(lines).fill(line))]]) {
    const began = performance.now();
    const segs = M.segments(blocks, marks);
    const took = performance.now() - began;
    const all = pieces(blocks, segs).flatMap(([, list]) => list);
    assert.deepEqual(all, marks.map(m => ['characters', [m.id]]));
    t.diagnostic(`${name}: ${took.toFixed(1)} ms`);
  }
});

// ── What a card says ──

const lines = draft => M.rows(draft).map(row => `${row.what}: ${row.text}`);

// As the server serializes them: every key is there, and an absent value is null or empty.
const said = (text, entry = null) => ({text, entry});
const link = (to, relation, text = '') => ({to, relation, text});

test('each draft has its rows', () => {
  const evidence = ['e1'];
  assert.deepEqual(M.rows({kind: 'node', graph: 'notes', label: 'A <b>note</b>', text: 'words', is: [], is_not: [], links: [], evidence, inferred: false, rationale: null}),
    [{what: 'One note in notes', text: '"A <b>note</b>"'}, {what: 'Text', text: 'words'}]);
  assert.deepEqual(lines({kind: 'node', graph: 'notes', label: 'Recall', text: 'It drops.', type: 'claim',
    is: [said('measured'), said('large')], is_not: [said('proven')],
    links: [link('documents/d', 'found_in'), link('notes_nodes/n', 'cites')],
    evidence, inferred: true, rationale: 'Two tables agree.'}), [
    'One note in notes: "Recall"', 'Type: claim', 'Text: It drops.', 'Is: measured', 'Is: large', 'Is not: proven',
    'One link from the note to documents/d: found_in', 'One link from the note to notes_nodes/n: cites', 'Inferred: Two tables agree.']);
  const edge = {kind: 'edge', graph: 'notes', from: 'documents/d', to: 'notes_nodes/n', relation: 'ties_to', text: 'why', evidence, inferred: false, rationale: null};
  assert.deepEqual(lines(edge), ['One link in notes from documents/d to notes_nodes/n: ties_to', 'Text: why']);
  assert.deepEqual(lines({...edge, text: '', inferred: true, rationale: 'r'}),
    ['One link in notes from documents/d to notes_nodes/n: ties_to', 'Inferred: r']);
  // The table names no graph for a field, so it is shown like any field that is not named.
  const statement = {kind: 'field', graph: 'notes', node: 'notes_nodes/n', field: 'is', text: 'small', evidence};
  assert.deepEqual(lines(statement), ['One statement in the Is list of notes_nodes/n: small', 'graph: "notes"']);
  assert.equal(lines({...statement, field: 'is_not'})[0], 'One statement in the Is not list of notes_nodes/n: small');
  assert.deepEqual(M.rows(null), []);
});

test('an unknown draft shows its JSON', () => {
  const odd = {kind: 'merge', graph: 'notes', into: ['a', 'b']};
  assert.deepEqual(M.rows(odd), [{what: 'merge', text: JSON.stringify(odd)}]);
});

test('a field that is not named shows its JSON before the inferred line', () => {
  const node = {kind: 'node', graph: 'notes', label: 'L', text: 't', weight: 0, tags: ['x'], blank: '', none: null, inferred: true, rationale: 'r'};
  assert.deepEqual(lines(node), ['One note in notes: "L"', 'Text: t', 'weight: 0', 'tags: ["x"]', 'Inferred: r']);
  assert.deepEqual(lines({kind: 'edge', graph: 'g', from: 'a/1', to: 'b/2', relation: 'r', inferred: false, rationale: 'kept'}),
    ['One link in g from a/1 to b/2: r', 'rationale: "kept"'], 'a rationale without the inferred mark is still written');
  assert.deepEqual(lines({kind: 'edge', graph: 'g', from: 'a/1', to: 'b/2', relation: 'r', inferred: true, rationale: null}),
    ['One link in g from a/1 to b/2: r', 'Inferred: '], 'that it was inferred is never hidden');
});

// The lines of one note's statements and links, without its headline.
const inside = lists => lines({kind: 'node', graph: 'notes', label: 'L', text: '', is: [], is_not: [], links: [],
  evidence: [], inferred: false, rationale: null, ...lists}).slice(1);

test('a filled entry follows its statement', () => {
  assert.deepEqual(inside({is: [said('a', 'ws-17'), said('b')], is_not: [said('c', 'ws-18')]}),
    ['Is: a', 'entry: "ws-17"', 'Is: b', 'Is not: c', 'entry: "ws-18"']);
});

test('a filled link text follows its link', () => {
  assert.deepEqual(inside({links: [link('x/y', 'cites', 'why'), link('x/z', 'found_in')]}),
    ['One link from the note to x/y: cites', 'text: "why"', 'One link from the note to x/z: found_in']);
});

test('an unknown key in a list follows its item, unless it is empty', () => {
  assert.deepEqual(inside({is: [{...said('a'), by: 'reader', tags: [], none: null}], links: [{...link('x/y', 'cites'), weight: 0}]}),
    ['Is: a', 'by: "reader"', 'One link from the note to x/y: cites', 'weight: 0']);
});

test('an item without its named words shows its JSON', () => {
  assert.deepEqual(inside({is: [{entry: 'ws-17'}, said(5), 'bare', null], links: [{to: 'x/y', relation: null, text: ''}]}),
    ['Is: {"entry":"ws-17"}', 'Is: {"text":5,"entry":null}', 'Is: "bare"', 'Is: null',
      'One link from the note: {"to":"x/y","relation":null,"text":""}']);
});

test('a mark whose words differ does not fit', () => {
  const blocks = blocksOf(FIXTURE);
  const m = mark('m', 10, 26, {exact: 'the marked words'});
  const shown = M.textAt(blocks, m.anchor.start, m.anchor.end);
  assert.equal(M.fits(m, shown), true);
  assert.equal(M.fits(m, 'the marked wordz'), false);
  assert.equal(M.fits(m, 'the marked words '), false, 'nothing is trimmed');
  assert.equal(M.fits(mark('m', 0, 2, {exact: '\u{e9}'}), 'e\u{301}'), false, 'nothing is normalized');
  assert.equal(M.fits(mark('m', null, null, {exact: 'the marked words'}), 'the marked words'), false, 'a mark that is nowhere');
});

test('a missing hash has its own line', () => {
  const line = file_changed => M.fileLine(mark('m', 0, 1, {anchor: {result: 'in_place', start: 0, end: 1, file_changed}}));
  const unknown = 'It cannot be told whether the file changed since this was marked.';
  assert.equal(line(true), 'The file changed since this was marked.');
  assert.equal(line(false), '');
  assert.equal(line(null), unknown);
  assert.equal(M.fileLine(mark('m', 0, 1, {anchor: {result: 'in_place', start: 0, end: 1}})), unknown);
});

test('a relation is a short name', () => {
  for (const name of ['a', '_', 'conflicts_with', 'v2', 'x'.repeat(64)]) assert.equal(M.relationOk(name), true, name);
  for (const name of ['', 'x'.repeat(65), 'Ties', 'ties to', 'ties-to', '\u{e9}', 'ties\n', null, undefined, 5]) {
    assert.equal(M.relationOk(name), false, String(name));
  }
});
