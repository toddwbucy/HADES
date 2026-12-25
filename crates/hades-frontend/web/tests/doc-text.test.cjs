/* The text model of the page /doc (g10 step 1, s51). */
const {test} = require('node:test');
const assert = require('node:assert/strict');
const {TextModel} = require('../doc-text.js');

const LIMIT = 64 * 1024;
const bytes = text => Buffer.byteLength(text, 'utf8');
const joined = model => model.blocks.map(block => block.text).join('');

function parse(text, size = Math.max(1, text.length)) {
  const model = new TextModel(), returned = [];
  for (let at = 0; at < text.length; at += size) returned.push(...model.push(text.slice(at, at + size)));
  returned.push(...model.finish());
  assert.deepEqual(returned, model.blocks, 'push and finish hand out each block once, in order');
  return model;
}
function contiguous(model, text) {
  assert.equal(joined(model), text);
  let at = 0;
  for (const block of model.blocks) {
    assert.equal(block.start, at);
    assert.equal(block.end, at + bytes(block.text));
    assert.ok(block.end > block.start, 'no empty block');
    at = block.end;
  }
}
const kinds = model => model.blocks.map(block => block.kind);

// Every kind, \r\n, tabs, a NUL, a 4-byte character and no last line end.
const MIXED = [
  '# Title é\r\n', '\r\n', 'Plain\ttext with a NUL \0 and 𝄞.\r\n', 'more text\n', '\n', '\n',
  '## Lists 中\n', '- one\n', '  * two\n', '3. three\n', '> quoted\n', '> again\n',
  '| a | b |\n', '|---|---|\n', '<!-- image -->\r\n', '```js\n', '# not a heading\n', '\n', '```\n',
  '###### deep\n', 'last line, no end',
].join('');

test('the blocks join to the stored text', () => {
  const model = parse(MIXED);
  contiguous(model, MIXED);
  assert.deepEqual(model.blocks.map(b => [b.kind, b.level, b.text]), [
    ['heading', 1, '# Title é\r\n'],
    ['blank', 0, '\r\n'],
    ['text', 0, 'Plain\ttext with a NUL \0 and 𝄞.\r\nmore text\n'],
    ['blank', 0, '\n\n'],
    ['heading', 2, '## Lists 中\n'],
    ['list', 0, '- one\n  * two\n3. three\n'],
    ['quote', 0, '> quoted\n> again\n'],
    ['table', 0, '| a | b |\n|---|---|\n'],
    ['image', 0, '<!-- image -->\r\n'],
    ['fence', 0, '```js\n# not a heading\n\n```\n'],
    ['heading', 6, '###### deep\n'],
    ['text', 0, 'last line, no end'],
  ]);
});

test('the parts can be cut anywhere', () => {
  const text = (MIXED + '\n').repeat(40);
  const whole = parse(text);
  contiguous(whole, text);
  // Size 1 also ends a part between the two halves of a surrogate pair.
  for (const size of [1, 7, 1000]) assert.deepEqual(parse(text, size).blocks, whole.blocks, `pieces of ${size}`);
});

test('push gives a block only when it is complete', () => {
  const model = new TextModel();
  assert.deepEqual(model.push('# Ti'), [], 'a cut line waits');
  assert.deepEqual(model.push('tle\nfirst\n').map(b => b.text), ['# Title\n']);
  assert.deepEqual(model.push('second\n'), [], 'the next line may belong to the block');
  assert.deepEqual(model.push('<!-- image -->\n').map(b => b.kind), ['text', 'image']);
  assert.deepEqual(model.push('~~~\ncode\n~~~\n').map(b => b.kind), ['fence']);
  assert.deepEqual(model.push('tail'), []);
  assert.deepEqual(model.finish().map(b => b.text), ['tail']);
  assert.deepEqual(model.finish(), []);
});

test('an empty text has no block', () => {
  const model = new TextModel();
  assert.deepEqual(model.push(''), []);
  assert.deepEqual(model.finish(), []);
  assert.deepEqual(model.outline(), []);
  assert.equal(model.locate(0), null);
});

test('a hash line inside a fence is not a heading', () => {
  const text = '````\n# inside\n```\n# the shorter run closes nothing\n~~~~\n# nor the other mark\n```` x\n# nor a run with words\n`````  \r\n# outside\n';
  const model = parse(text);
  assert.deepEqual(kinds(model), ['fence', 'heading']);
  assert.deepEqual(model.outline().map(h => h.title), ['outside']);
  assert.deepEqual(kinds(parse('~~~\n# open to the end\n\n')), ['fence']);
  assert.deepEqual(kinds(parse('   ```\n# indented fence\n   ```\n')), ['fence']);
  // Inline code at the start of a line must not swallow the headings after it.
  assert.deepEqual(kinds(parse('```a``` is inline\n# heading\n')), ['text', 'heading']);
});

test('only the exact marks start a heading or an image', () => {
  const model = parse('#no space\n####### seven\n # indented\nsee <!-- image --> here\n');
  assert.deepEqual(kinds(model), ['text']);
  assert.deepEqual(kinds(parse('<!-- image -->\n<!-- image -->\n')), ['image', 'image']);
});

test('the outline gives each heading its byte', () => {
  const model = parse(MIXED, 5), stored = Buffer.from(MIXED, 'utf8');
  const outline = model.outline();
  assert.deepEqual(outline.map(h => [h.level, h.title]), [[1, 'Title é'], [2, 'Lists 中'], [6, 'deep']]);
  for (const heading of outline) assert.equal(stored[heading.start], '#'.charCodeAt(0));
  for (const heading of outline) assert.equal(model.blocks[model.locate(heading.start).block].kind, 'heading');
});

test('a byte is found behind characters of every width', () => {
  const text = 'a é 中 𝄞 \0\t\r\n# é中𝄞\n- 𝄞𝄞é\n\nabc';
  const model = parse(text, 3);
  let byte = 0;
  const inside = [];
  for (const character of text) {
    const found = model.locate(byte);
    assert.ok(found, `byte ${byte}`);
    const block = model.blocks[found.block];
    assert.equal(block.start + bytes(block.text.slice(0, found.unit)), byte);
    assert.equal(String.fromCodePoint(block.text.codePointAt(found.unit)), character);
    for (let k = 1; k < bytes(character); k++) inside.push(byte + k);
    byte += bytes(character);
  }
  assert.ok(inside.length > 10);
  for (const at of inside) assert.equal(model.locate(at), null, `byte ${at} is inside a character`);
});

test('the end of the text is a position, and what lies outside is none', () => {
  const model = new TextModel();
  model.push('é\n');
  assert.equal(model.locate(0), null, 'the block of é is not complete yet');
  model.push('# h\ntail');
  assert.deepEqual(model.locate(3), {block: 1, unit: 0});
  assert.equal(model.locate(7), null, 'before finish, the next block starts here and is not known');
  model.finish();
  assert.deepEqual(model.locate(7), {block: 2, unit: 0});
  assert.deepEqual(model.locate(11), {block: 2, unit: 4});
  for (const at of [-1, 12, 1000, 1.5, NaN, undefined]) assert.equal(model.locate(at), null, String(at));
});

test('a lone surrogate does not stop the model', () => {
  const model = parse('a\ud834\nb\udd1e');
  assert.equal(joined(model), 'a\ud834\nb\udd1e');
});

test('a long line is cut into small blocks', () => {
  // Three widths, so a cut by a count of units or bytes alone would split a character.
  const line = 'aé中𝄞'.repeat(Math.ceil(1024 * 1024 / 10));
  const text = 'before\n' + line + '\nafter\n';
  const model = parse(text, 100000);
  contiguous(model, text);
  assert.ok(model.blocks.length >= 16);
  for (const block of model.blocks) {
    assert.ok(bytes(block.text) <= LIMIT);
    assert.equal(Buffer.from(block.text, 'utf8').toString('utf8'), block.text, 'cut between characters');
  }
});

test('many short lines of one kind stay in blocks of the same limit', () => {
  for (const line of ['x\n', '\n', '- é\n']) {
    const text = line.repeat(100000);
    const model = parse(text, 4096);
    contiguous(model, text);
    assert.ok(model.blocks.length > 1 && model.blocks.length < 12);
    for (const block of model.blocks) assert.ok(bytes(block.text) <= LIMIT);
  }
});

test('a long heading or image line stays one heading or one image', () => {
  const heading = parse('# ' + 'h'.repeat(3 * LIMIT) + '\n');
  assert.equal(heading.outline().length, 1);
  assert.deepEqual(kinds(heading), ['heading', 'text', 'text', 'text']);
  const image = parse('<!-- image -->' + ' '.repeat(2 * LIMIT) + '\n');
  assert.equal(kinds(image).filter(kind => kind === 'image').length, 1);
});

/* Work is counted and not timed, because a time also measures the other programs
   of the machine. The model does all its reading through these methods of
   strings, patterns and lists, so while `run` runs each adds the characters it
   reads or copies. */
function counted(run) {
  let count = 0;
  const undo = [];
  const wrap = (owner, name, cost) => {
    const original = owner[name];
    undo.push(() => { owner[name] = original; });
    owner[name] = function (...given) {
      const result = original.apply(this, given);
      count += cost(result, this, given);
      return result;
    };
  };
  try {
    wrap(String.prototype, 'indexOf', (at, text, [, from = 0]) => (at < 0 ? text.length : at + 1) - from);
    wrap(String.prototype, 'slice', result => result.length);
    wrap(String.prototype, 'codePointAt', () => 1);
    // `test` and `replace` call `exec` too. The whole line is the most it reads.
    wrap(RegExp.prototype, 'exec', (_, pattern, [text]) => text.length);
    wrap(Array.prototype, 'join', result => result.length);
    run();
  } finally {
    for (const restore of undo) restore();
  }
  return count;
}

// `blocks` of a model, with a count of the entries that are read from it.
function watched(model) {
  const seen = {reads: 0};
  model.blocks = new Proxy(model.blocks, {
    get(list, name) {
      if (typeof name === 'string' && /^\d+$/.test(name)) seen.reads += 1;
      return list[name];
    },
  });
  return seen;
}

// All the work of a text that comes in parts of `size`: its blocks and its outline.
function work(text, size) {
  const parts = [];
  for (let at = 0; at < text.length; at += size) parts.push(text.slice(at, at + size));
  const model = new TextModel(), seen = watched(model);
  const characters = counted(() => {
    for (const part of parts) model.push(part);
    model.finish();
    model.outline();
  });
  const reads = seen.reads;
  assert.equal(joined(model), text);
  return characters + reads;
}

test('the work grows with the text and not with its square', t => {
  const texts = {
    'every kind': [MIXED + '\n', 256],
    'one long line in small parts': ['x', 16],
    'line ends': ['\n', 256],
    'very many blocks': ['# h\n', 16],
  };
  for (const [name, [unit, size]] of Object.entries(texts)) {
    const make = length => unit.repeat(Math.ceil(length / unit.length));
    const small = work(make(64 * 1024), size), large = work(make(256 * 1024), size);
    const growth = large / small, each = large / (256 * 1024);
    t.diagnostic(`${name}: ${growth.toFixed(2)} times the work, ${each.toFixed(1)} for a character`);
    // Four times the text is 4 times the work, and 16 times when it is squared.
    assert.ok(growth < 5, `${name}: four times the text takes ${growth} times the work`);
    // This stops a block, which has a limit, from being read again for each line.
    assert.ok(each < 40, `${name}: ${each} for a character`);
  }
});

test('a position is found among very many blocks without a walk over them', () => {
  const model = parse('# h\n'.repeat(200000), 65536);
  assert.equal(model.blocks.length, 200000);
  const seen = watched(model);
  let most = 0;
  for (let k = 0; k < 200000; k += 1000) {
    seen.reads = 0;
    const found = model.locate(k * 4 + 2);
    most = Math.max(most, seen.reads);
    assert.equal(found.block, k);
  }
  // Halving 200,000 blocks takes 18 steps.
  assert.ok(most < 40, `${most} blocks were read for one position`);
});

