/* The folder screen in Node, with no package: folders.html and its two scripts
 * on the small document of page.cjs, a clock of our own and a fake server. */
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const {Element, parse} = require('./page.cjs');
const web = path.join(__dirname, '..');
const read = file => fs.readFileSync(path.join(web, file), 'utf8');
const M = require('../folders-model.js');

// ---------- the model ----------

const marks = (more = {}) => ({mapped:[], not_mapped:[], embedded:[], not_embedded:[], ...more});
const state = (m, place, apart) => { const e = M.effective(m, place, apart); return [e.map, e.embed]; };

test('the nearest mark at or above a place decides, and with none it is off', () => {
  const m = marks({mapped:['Documents', 'Documents/a/b'], not_mapped:['Documents/a'], embedded:['Documents'], not_embedded:['Documents/papers']});
  assert.deepEqual(state(m, 'Pictures'), [false, false]);
  assert.deepEqual(state(m, 'Documents'), [true, true]);
  assert.deepEqual(state(m, 'Documents/x/y'), [true, true]);
  assert.deepEqual(state(m, 'Documents/papers/old'), [true, false]);
  assert.deepEqual(state(m, 'Documents/a/c'), [false, false]);
  assert.deepEqual(state(m, 'Documents/a/b'), [true, true]);
  assert.deepEqual(state(m, 'Documentsx'), [false, false]);
  assert.equal(M.effective(m, 'Documents').own, true);
  assert.equal(M.effective(m, 'Documents/x').own, false);
});

test('Embed is on only where Map is', () => {
  assert.deepEqual(state(marks({embedded:['a']}), 'a'), [false, false]);
});

test('a hidden folder takes no mark from above', () => {
  const m = marks({mapped:['a'], embedded:['a']});
  assert.deepEqual(state(m, 'a/.cache'), [false, false]);
  assert.deepEqual(state(m, 'a/.cache/x'), [false, false]);
  const own = marks({mapped:['a', 'a/.cache']});
  assert.deepEqual(state(own, 'a/.cache'), [true, false]);
  assert.deepEqual(state(own, 'a/.cache/x'), [true, false]);
});

test('a new mark holds no entry that says what the place above says', () => {
  const m = marks({mapped:['a']});
  assert.deepEqual(M.setMark(m, 'a/b', 'map', true).mapped, ['a']);
  const off = M.setMark(m, 'a/b', 'map', false);
  assert.deepEqual(off.not_mapped, ['a/b']);
  assert.deepEqual(M.setMark(off, 'a/b', 'map', true), marks({mapped:['a']}));
  assert.deepEqual(M.setMark(marks(), 'a', 'map', false), marks());
  assert.deepEqual(m, marks({mapped:['a']}), 'the marks given are not changed');
});

test('a new mark takes out the entries below it', () => {
  const m = marks({mapped:['a/b', 'a/b/c', 'z'], not_mapped:['a/b/d'], embedded:['a/b'], not_embedded:['a/b/c']});
  assert.deepEqual(M.setMark(m, 'a', 'map', true), marks({mapped:['z', 'a'], embedded:['a/b'], not_embedded:['a/b/c']}));
  assert.deepEqual(M.setMark(m, 'a', 'map', false), marks({mapped:['z']}));
});

test('Embed on marks Map, and Map off takes Embed off', () => {
  const on = M.setMark(marks(), 'a', 'embed', true);
  assert.deepEqual(on, marks({mapped:['a'], embedded:['a']}));
  assert.deepEqual(M.setMark(on, 'a', 'map', false), marks());
  const deep = M.setMark(on, 'a/b', 'map', false);
  assert.deepEqual(deep, marks({mapped:['a'], embedded:['a'], not_mapped:['a/b']}));
  assert.deepEqual(state(deep, 'a/b'), [false, false]);
  assert.deepEqual(M.setMark(on, 'a', 'embed', false), marks({mapped:['a']}));
  assert.deepEqual(M.setMark(on, 'a/b', 'embed', false).not_embedded, ['a/b']);
});

test('Map on a folder deep below one without a mark does not embed it', () => {
  const m = marks({mapped:['a'], embedded:['a'], not_mapped:['a/b']});
  const next = M.setMark(m, 'a/b/c', 'map', true);
  assert.deepEqual(state(next, 'a/b/c'), [true, false]);
  assert.deepEqual(next.not_embedded, ['a/b/c']);
});

test('a mark on a hidden folder stays when the folder above is turned on, and goes when it is turned off', () => {
  const m = marks({mapped:['a/.x'], embedded:['a/.x']});
  const on = M.setMark(m, 'a', 'embed', true);
  assert.deepEqual(state(on, 'a/.x'), [true, true]);
  assert.deepEqual(M.setMark(on, 'a', 'map', false), marks());
});

test('a folder with a choice by type gets no entry in the embed lists', () => {
  const m = marks({mapped:['a'], embedded:['a'], not_mapped:['a/b']});
  const on = M.setMark(m, 'a/b/c', 'map', true, {typed:['a/b/c']});
  assert.deepEqual(on.not_embedded, []);
  assert.deepEqual(M.setMark(marks({embedded:['x']}), 'x', 'map', true, {typed:['x']}).not_embedded, []);
});

test('a folder on another disk takes no mark from above, and keeps its own', () => {
  const m = marks({mapped:['a', 'a/disk'], embedded:['a']});
  const apart = ['a/disk'];
  assert.deepEqual(state(marks({mapped:['a'], embedded:['a']}), 'a/disk', apart), [false, false]);
  assert.deepEqual(state(m, 'a/disk/x', apart), [true, false]);
  assert.deepEqual(M.setMark(marks({mapped:['a']}), 'a/disk', 'map', true, {apart}).mapped, ['a', 'a/disk']);
  assert.deepEqual(M.setMark(m, 'a', 'embed', true, {apart}).mapped, ['a', 'a/disk']);
  assert.deepEqual(M.setMark(marks({mapped:['a/disk']}), 'a', 'map', true, {apart}).mapped, ['a/disk', 'a']);
  assert.deepEqual(M.setMark(m, 'a', 'map', false, {apart}), marks());
  assert.deepEqual(M.setMark(m, 'a/disk', 'map', false, {apart}), marks({mapped:['a'], embedded:['a']}));
  assert.equal(M.isWay(marks({mapped:['a/disk/x']}), 'a', apart), true);
});

test('a way is a folder without a mark with a mark below it', () => {
  assert.equal(M.isWay(marks({mapped:['a/b/c']}), 'a'), true);
  assert.equal(M.isWay(marks({mapped:['a/b/c']}), 'a/b/c'), false);
  assert.equal(M.isWay(marks({mapped:['ab']}), 'a'), false);
});

const plan = (more = {}) => ({plan:'p1', map:{add:0, take_off:0}, embed:{files:0, bytes:0},
  remove:{unmapped:0, not_embedded:0, gone:0, linked:0}, linked:[], way:[], notes:[], ...more});

test('the line To do', () => {
  assert.equal(M.todo(plan({map:{add:3, take_off:0}, embed:{files:45, bytes:54e6}}), true),
    'To do: map 3 folders, embed up to 45 files (54 MB), remove nothing');
  assert.equal(M.todo(plan({map:{add:1, take_off:2}, remove:{unmapped:1, not_embedded:2, gone:0}}), true),
    'To do: map 1 folder, take 2 folders off the map, embed nothing, remove what was read of 3 files');
  const map = more => plan({map:{add:0, take_off:0, files:0, files_off:0, other:0, ...more}});
  assert.equal(M.todo(map({files:12}), false), 'To do: map 12 new files, embed nothing, remove nothing');
  assert.equal(M.todo(map({files:1}), false), 'To do: map 1 new file, embed nothing, remove nothing');
  assert.equal(M.todo(map({add:3, files:120}), false), 'To do: map 3 folders and 120 files, embed nothing, remove nothing');
  assert.equal(M.todo(map({files_off:2}), false), 'To do: take 2 files off the map, embed nothing, remove nothing');
  assert.equal(M.todo(map({take_off:1, files_off:5}), false), 'To do: take 1 folder and 5 files off the map, embed nothing, remove nothing');
  assert.equal(M.todo(map({other:3}), false), 'To do: update the map, embed nothing, remove nothing');
  assert.equal(M.todo(plan({save:true}), false), 'To do: save your marks, embed nothing, remove nothing');
  assert.equal(M.todo(plan(), false), 'Nothing to do.');
  assert.equal(M.todo(plan(), true), 'To do: save your marks. Nothing else changes.');
});

// ---------- the page ----------

const row = (place, more = {}) => ({name:place.split('/').pop(), place, lock:null, hidden:false, other_disk:false,
  has_folders:false, files:0, stored:null, waiting:0, failed:0, ...more});
const HOSTILE = '<img src=x onerror=alert(1)> "q" \'s\'\nsecond \u202Eline';
const TREE = {
  '': [row('Documents', {has_folders:true, files:2}), row('Pictures'), row('Projects', {other_disk:true}),
    row('Diary', {lock:'private'}), row(HOSTILE, {has_folders:true})],
  'Documents': [row('Documents/papers', {files:1}), row('Documents/letters')],
  [HOSTILE]: [row(`${HOSTILE}/in`)],
};
const run = (more = {}) => ({running:true, part:'send', done:1, total:4, failed:[], failed_total:0,
  kept_for_links:0, links_cut:0, error:null, summary:'', notes:[], ...more});

class PageElement extends Element {
  set innerHTML(_) { throw new Error('innerHTML is not allowed on this page'); }
  focus() { if (!this.hidden && !this.disabled) this.doc.activeElement = this; }
}

/// `server.<route>(body)` gives a value, `{status, body}` or a promise.
async function load(server = {}, {key = 'k'.repeat(64)} = {}) {
  const root = new Element('html');
  parse(read('folders.html'), root);
  const requests = [], logged = [], written = [], timers = [];
  let now = 0, ids = 0;
  const document = {
    title:'', activeElement:null,
    body:root.querySelector('body'), documentElement:root,
    getElementById:id => root.querySelector(`#${id}`),
    createElement:tag => Object.assign(new PageElement(tag), {doc:document}),
  };
  for (const node of root.all()) node.focus = () => { if (!node.hidden && !node.disabled) document.activeElement = node; };
  const location = {origin:'http://127.0.0.1:4321', pathname:'/folders', search:''};
  const routes = {
    start:() => ({database:'notes_kb', graphs:[], collections:[]}),
    marks:() => ({marks:marks(), missing:[], by_type:[], other_disks:[], first:false, run:null}),
    list:({at}) => ({at, rows:TREE[at] || [], files:at ? 1 : 7, left_out:0}),
    plan:() => plan(),
    ingest:() => ({run:run()}),
    run:() => ({run:null}),
    ...server,
  };
  const console = {};
  for (const name of ['log', 'info', 'warn', 'error', 'debug']) console[name] = (...a) => logged.push(a.join(' '));
  const context = vm.createContext({
    document, location, console,
    history:{replaceState:(...a) => written.push(a), pushState:(...a) => written.push(a)},
    localStorage:{getItem:name => name === 'hades.viewer.pageKey' ? key : null, setItem:(...a) => written.push(a)},
    setTimeout:(work, ms = 0) => { timers.push({work, at:now + ms, id:++ids}); return ids; },
    clearTimeout:id => { const i = timers.findIndex(t => t.id === id); if (i >= 0) timers.splice(i, 1); },
    fetch:async (url, {headers = {}, method = 'GET', body} = {}) => {
      const name = url.replace('/api/folders/', '').replace('/api/', '');
      requests.push({url, name, headers, method, body:body === undefined ? undefined : JSON.parse(body)});
      const reply = await routes[name](body === undefined ? {} : JSON.parse(body));
      const status = reply?.status || 200;
      const value = reply?.status ? reply.body : reply;
      return {ok:status === 200, status, json:async () => {
        if (typeof value !== 'object') throw new SyntaxError('not JSON');
        return JSON.parse(JSON.stringify(value));
      }};
    },
  });
  context.window = context;
  for (const script of root.querySelectorAll('script')) {
    const file = script.attributes.src.slice(1);
    vm.runInContext(read(file), context, {filename:file});
  }
  const settle = async () => { for (let i = 0; i < 40; i++) await new Promise(resolve => setImmediate(resolve)); };
  const page = {
    requests, logged, written, document, root, routes, settle,
    $:id => document.getElementById(id),
    text:id => page.$(id).textContent,
    sent:name => requests.filter(r => r.name === name),
    async wait(ms) {
      const end = now + ms;
      for (;;) {
        await settle();
        const next = timers.filter(t => t.at <= end).sort((a, b) => a.at - b.at || a.id - b.id)[0];
        if (!next) break;
        timers.splice(timers.indexOf(next), 1); now = next.at; next.work();
      }
      now = end; await settle();
    },
    box(name) {
      const found = root.all().find(n => n.tag === 'input' && n.getAttribute('aria-label') === name);
      if (!found) throw new Error(`no checkbox "${name}" in: ${root.textContent}`);
      return found;
    },
    async tick(name, on = true) {
      const box = page.box(name);
      assert.equal(box.disabled, false, `${name} is locked`);
      box.checked = on; box.onchange(); await settle();
    },
    async open(name) {
      const button = root.all().find(n => n.tag === 'button' && n.getAttribute('aria-label') === `Folders inside ${name}`);
      if (!button) throw new Error(`nothing to open for ${name}`);
      button.click(); await settle(); return button;
    },
    async press(id) { page.$(id).click(); await settle(); },
    rowOf(name) {
      let node = page.box(`Map ${name}`);
      while (!node.classList.contains('row')) node = node.parentElement;
      return node;
    },
  };
  await page.wait(0);
  return page;
}

test('the page is served from its own host, with no inline script', () => {
  const html = read('folders.html');
  assert.doesNotMatch(html, /<script(?![^>]*\ssrc="\/)/);
  assert.doesNotMatch(html, /https?:\/\/|\son[a-z]+=/);
  assert.match(html, /href="\/"/);
  assert.match(read('index.html'), /href="\/folders"/);
  assert.doesNotMatch(read('folders.js'), /innerHTML|insertAdjacentHTML|\balert\(|\bconfirm\(|\bprompt\(|console\./);
  assert.doesNotMatch(read('folders.css'), /italic|url\(/);
});

test('every call is a POST with the three headers and no folder name in the address', async () => {
  const page = await load();
  await page.open('Documents'); await page.tick('Map papers, inside Documents'); await page.wait(400);
  assert.equal(page.requests[0].url, '/api/start');
  assert.equal(page.requests[0].method, 'GET');
  for (const r of page.requests.slice(1)) {
    assert.match(r.url, /^\/api\/folders\/(marks|list|plan|ingest|run)$/);
    assert.equal(r.method, 'POST');
    assert.equal(r.headers['x-hades-page-key'], 'k'.repeat(64));
    assert.equal(r.headers['x-hades-database'], 'notes_kb');
    assert.equal(r.headers['x-hades-workspace'], '1');
    assert.equal(r.headers['content-type'], 'application/json');
  }
  assert.deepEqual(page.sent('list').map(r => r.body), [{at:'', hidden:false}, {at:'Documents', hidden:false}]);
  assert.deepEqual(page.written, []);
  assert.deepEqual(page.logged, []);
});

test('the tree loads a folder when it is opened, once', async () => {
  const page = await load();
  assert.equal(page.sent('list').length, 1);
  const button = await page.open('Documents');
  assert.equal(button.getAttribute('aria-expanded'), 'true');
  await page.open('Documents');
  assert.equal(button.getAttribute('aria-expanded'), 'false');
  await page.open('Documents');
  assert.equal(page.sent('list').length, 2);
  page.box('Embed letters, inside Documents');
  assert.match(page.text('tree'), /2 files/);
});

test('a row with a lock has a word and no checkbox', async () => {
  const locks = ['private', 'keys', 'closed', 'skipped', 'unreadable'];
  const page = await load({list:({at}) => ({at, rows:locks.map(lock => row(`f-${lock}`, {lock})), files:0, left_out:0})});
  assert.deepEqual(page.root.all().filter(n => n.tag === 'input').map(n => n.id), ['show-hidden', 'gone-box', 'links-box']);
  for (const word of [/private in your settings/, /holds keys/, /closed in your settings/, /build output or ignored/, /cannot be read/]) {
    assert.match(page.text('tree'), word);
  }
});

test('a key folder that has folders can still be opened', async () => {
  const page = await load({list:({at}) => ({at, rows:at ? [row('.claude/plans', {hidden:false})]
    : [row('.claude', {lock:'keys', hidden:true, has_folders:true})], files:0, left_out:0})});
  await page.open('.claude');
  await page.tick('Map plans, inside .claude');
});

test('a name with markup, quotes, a break and a right-to-left mark is text only', async () => {
  const page = await load();
  await page.tick(`Embed ${HOSTILE}`);
  await page.open(HOSTILE);
  const names = page.root.all().filter(n => n.tag === 'bdi' && n.textContent === HOSTILE);
  assert.equal(names.length, 1);
  assert.equal(names[0].children.length, 0);
  assert.equal(page.root.all().filter(n => n.tag === 'img').length, 1, 'the logo alone');
  assert.equal(page.box(`Map in, inside ${HOSTILE}`).checked, true);
  await page.wait(400);
  assert.deepEqual(page.sent('plan').at(-1).body.marks, marks({mapped:[HOSTILE], embedded:[HOSTILE]}));
  assert.deepEqual(page.written, []);
  assert.deepEqual(page.logged, []);
});

test('the checkboxes show what is inherited, and the words say what waits', async () => {
  const page = await load({
    marks:() => ({marks:marks({mapped:['Documents'], embedded:['Documents']}), other_disks:[], missing:[], by_type:['Documents/letters'], run:null}),
    list:({at}) => ({at, files:0, left_out:0, rows:at
      ? [row('Documents/papers', {stored:'embedded', waiting:3}), row('Documents/letters', {stored:'embedded'})]
      : [row('Documents', {stored:'embedded', has_folders:true}), row('Pictures', {stored:'mapped'}), row('Projects', {other_disk:true})]}),
  });
  await page.open('Documents');
  assert.equal(page.box('Embed papers, inside Documents').checked, true);
  assert.match(page.rowOf('Documents').textContent, /in the graph/);
  assert.match(page.rowOf('Pictures').textContent, /waits for Ingest/);
  assert.match(page.rowOf('Projects').textContent, /another disk/);
  assert.match(page.rowOf('papers, inside Documents').textContent, /3 files wait/);
  const typed = page.box('Embed letters, inside Documents');
  assert.equal(typed.disabled, true);
  assert.equal(typed.indeterminate, true);
  assert.match(page.rowOf('letters, inside Documents').textContent, /by type/);
  assert.doesNotMatch(page.rowOf('letters, inside Documents').textContent, /waits/);
});

test('hidden folders are asked for only when the box is ticked', async () => {
  const page = await load({list:({at, hidden}) => ({at, files:0, left_out:0,
    rows:hidden ? [row('Documents'), row('.notes', {hidden:true}),
      row('.ssh', {hidden:true, lock:'keys'})] : [row('Documents')]})});
  await page.tick('Map Documents');
  page.$('show-hidden').checked = true; page.$('show-hidden').onchange(); await page.settle();
  assert.deepEqual(page.sent('list').at(-1).body, {at:'', hidden:true});
  assert.equal(page.box('Map .notes').checked, false);
  assert.equal(page.box('Map Documents').checked, true);
  assert.match(page.rowOf('.notes').textContent, /hidden, needs its own mark/);
  // A folder that cannot be marked has no use for that.
  // It has no checkbox, so it is the third line of the list.
  const ssh = page.rowOf('.notes').parentElement.parentElement.children[2];
  assert.match(ssh.textContent, /\.ssh.*holds keys, cannot be marked/);
  assert.doesNotMatch(ssh.textContent, /needs its own mark/);
});

test('a plan is asked at most once in 400 ms, and an old answer is dropped', async () => {
  const answers = [];
  const page = await load({plan:() => new Promise(resolve => answers.push(resolve))});
  assert.equal(answers.length, 1, 'one at the start');
  answers[0](plan()); await page.settle();
  await page.tick('Map Documents'); await page.wait(200);
  await page.tick('Map Pictures'); await page.wait(399);
  assert.equal(answers.length, 1);
  assert.equal(page.$('ingest').disabled, true, 'no plan, no Ingest');
  await page.wait(1);
  assert.equal(answers.length, 2);
  await page.tick('Map Projects'); await page.wait(400);
  assert.equal(answers.length, 3);
  answers[2](plan({plan:'new', map:{add:3, take_off:0}})); await page.settle();
  answers[1](plan({plan:'old', map:{add:2, take_off:0}})); await page.settle();
  assert.match(page.text('todo'), /map 3 folders/);
  await page.press('ingest');
  assert.deepEqual(page.sent('ingest')[0].body, {plan:'new', confirmed:false, remove_gone:false, with_links:false});
});

test('an old answer that comes between two changes is dropped too', async () => {
  const answers = [];
  const page = await load({plan:() => new Promise(resolve => answers.push(resolve))});
  await page.tick('Map Documents');
  answers[0](plan({map:{add:9, take_off:0}})); await page.settle();
  assert.equal(page.$('ingest').disabled, true);
  assert.doesNotMatch(page.text('todo'), /9/);
});

test('Ingest is off when there is nothing to do', async () => {
  const page = await load();
  assert.equal(page.text('todo'), 'Nothing to do.');
  assert.equal(page.$('ingest').disabled, true);
});

test('new or gone names alone make Ingest available, with no question', async () => {
  for (const more of [{files:2}, {files_off:1}, {other:1}]) {
    const page = await load({plan:() => plan({map:{add:0, take_off:0, ...more}})});
    assert.equal(page.$('ingest').disabled, false, JSON.stringify(more));
    await page.press('ingest');
    assert.equal(page.$('question').hidden, true);
    assert.deepEqual(answered(page), {plan:'p1', confirmed:false, remove_gone:false, with_links:false});
  }
});

const MOVED = /changed somewhere else\. Here they are as saved\./;
const answer = (saved, state, missing = []) => ({marks:saved, state, missing, other_disks:[], by_type:[], first:false, run:null});
const refusal = code => ({status:409, body:{code, error:'Refused.'}});

for (const refusing of ['plan', 'ingest']) {
  test(`a folder that ${refusing} finds missing is listed, and the marks of the page stay`, async () => {
    let gone = false, refuse = false;
    const saved = marks({mapped:['Documents'], not_mapped:['Documents/gone']});
    const page = await load({
      marks:() => answer(saved, 's1', gone ? ['Documents/gone'] : []),
      plan:() => refuse && refusing === 'plan' ? (gone = true, refusal('MARK_MISSING')) : plan({map:{add:1, take_off:0}}),
      ingest:() => { gone = true; return refusal('MARK_MISSING'); },
    });
    refuse = true;
    await page.tick('Map Pictures'); await page.wait(400);
    if (refusing === 'ingest') await page.press('ingest');
    assert.match(page.text('notice'), /Refused\./);
    assert.match(page.text('missing'), /Documents\/gone.*not there.*connect it first/s);
    assert.equal(page.box('Map Pictures').checked, true);
    refuse = false;
    page.$('missing').all().find(n => n.tag === 'button').click(); await page.wait(400);
    const sent = page.sent('plan').at(-1).body;
    assert.deepEqual(sent.marks.not_mapped, []);
    assert.equal(sent.from, 's1');
    assert.ok(sent.marks.mapped.includes('Pictures'));
  });
}

const elsewhere = marks({mapped:['Documents'], not_mapped:['Documents/letters']});
for (const way of ['a plan that finds a folder missing', 'a run that failed', 'a stale Ingest', 'a stale plan']) {
  test(`a change made elsewhere outlives ${way}`, async () => {
    let saved = marks({mapped:['Documents']}), state = 's1';
    const change = () => { saved = elsewhere; state = 's2'; };
    const page = await load({
      marks:() => answer(saved, state),
      plan:({from}) => {
        if (from === state) return plan({map:{add:1, take_off:0}});
        return refusal(way === 'a plan that finds a folder missing' ? 'MARK_MISSING' : 'MARKS_OLD');
      },
      ingest:({}) => way === 'a run that failed'
        ? (change(), {run:run({running:false, error:'it broke', part:'map'})}) : (change(), refusal('MARKS_OLD')),
    });
    await page.tick('Map Pictures');
    if (way === 'a plan that finds a folder missing' || way === 'a stale plan') change();
    await page.wait(400);
    if (way === 'a run that failed' || way === 'a stale Ingest') await page.press('ingest');
    await page.wait(400);
    if (way !== 'a run that failed') assert.match(page.text('notice'), MOVED);
    assert.equal(page.box('Map Pictures').checked, false);
    const sent = page.sent('plan').at(-1).body;
    assert.deepEqual(sent, {marks:elsewhere, from:'s2'});
  });
}

test('the names on the way and the notes of the plan are shown', async () => {
  const page = await load({plan:() => plan({map:{add:1, take_off:0}, way:['Documents'], notes:['A note from the walk.']})});
  assert.match(page.text('way'), /names of these folders go in too, and nothing else/i);
  assert.match(page.text('way'), /Documents/);
  assert.match(page.text('notes'), /A note from the walk/);
});

const removing = () => plan({plan:'p9', map:{add:0, take_off:1}, remove:{unmapped:2, not_embedded:3, gone:4, linked:5}});
const LINKS = 'A document that somebody linked to stays, and is listed here afterwards. Taking a folder off the map removes it with its links.';
const answered = page => page.sent('ingest')[0].body;

test('a removal is asked about in the page, and gone and linked have their own boxes', async () => {
  const page = await load({plan:removing});
  assert.equal(page.$('question').hidden, true);
  await page.press('ingest');
  assert.equal(page.$('question').hidden, false);
  assert.match(page.text('question'), /5 files/);
  assert.match(page.text('question'), /1 folder comes off the map/);
  assert.match(page.text('question'), /This is permanent\. Only a backup brings it back\./);
  assert.match(page.text('question'), /4 files are gone from your disk/);
  assert.match(page.text('question'), /5 documents stay because of a link/);
  assert.ok(page.text('question').includes(LINKS));
  assert.equal(page.$('gone-box').checked, false);
  assert.equal(page.$('links-box').checked, false);
  assert.equal(page.document.activeElement, page.$('answer-no'));
  assert.equal(page.sent('ingest').length, 0);
  await page.press('answer-no');
  assert.equal(page.$('question').hidden, true);
  assert.equal(page.document.activeElement, page.$('ingest'));
  assert.equal(page.sent('ingest').length, 0);
  await page.press('ingest'); await page.press('answer-yes');
  assert.deepEqual(answered(page), {plan:'p9', confirmed:true, remove_gone:false, with_links:false});
});

test('Escape closes the question, and ticked boxes are sent', async () => {
  const page = await load({plan:removing});
  await page.press('ingest');
  page.$('question').onkeydown({key:'Escape', preventDefault() {}});
  assert.equal(page.$('question').hidden, true);
  await page.press('ingest');
  page.$('gone-box').checked = true; page.$('links-box').checked = true;
  await page.press('answer-yes');
  assert.deepEqual(answered(page), {plan:'p9', confirmed:true, remove_gone:true, with_links:true});
});

test('a folder that comes off the map is asked about, with no file removed', async () => {
  const page = await load({plan:() => plan({map:{add:0, take_off:2}})});
  await page.press('ingest');
  assert.equal(page.sent('ingest').length, 0);
  assert.match(page.text('question-title'), /Take 2 folders off the map\?/);
  assert.equal(page.$('gone-part').hidden, true);
  assert.equal(page.$('links-part').hidden, true);
  await page.press('answer-yes');
  assert.deepEqual(answered(page), {plan:'p1', confirmed:true, remove_gone:false, with_links:false});
});

for (const [what, field, box, sent] of [['gone files', 'gone', 'gone-box', 'remove_gone'], ['linked documents', 'linked', 'links-box', 'with_links']]) {
  test(`${what} alone make Ingest available`, async () => {
    const page = await load({plan:() => plan({remove:{unmapped:0, not_embedded:0, gone:0, linked:0, [field]:1}})});
    assert.match(page.text('todo'), field === 'gone' ? /1 file is gone from your disk/ : /1 document stays because of a link/);
    await page.press('ingest');
    await page.press('answer-yes');
    assert.deepEqual(answered(page), {plan:'p1', confirmed:false, remove_gone:false, with_links:false});
    await page.wait(1000);
    const again = await load({plan:() => plan({remove:{unmapped:0, not_embedded:0, gone:0, linked:0, [field]:1}})});
    await again.press('ingest');
    again.$(box).checked = true;
    await again.press('answer-yes');
    assert.deepEqual(answered(again), {plan:'p1', confirmed:true, remove_gone:false, with_links:false, [sent]:true});
  });
}

test('the first Ingest is announced, and saves the marks even with nothing to count', async () => {
  let first = true;
  const page = await load({
    marks:() => ({marks:marks({mapped:['Documents']}), other_disks:[], missing:[], by_type:[], first, run:null}),
    ingest:() => { first = false; return {run:run({running:false, part:'done'})}; },
  });
  assert.equal(page.$('first').hidden, false);
  assert.equal(page.text('first'), 'Your first Ingest here makes the map follow these marks.');
  assert.match(page.text('todo'), /save your marks/);
  await page.press('ingest'); await page.wait(400);
  assert.equal(page.$('first').hidden, true);
  assert.equal(page.$('ingest').disabled, true);
});

test('a later visit says nothing of a first Ingest', async () => {
  const page = await load();
  assert.equal(page.$('first').hidden, true);
});

test('a folder on another disk is not ticked by the folder above, and keeps its own mark', async () => {
  const page = await load({list:({at}) => ({at, files:0, left_out:0,
    rows:at ? [row('Documents/disk', {other_disk:true})] : [row('Documents', {has_folders:true})]})});
  await page.tick('Map Documents');
  await page.open('Documents');
  assert.equal(page.box('Map disk, inside Documents').checked, false);
  await page.tick('Map disk, inside Documents');
  await page.wait(400);
  assert.deepEqual(page.sent('plan').at(-1).body.marks.mapped, ['Documents', 'Documents/disk']);
});

test('an entry of a folder on another disk is kept before it was listed', async () => {
  const page = await load({marks:() => ({marks:marks({mapped:['Documents/disk']}), missing:[], by_type:[],
    other_disks:['Documents/disk'], first:false, run:null})});
  await page.tick('Map Documents'); await page.wait(400);
  assert.deepEqual(page.sent('plan').at(-1).body.marks.mapped, ['Documents/disk', 'Documents']);
});

test('the linked documents are named in the question, and the rest counted', async () => {
  const linked = ['Documents/<b>a</b>.pdf', 'Documents/c d.md'];
  const page = await load({plan:() => plan({linked, remove:{unmapped:0, not_embedded:0, gone:0, linked:7}})});
  await page.press('ingest');
  const names = page.$('links-list').all().filter(n => n.tag === 'bdi');
  assert.deepEqual(names.map(n => n.textContent), linked);
  assert.ok(names.every(n => !n.children.length));
  assert.match(page.text('links-list'), /and 5 more/);
});

test('with every linked document named, the question says of no more', async () => {
  const page = await load({plan:() => plan({linked:['a.md'], remove:{unmapped:0, not_embedded:0, gone:0, linked:1}})});
  await page.press('ingest');
  assert.equal(page.text('links-list'), 'a.md');
});

test('files that could not be read are counted on the row', async () => {
  const page = await load({list:({at}) => ({at, files:0, left_out:0, rows:[row('Documents', {failed:3}), row('Pictures', {failed:1})]})});
  assert.match(page.rowOf('Documents').textContent, /3 files could not be read/);
  assert.match(page.rowOf('Pictures').textContent, /1 file could not be read/);
});

test('the notes of a run are shown as text', async () => {
  const page = await load({marks:() => ({marks:marks(), other_disks:[], missing:[], by_type:[], first:false,
    run:run({running:false, part:'done', notes:['<b>2 files</b> were skipped.']})})});
  assert.match(page.text('run'), /<b>2 files<\/b> were skipped\./);
});

test('a refused Ingest during another one shows the running job', async () => {
  let saved = marks();
  const steps = [run({part:'read'}), run({running:false, part:'done'})];
  const page = await load({
    marks:() => ({marks:saved, other_disks:[], missing:[], by_type:[], first:false, run:null}),
    plan:() => plan({map:{add:1, take_off:0}}),
    ingest:() => ({status:409, body:{code:'RUNNING', error:'one is running'}}),
    run:() => ({run:steps.shift()}),
  });
  await page.tick('Map Documents'); await page.wait(400);
  await page.press('ingest');
  assert.match(page.text('run'), /Reading files/);
  assert.match(page.text('notice'), /Another Ingest.*not saved/s);
  assert.equal(page.box('Map Documents').disabled, true);
  saved = marks({mapped:['Pictures']});
  await page.wait(1000);
  assert.equal(page.box('Map Documents').checked, false);
  assert.equal(page.box('Map Pictures').checked, true);
});

test('a refused plan during a run shows the job, also when it has just ended', async () => {
  const page = await load({
    plan:() => ({status:409, body:{code:'RUNNING', error:'one is running'}}),
    run:() => ({run:run({running:false, part:'done', summary:'All done.'})}),
  });
  assert.equal(page.sent('run').length, 1);
  assert.match(page.text('run'), /All done\./);
  assert.equal(page.sent('marks').length, 2);
});

test('a change of a mark closes the question', async () => {
  const page = await load({plan:removing});
  await page.press('ingest');
  await page.tick('Map Pictures');
  assert.equal(page.$('question').hidden, true);
});

test('a run shows its part, count and failures, and locks the marks until it ends', async () => {
  const steps = [
    run({part:'read', done:2, failed:[{place:'Documents/a<b>.pdf', why:'not a PDF'}], failed_total:3}),
    run({running:false, part:'done', done:4, kept_for_links:1, links_cut:2, summary:'3 files were read.'}),
  ];
  let saved = marks();
  const page = await load({
    marks:() => ({marks:saved, other_disks:[], missing:[], by_type:[], run:null}),
    plan:({marks:m}) => m.mapped.length && !saved.mapped.length ? plan({map:{add:1, take_off:0}}) : plan(),
    ingest:() => { saved = marks({mapped:['Documents']}); return {run:run()}; },
    run:() => ({run:steps.shift()}),
  });
  await page.tick('Map Documents'); await page.wait(400);
  await page.press('ingest');
  assert.match(page.text('run'), /Sending files.*1 of 4/s);
  assert.equal(page.document.activeElement, page.$('run'));
  assert.equal(page.text('said'), 'Sending files');
  assert.equal(page.box('Map Documents').disabled, true);
  assert.equal(page.box('Map Pictures').disabled, true);
  assert.equal(page.$('ingest').disabled, true);
  await page.wait(999);
  assert.equal(page.sent('run').length, 0);
  await page.wait(1);
  assert.equal(page.sent('run').length, 1);
  assert.match(page.text('run'), /Reading files.*2 of 4/s);
  assert.match(page.text('run'), /Documents\/a<b>\.pdf.*not a PDF/s);
  assert.match(page.text('run'), /2 more/);
  await page.wait(1000);
  assert.match(page.text('run'), /Done/);
  assert.match(page.text('run'), /3 files were read\./);
  assert.match(page.text('run'), /1 document stays because of a link/);
  assert.match(page.text('run'), /2 links were cut/);
  assert.equal(page.text('said'), 'Done');
  assert.equal(page.box('Map Documents').disabled, false);
  assert.equal(page.box('Map Documents').checked, true);
  assert.equal(page.sent('marks').length, 2);
  await page.wait(5000);
  assert.equal(page.sent('run').length, 2, 'no more asking');
});

test('a page opened during a run shows it and asks for no plan', async () => {
  const page = await load({marks:() => ({marks:marks(), other_disks:[], missing:[], by_type:[], run:run({total:null, done:12, part:'map'})})});
  assert.match(page.text('run'), /Bringing the map up to date/);
  assert.match(page.text('run'), /12 so far/);
  assert.equal(page.box('Map Documents').disabled, true);
  assert.equal(page.sent('plan').length, 0);
  await page.wait(1000);
  assert.equal(page.sent('run').length, 1);
  assert.equal(page.box('Map Documents').disabled, false);
  await page.wait(400);
  assert.equal(page.sent('plan').length, 1);
});

test('a run that failed keeps the marks of this page', async () => {
  const page = await load({
    plan:() => plan({map:{add:1, take_off:0}}),
    run:() => ({run:run({running:false, part:'map', error:'The settings file could not be written.'})}),
  });
  await page.tick('Map Documents'); await page.wait(400);
  await page.press('ingest'); await page.wait(1400);
  assert.match(page.text('run'), /The settings file could not be written\./);
  assert.equal(page.box('Map Documents').checked, true);
  assert.equal(page.box('Map Documents').disabled, false);
});

test('while the viewer does not answer during a run, the page asks again', async () => {
  let calls = 0;
  const page = await load({
    marks:() => ({marks:marks(), other_disks:[], missing:[], by_type:[], run:run()}),
    run:() => { if (!calls++) throw new Error('gone'); return {run:run({done:3})}; },
  });
  await page.wait(1000);
  assert.match(page.text('notice'), /does not answer/);
  await page.wait(1000);
  assert.match(page.text('run'), /3 of 4/);
  assert.equal(page.text('notice'), '');
});

test('PLAN_OLD makes a new plan and says so', async () => {
  let plans = 0;
  const page = await load({
    plan:() => plan({plan:`p${++plans}`, map:{add:plans, take_off:0}}),
    ingest:() => ({status:409, body:{code:'PLAN_OLD', error:'stale'}}),
  });
  await page.press('ingest'); await page.wait(400);
  assert.match(page.text('notice'), /Something changed.*press Ingest again/s);
  assert.equal(plans, 2);
  assert.match(page.text('todo'), /map 2 folders/);
  assert.equal(page.$('ingest').disabled, false);
});

test('a refused Ingest leaves the keyboard on the button', async () => {
  const page = await load({
    plan:() => plan({map:{add:1, take_off:0}}),
    ingest:() => ({status:400, body:{code:'CONFIRM', error:'Say yes first.'}}),
  });
  await page.press('ingest');
  assert.match(page.text('notice'), /Say yes first\./);
  assert.equal(page.document.activeElement, page.$('ingest'));
});

test('another refusal shows its own text', async () => {
  const page = await load({plan:() => ({status:400, body:{code:'MARK_REFUSED', error:'Keys cannot be marked.'}})});
  assert.match(page.text('notice'), /Keys cannot be marked\./);
  assert.equal(page.$('ingest').disabled, true);
});

test('linked documents of gone files show both boxes and say that both are needed', async () => {
  const page = await load({plan:() => plan({remove:{unmapped:0, not_embedded:0, gone:0, linked:2, gone_linked:1}})});
  await page.press('ingest');
  assert.equal(page.$('gone-part').hidden, false);
  assert.equal(page.$('links-part').hidden, false);
  assert.match(page.text('gone-text'), /1 linked document belongs to a file that is gone\. To remove it, tick this box and the one below\./);
  page.$('gone-box').checked = true; page.$('links-box').checked = true;
  await page.press('answer-yes');
  assert.deepEqual(answered(page), {plan:'p1', confirmed:true, remove_gone:true, with_links:true});
});

test('a plan that another page stopped says so and is not asked again by itself', async () => {
  const page = await load({plan:() => ({status:409, body:{code:'PLAN_STOPPED', error:'Another page asked.'}})});
  await page.wait(5000);
  assert.match(page.text('notice'), /Another page asked\./);
  assert.equal(page.sent('plan').length, 1);
  assert.equal(page.$('ingest').disabled, true);
});

test('a 401 says to open the link again', async () => {
  const page = await load({start:() => ({status:401, body:'Open the link'})});
  assert.match(page.text('notice'), /open the link/i);
  assert.equal(page.sent('marks').length, 0);
  const later = await load({
    marks:() => ({marks:marks(), other_disks:[], missing:[], by_type:[], run:run()}),
    run:() => ({status:401, body:'no'}),
  });
  await later.wait(5000);
  assert.match(later.text('notice'), /open the link/i);
  assert.equal(later.sent('run').length, 1);
});

test('a mark on a folder that is gone is shown and can be taken off', async () => {
  const page = await load({
    marks:() => ({marks:marks({mapped:['Old stuff'], embedded:['Old stuff']}), other_disks:[], missing:['Old stuff'], by_type:[], run:null}),
  });
  assert.equal(page.$('missing').hidden, false);
  assert.match(page.text('missing'), /Old stuff.*not there/s);
  assert.match(page.text('missing'), /If it is on a disk that is not connected, connect it first\. Taking the mark off removes what was read of it\./);
  const button = page.$('missing').all().find(n => n.tag === 'button');
  assert.equal(button.getAttribute('aria-label'), 'Take the mark off Old stuff');
  button.click(); await page.wait(400);
  assert.deepEqual(page.sent('plan').at(-1).body, {marks:marks()});
  assert.equal(page.$('missing').hidden, true);
  assert.match(page.text('todo'), /save your marks/);
  assert.equal(page.$('ingest').disabled, false);
});

test('a run that cannot be looked up is asked for again', async () => {
  const answers = [{status:503, body:{code:'MCP_BUSY', error:'busy'}}, {run:run({part:'read'})}];
  const page = await load({
    plan:() => plan({map:{add:1, take_off:0}}),
    ingest:() => ({status:409, body:{code:'RUNNING', error:'one is running'}}),
    run:() => answers.shift() || {run:run({part:'read'})},
  });
  await page.tick('Map Documents'); await page.wait(400);
  await page.press('ingest');
  assert.match(page.text('notice'), /busy.*again/is);
  assert.equal(page.box('Map Documents').disabled, true);
  await page.wait(1000);
  assert.match(page.text('run'), /Reading files/);
  assert.match(page.text('notice'), /Another Ingest/);
});

test('the marks stay locked until the saved ones have come after a run', async () => {
  for (const fails of [false, true]) {
    let answer, asked = 0;
    const page = await load({
      marks:() => asked++ ? new Promise(resolve => answer = resolve)
        : {marks:marks(), other_disks:[], missing:[], by_type:[], first:false, run:run()},
      run:() => ({run:run({running:false, part:'done'})}),
    });
    await page.wait(1000);
    assert.equal(page.box('Map Documents').disabled, true);
    answer(fails ? {status:500, body:{error:'no marks'}}
      : {marks:marks(), other_disks:[], missing:[], by_type:[], first:false, run:null});
    await page.settle();
    assert.equal(page.box('Map Documents').disabled, false, `fails: ${fails}`);
  }
});

test('while Ingest runs the rows say so, and the lines about waiting are gone', async () => {
  let saved = marks(), stored = null, first = true;
  const page = await load({
    marks:() => ({marks:saved, other_disks:[], missing:[], by_type:[], first, run:null}),
    list:({at}) => ({at, files:0, left_out:0, rows:at ? [] : [row('Documents', {stored, waiting:stored ? 0 : 3})]}),
    plan:() => plan({map:{add:1, take_off:0}}),
    ingest:() => { saved = marks({mapped:['Documents'], embedded:['Documents']}); first = false; return {run:run()}; },
    run:() => { stored = 'embedded'; return {run:run({running:false, part:'done'})}; },
  });
  const shown = id => !page.$(id).hidden;
  assert.equal(shown('calm'), true);
  assert.equal(shown('first'), true);
  await page.tick('Map Documents'); await page.tick('Embed Documents'); await page.wait(400);
  await page.press('ingest');
  assert.match(page.rowOf('Documents').textContent, /in this Ingest/);
  assert.doesNotMatch(page.rowOf('Documents').textContent, /waits/);
  assert.equal(shown('calm'), false);
  assert.equal(shown('first'), false);
  await page.wait(1000);
  assert.match(page.rowOf('Documents').textContent, /in the graph/);
  assert.doesNotMatch(page.rowOf('Documents').textContent, /in this Ingest|waits/);
  assert.equal(shown('calm'), true);
  assert.equal(shown('first'), false);
});
