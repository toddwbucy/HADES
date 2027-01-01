/* The pairing panel of the page (g9 step 3), on a clock that the test turns. */
const test = require('node:test');
const assert = require('node:assert/strict');
const {load} = require('./page.cjs');

const START = {database:'laptop_kb', graphs:[{name:'papers'}], collections:[{name:'documents', type:'document', count:1}]};
const PAPER = {id:'documents/paper_a', collection:'documents', label:'Pooling', degree:0, attrs:{text:'secret text'}};
const PACKET = 'HADES front end, view at 2026-12-24T18:03:11Z\ndatabase: laptop_kb\ngraph: papers, node documents/paper_a "Pooling"\n';
const session = (more = {}) => ({id:'0123456789abcdef', folder:'my-project', title:null, picked:false,
  first_seen:'2026-12-24T18:00:00Z', last_seen:'2026-12-24T18:00:00Z', last_tool:null, last_packet:null, ...more});

function clock() {
  let now = 0, next = 1; const timers = new Map();
  return {
    globals:{setTimeout:(run, after = 0) => { timers.set(next, {run, at:now + after}); return next++; },
      clearTimeout:id => timers.delete(id)},
    async pass(ms, settle) {
      const end = now + ms;
      for (;;) {
        const due = [...timers].filter(([, t]) => t.at <= end).sort((a, b) => a[1].at - b[1].at)[0];
        if (!due) break;
        timers.delete(due[0]); now = due[1].at; due[1].run(); await settle();
      }
      now = end;
    },
  };
}

async function open({pairing = {}, routes = {}} = {}) {
  const time = clock(), listeners = {}, held = {state:'on', reason:null, refresh:0, sessions:[], ...pairing};
  const page = await load({
    globals:{...time.globals, addEventListener:(name, run) => (listeners[name] ||= []).push(run)},
    answer:(path, query) => {
      if (path in routes) return routes[path](query);
      switch (path) {
        case '/api/start': return START;
        case '/api/list': return {rows:[{id:PAPER.id, label:PAPER.label}], total:1};
        case '/api/node': return PAPER;
        case '/api/neighbors': return {nodes:[], edges:[], rows:0};
        case '/api/pairing': return held;
        case '/api/view': case '/api/pair': return {};
        default: throw new Error(`no route ${path}`);
      }
    },
  });
  page.held = held;
  page.pass = ms => time.pass(ms, page.settle);
  page.fire = async name => { for (const run of listeners[name] || []) run({}); await page.settle(); };
  page.sent = path => page.requests.filter(r => r.path === path);
  page.select = async () => { await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling'); };
  return page;
}

test('a selection posts ids and a name and nothing else', async () => {
  const page = await open();
  await page.pass(200);
  await page.select(); await page.pass(200);
  const post = page.sent('/api/view').at(-1);
  assert.equal(post.method, 'POST');
  assert.equal(post.headers['x-hades-workspace'], '1');
  assert.equal(post.headers['x-hades-database'], 'laptop_kb');
  assert.equal(post.headers['x-hades-page-key'], 'k'.repeat(64));
  assert.deepEqual(Object.keys(post.body), ['tab', 'view']);
  assert.match(post.body.tab, /^[A-Za-z0-9_-]{1,64}$/);
  assert.deepEqual(post.body.view, {graph:'papers', node:{id:PAPER.id, name:'Pooling'}, edge:null});
  assert.equal(JSON.stringify(post.body).includes('secret'), false);
});

test('ten changes make one post and the last one wins, also while a post is slow', async () => {
  let answer = null;
  const page = await open({routes:{'/api/view':() => answer ? new Promise(done => { answer = done; }) : {}}});
  await page.pass(200);
  const before = page.sent('/api/view').length;
  await page.run('mergeDelta({nodes:[0,1,2,3,4,5,6,7,8,9].map(i => ({id:`documents/n${i}`,collection:"documents",label:`n${i}`,degree:0,attrs:{}})), edges:[]}, {x:0,y:0})');
  page.run('for (let i = 0; i < 10; i++) selectNode(`documents/n${i}`)');
  await page.settle(); await page.pass(200);
  assert.equal(page.sent('/api/view').length, before + 1);
  assert.equal(page.sent('/api/view').at(-1).body.view.node.id, 'documents/n9');
  answer = () => {};
  page.run('selectNode("documents/n1")'); await page.pass(200);
  assert.equal(page.sent('/api/view').length, before + 2);
  const release = answer; answer = null;
  page.run('selectNode("documents/n2")'); await page.pass(200);
  page.run('selectNode("documents/n3")'); await page.pass(200);
  assert.equal(page.sent('/api/view').length, before + 2, 'one post is in flight at a time');
  release({}); await page.settle();
  assert.equal(page.sent('/api/view').length, before + 3);
  assert.equal(page.sent('/api/view').at(-1).body.view.node.id, 'documents/n3');
});

test('focus posts the view again', async () => {
  const page = await open();
  await page.pass(200);
  const before = page.sent('/api/view').length;
  await page.fire('focus'); await page.pass(200);
  assert.equal(page.sent('/api/view').length, before + 1);
});

test('closing posts no view', async () => {
  const page = await open();
  await page.select(); await page.pass(200);
  await page.fire('pagehide');
  const post = page.sent('/api/view').at(-1);
  assert.equal(post.body.view, null);
  assert.equal(post.keepalive, true);
});

test('the list starts with its words for no session', async () => {
  const page = await open();
  await page.pass(10);
  assert.match(page.text('pairing'), /^Claude Code sessions/);
  assert.match(page.text('pairing-list'), /No session has reported yet/);
  assert.match(page.text('pairing'), /A cleared session shows as a new one\./);
});

test('picking sends the session and the flag', async () => {
  const page = await open({pairing:{sessions:[session()]}});
  await page.pass(10);
  assert.match(page.text('pairing-list'), /^my-project01234567 · my-project · last seen /);
  const box = page.$('pairing-list').querySelector('input');
  box.checked = true; box.onchange(); await page.settle();
  assert.deepEqual(page.sent('/api/pair').at(-1).body, {session:'0123456789abcdef', picked:true});
});

test('a session that left the list says so', async () => {
  const refusal = () => ({status:404, body:{code:'NOT_FOUND', error:'This session is no longer in the list.'}});
  const page = await open({pairing:{sessions:[session()]}, routes:{'/api/pair':refusal}});
  await page.pass(10);
  const box = page.$('pairing-list').querySelector('input');
  box.checked = true; box.onchange(); await page.settle();
  assert.match(page.text('pairing-error'), /This session is no longer in the list\./);
});

test('the packet is shown word for word', async () => {
  const sent = session({picked:true, last_packet:{text:PACKET, at:'2026-12-24T18:03:11Z'},
    last_tool:{name:'db_get', at:'2026-12-24T18:03:12Z'}});
  const page = await open({pairing:{sessions:[sent]}});
  await page.pass(10);
  assert.equal(page.$('pairing-list').querySelector('pre').textContent, PACKET);
  assert.match(page.text('pairing-list'), /Last HADES tool: db_get, .*Sent at /);
});

test('a title with markup stays text', async () => {
  const title = '<img src=x onerror=alert(1)>';
  const page = await open({pairing:{sessions:[session({title})]}});
  await page.pass(10);
  assert.equal(page.$('pairing-list').querySelector('strong').textContent, title);
  assert.equal(page.$('pairing-list').querySelector('img'), null);
});

test('a tool call reads the open node again', async () => {
  const page = await open();
  await page.select(); await page.pass(1100);
  await page.run('var rounds = 0; hadesPairing.onRefresh(() => { rounds++; })');
  const before = page.sent('/api/node').length;
  page.held.refresh = 3; await page.pass(1000);
  assert.equal(page.sent('/api/node').length, before + 1);
  assert.equal(page.run('rounds'), 1);
  await page.pass(2000);
  assert.equal(page.sent('/api/node').length, before + 1, 'once for one change');
});

test('a hidden page does not ask', async () => {
  const page = await open();
  await page.pass(10);
  page.document.visibilityState = 'hidden';
  const before = page.sent('/api/pairing').length;
  await page.pass(5000);
  assert.equal(page.sent('/api/pairing').length, before);
  page.document.visibilityState = 'visible';
  await page.pass(1000);
  assert.equal(page.sent('/api/pairing').length, before + 1);
});

test('pairing that is off says why', async () => {
  const page = await open({pairing:{state:'off', reason:'another hades-viewer already holds the pairing'}});
  await page.pass(10);
  assert.equal(page.text('pairing-state'), 'Pairing is off: another hades-viewer already holds the pairing.');
});

// With two windows, one that nobody touched must not take the view back.
test('a tool call makes an untouched page post nothing and keeps the reader', async () => {
  const page = await open();
  await page.select(); await page.pass(1100);
  const posts = page.sent('/api/view').length;
  page.run('workspace.notice("kept")');
  page.$('reader-body').textContent = 'as the person sees it';
  page.held.refresh = 1; await page.pass(2000);
  assert.equal(page.sent('/api/view').length, posts);
  assert.equal(page.text('reader-body'), 'as the person sees it');
  assert.equal(page.text('notice'), 'kept');
  await page.fire('focus'); await page.pass(200);
  assert.equal(page.sent('/api/view').length, posts + 1, 'the person came back to it');
  await page.fire('pagehide'); await page.fire('pageshow'); await page.pass(200);
  assert.equal(page.sent('/api/view').at(-1).body.view.node.id, PAPER.id);
});

test('a change that a tool call made is shown', async () => {
  let paper = PAPER;
  const page = await open({routes:{'/api/node':() => paper}});
  await page.select(); await page.pass(1100);
  paper = {...PAPER, attrs:{text:'new words'}};
  page.held.refresh = 1; await page.pass(1000);
  assert.match(page.text('inspect-body'), /new words/);
});

test('a change does not take the text that the person selected', async () => {
  let paper = PAPER;
  const page = await open({routes:{'/api/node':() => paper}});
  await page.select(); await page.pass(1100);
  page.run('var picked = ""');
  page.run('getSelection = () => picked ? {rangeCount:1, toString:() => picked, getRangeAt:() => ({commonAncestorContainer:document.getElementById("reader-body")})} : null');
  page.$('reader-body').textContent = 'as the person sees it';
  page.run('picked = "person"');
  paper = {...PAPER, attrs:{text:'new words'}};
  page.held.refresh = 1; await page.pass(1000);
  assert.equal(page.text('reader-body'), 'as the person sees it');
  assert.match(page.text('notice'), /changed/);
  assert.match(page.text('inspect-body'), /new words/);
});
