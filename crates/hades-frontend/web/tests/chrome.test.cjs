/* The driver of the page tests and the world that they open (g11, s57).
   The world's own tests need no browser. The others are skipped without one, and fail in CI. */
const test = require('node:test');
const assert = require('node:assert/strict');
const {spawn} = require('node:child_process');
const fs = require('node:fs'), os = require('node:os'), path = require('node:path');
const {browserTest, eventually, findBrowser, needBrowser, open, policyIn} = require('./chrome.cjs');
const {world, HOSTILE, LONG} = require('./map-world.cjs');

const BLANK = '/tests-blank';
const ACCESS = fs.readFileSync(path.join(__dirname, '../../src/access.rs'), 'utf8');
const SLOW = 60000;                                          // many builds share the machine

/// The processes of a browser, found here and not by the driver: by their session, or by the profile
/// folder in their arguments or their environment.
function alive({pid, dir}) {
  const read = (p, name) => { try { return fs.readFileSync(`/proc/${p}/${name}`, 'latin1'); } catch { return ''; } };
  const stat = p => read(p, 'stat').split(') ').pop().split(' '), started = p => +stat(p)[19];
  const mine = started(process.pid);                         // nothing that this test began is older than it
  return fs.readdirSync('/proc').filter(p => /^\d+$/.test(p) && +p !== process.pid && started(p) >= mine).filter(p => {
    const [state, , , session] = stat(p);
    return state && state !== 'Z' && (+session === pid || read(p, 'environ').includes(dir) || read(p, 'cmdline').includes(dir));
  });
}
function assertGone(browser) {
  assert.deepEqual(alive(browser), []);
  assert.equal(fs.existsSync(browser.dir), false);
}
/// Asks as `viewer.js` does, with the two headers, or with those that the test names.
const ask = (address, headers = `{'x-hades-page-key': localStorage.getItem('hades.viewer.pageKey'), 'x-hades-database': 'laptop_kb'}`) =>
  `fetch(${JSON.stringify(address)}, {headers: ${headers}}).then(async r => [r.status, await r.text()])`;

// A second process of this file. The test below stops it, or lets it throw.
if (process.env.HADES_CHROME_TEST_CHILD) {
  open({answer: () => ({json: {}}), path: BLANK}).then(({pid, dir}) => {
    fs.writeSync(1, JSON.stringify({pid, dir}) + '\n');
    if (process.env.HADES_CHROME_TEST_CHILD === 'throw') throw Error('thrown on purpose');
    setInterval(() => {}, 1000);
  });
} else {

  browserTest('a page opens under the viewer\'s policy', async () => {
    const page = await open({answer: () => ({json: {}}), path: BLANK});
    assert.equal(await page.eval(`fetch('${BLANK}').then(r => r.headers.get('content-security-policy'))`), policyIn(ACCESS));
    assert.deepEqual(page.errors, []);
    await page.eval(`document.body.append(Object.assign(document.createElement('script'), {textContent: 'window.ran = true'}))`);
    await eventually(() => page.errors.some(e => /Content Security Policy.*script-src 'self'/.test(e)), 'a report of the policy', SLOW);
    assert.equal(await page.eval('window.ran'), undefined);
  });

  test('the policy is the one of access.rs', () => {
    const policy = policyIn(ACCESS);
    assert.match(policy, /^default-src 'none'; script-src 'self'; /);
    assert.match(policy, /; frame-ancestors 'none'$/);
    assert.doesNotMatch(policy, /\\|\s\s/);
    assert.throws(() => policyIn(ACCESS.replace('const POLICY:', 'const RULES:')), /POLICY/);
  });

  browserTest('a request without the key is refused', async () => {
    const answered = [];
    const page = await open({answer: request => { answered.push(request.path); return {json: {ok: true}}; }, path: BLANK});
    for (const headers of [`{}`, `{'x-hades-database': 'laptop_kb'}`, `{'x-hades-database': 'laptop_kb', 'x-hades-page-key': 'a'}`]) {
      for (const address of ['/api/start', '/api/node?id=a/b']) assert.equal((await page.eval(ask(address, headers)))[0], 401, headers);
    }
    assert.deepEqual(answered, []);
    assert.equal(page.requests.length, 6);
    assert.equal(page.errors.filter(e => /^401 /.test(e)).length, 6);
    assert.deepEqual(await page.eval(ask('/api/node?id=a/b')), [200, '{"ok":true}']);
    // The same place in the browser's storage as the viewer's own script uses.
    assert.ok(fs.readFileSync(path.join(__dirname, '../open.js'), 'utf8').includes('"hades.viewer.pageKey"'));
  });

  browserTest('a request without the database is refused', async () => {
    const page = await open({answer: ({path, params}) => ({json: {path, params}}), path: BLANK});
    const key = `'x-hades-page-key': localStorage.getItem('hades.viewer.pageKey')`;
    assert.equal((await page.eval(ask('/api/node?id=a/b', `{${key}}`)))[0], 409);
    assert.equal((await page.eval(ask('/api/node?id=a/b', `{${key}, 'x-hades-database': 'reader_kb'}`)))[0], 409);
    assert.equal(page.errors.filter(e => /^409 /.test(e)).length, 2);
    assert.equal((await page.eval(ask('/api/start', `{${key}}`)))[0], 200);
    assert.deepEqual(await page.eval(ask('/api/node?id=a%2Fb')), [200, '{"path":"/api/node","params":{"id":"a/b"}}']);
    assert.equal(page.requests.at(-1).headers['x-hades-database'], 'laptop_kb');
  });

  browserTest('nothing leaves the machine', async () => {
    const page = await open({answer: () => ({json: {}}), path: BLANK});
    // The first wall: the policy stops the page before there is a request.
    assert.match(await page.eval(`fetch('https://example.com/').then(() => 'answered', String)`), /TypeError/);
    assert.deepEqual(page.outside, []);
    // The second: no policy covers a page that goes elsewhere or opens a window, and the driver refuses both.
    const {errorText} = await page.send('Page.navigate', {url: 'https://example.com/away'});
    assert.equal(errorText, 'net::ERR_BLOCKED_BY_CLIENT');
    await page.go(BLANK);
    await page.send('Runtime.evaluate', {expression: `void window.open('https://example.com/window')`, userGesture: true});
    await eventually(() => page.outside.length === 2, 'the request of the new window', SLOW);
    assert.deepEqual(page.outside, ['https://example.com/away', 'https://example.com/window']);
    // The third: with the driver out of the way the browser finds no host. `localhost` needs no name server, and
    // nothing listens on that port, so this request stays here even when the rule is missing.
    await page.browser('Fetch.disable');
    for (const url of ['http://localhost:47/', 'http://127.0.0.1:47/']) {
      assert.equal((await page.send('Page.navigate', {url})).errorText, 'net::ERR_NAME_NOT_RESOLVED', url);
    }
  });

  test('a missing browser is a skip here and a failure in CI', () => {
    const skipped = [], t = {skip: reason => skipped.push(reason)};
    assert.equal(findBrowser({PATH: ''}), null);
    assert.equal(needBrowser(t, {PATH: ''}), null);
    assert.equal(skipped.length, 1);
    assert.match(skipped[0], /no Chrome/);
    assert.throws(() => needBrowser(t, {PATH: '', HADES_BROWSER_TESTS: '1'}), /no Chrome.*HADES_BROWSER_TESTS/);
    assert.equal(skipped.length, 1);
    // The order of the names, and the setting before them.
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hades-path-'));
    try {
      const put = name => { fs.writeFileSync(path.join(dir, name), '', {mode: 0o755}); return path.join(dir, name); };
      for (const name of ['chromium-browser', 'chromium', 'google-chrome']) {
        const file = put(name);
        assert.equal(findBrowser({PATH: `/nowhere:${dir}`}), file);
      }
      assert.equal(findBrowser({PATH: dir, CHROMIUM_PATH: '/a/browser'}), '/a/browser');
    } finally { fs.rmSync(dir, {recursive: true}); }
  });

  browserTest('files of web are served and any other path is an error', async () => {
    const page = await open({answer: world().answer, path: BLANK});
    assert.deepEqual(await page.eval(`fetch('/map-model.js').then(async r => [r.status, r.headers.get('content-type'), (await r.text()).length > 1000])`),
      [200, 'text/javascript; charset=utf-8', true]);
    assert.deepEqual(page.errors, []);
    for (const address of ['/nothing.js', '/tests/chrome.cjs', '/..%2f..%2fCargo.toml']) {
      assert.equal(await page.eval(`fetch('${address}').then(r => r.status)`), 404, address);
      assert.match(page.errors.at(-1), /^404 \//);
    }
    const [status, body] = await page.eval(ask('/api/search?text=a'));
    assert.deepEqual([status, Object.keys(JSON.parse(body))], [404, ['code', 'error']]);
    assert.match(page.errors.at(-1), /^404 \/api\/search/);
    assert.equal(page.errors.length, 4);
  });

  browserTest('the mouse, the keys and the history reach the page', async () => {
    const page = await open({answer: () => ({json: {}}), path: BLANK, width: 900, height: 500});
    assert.deepEqual(await page.eval('[innerWidth, innerHeight, document.visibilityState, document.hasFocus()]'), [900, 500, 'visible', true]);
    const listen = `window.seen = [];
      for (const kind of ['click', 'dblclick', 'contextmenu', 'keydown'])
        addEventListener(kind, e => { if (kind === 'contextmenu') e.preventDefault(); seen.push(kind + ' ' + (e.key || e.clientX + ',' + e.clientY)); });
      addEventListener('mousemove', e => { if (e.buttons === 1) window.dragged = [e.clientX, e.clientY]; });
      addEventListener('popstate', () => seen.push('popstate'))`;
    await page.eval(listen);
    await page.click(10, 20);
    await page.doubleClick(30, 40);
    await page.rightClick(50, 60);
    await page.drag(100, 100, 200, 150);
    assert.deepEqual(await page.eval('dragged'), [200, 150]);
    for (const key of ['Escape', 'Enter', 'Tab', 'ArrowDown', 'ArrowUp', ' ']) await page.key(key);
    const seen = await page.eval('seen');
    assert.deepEqual(seen.filter(s => !/^click (100|200|150)/.test(s)), ['click 10,20', 'click 30,40', 'click 30,40', 'dblclick 30,40', 'contextmenu 50,60',
      'keydown Escape', 'keydown Enter', 'keydown Tab', 'keydown ArrowDown', 'keydown ArrowUp', 'keydown  ']);
    await assert.rejects(page.key('Q'), /Q/);

    await page.eval(`seen = []; history.pushState({}, '', '?at=1')`);
    await page.back();
    await page.until(`seen.includes('popstate')`, SLOW);      // the same document is still there
    await page.go(`${BLANK}?at=2`);
    assert.equal(await page.eval('location.search + typeof seen'), '?at=2undefined');
    await page.back();
    assert.equal(await page.eval('location.search + typeof seen'), 'undefined');
    await page.eval('window.old = true');
    await page.reload();
    assert.equal(await page.eval('typeof old'), 'undefined');
    await assert.rejects(page.back(), /first/);
    assert.deepEqual(page.errors, []);
  });

  browserTest('errors of the page are seen, and a dialog stops nothing', async () => {
    const page = await open({answer: () => ({json: {}}), path: BLANK});
    await page.eval(`console.error('said', 7); setTimeout(() => { throw Error('thrown later'); }); alert(1)`);
    await eventually(() => page.errors.length >= 3, 'three errors', SLOW);
    for (const text of [/^said 7$/, /thrown later/, /dialog.*1/]) assert.ok(page.errors.some(e => text.test(e)), `${text} in ${page.errors}`);
  });

  browserTest('each fault is a clear failure and never a hang', async () => {
    const thrown = await open({answer: () => { throw Error('the test is wrong'); }, path: BLANK});
    assert.equal((await thrown.eval(ask('/api/start')).catch(e => [e.message]))[0], 'the answer to /api/start failed: the test is wrong');
    await assert.rejects(thrown.eval('1'), /the test is wrong/);
    await assert.rejects(thrown.close(), /the test is wrong/);
    assertGone(thrown);

    const silent = await open({answer: () => new Promise(() => {}), path: BLANK, limit: 2000});
    await assert.rejects(silent.eval(ask('/api/start')), /no answer to \/api\/start within 2000 ms/);
    await assert.rejects(silent.close(), /no answer to \/api\/start/);

    const stuck = await open({answer: () => ({json: {}}), path: BLANK, limit: 2000});
    await assert.rejects(stuck.until('window.never', 3000), /window\.never.*3000 ms.*undefined/s);
    await assert.rejects(stuck.until('never.there', 3000), /never is not defined/);
    await assert.rejects(stuck.eval('new Promise(() => {})'), /Runtime\.evaluate.*ms/);
    await stuck.close();

    const dead = await open({answer: () => ({json: {}}), path: BLANK});
    const waiting = dead.eval('new Promise(() => {})');
    process.kill(dead.pid, 'SIGKILL');
    await assert.rejects(waiting, /the browser ended/);
    await assert.rejects(dead.until('true'), /the browser ended/);
    await assert.rejects(dead.close(), /the browser ended/);
    assertGone(dead);

    const crashed = await open({answer: () => ({json: {}}), path: BLANK});
    crashed.send('Page.crash');
    await assert.rejects(crashed.eval('new Promise(() => {})'), /the page crashed/);
    await assert.rejects(crashed.close(), /the page crashed/);
  });

  browserTest('a program that is no browser fails by name', async () => {
    const before = process.env.CHROMIUM_PATH;
    try {
      for (const [program, why] of [['/nowhere/chrome', /\/nowhere\/chrome did not start.*ENOENT/], ['/bin/false', /\/bin\/false closed its pipe/]]) {
        process.env.CHROMIUM_PATH = program;
        await assert.rejects(open({answer: () => ({json: {}}), path: BLANK}), why);
      }
    } finally { if (before === undefined) delete process.env.CHROMIUM_PATH; else process.env.CHROMIUM_PATH = before; }
  });

  browserTest('the browser is gone after close', async () => {
    const page = await open({answer: () => ({json: {}}), path: BLANK});
    assert.ok(alive(page).length > 1, 'the search finds a browser that runs');
    assert.ok(fs.existsSync(page.dir));
    assert.equal(path.dirname(page.dir), os.tmpdir());
    await page.close();
    assertGone(page);
    await page.close();                                     // twice is no fault
    await assert.rejects(page.eval('1'), /closed/);
  });

  browserTest('what a launcher started is gone too', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hades-launcher-'));
    const launcher = path.join(dir, 'launcher'), before = process.env.CHROMIUM_PATH;
    const browser = findBrowser(), scripts = [
      // A session of its own, so that neither the process id nor the group of the launcher leads to it.
      ['alone', `setsid "${browser}" "$@" &\nexit 0`],
      // Only the session leads to the helper, and it does not end with the browser.
      ['beside', `env -i sleep 600 &\nexec "${browser}" "$@"`],
    ];
    try {
      for (const [how, script] of scripts) {
        fs.writeFileSync(launcher, `#!/bin/sh\n${script}\n`, {mode: 0o755});
        process.env.CHROMIUM_PATH = launcher;
        const page = await open({answer: () => ({json: {}}), path: BLANK});
        const cmdlines = alive(page).map(p => fs.readFileSync(`/proc/${p}/cmdline`, 'latin1'));
        assert.ok(cmdlines.length > 1);
        if (how === 'alone') assert.ok(!alive(page).includes(String(page.pid)), 'the launcher itself has ended');
        else assert.ok(cmdlines.some(c => c.includes('sleep')), 'the helper runs');
        await page.close();
        assertGone(page);
      }
    } finally {
      if (before === undefined) delete process.env.CHROMIUM_PATH; else process.env.CHROMIUM_PATH = before;
      fs.rmSync(dir, {recursive: true});
    }
  });

  browserTest('a test that stops or throws leaves no browser', async () => {
    for (const how of ['throw', 'SIGTERM', 'SIGINT']) {
      const child = spawn(process.execPath, [__filename], {env: {...process.env, HADES_CHROME_TEST_CHILD: how}, stdio: ['ignore', 'pipe', 'pipe']});
      const ended = new Promise(done => child.on('close', (code, signal) => done({code, signal})));
      let out = '', err = '';
      child.stdout.on('data', d => out += d);
      child.stderr.on('data', d => err += d);
      await eventually(() => out.includes('\n') || child.exitCode !== null, 'the second process to open its page', 3 * SLOW);
      assert.ok(out.includes('\n'), err);
      const browser = JSON.parse(out);
      if (how !== 'throw') { assert.ok(alive(browser).length > 1); child.kill(how); }
      const {code, signal} = await ended;
      if (how === 'throw') { assert.equal(code, 1); assert.match(err, /thrown on purpose/); } else assert.equal(signal, how);
      assertGone(browser);
    }
  });

  // --- the world, without a browser ---

  const get = (w, path, params = {}) => w.answer({path, params, headers: {}});
  const overview = async (w, group, after) => {
    const {status, json} = await get(w, '/api/overview', {...group && {group}, ...after && {after}});
    assert.equal(status, 200, JSON.stringify(json));
    return json;
  };
  /// Every page of `read(after)`, with a limit, so that a cursor that stands still is a failure and no hang.
  async function pages(read) {
    const all = [];
    for (let after; all.length < 50; ) {
      const page = await read(after);
      all.push(page);
      if (page.more === null) return all;
      after = page.more;
    }
    assert.fail('50 pages and no end');
  }
  const kinds = reply => reply.children.reduce((n, c) => ({...n, [c.kind]: (n[c.kind] || 0) + 1}), {});

  test('the world pages by cursor', async () => {
    const w = world(), group = w.id('Downloads');
    const all = await pages(after => overview(w, group, after));
    assert.equal(all.length, 12);
    assert.ok(all.every(p => p.children.length === 100 && p.children_total === 1200));
    const names = all.flatMap(p => p.children.map(c => c.name));
    assert.equal(new Set(names).size, 1200);
    assert.deepEqual(names, [...names].sort());
    // The row that a cursor names may be gone. The next page still starts after it.
    const [first, second] = all;
    w.remove(first.children.at(-1).id);
    assert.deepEqual((await overview(w, group, first.more)).children, second.children);
    // A cursor belongs to one group.
    const {status, json} = await get(w, '/api/overview', {group: w.id('Projects'), after: first.more});
    assert.deepEqual([status, json], [400, {code: 'INVALID_PARAMS', error: `invalid parameter 'after': the cursor was not given for this group`}]);
  });

  test('the world holds what the plan says', async () => {
    const w = world(), top = await overview(w), src = 'Projects/HADES/src';
    assert.deepEqual(kinds(top), {folder: 25, file: 3, collection: 1});
    assert.deepEqual(top.children.at(-1), {id: 'notes_nodes', kind: 'collection', name: 'notes_nodes', counts: {rows: 12}});
    assert.deepEqual(top.summary, {revision: 43, computed_at: '2026-12-24T18:03:11Z', stale: false});
    assert.equal(top.children.filter(c => c.closed).length, 1);
    assert.equal(top.children.filter(c => c.present === false).length, 1);
    assert.equal(LONG.length, 255);
    for (const name of [HOSTILE, LONG]) assert.ok(top.children.some(c => c.name === name));
    assert.deepEqual(new Set(top.children.filter(c => c.kind === 'file').map(c => c.state)), new Set(['current', 'drifted', 'mapped']));
    assert.deepEqual(kinds(await overview(w, w.id('Projects'))), {folder: 40});
    assert.deepEqual(kinds(await overview(w, w.id('Projects/HADES'))), {folder: 12, file: 8});

    const inside = await overview(w, w.id(src));
    assert.deepEqual(inside.group.place, ['top', w.id('Projects'), w.id('Projects/HADES')]);
    assert.deepEqual(inside.groups[w.id('Projects')], {name: 'Projects'});
    const read = inside.children.filter(c => c.reading);
    assert.deepEqual(read.map(c => [c.name, c.reading.split('/')[0]]), [['dispatch.rs', 'codebase_files'], ['guide.md', 'documents']]);
    assert.equal(inside.children.filter(c => c.state === 'mapped').length, 60);
    const file = await overview(w, w.id(`${src}/dispatch.rs`));
    assert.deepEqual([kinds(file), file.order], [{symbol: 40}, 'symbols by line']);
    assert.ok(file.links.length >= 30);
  });

  test('the counts and the links of the world add up', async () => {
    const w = world(), top = await overview(w);
    // Counted here from the pages, folder by folder.
    async function walk(id) {
      const rows = (await pages(after => overview(w, id, after))).flatMap(p => p.children);
      let files = rows.filter(c => c.kind === 'file').length;
      for (const c of rows) if (c.kind === 'folder' && !c.closed) {
        const below = await walk(c.id);
        assert.equal(c.counts.files, below, c.name);
        files += below;
      }
      return files;
    }
    assert.equal(top.group.counts.files, await walk('top'));
    const {counts} = top.group;
    assert.equal(Object.values(counts.state).reduce((a, b) => a + b), counts.files);
    assert.equal(Object.values(counts.route).reduce((a, b) => a + b), counts.files);
    const ids = new Set(top.children.map(c => c.id));
    assert.ok(top.links.length > 3 && top.links.every(l => ids.has(l.from) && ids.has(l.to)));
    assert.equal(top.links_total, top.links.length);
    // The links of a group with its neighbors are those of the level above that touch it.
    const projects = await overview(w, w.id('Projects'));
    const touching = top.links.filter(l => [l.from, l.to].includes(projects.group.id)).reduce((n, l) => n + l.count, 0);
    assert.equal(projects.beside.reduce((n, b) => n + b.count, 0), touching);
    assert.equal(projects.links_out, touching);
    // A link that ends at the folder itself stands for that folder.
    const hades = await overview(w, w.id('Projects/HADES'));
    assert.equal(hades.links.filter(l => l.to === hades.group.id).length, 1);
  });

  test('the 120 callers of dispatch come in three pages', async () => {
    const w = world(), node = 'codebase_symbols/dispatch';
    const around = async after => {
      const {status, json} = await get(w, '/api/around', {node, ...after && {after}});
      assert.equal(status, 200, JSON.stringify(json));
      return json;
    };
    const all = await pages(around);
    assert.deepEqual(all.map(p => p.edges.length), [50, 50, 20]);
    assert.deepEqual(all[0].relations, [{relation: 'codebase_calls_edges', direction: 'inbound', total: 111, returned: 41},
      {relation: 'notes_edges', direction: 'inbound', total: 9, returned: 9}]);
    assert.equal(new Set(all.flatMap(p => p.edges.map(e => e.id))).size, 120);
    const nodes = all.flatMap(p => p.nodes), file = w.id('Projects/HADES/src/dispatch.rs');
    const last = n => n.missing ? 'gone' : n.place.at(-1);
    const by = nodes.reduce((n, x) => n.set(last(x), (n.get(last(x)) || 0) + 1), new Map());
    assert.deepEqual([...by.values()].sort((a, b) => a - b), [1, 9, 30, 80]);
    assert.equal(by.get(file), 30);
    assert.deepEqual(nodes.filter(n => n.missing), [{id: 'codebase_symbols/gone_caller', depth: 1, missing: true}]);
    const service = all[0].nodes.find(n => n.label === 'handle_request').place.at(-1);
    assert.deepEqual(all[0].groups[service], {name: 'service.rs', reading: service.replace('home_files', 'codebase_files')});
    for (const p of all) for (const n of [p.node, ...p.nodes]) for (const id of n.place || []) assert.ok(p.groups[id], id);

    const {json: place} = await get(w, '/api/around', {node, depth: '0'});
    assert.deepEqual([place.nodes, place.edges, place.more, place.relations.map(r => [r.total, r.returned])], [[], [], null, [[111, 0], [9, 0]]]);
    assert.deepEqual(place.node.place.at(-1), file);
    assert.equal((await get(w, '/api/around', {node, depth: '2'})).status, 400);
  });

  test('a world without a map shows its collections', async () => {
    const w = world({map: false}), top = await overview(w);
    assert.deepEqual([top.grouping, 'summary' in top, top.order], ['collection', false, 'collections by name']);
    assert.ok(top.children.every(c => c.kind === 'collection' && c.counts.rows > 0));
    for (const l of top.links) assert.deepEqual(Object.keys(l), ['relation', 'from_groups', 'to_groups', 'count']);
    const rows = await pages(after => overview(w, 'codebase_symbols', after));
    assert.equal(rows.flatMap(p => p.children).length, top.children.find(c => c.id === 'codebase_symbols').counts.rows);
    const {json} = await get(w, '/api/around', {node: 'codebase_symbols/dispatch', depth: '0'});
    assert.deepEqual(json.node.place, ['top', 'codebase_symbols']);
  });

  test('the counts of a missing and of an old summary', async () => {
    const missing = await overview(world({missing: true}));
    assert.deepEqual(missing.summary, {missing: true});
    assert.ok(missing.children.every(c => c.kind === 'collection' || !('counts' in c) || c.reading));
    assert.ok(!('counts' in missing.group) && !('links' in missing) && !('links_out' in missing));
    assert.equal((await overview(world({stale: true, revision: 7}))).summary.stale, true);

    const w = world(), id = w.id('Projects/HADES/README.md');
    const before = (await overview(w)).group.counts.files;
    w.remove(id);
    const old = await overview(w);
    assert.deepEqual([old.summary.stale, old.summary.revision, old.group.counts.files], [true, 43, before]);
    assert.ok(!(await overview(w, w.id('Projects/HADES'))).children.some(c => c.id === id));
    w.setRevision(44);
    const now = await overview(w);
    assert.deepEqual([now.summary.stale, now.summary.revision, now.group.counts.files], [false, 44, before - 1]);
    assert.notEqual(now.summary.computed_at, old.summary.computed_at);
    assert.throws(() => w.remove('home_files/none'), /home_files\/none/);
  });

  test('a path of the world can fail, and one reply can be held', async () => {
    const w = world();
    const mend = w.fail('/api/overview', 503, {code: 'VIEWER_BUSY', error: 'busy'});
    assert.deepEqual(await get(w, '/api/overview'), {status: 503, json: {code: 'VIEWER_BUSY', error: 'busy'}});
    assert.equal((await get(w, '/api/start')).status, 200);
    mend();
    assert.equal((await get(w, '/api/overview')).status, 200);

    const release = w.hold('/api/overview'), order = [];
    const held = get(w, '/api/overview', {group: w.id('Projects')}).then(r => order.push(r.json.group.name));
    await get(w, '/api/overview', {group: w.id('Downloads')}).then(r => order.push(r.json.group.name));
    release();
    await held;
    assert.deepEqual(order, ['Downloads', 'Projects']);
  });

  test('what the world does not hold is refused as the viewer does it', async () => {
    const w = world(), none = `home_folders/${'0'.repeat(32)}`;
    const cases = [
      ['/api/overview', {group: none}, 404, 'NOT_FOUND', `node not found: ${none}`],
      ['/api/overview', {group: 'home_schema'}, 400, 'INVALID_PARAMS'],
      ['/api/overview', {group: w.id('Projects/HADES/LICENSE')}, 400, 'INVALID_PARAMS'],
      ['/api/around', {node: none}, 404, 'NOT_FOUND', `node not found: ${none}`],
      ['/api/around', {}, 400, 'INVALID_PARAMS'],
      ['/api/node', {id: 'documents/none'}, 404, 'NOT_FOUND'],
      ['/api/node', {}, 400, 'INVALID_PARAMS'],
    ];
    for (const [path, params, status, code, error] of cases) {
      const reply = await get(w, path, params);
      assert.deepEqual([reply.status, reply.json.code], [status, code], JSON.stringify(params));
      assert.deepEqual(Object.keys(reply.json), ['code', 'error']);
      if (error) assert.equal(reply.json.error, error);
    }
    assert.equal(await get(w, '/api/search', {text: 'a'}), undefined);
    const {json: node} = await get(w, '/api/node', {id: 'codebase_symbols/dispatch'});
    assert.deepEqual([Object.keys(node), node.label], [['id', 'collection', 'label', 'degree', 'attrs'], 'dispatch']);
    const {json: start} = await get(w, '/api/start');
    assert.deepEqual([Object.keys(start), start.database], [['database', 'graphs', 'collections'], 'laptop_kb']);
    assert.ok(start.collections.every(c => Object.keys(c).join() === 'name,type,count'));
  });
}
