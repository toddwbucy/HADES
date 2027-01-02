/* The page in a real Chromium, over its debugging port. No package is needed.
 * `the_page_works_in_a_browser` in tests/viewer_without_hades.rs starts it with a
 * real hades-viewer behind it and a fake endpoint behind that.
 *
 * VIEWER_LINK: the link that hades-viewer printed. BROWSER_PROFILE: an empty
 * folder. CHROMIUM_PATH: the browser. BROWSER_SHOTS: a folder for pictures. */
const assert = require('node:assert/strict');
const fs = require('node:fs'), path = require('node:path');
const {spawn} = require('node:child_process');
const {CHROMIUM_PATH, VIEWER_LINK, BROWSER_PROFILE, BROWSER_SHOTS} = process.env;
const COMMAND_MS = 20000, UNTIL_MS = 15000;
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));

function devtools(child) {
  return new Promise((resolve, reject) => {
    let text = '';
    child.stderr.on('data', part => {
      text += part;
      const found = text.match(/DevTools listening on (ws:\S+)/);
      if (found) resolve(found[1]);
    });
    child.on('exit', () => reject(new Error(`the browser ended: ${text.slice(-500)}`)));
    setTimeout(() => reject(new Error('the browser gave no debugging port')), 20000).unref();
  });
}

(async () => {
  const child = spawn(CHROMIUM_PATH, ['--headless=new', '--no-first-run', '--disable-background-networking',
    '--disable-component-update', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--window-size=1440,1000',
    '--remote-debugging-port=0', `--user-data-dir=${BROWSER_PROFILE}`, 'about:blank'], {stdio:['ignore', 'ignore', 'pipe']});
  try {
    const socket = new WebSocket(await devtools(child));
    await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
    let next = 0; const waiting = new Map(), problems = [], requests = [];
    /// Ends one command, once: by its answer, by its time limit or by the end of
    /// the connection.
    const settle = (id, error, result) => {
      const command = waiting.get(id); if (!command) return;
      waiting.delete(id); clearTimeout(command.timer);
      if (error) command.reject(error); else command.resolve(result);
    };
    const open = () => socket.readyState === WebSocket.OPEN;
    const closed = () => new Error('the connection to the browser is closed');
    socket.onclose = socket.onerror = () => { for (const id of [...waiting.keys()]) settle(id, closed()); };
    socket.onmessage = ({data}) => {
      const {id, result, error, method, params} = JSON.parse(data);
      if (id) { settle(id, error && new Error(error.message), result); return; }
      if (method === 'Runtime.exceptionThrown') problems.push(params.exceptionDetails.exception?.description || params.exceptionDetails.text);
      if (method === 'Runtime.consoleAPICalled' && params.type === 'error') problems.push(params.args.map(a => a.value ?? a.description).join(' '));
      // What the page's policy blocks is an entry here.
      if (method === 'Log.entryAdded' && params.entry.level === 'error') problems.push(`${params.entry.text} ${params.entry.url || ''}`);
      if (method === 'Network.requestWillBeSent') requests.push(params.request);
    };
    const send = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
      if (!open()) { reject(closed()); return; }
      const id = ++next, timer = setTimeout(() => settle(id, new Error(`the browser did not answer ${method}`)), COMMAND_MS);
      waiting.set(id, {resolve, reject, timer}); socket.send(JSON.stringify({id, method, params, sessionId}));
    });
    /// A tab of the one browser: two tabs share the cookie and the storage.
    async function tab(url, where = {}) {
      const {targetId} = await send('Target.createTarget', {url:'about:blank', ...where});
      const {sessionId} = await send('Target.attachToTarget', {targetId, flatten:true});
      const ask = (method, params) => send(method, params, sessionId);
      for (const domain of ['Runtime', 'Log', 'Network', 'Page']) await ask(`${domain}.enable`);
      const run = async expression => {
        const {result, exceptionDetails} = await ask('Runtime.evaluate', {expression, awaitPromise:true, returnByValue:true});
        if (exceptionDetails) throw new Error(`${expression}: ${exceptionDetails.exception?.description}`);
        return result.value;
      };
      const until = async (expression, what = expression) => {
        for (const end = Date.now() + UNTIL_MS; Date.now() < end; await wait(50)) {
          if (await run(`!!(${expression})`).catch(error => { if (open()) return false; throw error; })) return;
        }
        throw new Error(`never came: ${what}\n${await run('document.body.innerText').catch(() => '')}`);
      };
      const press = async ({x, y}, clickCount = 1) => {
        await ask('Input.dispatchMouseEvent', {type:'mouseMoved', x, y});
        for (const type of ['mousePressed', 'mouseReleased']) await ask('Input.dispatchMouseEvent', {type, x, y, button:'left', clickCount});
      };
      const mouse = (type, x, y) => ask('Input.dispatchMouseEvent', {type, x, y, button:type === 'mouseMoved' ? 'none' : 'left', buttons:type === 'mouseReleased' ? 0 : 1, clickCount:type === 'mouseMoved' ? 0 : 1});
      const click = async selector => press(await run(`(() => { const e = document.querySelector(${JSON.stringify(selector)});
        e.scrollIntoView({block:'nearest'}); const r = e.getBoundingClientRect(); return {x:r.x + r.width / 2, y:r.y + r.height / 2}; })()`));
      const size = (width, height) => ask('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor:1, mobile:false});
      const shot = async name => {
        if (!BROWSER_SHOTS) return;
        const {data} = await ask('Page.captureScreenshot', {format:'png'});
        fs.writeFileSync(path.join(BROWSER_SHOTS, `${name}.png`), Buffer.from(data, 'base64'));
      };
      await ask('Page.navigate', {url});
      return {run, until, press, mouse, click, size, shot, front:() => ask('Page.bringToFront')};
    }

    // --- the link, and the empty page ---
    const page = await tab(VIEWER_LINK);
    const {run, until, click} = page;
    const text = id => run(`document.getElementById('${id}').textContent`);
    await until("location.pathname === '/' && document.getElementById('db-name')?.textContent === 'laptop_kb'");
    assert.equal(await run('location.href.includes("key=")'), false, 'the address holds no key');
    assert.equal(await run('document.cookie'), '', 'no script reads the cookie');
    assert.equal(await text('reader-body'), 'Open a document, a file or a search hit to start.');
    assert.equal(await run('graph.order'), 0);
    await page.shot('1-start');

    // --- a list, a document, and its neighbor by a double click on the map ---
    await click('#start-tabs button'); await until("document.querySelector('#start-list button')");
    assert.equal(await text('start-status'), '2 documents.');
    await click('#start-list button');
    await until("document.getElementById('reader-title').textContent === 'Pooling after the window'");
    await wait(800); // The camera moves to the node.
    const node = await run(`(() => { const r = document.querySelector('#canvas').getBoundingClientRect();
      const p = renderer.graphToViewport(graph.getNodeAttributes('documents/paper_a')); return {x:r.x + p.x, y:r.y + p.y}; })()`);
    await page.press(node); await page.press(node, 2);
    await until('graph.order === 2 && graph.size === 1', 'the neighbor');
    await until("document.querySelector('#reader-links').textContent.includes('has_chunk')");
    // The layout runs in a worker made from a blob, which the policy has to allow.
    const before = await run("graph.getNodeAttribute('chunks/paper_a_chunk_0', 'x')");
    await until(`graph.getNodeAttribute('chunks/paper_a_chunk_0', 'x') !== ${before}`, 'the layout moves a node');
    await until('!layout.isRunning()', 'the layout ends');
    assert.ok(await run(`graph.nodes().every(id => { const p = renderer.graphToViewport(graph.getNodeAttributes(id)), r = document.querySelector('#canvas');
      return p.x > 0 && p.y > 0 && p.x < r.clientWidth && p.y < r.clientHeight; })`), 'every node of a small map is in view');

    // --- the text, and a quotation of it ---
    await click('#reader-actions button');
    await until("document.getElementById('reader-body').textContent.includes('Each passage is then pooled')");
    // The two passages share two words, which the page shows once.
    assert.equal(await text('reader-body'), 'Late chunking reads the whole window first. Each passage is then pooled.');
    assert.equal(await text('reader-note'), '');
    await page.shot('2-text');
    await run(`(() => { const t = document.querySelector('#reader-body').firstChild, r = document.createRange();
      r.setStart(t, 0); r.setEnd(t, 13); getSelection().removeAllRanges(); getSelection().addRange(r); })()`);
    await run("document.getElementById('add-context').click()");
    assert.equal(await run("document.querySelector('#context-items').textContent.includes('Late chunking')"), true);

    // --- a search, and its hit ---
    await run("document.getElementById('search-query').value = 'how late chunking works'");
    await click('#search-submit'); await until("document.querySelectorAll('#search-results .search-hit').length === 3");
    await click('#search-results .search-hit');
    await until("state.selected === 'chunks/paper_a_chunk_0' && document.getElementById('reader-body').textContent === 'Late chunking reads the whole window first.'");
    await page.shot('3-hit');

    // --- a relationship, by its link, in a second tab ---
    await run("inspectEdge('paper_chunk_edges/paper_a_has_chunk_0')");
    const second = await tab(await run('location.href'));
    await second.until("document.getElementById('reader-kind').textContent === 'Relationship'");

    // --- the original PDF, at the page of a passage, and the text in its place ---
    const paper = await tab(`${new URL(VIEWER_LINK).origin}/?db=laptop_kb&node=chunks/made_up_chunk_1`);
    await paper.front();
    await paper.until("document.getElementById('pdf-place').textContent === 'The passage is on page 2 of 3.'", 'the page of the passage');
    assert.equal(await paper.run("document.getElementById('reader-title').textContent"), 'Made up.pdf');
    await paper.until("document.querySelector('.pdf-page[data-page=\"2\"] .textLayer')?.textContent.includes('river carries')", 'the words of page 2');
    assert.ok(await paper.run(`(() => { const c = document.querySelector('.pdf-page[data-page="2"] canvas');
      const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; for (let i = 0; i < d.length; i += 4) if (d[i] < 90 && d[i + 3] > 200) return true; return false; })()`), 'page 2 is drawn');
    await wait(200);
    assert.ok(await paper.run(`(() => { const p = document.querySelector('.pdf-page[data-page="2"]').getBoundingClientRect(), r = document.getElementById('reader').getBoundingClientRect();
      return p.top >= r.top && p.top < r.top + 120; })()`), 'page 2 is at the top of the reader');
    assert.equal(await paper.run("document.getElementById('reader-body').offsetHeight"), 0);
    assert.ok(await paper.run('document.documentElement.scrollHeight <= innerHeight + 1'), 'the PDF scrolls in the reader alone');
    await paper.shot('5-pdf');
    await paper.click('#pdf-toggle');
    assert.ok(await paper.run("document.getElementById('reader-body').offsetHeight > 0 && document.getElementById('reader-body').textContent.includes('small stones') && !document.getElementById('pdf-pages').offsetHeight"));
    await paper.click('#pdf-toggle');
    await paper.until("document.getElementById('pdf-place').textContent === 'The passage is on page 2 of 3.'");

    // The unseen words lie on the drawn ones: on a page of another unit, a plain one and a turned one.
    for (const number of [1, 2, 3]) {
      const page = `document.querySelector('.pdf-page[data-page="${number}"]')`;
      await paper.run(`${page}.scrollIntoView()`);
      await paper.until(`${page}.querySelector('canvas') && ${page}.querySelector('.textLayer span')`, `page ${number}`);
      await wait(200);
      const {ink, words} = await paper.run(`(() => { const page = ${page}, c = page.querySelector('canvas'), at = c.getBoundingClientRect();
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let l = 1e9, t = 1e9, r = 0, b = 0;
        for (let y = 0; y < c.height; y++) for (let x = 0; x < c.width; x++) if (d[4 * (y * c.width + x)] < 128) { l = Math.min(l, x); r = Math.max(r, x); t = Math.min(t, y); b = Math.max(b, y); }
        const k = at.width / c.width, w = page.querySelector('.textLayer span').getBoundingClientRect();
        return {ink:[at.left + l * k, at.top + t * k, at.left + r * k, at.top + b * k], words:[w.left, w.top, w.right, w.bottom]}; })()`);
      for (let side = 0; side < 4; side++) assert.ok(Math.abs(ink[side] - words[side]) < 14, `page ${number}: the words ${words.map(Math.round)} lie on the ink ${ink.map(Math.round)}`);
    }

    // A PDF that comes late and is closed takes nothing from the one that is shown.
    await paper.run(`(async () => { window.T = document.createElement('div'); T.style.cssText = 'position:fixed;top:0;left:0;width:400px;z-index:9'; document.body.append(T);
      window.B = await api('/api/original', {parent:'made_up'}, r => r.arrayBuffer());
      const shown = await HadesOriginal.open(T, new Uint8Array(B.slice(0))), late = await HadesOriginal.open(T, new Uint8Array(B.slice(0)));
      late.close(); window.left = T.querySelectorAll('.pdf-page').length; shown.close(); })()`);
    assert.equal(await paper.run('left'), 3, 'the shown PDF keeps its pages');
    assert.equal(await paper.run('T.childElementCount'), 0);

    // A page that leaves while it is drawn keeps no picture.
    await paper.run(`(async () => { const real = window.requestAnimationFrame, held = []; window.requestAnimationFrame = f => held.push(f);
      const pdf = await HadesOriginal.open(T, new Uint8Array(B.slice(0))), rest = n => new Promise(done => setTimeout(done, n));
      for (let i = 0; i < 50 && !held.length; i++) await rest(50);
      window.waited = held.length; T.style.display = 'none'; await rest(400);
      window.requestAnimationFrame = real; for (const f of held) real(f); await rest(600);
      window.kept = T.querySelectorAll('canvas').length; pdf.close(); T.remove(); })()`);
    assert.ok(await paper.run('waited') > 0, 'a page was being drawn');
    assert.equal(await paper.run('kept'), 0, 'no picture of a page that left');

    // --- every request went to this machine's viewer ---
    const origin = new URL(VIEWER_LINK).origin;
    for (const {url, method} of requests) {
      assert.ok(url.startsWith(`${origin}/`) || /^(data|blob|about):/.test(url), `a request to ${url}`);
      assert.equal(method, 'GET');
    }
    assert.ok(requests.some(({url}) => url.includes('/api/neighbors')));

    // --- the columns: a drag, a double click, a fold, and a reload ---
    await page.front();
    const edge = id => run(`(() => { const r = document.getElementById('${id}').getBoundingClientRect(); return {x:r.left, y:r.top, width:r.width, height:r.height}; })()`);
    const drag = async (id, dx, dy = 0) => {
      const r = await edge(id), x = r.x + r.width / 2, y = r.y + r.height * 0.8;
      await page.mouse('mousePressed', x, y); await page.mouse('mouseMoved', x + dx, y + dy); await page.mouse('mouseReleased', x + dx, y + dy); await wait(150);
    };
    for (const [bar, column, dx] of [['gap-left', 'controls', 120], ['gap-right', 'inspector', -120]]) {
      const before = (await edge(column)).width, map = (await edge('canvas')).width;
      await drag(bar, dx);
      const now = (await edge(column)).width;
      assert.ok(Math.abs(now - before - 120) < 2, `${column} grows by the drag: from ${before} to ${now}`);
      assert.ok((await edge('canvas')).width < map);
      assert.equal(await run("document.querySelector('#graph canvas').clientWidth === document.getElementById('graph').clientWidth"), true, 'the map is drawn at its new size');
    }
    // The arrow keys start from what is seen, in each layout and with no share kept.
    const key = name => run(`document.getElementById('gap-map').onkeydown({key:'${name}', target:document.getElementById('gap-map'), preventDefault() {}})`);
    const reader = (await edge('reader')).height;
    await key('ArrowDown'); assert.ok((await edge('reader')).height > reader + 10, 'down gives the reader more');
    await key('ArrowUp'); assert.ok(Math.abs((await edge('reader')).height - reader) < 8, 'up takes it back');
    const high = (await edge('canvas')).height; await drag('gap-map', 0, -100);
    assert.ok((await edge('canvas')).height > high + 60, 'the map takes what the reader gives');
    const roomy = (await edge('canvas')).width;
    await click('#fold-left'); await click('#fold-right'); await wait(150);
    assert.equal((await edge('controls')).width + (await edge('inspector')).width, 0);
    assert.ok((await edge('canvas')).width > roomy + 400, 'both columns give their room to the map');
    await page.shot('3-folded');
    await run('location.reload()'); await wait(300); await until("typeof graph === 'object' && document.body.classList.contains('fold-left')", 'the fold is kept');
    await click('#fold-left'); await click('#fold-right'); await wait(150);
    const given = (await edge('controls')).width;
    const at = await edge('gap-left'); await page.press({x:at.x + 16, y:at.y + at.height * 0.8}, 1); await page.press({x:at.x + 16, y:at.y + at.height * 0.8}, 2); await wait(150);
    assert.ok((await edge('controls')).width < given - 80, 'a double click puts the width back');

    // --- the layouts ---
    const box = id => run(`(() => { const r = document.getElementById('${id}').getBoundingClientRect(); return {left:r.left, right:r.right, top:r.top, bottom:r.bottom}; })()`);
    const layout = async name => {
      await run(`(() => { const p = document.getElementById('workspace-layout'); p.value = '${name}'; p.dispatchEvent(new Event('change', {bubbles:true})); })()`);
      await wait(150);
    };
    assert.ok(await run('document.documentElement.scrollHeight <= innerHeight + 1'), 'the page stays within the window');
    await page.size(3840, 2160); await layout('wide');
    const panes = [];
    for (const id of ['controls', 'reader', 'canvas', 'inspector']) panes.push(await box(id));
    for (let i = 1; i < panes.length; i++) assert.ok(panes[i].left >= panes[i - 1].right - 1, 'wide panes sit side by side');
    await page.size(1440, 1000); await layout('compact');
    assert.ok((await box('canvas')).top >= (await box('reader')).bottom - 1, 'compact puts the graph below the reader');
    await layout('auto'); await page.size(390, 844); await wait(150);
    assert.ok(await run('document.documentElement.scrollWidth <= innerWidth + 1'), 'no sideways scroll on a phone');
    await page.shot('4-narrow');
    assert.deepEqual(problems, []);

    // --- a browser that never opened the link ---
    const {browserContextId} = await send('Target.createBrowserContext');
    const stranger = await tab(`${origin}/`, {browserContextId});
    await stranger.until("location.href !== 'about:blank' && document.body.innerText", 'the refusal page');
    assert.equal(await stranger.run('document.body.innerText'), 'Open the link that hades-viewer printed when it started.');
    console.log('Browser checks passed: link, empty start, list, double click, layout worker, text, quotation, search, deep link, original PDF, one origin, layouts, no page errors.');
  } finally {
    child.kill();
    // A browser that hangs does not end on the first signal.
    setTimeout(() => child.kill('SIGKILL'), 5000).unref();
    await new Promise(resolve => (child.exitCode === null && child.signalCode === null ? child.on('exit', resolve) : resolve()));
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
