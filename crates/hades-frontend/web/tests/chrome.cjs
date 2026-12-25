/* The viewer's page in a real Chrome, with no server and no network (g11, s57).

   Chrome speaks its debugging protocol over a pipe, so no port is opened and no package is needed. Every
   request is caught in the browser and answered here: a file of `web/`, or what the test gives for `/api/`.
   The replies carry the policy of `src/access.rs`, and the two gates of the viewer stand before each answer.
   So a page that passes here has passed the rules that it meets in the real viewer, but for the cookie.

   It runs on Linux, as the viewer's CI does. The search for left-over processes reads /proc. */
const {spawn} = require('node:child_process');
const {randomBytes} = require('node:crypto');
const fs = require('node:fs'), os = require('node:os'), path = require('node:path');
const test = require('node:test');

const ORIGIN = 'http://viewer.invalid', WEB = path.join(__dirname, '..');
const BLANK = '/tests-blank';                                 // a page of this driver, with the viewer's policy
const KEY_HEADER = 'x-hades-page-key', DATABASE_HEADER = 'x-hades-database';
const TYPES = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.png': 'image/png', '.json': 'application/json'};
// A cold start took 36 seconds on a machine with many builds beside it.
const START_LIMIT = 180000, LIMIT = 30000;
// A command waits longer than an answer, so that the message names the answer that did not come.
const MARGIN = 10000;
const LACK = 'no Chrome or Chromium is on PATH, and CHROMIUM_PATH is not set';
const FLAGS = ['--headless=new', '--remote-debugging-pipe', '--no-first-run', '--no-sandbox', '--disable-background-networking',
  '--host-resolver-rules=MAP * ~NOTFOUND', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'];
const KEYS = {Escape: ['Escape', 27], Enter: ['Enter', 13, '\r'], Tab: ['Tab', 9], ArrowDown: ['ArrowDown', 40],
  ArrowUp: ['ArrowUp', 38], ' ': ['Space', 32, ' ']};

/// The policy as `access.rs` sends it. In a Rust string a backslash at the end of a line takes the line
/// break and the spaces after it away.
function policyIn(source) {
  const found = /const POLICY: &str = "([^"]+)";/.exec(source);
  const policy = found && found[1].replace(/\\\n\s*/g, '');
  if (!policy || policy.includes('\\')) throw Error('src/access.rs holds no POLICY that chrome.cjs can read');
  return policy;
}

function findBrowser(env = process.env) {
  if (env.CHROMIUM_PATH) return env.CHROMIUM_PATH;            // not checked: a wrong one must fail, not skip
  const dirs = (env.PATH || '').split(path.delimiter).filter(Boolean);
  for (const name of ['google-chrome', 'chromium', 'chromium-browser']) for (const dir of dirs) {
    const file = path.join(dir, name);
    try { fs.accessSync(file, fs.constants.X_OK); if (fs.statSync(file).isFile()) return file; } catch { /* not here */ }
  }
  return null;
}

/// The browser, or null after the test `t` was skipped. In CI the lack of one is a failure, or else
/// the page tests could stop running there and nobody would see it.
function needBrowser(t, env = process.env) {
  const found = findBrowser(env);
  if (!found && env.HADES_BROWSER_TESTS === '1') throw Error(`${LACK}. HADES_BROWSER_TESTS=1 makes this a failure.`);
  if (!found) t.skip(LACK);
  return found;
}

const pause = ms => new Promise(done => setTimeout(done, ms));
/// Waits until `check` gives a true value, and returns it.
async function eventually(check, what, ms = LIMIT) {
  for (const end = Date.now() + ms; ; await pause(20)) {
    const value = check();
    if (value) return value;
    if (Date.now() > end) throw Error(`waited ${ms} ms for ${what}`);
  }
}

/// All processes that a start made and that still run. Chrome's crash handlers have sessions of their own, and
/// a launcher may leave the browser behind in another one. Those keep the environment, where HOME is the profile
/// folder. Chrome's helpers overwrite theirs, but stay in the session of their browser. So each session that was
/// found is kept in `sessions`: the helpers outlive the browser by a moment, and still write to the folder.
/// The environment of a process that was there before (`born`, in ticks since the machine's start) is not read:
/// such a read waits for the memory of a busy process, and over all processes it took a minute under load.
function processesOf({sessions, dir, born}) {
  const read = (p, name) => { try { return fs.readFileSync(`/proc/${p}/${name}`, 'latin1'); } catch { return ''; } };
  const all = fs.readdirSync('/proc').filter(p => /^\d+$/.test(p) && +p !== process.pid).map(p => {
    const fields = read(p, 'stat').split(') ').pop().split(' ');
    return {pid: +p, state: fields[0], session: +fields[3], started: +fields[19]};
  }).filter(p => p.state && p.state !== 'Z');
  // None of these sessions is the test's own: the first process got a new one, and so has all that it starts.
  for (const p of all) if (p.started >= born && !sessions.has(p.session) && read(p.pid, 'environ').split('\0').includes(`HOME=${dir}`)) sessions.add(p.session);
  return all.filter(p => sessions.has(p.session)).map(p => p.pid);
}

/// Ends them and removes the folder. Synchronous, since a process that is going down can wait for nothing.
/// Killed and not asked to leave: nothing in the profile is worth keeping.
function clear(page) {
  const cell = new Int32Array(new SharedArrayBuffer(4));
  for (const end = Date.now() + 60000; ; Atomics.wait(cell, 0, 0, 20)) {
    const left = processesOf(page);
    if (!left.length) break;
    // First the signal and then the clock: on a loaded machine one search alone can outlast the limit.
    for (const p of left) try { process.kill(p, 'SIGKILL'); } catch { /* it ended by itself */ }
    if (Date.now() > end) throw Error(`the browser's processes ${left} did not end`);
  }
  fs.rmSync(page.dir, {recursive: true, force: true, maxRetries: 5, retryDelay: 50});
}

const running = new Set();
const clearAll = () => { for (const page of running) { clear(page); running.delete(page); } };
let watched = false;
/// A test process that throws passes `exit`. One that is stopped does not, so the signals need their own way.
/// Nothing can be done at SIGKILL: Chrome then ends by itself when its pipe closes, but the folder stays.
function watchTheEnd() {
  if (watched) return;
  watched = true;
  process.on('exit', clearAll);
  for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.once(signal, () => {
    clearAll();
    process.removeAllListeners(signal);
    process.kill(process.pid, signal);
  });
}

class Page {
  #child; #answer; #policy; #database; #limit = START_LIMIT; #key = randomBytes(32).toString('hex');
  #session; #frame; #loader = null; #loaded = new Set(); #moves = 0;
  #sent = 0; #waiting = new Map(); #open = new Set(); #fault = null; #closed = null; #stderr = '';
  requests = []; errors = [];
  outside = [];                                               // addresses off the viewer that were asked for. All were refused

  constructor({answer, database}) {
    this.#policy = policyIn(fs.readFileSync(path.join(WEB, '../src/access.rs'), 'utf8'));
    Object.assign(this, {dir: fs.mkdtempSync(path.join(os.tmpdir(), 'hades-chrome-'))});
    [this.#answer, this.#database] = [answer, database];
  }

  // --- the start and the end ---

  async start(program, {path: first, width, height, limit}) {
    running.add(this);
    watchTheEnd();
    // A small environment. Settings of the person's own browser, a proxy or a desktop bus must not reach it, and
    // what it writes must stay in the folder that is removed.
    const {PATH, LANG, TZ} = process.env, env = {PATH, HOME: this.dir, TMPDIR: this.dir, ...LANG && {LANG}, ...TZ && {TZ}};
    const born = os.uptime() * 100 - 100;                     // a second of room
    const child = this.#child = spawn(program, [...FLAGS, `--user-data-dir=${this.dir}`, 'about:blank'],
      {detached: true, env, stdio: ['ignore', 'ignore', 'pipe', 'pipe', 'pipe']});
    Object.assign(this, {pid: child.pid, born, sessions: new Set([child.pid])});
    const [, , stderr, input, output] = child.stdio, ended = why => this.#end(Error(`the browser ended: ${why}. ${this.#lastWords()}`));
    child.on('error', e => ended(`${program} did not start, ${e.message}`));
    input.on('error', () => {});                              // `output` closes at the same time, and says so
    stderr.on('data', text => { this.#stderr = (this.#stderr + text).slice(-20000); });
    // The pipe and not the process: a launcher may end while the browser that it started goes on.
    output.on('close', () => ended(`${program} closed its pipe`));
    let rest = [];
    output.on('data', data => {
      for (let at; (at = data.indexOf(0)) >= 0; data = data.subarray(at + 1)) {
        const message = Buffer.concat([...rest, data.subarray(0, at)]);
        rest = [];
        this.#take(JSON.parse(message));
      }
      rest.push(data);
    });
    // A test that forgets its page must end all the same. While something is awaited its timer holds the process.
    for (const held of [child, stderr, input, output]) held.unref();

    // On the browser and not on one page, so that a window or a worker that the page opens is caught too.
    // A WebSocket is the one thing that does not come this way. The policy and the resolver rule stand before it.
    await this.browser('Fetch.enable', {patterns: [{urlPattern: '*'}]});
    let target;
    for (const end = Date.now() + START_LIMIT; !target; await pause(20)) {
      target = (await this.browser('Target.getTargets')).targetInfos.find(t => t.type === 'page');
      if (Date.now() > end) throw Error('the browser opened no page');
    }
    this.#frame = target.targetId;                            // the main frame of a page has the id of its target
    this.#session = (await this.browser('Target.attachToTarget', {targetId: target.targetId, flatten: true})).sessionId;
    for (const domain of ['Page', 'Runtime', 'Log', 'Inspector']) await this.send(`${domain}.enable`);
    await this.send('Page.setLifecycleEventsEnabled', {enabled: true});
    await this.send('Emulation.setDeviceMetricsOverride', {width, height, deviceScaleFactor: 1, mobile: false});
    await this.send('Emulation.setFocusEmulationEnabled', {enabled: true});
    // What `open.js` does in the viewer, before any script of the page.
    await this.send('Page.addScriptToEvaluateOnNewDocument',
      {source: `if (location.origin === "${ORIGIN}") localStorage.setItem("hades.viewer.pageKey", "${this.#key}")`});
    await this.go(first);
    await this.send('Page.resetNavigationHistory');           // so that Back never leads to the empty start page
    this.#limit = limit;
  }

  /// Ends the browser and removes its folder. A fault that ended the page's work is thrown here at the latest.
  close() {
    this.#closed ||= (async () => {
      const fault = this.#fault;
      this.#end(Error('the page was closed'));
      clear(this);
      running.delete(this);                                   // after it, so that a clean-up that failed is tried again at exit
      if (fault) throw fault;
    })();
    const first = this.#closed;
    this.#closed = first.catch(() => {});                     // told once
    return first;
  }

  #lastWords() {
    const lines = this.#stderr.split('\n').filter(line => line && !line.includes('dbus/'));
    return lines.length ? `Its last words: ${lines.slice(-5).join('\n')}` : 'It said nothing.';
  }

  /// The first fault stays, and everything that waits or is asked later fails with it at once.
  #end(error) {
    if (this.#fault) return;
    this.#fault = error;
    for (const {fail} of this.#waiting.values()) fail(error);
    this.#waiting.clear();
  }

  // --- the protocol ---

  /// One command to the page. For what this class has no name for, as a screenshot.
  send(method, params = {}, limit = this.#limit + MARGIN) { return this.#call(method, params, limit, this.#session); }
  /// One command to the browser as a whole.
  browser(method, params = {}, limit = this.#limit + MARGIN) { return this.#call(method, params, limit); }

  #call(method, params, limit, sessionId) {
    const reply = new Promise((done, fail) => {
      if (this.#fault) return fail(this.#fault);
      const id = ++this.#sent;
      const late = setTimeout(() => {
        this.#waiting.delete(id);
        fail(Error(`${method} took more than ${limit} ms.${this.#unanswered()}`));
      }, limit);
      const settle = go => value => { clearTimeout(late); go(value); };
      this.#waiting.set(id, {method, done: settle(done), fail: settle(fail)});
      this.#child.stdio[3].write(JSON.stringify({id, method, params, sessionId}) + '\0');
    });
    reply.catch(() => {});                                    // a test may drop a call that is still open when it closes
    return reply;
  }

  #unanswered() { return this.#open.size ? ` Not answered yet: ${[...this.#open].join(', ')}.` : ''; }

  #take({id, result, error, method, params, sessionId}) {
    if (id) {
      const call = this.#waiting.get(id);
      this.#waiting.delete(id);
      if (error) call?.fail(Error(`${call.method}: ${error.message}`)); else call?.done(result);
    } else if (method === 'Fetch.requestPaused') {
      this.#request(params).catch(e => {
        // The page went on and wants no answer any more.
        if (!/Invalid InterceptionId/.test(e.message)) this.#end(e);
      });
    } else if (sessionId && sessionId === this.#session) this.#event(method, params);
  }

  #event(method, p) {
    const text = o => o.value !== undefined ? String(o.value) : o.description || o.type;
    if (method === 'Runtime.exceptionThrown') this.errors.push(p.exceptionDetails.exception?.description || p.exceptionDetails.text);
    else if (method === 'Runtime.consoleAPICalled') { if (['error', 'assert'].includes(p.type)) this.errors.push(p.args.map(text).join(' ')); }
    // Reports of the policy come this way. A status that the test chose is no error, and #request notes the others.
    else if (method === 'Log.entryAdded') { if (p.entry.level === 'error' && p.entry.source !== 'network') this.errors.push(p.entry.text); }
    else if (method === 'Page.javascriptDialogOpening') {
      // It would stop the page, and with it every later command.
      if (p.type !== 'beforeunload') this.errors.push(`a dialog opened: ${p.type} ${p.message}`);
      this.send('Page.handleJavaScriptDialog', {accept: p.type === 'beforeunload'});
    } else if (method === 'Page.frameNavigated') { if (!p.frame.parentId) { this.#loader = p.frame.loaderId; this.#moves++; } }
    else if (method === 'Page.navigatedWithinDocument') { if (p.frameId === this.#frame) this.#moves++; }
    else if (method === 'Page.lifecycleEvent') { if (p.name === 'load' && p.frameId === this.#frame) this.#loaded.add(p.loaderId); }
    else if (method === 'Inspector.targetCrashed') this.#end(Error(`the page crashed. ${this.#lastWords()}`));
  }

  // --- the answers ---

  async #request({requestId, request}) {
    const url = new URL(request.url);
    // `blob:` and `chrome:` addresses are inside the browser.
    if (!/^(http|ws)s?:$/.test(url.protocol)) return this.browser('Fetch.continueRequest', {requestId});
    if (url.origin !== ORIGIN) {
      this.outside.push(request.url);
      this.errors.push(`refused, for it leaves the viewer: ${request.url}`);
      return this.browser('Fetch.failRequest', {requestId, errorReason: 'BlockedByClient'});
    }
    const api = url.pathname === '/api' || url.pathname.startsWith('/api/');
    const {status, type, body} = api ? await this.#api(request, url) : this.#file(url.pathname);
    const headers = {'content-type': type, 'cache-control': 'no-store', 'x-content-type-options': 'nosniff',
      'referrer-policy': 'no-referrer', 'content-security-policy': this.#policy};
    return this.browser('Fetch.fulfillRequest', {requestId, responseCode: status, body: Buffer.from(body).toString('base64'),
      responseHeaders: Object.entries(headers).map(([name, value]) => ({name, value}))});
  }

  #file(name) {
    if (name === BLANK) return {status: 200, type: TYPES['.html'], body: '<!DOCTYPE html><meta charset="utf-8"><title>blank</title><body></body>'};
    let file = null;
    try { file = path.join(WEB, name === '/' ? 'index.html' : decodeURIComponent(name)); } catch { /* no such name */ }
    // The tests stand in `web/` too, and the viewer does not serve them.
    if (file?.startsWith(WEB + path.sep) && !file.startsWith(__dirname) && fs.statSync(file, {throwIfNoEntry: false})?.isFile()) {
      return {status: 200, type: TYPES[path.extname(file)] || 'application/octet-stream', body: fs.readFileSync(file)};
    }
    // Chrome asks for the icon by itself, at a moment of its own. No page names it, so it is nobody's error.
    if (name !== '/favicon.ico') this.errors.push(`404 ${name}`);
    return {status: 404, type: 'text/plain', body: ''};
  }

  /// The gates of `access.rs` in their order, then the test's answer.
  async #api(request, url) {
    const headers = Object.fromEntries(Object.entries(request.headers).map(([name, value]) => [name.toLowerCase(), value]));
    const asked = {path: url.pathname, params: Object.fromEntries(url.searchParams), headers};
    const json = (status, value) => ({status, type: TYPES['.json'], body: JSON.stringify(value)});
    this.requests.push(asked);
    if (headers[KEY_HEADER] !== this.#key) {
      this.errors.push(`401 ${asked.path}: the request had no page key, or a wrong one`);
      return {status: 401, type: 'text/plain; charset=utf-8', body: 'Open the link that hades-viewer printed when it started.'};
    }
    if (asked.path !== '/api/start' && headers[DATABASE_HEADER] !== this.#database) {
      this.errors.push(`409 ${asked.path}: the request did not name the database`);
      return json(409, {error: 'This page was opened on another database. Reload it.'});
    }
    if (request.method !== 'GET') {
      this.errors.push(`405 ${asked.path}: every route is a GET, and this was a ${request.method}`);
      return {status: 405, type: 'text/plain', body: ''};
    }
    const entry = `${asked.path}${url.search}`;
    // A fault of the test and not of the page. It ends the page's work, so that the test fails with these words.
    const late = setTimeout(() => this.#end(Error(`no answer to ${entry} within ${this.#limit} ms`)), this.#limit);
    late.unref();                                             // a reply that nobody waits for must not hold the process
    this.#open.add(entry);
    try {
      const reply = await this.#answer(asked);
      if (reply) return json(reply.status ?? 200, reply.json);
      this.errors.push(`404 ${entry}: the test has no answer for it`);
      return json(404, {code: 'NOT_FOUND', error: `no route ${asked.path}`});
    } catch (e) {
      this.#end(Error(`the answer to ${entry} failed: ${e.message}`, {cause: e}));
      return json(500, {code: 'VIEWER_TEST', error: 'the test failed'});
    } finally { clearTimeout(late); this.#open.delete(entry); }
  }

  // --- what a test does with the page ---

  /// The value of an expression, by JSON. A promise is awaited. This is not JavaScript's `eval`: the text is the
  /// test's own, and it runs in the page and not in this process.
  eval(expression) { return this.#evaluate(expression, this.#limit + MARGIN); }

  #evaluate(expression, limit) {
    const value = this.send('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true}, limit).then(({result, exceptionDetails}) => {
      if (exceptionDetails) throw Error(`${expression.slice(0, 200)}: ${exceptionDetails.exception?.description || exceptionDetails.text}`);
      return result.value;
    });
    value.catch(() => {});
    return value;
  }

  /// Waits until the expression is true, and returns its value. An expression that throws is not true yet.
  async until(expression, ms = 5000) {
    let last;
    // The page gets its time to answer beside `ms`. Else a browser that stood still for a moment would fail a test
    // whose condition was true all along.
    for (const end = Date.now() + ms; !last || Date.now() < end; await pause(20)) {
      try {
        const value = await this.#evaluate(expression, Math.max(0, end - Date.now()) + MARGIN);
        if (value) return value;
        last = `its last value was ${JSON.stringify(value)}`;
      } catch (e) {
        if (this.#fault) throw this.#fault;
        last = `it threw ${e.message}`;
      }
    }
    throw Error(`${expression.slice(0, 200)} was not true within ${ms} ms, and ${last}.${this.#unanswered()} Errors of the page: ${JSON.stringify(this.errors)}`);
  }

  #mouse(type, x, y, button = 'none', clickCount = 0) {
    const buttons = type === 'mouseReleased' ? 0 : {none: 0, left: 1, right: 2}[button];
    return this.send('Input.dispatchMouseEvent', {type, x, y, button, buttons, clickCount});
  }
  async #press(x, y, button, clicks) {
    await this.#mouse('mouseMoved', x, y);
    for (let n = 1; n <= clicks; n++) {
      await this.#mouse('mousePressed', x, y, button, n);
      await this.#mouse('mouseReleased', x, y, button, n);
    }
  }
  click(x, y) { return this.#press(x, y, 'left', 1); }
  doubleClick(x, y) { return this.#press(x, y, 'left', 2); }
  rightClick(x, y) { return this.#press(x, y, 'right', 1); }
  async drag(x, y, toX, toY) {
    const steps = 8;                                          // a page tells a drag from a click by the way between
    await this.#mouse('mouseMoved', x, y);
    await this.#mouse('mousePressed', x, y, 'left', 1);
    for (let i = 1; i <= steps; i++) await this.#mouse('mouseMoved', x + (toX - x) * i / steps, y + (toY - y) * i / steps, 'left');
    await this.#mouse('mouseReleased', toX, toY, 'left', 1);
  }

  async key(key) {
    if (!Object.hasOwn(KEYS, key)) throw Error(`chrome.cjs has no key ${key}`);
    const [code, windowsVirtualKeyCode, text] = KEYS[key], event = {key, code, windowsVirtualKeyCode};
    await this.send('Input.dispatchKeyEvent', {type: text ? 'keyDown' : 'rawKeyDown', ...event, ...text && {text}});
    await this.send('Input.dispatchKeyEvent', {type: 'keyUp', ...event});
  }

  async #when(check, what) {
    await eventually(() => { if (this.#fault) throw this.#fault; return check(); }, what, this.#limit);
  }

  /// Loads a path of the viewer. The page is there when its `load` event was sent.
  async go(to) {
    const {loaderId, errorText} = await this.send('Page.navigate', {url: ORIGIN + to});
    if (errorText) throw Error(`${to}: ${errorText}`);
    if (loaderId) await this.#when(() => this.#loader === loaderId && this.#loaded.has(loaderId), `${to} to load`);
  }

  async reload() {
    const old = this.#loader;
    await this.send('Page.reload');
    await this.#when(() => this.#loader !== old && this.#loaded.has(this.#loader), 'the page to load again');
  }

  /// The Back button of the browser. The page's `popstate` can come a moment later.
  async back() {
    const {currentIndex, entries} = await this.send('Page.getNavigationHistory');
    if (currentIndex === 0) throw Error('this is the first page of the history');
    const before = this.#moves;
    await this.send('Page.navigateToHistoryEntry', {entryId: entries[currentIndex - 1].id});
    await this.#when(() => this.#moves > before && this.#loaded.has(this.#loader), 'the page before this one');
  }
}

/// Opens a page of the viewer in a browser of its own. `answer({path, params, headers})` gives `{status, json}`,
/// or a promise of it, for each `/api/` request that passed the gates. Nothing stands for a route that is not there.
/// `limit` is the time for one answer and for one command.
async function open({answer, path = '/', width = 1440, height = 900, database = 'laptop_kb', limit = LIMIT}) {
  const program = findBrowser();
  if (!program) throw Error(LACK);
  const page = new Page({answer, database});
  try {
    await page.start(program, {path, width, height, limit});
    return page;
  } catch (e) {
    await page.close().catch(() => {});
    throw e;
  }
}

/// A test that needs the browser. Pages that it left open are closed, also when it failed.
function browserTest(name, run) {
  test(name, {timeout: 600000}, async t => {
    if (!needBrowser(t)) return;
    const faults = [];
    await run(t).catch(e => faults.push(e));
    for (const page of [...running]) await page.close().catch(e => faults.push(e));
    if (faults.length) throw faults[0];                       // the test's own error first
  });
}

module.exports = {browserTest, eventually, findBrowser, needBrowser, open, policyIn};
