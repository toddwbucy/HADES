/* The page from its first request on (g9 step 2). */
const test = require('node:test');
const assert = require('node:assert/strict');
const {load} = require('./page.cjs');

const START = {database:'laptop_kb', graphs:[{name:'papers'}, {name:'codebase_graph'}], collections:[
  {name:'documents', type:'document', count:2}, {name:'codebase_files', type:'document', count:1}, {name:'chunks', type:'document', count:3}]};
const node = (id, attrs = {}, label = id) => ({id, collection:id.split('/')[0], label, degree:0, attrs});
const edge = (id, source, target) => ({id, collection:id.split('/')[0], source, target, attrs:{relation:'has_chunk'}});
const EXACT = {whole:true, gap:false, overlap:false, spacing:false};
const HIT = {corpus:'default', parent:'paper_a', parent_id:'documents/paper_a', index:0, title:'Pooling', text:'Late chunking.'};

/// The seven routes. `more` replaces one by its path.
const library = (more = {}) => (path, query) => {
  if (path in more) return more[path](query);
  switch (path) {
    case '/api/start': return START;
    case '/api/list': return query.corpus === 'default'
      ? {rows:[{id:'documents/paper_a', label:'Pooling'}, {id:'documents/paper_b', label:'paper_b'}], total:2}
      : {rows:[{id:'codebase_files/f1', label:'src/search.rs'}], total:1};
    case '/api/node': return query.id.startsWith('chunks/')
      ? node(query.id, {parent_key:'paper_a', chunk_index:0, text:'Late chunking.'}) : node(query.id, {status:'PROCESSED'}, 'Pooling');
    case '/api/neighbors': return {nodes:[node('chunks/c0', {parent_key:'paper_a'})], edges:[edge('links/e0', 'documents/paper_a', 'chunks/c0')], rows:1};
    case '/api/search': return {hits:[HIT]};
    case '/api/passage': return {id:'chunks/c0'};
    case '/api/text': return {...EXACT, text:'Late chunking.\n\nThen pooling.'};
    default: throw new Error(`no route ${path}`);
  }
};
const refusing = (path, status, body) => library({[path]:() => ({status, body})});
const nodes = page => [...page.run('graph.nodes()')];

test('the page starts empty and asks one route', async () => {
  const page = await load({answer:library()});
  assert.deepEqual(page.paths(), ['/api/start']);
  assert.deepEqual(nodes(page), []);
  assert.equal(page.text('db-name'), 'laptop_kb');
  assert.equal(page.text('reader-body'), 'Open a document, a file or a search hit to start.');
  assert.equal(page.$('graph-picker').value, 'papers');
  assert.equal(page.text('start-tabs'), 'Documents (2)Code files (1)');
  assert.match(page.text('collections'), /chunks · 3/);
});

test('the link to the folder screen shows only when the viewer has it', async () => {
  for (const [folders, hidden] of [[true, false], [false, true], [undefined, true]]) {
    const page = await load({answer:library({'/api/start':() => ({...START, folders})})});
    assert.equal(page.$('folders-link').hidden, hidden, String(folders));
  }
});

test('every request names the database it was opened on', async () => {
  const page = await load({answer:library()});
  await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling');
  await page.button('reader-actions', 'Read the text'); await page.doubleClick('documents/paper_a');
  await page.search('chunking'); await page.button('search-results', 'Pooling');
  assert.deepEqual([...new Set(page.paths())].sort(), ['/api/list', '/api/neighbors', '/api/node', '/api/passage', '/api/search', '/api/start', '/api/text']);
  for (const [i, {path, query, headers, method}] of page.requests.entries()) {
    assert.equal(method, 'GET'); assert.equal('db' in query, false, path);
    assert.equal(headers['x-hades-page-key'], 'k'.repeat(64), path);
    assert.equal(headers['x-hades-database'], i ? 'laptop_kb' : undefined, path);
  }
});

test('a document opens, then grows', async () => {
  const page = await load({answer:library()});
  await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling');
  assert.deepEqual(page.paths().slice(2), ['/api/node']);
  assert.deepEqual(nodes(page), ['documents/paper_a']);
  assert.equal(page.text('reader-title'), 'Pooling');
  page.$('graph-picker').onchange({target:{value:'codebase_graph'}});
  await page.doubleClick('documents/paper_a');
  assert.deepEqual(page.paths().slice(3), ['/api/neighbors']);
  assert.deepEqual(page.requests.at(-1).query, {id:'documents/paper_a', graph:'codebase_graph'});
  await page.doubleClick('documents/paper_a');
  assert.deepEqual(nodes(page), ['documents/paper_a', 'chunks/c0']);
  assert.equal(page.run('graph.size'), 1);
  assert.match(page.text('reader-links'), /has_chunk/);
  assert.equal(page.text('overlay'), 'nothing new in codebase_graph');
  assert.equal(page.location.search, '?db=laptop_kb&graph=codebase_graph&node=documents%2Fpaper_a&expand=1');
});

test('a neighbor is asked for, with its text, when it is picked, and once', async () => {
  const page = await load({answer:library()});
  await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling');
  await page.doubleClick('documents/paper_a');
  const before = page.requests.length;
  await page.run('selectNode("chunks/c0"); selectNode("chunks/c0")'); await page.settle();
  await page.run('selectNode(null); selectNode("chunks/c0")'); await page.settle();
  assert.deepEqual(page.requests.slice(before).map(r => r.query), [{id:'chunks/c0'}]);
  assert.equal(page.text('reader-body'), 'Late chunking.');
});

test('a hit opens its chunk, or its document when the chunk is not found', async () => {
  for (const [hit, found, asked, opened] of [
    [HIT, 'chunks/c0', true, 'chunks/c0'], [HIT, null, true, 'documents/paper_a'], [{...HIT, index:null}, null, false, 'documents/paper_a']]) {
    const page = await load({answer:library({'/api/search':() => ({hits:[hit]}), '/api/passage':() => ({id:found})})});
    await page.search('chunking'); await page.button('search-results', 'Pooling');
    const passages = page.requests.filter(r => r.path === '/api/passage').map(r => r.query);
    assert.deepEqual(passages, asked ? [{corpus:'default', parent:'paper_a', index:'0'}] : []);
    assert.deepEqual(nodes(page), [opened]);
  }
});

test('the text of a document and of the document around a chunk', async () => {
  const page = await load({answer:library()});
  await page.search('chunking'); await page.button('search-results', 'Pooling');
  await page.button('reader-actions', 'Read the whole document');
  assert.deepEqual(page.requests.at(-1).query, {corpus:'default', parent:'paper_a'});
  assert.equal(page.text('reader-body'), 'Late chunking.\n\nThen pooling.');
  assert.equal(page.text('reader-title'), 'Pooling'); assert.equal(page.text('reader-note'), '');
  assert.equal(page.$('notice').hidden, true);
});

test('a text that arrives while its document is still loading is shown', async () => {
  let release; const waiting = new Promise(resolve => { release = resolve; });
  const page = await load({answer:library({
    '/api/neighbors':() => ({nodes:[node('codebase_files/f1')], edges:[]}),
    '/api/node':async ({id}) => { if (id === 'codebase_files/f1') await waiting; return node(id, {}, 'src/search.rs'); }})});
  await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling');
  await page.doubleClick('documents/paper_a');
  page.run('selectNode("codebase_files/f1")');
  await page.button('reader-actions', 'Read the text');
  release(); await page.settle();
  assert.equal(page.text('reader-body'), 'Late chunking.\n\nThen pooling.');
});

test('a text that is not whole says so', async () => {
  const page = await load({answer:library({'/api/text':() => ({...EXACT, text:'A part.', whole:false})})});
  await page.button('start-tabs', 'Code files'); await page.button('start-list', 'src/search.rs');
  await page.button('reader-actions', 'Read the text');
  assert.equal(page.requests.at(-1).query.corpus, 'codebase');
  assert.equal(page.text('reader-body'), 'A part.');
  assert.equal(page.text('reader-note'), 'This text is longer than one reply can hold. Some parts are missing.');
});

test('what is not exact about a text is said, in the page and in a quotation', async () => {
  const page = await load({answer:library({'/api/text':() => ({text:'One.\n\n[…]\n\nTwo.', whole:true, gap:true, overlap:true, spacing:true})})});
  await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling');
  await page.button('reader-actions', 'Read the text');
  const note = '[…] stands where a part may be missing. Some passages may overlap, so words can be here twice. '
    + 'Blank lines and spaces between passages may differ from the original.';
  assert.equal(page.text('reader-note'), note);
  await page.click(page.$('add-context'));
  assert.equal(page.run('HadesWorkspaceModel.reference({db:"a"}, {id:"documents/a", attrs:{}, sourceText:"One.", sourceNote:"n"}, "node").excerpt_note'), 'n');
  page.run('selectNode(null)');
  assert.equal(page.text('reader-note'), '');
});

test('with no index for passages a hit opens its document and says why', async () => {
  const why = 'This database has no index for finding the passages of a document or file.';
  const none = () => ({status:502, body:{code:'NO_PASSAGE_INDEX', error:why}});
  const page = await load({answer:library({'/api/passage':none, '/api/text':none})});
  await page.search('chunking'); await page.button('search-results', 'Pooling');
  assert.deepEqual(nodes(page), ['documents/paper_a']);
  assert.equal(page.text('reader-title'), 'Pooling');
  assert.equal(page.text('notice'), `${why} (NO_PASSAGE_INDEX)`);
  await page.button('reader-actions', 'Read the text');
  assert.equal(page.text('notice'), `${why} (NO_PASSAGE_INDEX)`);
});

test('a cut list and an empty database say so', async () => {
  const cut = await load({answer:library({'/api/list':() => ({rows:[{id:'documents/a', label:'A'}], total:4200})})});
  await cut.button('start-tabs', 'Documents');
  assert.equal(cut.text('start-status'), 'Showing 1 of 4200. Search may find others.');
  const empty = await load({answer:library({'/api/start':() => ({database:'reader_kb', graphs:[], collections:[]})})});
  assert.equal(empty.text('reader-body'), 'This database holds no documents and no code files yet.');
  assert.ok(empty.$('start-tabs').children.every(button => button.disabled));
  assert.equal(empty.$('graph-picker').disabled, true);
});

test('each refusal has its text', async () => {
  for (const [status, body, text] of [
    [401, 'Open the link', 'This page has no access. Open the link that hades-viewer printed when it started.'
      + ' If that link was used already, restart hades-viewer and open its new link.'],
    [409, {error:'x'}, 'This page was opened on another database. Reload it.'],
    [413, {code:'MCP_RESPONSE_TOO_LARGE', error:'x'}, 'This is too large to show here.'],
    [503, {code:'MCP_BUSY', error:'x'}, 'The library is busy. Try again.'],
    [403, {code:'REFUSED', error:'not held for this client'}, 'not held for this client (REFUSED)'],
    [502, {code:'TRANSPORT', error:'no route'}, 'no route (TRANSPORT)'],
    [404, {code:'NOT_FOUND', error:'gone'}, 'gone (NOT_FOUND)'],
    [502, 'not json', 'The request failed. (HTTP 502)'],
  ]) {
    const list = await load({answer:refusing('/api/list', status, body)});
    await list.button('start-tabs', 'Documents');
    assert.equal(list.text('start-status'), text); assert.equal(list.$('start-list').children.length, 0);
    const search = await load({answer:refusing('/api/search', status, body)});
    await search.search('x'); assert.equal(search.text('search-status'), text);
    for (const path of ['/api/node', '/api/neighbors', '/api/text', '/api/passage']) {
      const page = await load({answer:refusing(path, status, body)});
      if (path === '/api/passage') { await page.search('x'); await page.button('search-results', 'Pooling'); }
      else { await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling'); }
      if (path === '/api/neighbors') await page.doubleClick('documents/paper_a');
      if (path === '/api/text') await page.button('reader-actions', 'Read the text');
      assert.equal(page.text('notice'), text, path); assert.equal(page.$('notice').hidden, false);
    }
    const start = await load({answer:refusing('/api/start', status, body)});
    assert.equal(start.text('reader-body'), text);
  }
  const gone = await load({answer:library({'/api/start':() => { throw new TypeError('failed to fetch'); }})});
  assert.match(gone.text('reader-body'), /^hades-viewer does not answer/);
  // A browser that never opened the link holds no key, and asks all the same.
  const keyless = await load({key:null, answer:refusing('/api/start', 401, '')});
  assert.equal(keyless.requests[0].headers['x-hades-page-key'], '');
  assert.match(keyless.text('reader-body'), /^This page has no access/);
});

test('a link opens its node, its connections and its edge', async () => {
  const search = '?db=laptop_kb&graph=codebase_graph&node=documents%2Fpaper_a&expand=1&edge=links%2Fe0';
  const page = await load({search, answer:library()});
  assert.deepEqual(page.paths(), ['/api/start', '/api/node', '/api/neighbors']);
  assert.equal(page.requests[2].query.graph, 'codebase_graph');
  assert.equal(page.text('reader-kind'), 'Relationship');
  assert.equal(page.run('currentLink(state.selected, state.selectedEdge)').includes('edge=links%2Fe0'), true);
  const only = await load({search:'?node=documents%2Fpaper_a', answer:library()});
  assert.deepEqual(only.paths(), ['/api/start', '/api/node']);
});

test('a link for another database is not followed', async () => {
  const page = await load({search:'?db=reader_kb&graph=papers&node=documents%2Fpaper_a&expand=1', answer:library()});
  assert.deepEqual(page.paths(), ['/api/start']);
  assert.equal(page.text('notice'), 'This page was opened on another database. Reload it.');
  assert.equal(page.location.search, '?db=laptop_kb&graph=papers');
});

test('a late answer does not replace what the person picked since', async () => {
  let release; const waiting = new Promise(resolve => { release = resolve; });
  const page = await load({answer:library({'/api/node':async ({id}) => { if (id === 'documents/paper_a') await waiting; return node(id, {}, id); }})});
  await page.button('start-tabs', 'Documents');
  await page.button('start-list', 'Pooling'); await page.button('start-list', 'paper_b');
  release(); await page.settle();
  assert.equal(page.text('reader-title'), 'documents/paper_b');
});

test('a refresh of the selected node does not stop the opening of another one', async () => {
  const held = {}, hold = id => new Promise(resolve => { held[id] = resolve; });
  const neighbors = {nodes:[node('chunks/c0')], edges:[edge('links/e0', 'documents/paper_a', 'chunks/c0')], rows:1};
  const page = await load({answer:library({
    '/api/neighbors':async () => { if (page.run('grown.size')) await hold('neighbors'); return neighbors; },
    '/api/node':async ({id}) => { if (id !== 'documents/paper_a') await hold(id); return node(id, {}, id); }})});
  await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling');
  await page.doubleClick('documents/paper_a');
  // The details of a node that was picked on the map come after the click on a row.
  page.run('selectNode("chunks/c0")'); await page.button('start-list', 'paper_b');
  held['chunks/c0'](); await page.settle();
  assert.equal(page.text('reader-title'), 'chunks/c0');
  held['documents/paper_b'](); await page.settle();
  assert.equal(page.text('reader-title'), 'documents/paper_b');
  // The same with an expansion, and a node that the person picks still wins.
  for (const picked of [null, 'documents/paper_b']) {
    page.run('full.delete("chunks/c0"); selectNode("documents/paper_a"); expandNode("documents/paper_a")');
    page.run('window.workspace.open("chunks/c0")'); await page.settle();
    held.neighbors(); await page.settle();
    if (picked) page.run(`selectNode("${picked}")`);
    held['chunks/c0'](); await page.settle();
    assert.equal(page.text('reader-title'), picked || 'chunks/c0');
  }
});

test('an expansion in the graph before does not count in the new one', async () => {
  let release; const waiting = new Promise(resolve => { release = resolve; });
  const page = await load({answer:library({'/api/neighbors':async () => { await waiting; return {nodes:[node('chunks/c0')], edges:[], rows:0}; }})});
  await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling');
  await page.button('reader-actions', 'Show what it connects to');
  page.$('graph-picker').onchange({target:{value:'codebase_graph'}});
  release(); await page.settle();
  assert.deepEqual(nodes(page), ['documents/paper_a', 'chunks/c0']);
  assert.match(page.text('reader-actions'), /Show what it connects to/);
  await page.button('reader-actions', 'Show what it connects to');
  assert.doesNotMatch(page.text('reader-actions'), /Show what it connects to/);
});

test('a change of the graph leaves an edge for its node', async () => {
  for (const from of ['documents/paper_a', null]) {
    const page = await load({answer:library()});
    await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling');
    await page.doubleClick('documents/paper_a');
    page.run(`selectNode(${JSON.stringify(from)}); inspectEdge("links/e0")`);
    assert.equal(page.text('reader-kind'), 'Relationship');
    page.$('graph-picker').onchange({target:{value:'codebase_graph'}});
    assert.equal(page.text('reader-title'), 'Pooling');
    page.run('copyText = link => { copied = link; }; var copied');
    page.$('share-view').onclick();
    assert.equal(page.run('copied'), 'http://127.0.0.1:4321/?db=laptop_kb&graph=codebase_graph&node=documents%2Fpaper_a');
    assert.equal(page.location.search, '?db=laptop_kb&graph=codebase_graph&node=documents%2Fpaper_a');
  }
});

test('a document with no stored text says so', async () => {
  const page = await load({answer:library({'/api/text':() => ({...EXACT, text:''})})});
  await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling');
  assert.equal(page.text('reader-body'), 'The text is not loaded yet.');
  await page.button('reader-actions', 'Read the text');
  assert.equal(page.text('reader-body'), 'No text is stored for this one.');
  page.run('selectNode(null); selectNode("documents/paper_a")');
  assert.equal(page.text('reader-body'), 'No text is stored for this one.');
});

test('a neighborhood that reached the limit says that there may be more', async () => {
  for (const [rows, told] of [[99, false], [100, true]]) {
    // One row of the reply led to a document that is gone.
    const page = await load({answer:library({'/api/neighbors':() => ({nodes:[node('chunks/c0')], edges:[], rows})})});
    await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling');
    await page.doubleClick('documents/paper_a');
    assert.equal(page.text('overlay'), '+1 nodes' + (told ? ' · one request loads at most 100 connections. There may be more.' : ''));
  }
});

test('text from the database stays text', async () => {
  const markup = '<img src=x onerror=alert(1)>', images = page => page.root.querySelectorAll('img').length;
  const evil = id => node(id, {[markup]:markup, type:markup, text:markup}, markup);
  const page = await load({answer:library({
    '/api/start':() => ({...START, graphs:[{name:markup}], collections:[...START.collections, {name:markup, type:'document', count:1}]}),
    '/api/list':() => ({rows:[{id:'documents/a', label:markup}], total:1}),
    '/api/node':({id}) => evil(id),
    '/api/neighbors':() => ({nodes:[evil('chunks/c')], edges:[{...edge('l/1', 'documents/a', 'chunks/c'), collection:markup, attrs:{relation:markup, [markup]:markup}}]}),
    '/api/search':() => ({hits:[{...HIT, title:markup, text:markup}]}),
    '/api/text':() => ({...EXACT, text:markup, whole:false})})});
  const before = images(await load({answer:library()}));
  assert.equal(images(page), before);
  await page.button('start-tabs', 'Documents'); await page.button('start-list', markup);
  await page.doubleClick('documents/a'); await page.button('reader-actions', 'Read the text');
  assert.equal(page.text('reader-body'), markup);
  await page.click(page.$('add-context')); await page.search('x');
  page.run('inspectEdge("l/1")');
  assert.ok(page.text('search-results').includes(markup) && page.text('context-items').includes(markup));
  assert.equal(images(page), before);
});

test('the briefing holds no command', async () => {
  const page = await load({answer:library({'/api/node':({id}) => node(id, {long:'word '.repeat(5000), note:'short'}, 'Pooling')})});
  await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling');
  const briefing = page.run('agentPayload("documents/paper_a")');
  assert.equal(/hades --db|```|db get|CLI|Run /.test(briefing), false, briefing.slice(0, 400));
  assert.ok(briefing.includes('> 1 attribute(s) shortened to fit.'));
  assert.ok(briefing.includes('http://127.0.0.1:4321/?db=laptop_kb&graph=papers&node=documents%2Fpaper_a'));
  assert.ok(briefing.length < 13000);
});

/// How far two colors are apart, by the rule of WCAG: 1 is none. A shape needs 3 to be
/// seen, and a text 4.5.
const contrast = (...colors) => {
  const [light, dark] = colors.map(color => [1, 3, 5].map(at => parseInt(color.slice(at, at + 2), 16) / 255)
    .map(c => c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4))
    .map(([r, g, b]) => 0.2126 * r + 0.7152 * g + 0.0722 * b).sort((a, b) => b - a);
  return (light + 0.05) / (dark + 0.05);
};
const file = name => require('node:fs').readFileSync(require('node:path').join(__dirname, '..', name), 'utf8');

test('every dot, line and name is easy to see on the map, in both themes', async () => {
  const css = file('theme.css');
  for (const [theme, rule] of [['dark', /:root \{([^}]*)\}/], ['light', /:root\.light \{([^}]*)\}/]]) {
    const named = Object.fromEntries([...css.match(rule)[1].matchAll(/--([\w-]+):(#[0-9a-f]{6});/g)].map(([, name, color]) => [name, color]));
    const page = await load({answer:library()});
    if (page.run('HadesTheme.name()') !== theme) await page.click(page.$('theme'));
    assert.equal(page.run('HadesTheme.name()'), theme);
    const map = page.run('colors.map');
    assert.equal(named.map, map, 'the page paints the background that is measured');
    for (const color of page.run('[...colors.kinds]')) assert.ok(contrast(color, map) >= 3, `${theme}: ${color}`);
    assert.ok(contrast(page.run('colors.name'), map) >= 7);
    for (const back of ['bg', 'panel', 'raise']) {
      for (const text of ['fg', 'muted']) assert.ok(contrast(named[text], named[back]) >= 7, `${theme}: ${text} on ${back}`);
      for (const text of ['accent', 'warn']) assert.ok(contrast(named[text], named[back]) >= 4.5, `${theme}: ${text} on ${back}`);
    }
    assert.ok(contrast(named.on, named['on-text']) >= 7);
    await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling'); await page.button('start-list', 'paper_b');
    await page.doubleClick('documents/paper_a');
    // With a node selected the others step back, and with an emphasis the other lines do.
    for (const set of ['selectNode(null)', 'selectNode("documents/paper_b")', 'selectNode(null); state.edgeVal = "another"']) {
      await page.run(set); await page.settle();
      const drawn = page.run(`[...graph.mapNodes((id, data) => nodeReducer(id, data)), ...graph.mapEdges((id, data) => edgeReducer(id, data))]
        .filter(one => !one.hidden).map(one => one.color)`);
      assert.ok(drawn.length >= 2);
      for (const color of drawn) assert.ok(contrast(color, map) >= 3, `${theme}, ${set}: ${color}`);
    }
  }
});

test('the page starts light, and the button changes the map that is open', async () => {
  const page = await load({answer:library()});
  assert.equal(page.run('HadesTheme.name()'), 'light'); assert.equal(page.text('theme'), 'Dark');
  assert.ok(page.root.classList.contains('light'));
  await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling');
  const color = () => page.run('nodeReducer("documents/paper_a", graph.getNodeAttributes("documents/paper_a")).color');
  const before = color(), nodes = page.run('graph.order'), asked = page.requests.length;
  await page.click(page.$('theme'));
  assert.equal(page.root.classList.contains('light'), false); assert.equal(page.text('theme'), 'Light');
  assert.notEqual(color(), before);
  assert.equal(page.run('Sigma.last.set.labelColor.color'), page.run('colors.name'));
  assert.ok(page.$('legend').textContent.includes('documents'));
  assert.equal(page.run('graph.order'), nodes); assert.equal(page.requests.length, asked, 'nothing is asked again');
});

test('no style of the page brings a color of its own', () => {
  for (const name of ['index.html', 'workspace.css', 'folders.html', 'folders.css']) {
    assert.deepEqual(file(name).match(/(?<![&\w"])#[0-9a-f]{6}(?:[0-9a-f]{2})?\b/gi) || [], [], name);
  }
});

test('the name of a picked node stands on a box of its own', async () => {
  const page = await load({answer:library()});
  const drawn = [];
  const context = {measureText:text => ({width:text.length * 8}), beginPath() {}, arc() {}, stroke() { drawn.push(['ring', this.strokeStyle]); },
    fillRect(x, y, w, h) { drawn.push(['box', this.fillStyle, x, w]); }, strokeRect() {}, fillText(text, x) { drawn.push(['text', this.fillStyle, x, text]); }};
  const draw = page.run('drawNamed'), settings = {labelSize:14, labelFont:'Arial', labelWeight:'normal'};
  draw(context, {x:10, y:10, size:5, label:'Pooling'}, settings);
  const [ring, box, text] = drawn;
  assert.deepEqual([ring[0], box[0], text[0], text[3]], ['ring', 'box', 'text', 'Pooling']);
  assert.ok(contrast(text[1], box[1]) >= 7, `${text[1]} on ${box[1]}`);
  assert.ok(box[2] < text[2] && box[2] + box[3] > text[2] + 7 * 8, 'the box holds the whole name');
  // sigma wrote the name already, 3 to the right of the dot, and the box covers that.
  assert.ok(box[2] <= 10 + 5 + 3, `the box starts at ${box[2]}`);
  // A node whose name is not shown has its ring all the same.
  drawn.length = 0; draw(context, {x:10, y:10, size:5, label:''}, settings);
  assert.deepEqual(drawn.map(one => one[0]), ['ring']);
});

test('a long name is cut on the map until its node is picked', async () => {
  const name = 'A very long title of a paper about pooling.pdf';
  const page = await load({answer:library({'/api/node':query => node(query.id, {}, name)})});
  await page.button('start-tabs', 'Documents'); await page.button('start-list', 'Pooling');
  const shown = () => page.run('nodeReducer("documents/paper_a", graph.getNodeAttributes("documents/paper_a")).label');
  assert.equal(shown(), name);
  await page.run('selectNode(null)'); await page.settle();
  assert.equal(shown(), 'A very long title of a pape\u2026');
  assert.equal(page.run('graph.getNodeAttribute("documents/paper_a", "label")'), name);
});

test('one click folds a column, and the next one opens it', async () => {
  const page = await load({answer:library()});
  for (const side of ['left', 'right']) {
    const button = page.$(`fold-${side}`), folded = () => page.document.body.classList.contains(`fold-${side}`);
    assert.equal(folded(), false); assert.match(button.getAttribute('aria-label'), /^Fold /);
    await page.click(button); assert.equal(folded(), true); assert.match(button.getAttribute('aria-label'), /^Open /);
    assert.equal(JSON.parse(page.run(`localStorage.getItem('hades.viewer.columns')`))[`fold-${side}`], true);
    await page.click(button); assert.equal(folded(), false);
  }
});
