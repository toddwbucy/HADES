const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../reading.js'), 'utf8');
// The URL names the selected reading. The conversation it once carried went with the chat (g9 step 2).
function readingUrl(search, state) {
  const code = source.slice(source.indexOf('function syncReadingUrl('), source.indexOf('const pendingKey='));
  const location = {search}, ctx = {URLSearchParams, location, state,
    history:{replaceState:(_state, _title, url) => {location.pathname=new URL(url, 'http://fixture').pathname;location.search=new URL(url, 'http://fixture').search;}}};
  const sync = vm.runInNewContext(code + ';syncReadingUrl', ctx);
  return {ctx, location, sync};
}
test('the reading page imports only the PDF library', () => {
  // Every static form: named, default, namespace, side-effect, on one line or several.
  const imports = [...source.matchAll(/(?:^|;)\s*import\s*(?:[^'"();]*?\bfrom\s*)?['"]([^'"]+)['"]/gm)].map(m => m[1]);
  assert.deepEqual(imports, ['/vendor/pdf.mjs']);
});
test('the reading URL names the selected reading and drops an old conversation', () => {
  const f = readingUrl('?session=reading&conversation=older', {id:'reading', graph:'knowledge'});
  f.sync();
  assert.equal(f.location.pathname + f.location.search, '/reading?session=reading');
});
const guard = source.slice(source.indexOf('function checkRemovalDrafts('), source.indexOf('async function setArchived('));
test('switching readings renames the URL and deselecting clears it', () => {
  const f = readingUrl('?session=reading', {id:'reading', graph:'knowledge'});
  f.ctx.state = {id:'another', graph:'knowledge'}; f.sync();
  assert.equal(new URLSearchParams(f.location.search).get('session'), 'another');
  f.ctx.state = null; f.sync();
  assert.equal(f.location.pathname + f.location.search, '/reading');
});
function fixture(state, drafts, editingPassage = null) {
  // No `$`: the guard reads page state only, never a field of the page.
  return vm.runInNewContext(guard + ';checkRemovalDrafts', {
    state, boundaryDrafts:new Map(drafts.map(id => [id, {is:'Unsaved boundary'}])), editingPassage
  });
}
test('a target boundary draft blocks removal even after changing or clearing the selection', () => {
  for (const state of [{id:'target'}, {id:'another'}, null]) {
    assert.throws(() => fixture(state, ['target'])('target'), /unfinished edits/);
  }
});
test('passage edits only block removal of their selected reading', () => {
  const check = fixture({id:'selected'}, [], {text:'Draft'});
  assert.throws(() => check('selected'), /unfinished edits/);
  assert.doesNotThrow(() => check('another'));
  assert.doesNotThrow(() => fixture({id:'selected'}, [])('selected'), 'nothing unsaved, nothing to block');
  assert.doesNotThrow(() => fixture({id:'another'}, ['another'])('target'));
});

test('passage edits block source creation, resumption and direct restoration before requests', async () => {
  const switchAndOpen = source.slice(source.indexOf('function checkReadingSwitch('), source.indexOf('async function load('));
  const archive = source.slice(source.indexOf('async function setArchived('), source.indexOf('function checkReadingSwitch('));
  let calls = 0;
  const {openSource, setArchived} = vm.runInNewContext(switchAndOpen + archive + ';({openSource,setArchived})', {
    editingPassage:{text:'Unsaved correction'}, api:() => {calls++; throw Error('Unexpected request');}
  });
  await assert.rejects(openSource('hash', 'title'), /Save or cancel the passage edit/);
  await assert.rejects(openSource('hash', 'title', true), /Save or cancel the passage edit/);
  await assert.rejects(setArchived('removed', false), /Save or cancel the passage edit/);
  assert.equal(calls, 0);
});
