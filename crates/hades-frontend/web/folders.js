/* The folder screen. Names of folders come from a disk: they reach the page
 * through textContent and attributes only, and they go in no address, no
 * storage and no log. */
(function () {
  'use strict';
  const M = window.HadesFoldersModel;
  const $ = id => document.getElementById(id);
  const PAGE_KEY = 'hades.viewer.pageKey';
  const NO_ACCESS = 'This page has no access. Open the link that hades-viewer printed when it started. If that link was used already, restart hades-viewer and open its new link.';
  const STALE = 'This page was opened on another database. Reload it.';
  const GONE = 'hades-viewer does not answer. If it has stopped, start it again and open the link it prints.';
  const CHANGED = 'Something changed since that line was made. Here is the new line. Look at it, then press Ingest again.';
  const LOCKS = {
    private:'private in your settings', keys:'holds keys, cannot be marked', closed:'closed in your settings',
    skipped:'build output or ignored, stays closed', unreadable:'cannot be read',
  };
  const MOVED = 'The marks were changed somewhere else. Here they are as saved.';
  const STOPPED = 'Ingest stopped. Here are your marks as saved. Look at them before you press Ingest again.';
  const PARTS = {map:'Bringing the map up to date', choose:'Setting what to embed', send:'Sending files',
    read:'Reading files', remove:'Removing', done:'Done'};

  const state = {
    db:null, marks:null, saved:null, from:null, missing:[], byType:[], first:false, apart:new Set(), run:null, plan:null,
    asked:0, timer:null, pollTimer:null, starting:false, syncing:false, mine:false, dead:false, hidden:false,
    open:new Set(), rows:[], tree:0,
  };

  function el(tag, className = '', text = '') {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }
  /// A name stays apart from the words around it, whatever its direction is.
  const name = text => el('bdi', 'name', text);

  async function api(path, body) {
    const headers = {};
    try { headers['x-hades-page-key'] = localStorage.getItem(PAGE_KEY) || ''; } catch (_) { /* 401 */ }
    if (state.db) headers['x-hades-database'] = state.db;
    const options = {headers};
    if (body !== undefined) {
      headers['x-hades-workspace'] = '1';
      headers['content-type'] = 'application/json';
      options.method = 'POST';
      options.body = JSON.stringify(body);
    }
    let response, answer = null;
    try { response = await fetch(path, options); } catch (_) { throw new Error(GONE); }
    try { answer = await response.json(); } catch (_) { /* a refusal can be plain text */ }
    if (response.ok && answer) return answer;
    const code = answer?.code;
    if (response.status === 401) { state.dead = true; throw new Error(NO_ACCESS); }
    const error = new Error(!code && response.status === 409 ? STALE
      : answer?.error || `The request failed (HTTP ${response.status}).`);
    error.code = code;
    throw error;
  }
  const post = (route, body = {}) => api(`/api/folders/${route}`, body);
  const many = (n, one, more) => `${n} ${n === 1 ? one : more}`;

  let noticeFrom = '';
  function notice(text, from = '') {
    noticeFrom = from;
    $('notice').textContent = text;
    $('notice').hidden = !text;
  }

  const locked = () => !state.marks || state.starting || state.syncing || !!state.run?.running || state.dead;

  // ---------- the tree ----------

  const label = place => {
    const parent = M.parentOf(place);
    return parent === null ? place : `${place.slice(parent.length + 1)}, inside ${parent}`;
  };

  function words(row) {
    const list = [];
    if (row.lock) list.push(LOCKS[row.lock] || 'cannot be marked');
    if (row.files) list.push(M.count(row.files, 'file'));
    if (row.other_disk) list.push('another disk');
    if (row.hidden && !row.lock) list.push('hidden, needs its own mark');
    // While a run goes, what waits is being worked on.
    const going = !!state.run?.running;
    if (row.waiting && !going) list.push(many(row.waiting, 'file waits', 'files wait'));
    if (row.failed) list.push(`${M.count(row.failed, 'file')} could not be read`);
    if (row.lock) return list;
    const apart = [...state.apart];
    const mark = M.effective(state.marks, row.place, apart);
    const byType = mark.map && state.byType.includes(row.place);
    if (byType) list.push('by type');
    const way = !mark.map && M.isWay(state.marks, row.place, apart);
    const want = mark.embed ? 'embedded' : mark.map ? 'mapped' : way ? 'way' : null;
    if (way) list.push('only the name goes in');
    // With a choice by type the marks do not say how much is embedded.
    const differs = byType ? !want !== !row.stored : want !== row.stored;
    if (going && (differs || row.waiting)) list.push('in this Ingest');
    else if (differs) list.push('waits for Ingest');
    else if (want) list.push(way ? 'name is in the graph' : 'in the graph');
    return list;
  }

  function refreshRow(entry) {
    const {row, boxes, said} = entry;
    said.replaceChildren(...words(row).map(text => el('span', 'word', text)));
    if (!boxes) return;
    const mark = M.effective(state.marks, row.place, [...state.apart]);
    const typed = state.byType.includes(row.place);
    boxes.map.checked = mark.map;
    boxes.map.disabled = locked();
    boxes.embed.checked = mark.embed;
    boxes.embed.indeterminate = typed && mark.map;
    boxes.embed.disabled = locked() || typed;
  }

  function checkbox(row, kind, word) {
    const box = el('input');
    box.type = 'checkbox';
    box.setAttribute('aria-label', `${word} ${label(row.place)}`);
    box.onchange = () => {
      notice('');
      change(M.setMark(state.marks, row.place, kind, box.checked, {typed:state.byType, apart:[...state.apart]}));
    };
    const wrap = el('label', 'mark');
    wrap.append(box, el('span', '', word));
    return {box, wrap};
  }

  function folder(row) {
    if (row.other_disk) state.apart.add(row.place); else state.apart.delete(row.place);
    const line = el('div', 'row'), item = el('li', 'folder'), inside = el('ul');
    inside.hidden = true;
    const private_ = row.lock === 'private';
    if (row.has_folders && !private_) {
      const button = el('button', 'toggle');
      button.setAttribute('type', 'button');
      button.setAttribute('aria-label', `Folders inside ${label(row.place)}`);
      let loaded = false;
      const show = open => {
        button.setAttribute('aria-expanded', String(open));
        button.textContent = open ? '▼' : '▶';
        inside.hidden = !open;
        if (open && !loaded) {
          loaded = true;
          fill(row.place, inside).then(ok => { loaded = ok; });
        }
      };
      button.onclick = () => {
        const open = !state.open.has(row.place);
        if (open) state.open.add(row.place); else state.open.delete(row.place);
        show(open);
      };
      line.append(button);
      show(state.open.has(row.place));
    } else line.append(el('span', 'toggle'));
    const said = el('span', 'words'), title = el('span', 'title');
    title.append(name(row.name), said);
    line.append(title);
    const entry = {row, said, boxes:null};
    if (!row.lock) {
      const map = checkbox(row, 'map', 'Map'), embed = checkbox(row, 'embed', 'Embed');
      entry.boxes = {map:map.box, embed:embed.box};
      const marks = el('span', 'marks');
      marks.append(map.wrap, embed.wrap);
      line.append(marks);
    }
    state.rows.push(entry);
    refreshRow(entry);
    item.append(line, inside);
    return item;
  }

  /// Puts the folders of one place into `list`. False when it did not load.
  async function fill(at, list) {
    const tree = state.tree;
    list.replaceChildren(el('li', 'quiet', 'Loading…'));
    let answer;
    try { answer = await post('list', {at, hidden:state.hidden}); } catch (error) {
      if (tree !== state.tree) return false;
      list.replaceChildren(el('li', 'quiet', 'This folder did not load. Close it and open it to try again.'));
      notice(error.message);
      return false;
    }
    if (tree !== state.tree) return false;
    const items = answer.rows.map(folder);
    if (!at) items.push(el('li', 'quiet', `Loose files at the top of your home folder stay out. There are ${answer.files}.`));
    if (answer.left_out) items.push(el('li', 'quiet', `${answer.left_out} left out here.`));
    if (!items.length) items.push(el('li', 'quiet', 'No folders here.'));
    list.replaceChildren(...items);
    return true;
  }

  function reload() {
    state.tree += 1;
    state.rows = [];
    return fill('', $('tree'));
  }

  // ---------- marks and the plan ----------

  function change(marks) {
    state.marks = marks;
    render();
    replan(400);
  }

  /// The plan of before says nothing about the marks of now.
  function replan(wait) {
    state.asked += 1;
    state.plan = null;
    clearTimeout(state.timer);
    closeQuestion();
    renderBar();
    if (!state.run?.running && !state.dead) state.timer = setTimeout(askPlan, wait);
  }

  async function askPlan() {
    const asked = state.asked;
    try {
      const plan = await post('plan', {marks:state.marks, from:state.from});
      if (asked !== state.asked) return;
      state.plan = plan;
      if (noticeFrom === 'plan') notice('');
    } catch (error) {
      if (asked !== state.asked) return;
      if (error.code === 'RUNNING') return running();
      if (error.code === 'MARKS_OLD') return adopt();
      notice(error.message, 'plan');
      if (error.code === 'MARK_MISSING') return showMissing();
    }
    renderBar();
  }

  /// A folder went away after this page loaded: ask which, and keep what is
  /// marked here. The button of its line takes the mark off.
  async function showMissing() {
    const text = $('notice').textContent;
    let moved;
    try { moved = (await loadMarks(true)).moved; } catch (error) { notice(error.message); return; }
    if (moved) return showMoved();
    notice(text, 'plan');
    render();
  }

  /// Something else saved marks since this page loaded them. Its own unsaved ones
  /// are dropped: sending them would put the old ones back.
  async function adopt() {
    try { await loadMarks(false); } catch (error) { notice(error.message); return; }
    showMoved();
  }

  function showMoved() {
    notice(MOVED);
    reload();
    render();
    replan(400);
  }

  function renderMissing() {
    const gone = state.missing.filter(place => !M.same(state.marks, M.dropMarks(state.marks, place)));
    $('missing').hidden = !gone.length;
    $('missing').replaceChildren(...gone.map(place => {
      const line = el('p'), button = el('button', '', 'Take the mark off');
      button.setAttribute('type', 'button');
      button.setAttribute('aria-label', `Take the mark off ${place}`);
      button.disabled = locked();
      button.onclick = () => { notice(''); change(M.dropMarks(state.marks, place)); };
      // Taking a mark off removes something only where the mark maps.
      const maps = [...state.marks.mapped, ...state.marks.embedded]
        .some(at => at === place || at.startsWith(`${place}/`));
      const lose = maps ? ' Taking the mark off removes what was read of it.' : '';
      line.append(name(place), el('span', '', ` has a mark, but it is not there. If it is on a disk that is not connected, connect it first.${lose} `), button);
      return line;
    }));
  }

  /// The first Ingest writes the marks, also when they look as the map does.
  const unsaved = () => !!state.marks
    && ((state.first && state.marks.mapped.length > 0) || !M.same(state.marks, state.saved));

  function renderBar() {
    const plan = state.plan;
    const changed = unsaved();
    const todo = $('todo');
    if (state.run?.running) todo.textContent = 'The marks are locked while Ingest runs.';
    else if (!plan) todo.textContent = state.marks && !state.dead && noticeFrom !== 'plan' ? 'Working out what to do…' : '';
    else {
      todo.replaceChildren(el('span', '', M.todo(plan, changed)));
      const gone = plan.remove.gone;
      if (gone) todo.append(el('span', 'also', `${many(gone, 'file is', 'files are')} gone from your disk and still in the database.`));
      const linked = plan.remove.linked;
      if (linked) todo.append(el('span', 'also', `${many(linked, 'document stays', 'documents stay')} because of a link.`));
    }
    const way = plan?.way || [];
    $('way').hidden = !way.length;
    const list = el('ul');
    list.append(...way.map(place => { const item = el('li'); item.append(name(place)); return item; }));
    $('way').replaceChildren(el('p', '', 'The names of these folders go in too, and nothing else of them:'), list);
    $('notes').replaceChildren(...(plan?.notes || []).map(text => el('p', '', text)));
    $('ingest').disabled = locked() || !plan || !(M.hasWork(plan) || changed || plan.remove.gone || plan.remove.linked);
  }

  function render() {
    if (!state.marks) return;
    state.rows.forEach(refreshRow);
    $('show-hidden').disabled = state.dead;
    const going = !!state.run?.running;
    $('calm').hidden = going;
    $('first').hidden = !state.first || going;
    renderMissing();
    renderBar();
  }

  // ---------- the question and the run ----------

  function closeQuestion() { $('question').hidden = true; }

  /// Whether the plan takes anything off the map or out of the database.
  const removes = plan => plan.map.take_off + M.removed(plan) > 0;

  function ask(plan) {
    const files = M.removed(plan), off = plan.map.take_off, {gone, linked, gone_linked:both = 0} = plan.remove;
    const lines = [];
    let title = gone ? 'Some files are gone from your disk.' : 'Some documents stay because of a link.';
    if (files) {
      title = `Remove what was read of ${M.count(files, 'file')}?`;
      if (off) lines.push(`${many(off, 'folder comes', 'folders come')} off the map.`);
    } else if (off) title = `Take ${M.count(off, 'folder')} off the map?`;
    lines.push('A document that somebody linked to stays, and is listed here afterwards. Taking a folder off the map removes it with its links.');
    $('question-title').textContent = title;
    $('question-lines').replaceChildren(...lines.map(text => el('p', '', text)));
    $('gone-part').hidden = !(gone || both);
    $('gone-box').checked = false;
    $('gone-text').textContent = [
      gone ? `${many(gone, 'file is', 'files are')} gone from your disk. The text is still in the database.` : '',
      // These are gone files and linked documents, so both answers are needed.
      both ? `${many(both, 'linked document belongs to a file', 'linked documents belong to files')} that ${both === 1 ? 'is' : 'are'} gone. To remove ${both === 1 ? 'it' : 'them'}, tick this box and the one below.` : '',
    ].filter(Boolean).join(' ');
    $('links-part').hidden = !linked;
    $('links-box').checked = false;
    $('links-text').textContent = linked ? `${many(linked, 'document stays', 'documents stay')} because of a link.` : '';
    $('answer-yes').textContent = removes(plan) ? 'Yes, ingest and remove' : 'Ingest';
    const items = plan.linked.map(place => { const item = el('li'); item.append(name(place)); return item; });
    const more = linked - items.length;
    if (more > 0) items.push(el('li', '', `and ${more} more`));
    $('links-list').replaceChildren(...items);
    $('question').hidden = false;
    $('answer-no').focus();
  }

  /// Another Ingest holds the run: show it. What this page marked is not saved.
  async function running() {
    notice(unsaved() ? 'Another Ingest was running. Your marks here were not saved.' : 'Another Ingest is running.');
    state.asked += 1;
    state.plan = null;
    state.mine = false;
    await find($('notice').textContent);
  }

  /// Looks up the run that holds the Ingest, until the answer comes. `said` is the
  /// line about it, which a failed question takes the place of for a while.
  async function find(said) {
    // Locked until it is known what goes on.
    state.starting = true;
    clearTimeout(state.timer);
    render();
    let run;
    try { ({run} = await post('run')); } catch (error) {
      if (state.dead) {
        state.starting = false;
        notice(error.message);
      } else {
        notice(`${error.message}. Asking again.`);
        state.pollTimer = setTimeout(() => find(said), 1000);
      }
      render();
      return;
    }
    state.starting = false;
    notice(said);
    if (run?.running) return follow(run);
    // It ended in between.
    state.run = run;
    showRun(run);
    await finished(run);
  }

  async function send(removeGone, withLinks) {
    const plan = state.plan;
    if (!plan || locked()) return;
    closeQuestion();
    notice('');
    state.starting = true;
    render();
    try {
      const {run} = await post('ingest', {plan:plan.plan, confirmed:removes(plan) || removeGone || withLinks,
        remove_gone:removeGone, with_links:withLinks});
      state.starting = false;
      state.mine = true;
      const followed = follow(run);
      // The button is off now, so the keyboard goes on from the run.
      $('run').focus();
      await followed;
    } catch (error) {
      state.starting = false;
      if (error.code === 'PLAN_OLD') {
        notice(CHANGED);
        reload();
        replan(400);
        render();
      } else if (error.code === 'RUNNING') {
        await running();
      } else if (error.code === 'MARKS_OLD') {
        await adopt();
      } else {
        notice(error.message);
        if (error.code === 'MARK_MISSING') await showMissing();
        render();
        $('ingest').focus();
      }
    }
  }

  /// Read out for a screen reader when the part changes, and not at each count.
  function say(text) {
    if ($('said').textContent !== text) $('said').textContent = text;
  }

  function showRun(run) {
    const box = $('run');
    box.hidden = !run;
    say(run ? PARTS[run.part] || run.part : '');
    if (!run) return;
    const parts = [el('h2', '', run.running ? 'Ingest is running' : 'Last Ingest')];
    parts.push(el('p', 'part', PARTS[run.part] || run.part));
    if (run.running) {
      parts.push(el('p', '', run.total === null ? `${run.done} so far` : `${run.done} of ${run.total}`));
      parts.push(el('p', 'quiet', 'You can close this page. Ingest goes on.'));
    }
    if (run.error) parts.push(el('p', 'problem', `It stopped: ${run.error}`));
    if (run.failed_total) {
      parts.push(el('p', 'problem', `${M.count(run.failed_total, 'file')} failed:`));
      const list = el('ul');
      list.append(...run.failed.map(({place, why}) => {
        const item = el('li');
        item.append(name(place), el('span', 'why', why));
        return item;
      }));
      parts.push(list);
      const more = run.failed_total - run.failed.length;
      if (more > 0) parts.push(el('p', '', `And ${more} more.`));
    }
    const kept = run.kept_for_links, cut = run.links_cut;
    if (kept) parts.push(el('p', '', kept === 1 ? '1 document stays because of a link.' : `${kept} documents stay because of links.`));
    if (cut) parts.push(el('p', '', cut === 1 ? '1 link was cut.' : `${cut} links were cut.`));
    parts.push(...run.notes.map(text => el('p', '', text)));
    if (run.summary) parts.push(el('p', 'summary', run.summary));
    box.replaceChildren(...parts);
  }

  /// Shows a run, and asks again every second until it ends.
  async function follow(run) {
    const was = state.run?.running || state.mine;
    state.run = run;
    // Locked until the saved marks are here, which would else take a new tick away.
    if (!run?.running && was) state.syncing = true;
    showRun(run);
    render();
    if (run?.running) {
      clearTimeout(state.timer);
      clearTimeout(state.pollTimer);
      state.asked += 1;
      state.plan = null;
      closeQuestion();
      renderBar();
      state.pollTimer = setTimeout(poll, 1000);
    } else if (was) await finished(run);
  }

  async function poll() {
    let answer;
    try { answer = await post('run'); } catch (error) {
      notice(error.message, 'poll');
      if (!state.dead) state.pollTimer = setTimeout(poll, 1000);
      render();
      return;
    }
    if (noticeFrom === 'poll') notice('');
    await follow(answer.run);
  }

  async function finished(run) {
    // After a failure, what this page sent may not be saved. Keep it here, unless
    // the saved marks have changed: they can be its own, already written.
    const keep = state.mine && run?.error;
    state.mine = false;
    state.syncing = true;
    render();
    try {
      const sent = state.marks;
      const {moved} = await loadMarks(keep);
      if (moved && !M.same(state.marks, sent)) notice(STOPPED);
    } catch (error) { notice(error.message); }
    state.syncing = false;
    reload();
    render();
    replan(400);
  }

  /// With `keep` the marks of the page stay, while they come from the present
  /// state. `moved` says that they did not.
  async function loadMarks(keep) {
    const answer = await post('marks');
    const moved = !!keep && answer.state !== state.from;
    if (!keep || moved) {
      state.saved = answer.marks;
      state.marks = answer.marks;
      state.from = answer.state;
    }
    state.missing = answer.missing;
    state.byType = answer.by_type;
    // Known before they are listed, so that a mark above leaves their entries.
    for (const place of answer.other_disks) state.apart.add(place);
    state.first = answer.first;
    return {run:answer.run, moved};
  }

  // ---------- the start ----------

  async function start() {
    $('ingest').onclick = () => {
      const plan = state.plan;
      if (!plan) return;
      if (removes(plan) || plan.remove.gone || plan.remove.linked) ask(plan); else send(false, false);
    };
    $('answer-no').onclick = () => { closeQuestion(); $('ingest').focus(); };
    $('answer-yes').onclick = () => send(!$('gone-part').hidden && !!$('gone-box').checked,
      !!state.plan?.remove.linked && !!$('links-box').checked);
    $('question').onkeydown = event => {
      if (event.key !== 'Escape') return;
      event.preventDefault();
      $('answer-no').onclick();
    };
    $('show-hidden').onchange = () => {
      if (!state.marks) return;
      state.hidden = !!$('show-hidden').checked;
      reload();
    };
    try {
      state.db = (await api('/api/start')).database;
      $('db-name').textContent = state.db;
      const {run} = await loadMarks(false);
      // Set before the tree is built, so that no box is open during a run.
      state.run = run;
      reload();
      if (run?.running) await follow(run);
      else {
        showRun(run);
        render();
        replan(0);
      }
    } catch (error) {
      notice(error.message);
    }
  }

  start();
})();
