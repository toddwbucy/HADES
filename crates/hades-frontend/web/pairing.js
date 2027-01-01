/* The Claude Code sessions, the person's picks, and the open view as the viewer
 * holds it (g9 step 3). It posts ids and one name each, and nothing else of the
 * page. Every text from a session or a packet reaches the page as text. */
(() => {
  const $ = id => document.getElementById(id);
  const el = (tag, text, className) => {
    const node = document.createElement(tag); if (text !== undefined) node.textContent = text;
    if (className) node.className = className; return node;
  };
  // One per load, so that closing one tab does not take away another's view.
  const TAB = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
  const SETTLE = 150, ASK_EVERY = 1000;
  const EMPTY = "No session has reported yet. A session shows here once the hooks are set up and it starts or gets a prompt.";
  const FOOT = "A picked session gets the ids and names of what is open here with its next prompt. What was sent stays in that session. A cleared session shows as a new one.";

  let waiting = null, sending = false, again = false, closed = false;
  // What this page posted last. The same view is not posted again unless the
  // person came back to the page: a window that nobody touched must not take
  // the view from the one in use.
  let posted = null;
  let asking = false, asked = false, shown = "", seen = null, behind = false, reading = false;
  const after = [];

  function current() {
    let node = null, edge = null;
    if (state.selectedEdge && graph.hasEdge(state.selectedEdge)) {
      const a = graph.getEdgeAttributes(state.selectedEdge);
      edge = {id:state.selectedEdge, name:String(a.attrs?.relation || a.collection)};
    } else if (state.selected && graph.hasNode(state.selected)) {
      node = {id:state.selected, name:String(graph.getNodeAttribute(state.selected, "label") || "")};
    }
    return {graph:state.graphName, node, edge};
  }

  // One post at a time, and the newest view follows it, so an old one cannot
  // arrive last.
  async function send() {
    if (closed) return;
    if (sending) { again = true; return; }
    const view = current(), text = JSON.stringify(view);
    if (text !== posted) {
      sending = true;
      posted = text;
      try { await post("/api/view", {tab:TAB, view}); }
      catch (_) { posted = null; /* The next change sends it, and the list says what is wrong. */ }
      sending = false;
    }
    if (again) { again = false; await send(); }
  }

  function viewChanged() {
    // The first call comes once the page knows its database.
    if (!state.db) return;
    if (!asked) { asked = true; setTimeout(tick, 0); }
    if (waiting !== null) return;
    waiting = setTimeout(() => { waiting = null; send(); }, SETTLE);
  }

  async function tick() {
    if (document.visibilityState !== "hidden") await list();
    setTimeout(tick, ASK_EVERY);
  }

  async function list() {
    if (asking) return;
    asking = true;
    try {
      const reply = await api("/api/pairing");
      $("pairing-error").textContent = "";
      render(reply);
      if (seen !== null && reply.refresh !== seen) readAgain();
      seen = reply.refresh;
    } catch (error) { $("pairing-error").textContent = error.message; }
    asking = false;
  }

  // A picked session called a HADES tool. One round at a time, and one more when
  // a call came during it.
  async function readAgain() {
    behind = true;
    if (reading) return;
    reading = true;
    while (behind) {
      behind = false;
      await refreshSelected();
      for (const run of after) {
        try { await run(); } catch (error) { console.error(error); }
      }
    }
    reading = false;
  }

  function render(reply) {
    const text = JSON.stringify([reply.state, reply.reason, reply.sessions]);
    // Built anew only on a change, so that a checkbox keeps its focus.
    if (text === shown) return;
    shown = text;
    $("pairing-state").textContent = reply.state === "off" ? `Pairing is off: ${reply.reason}.` : "";
    $("pairing-list").replaceChildren(...reply.sessions.map(row));
    if (!reply.sessions.length) $("pairing-list").append(el("p", EMPTY, "hint"));
  }

  const time = at => new Date(at).toLocaleTimeString();

  function row(session) {
    const card = el("div", undefined, "context-card");
    card.append(el("strong", session.title || session.folder || "session"));
    card.append(el("small", [session.id.slice(0, 8), session.folder, `last seen ${time(session.last_seen)}`]
      .filter(Boolean).join(" · "), "muted"));
    const label = el("label"), box = el("input");
    box.setAttribute("type", "checkbox");
    box.checked = session.picked;
    box.onchange = () => pick(session.id, box.checked);
    label.append(box, el("span", " Send what is open here"));
    card.append(label);
    if (session.picked && session.last_tool) {
      card.append(el("p", `Last HADES tool: ${session.last_tool.name}, ${time(session.last_tool.at)}`, "hint"));
    }
    if (session.picked && session.last_packet) {
      card.append(el("p", `Sent at ${time(session.last_packet.at)}`, "hint"));
      card.append(el("pre", session.last_packet.text));
    }
    return card;
  }

  async function pick(session, picked) {
    let problem = "";
    try { await post("/api/pair", {session, picked}); }
    catch (error) { problem = error.message; }
    // The box shows what the viewer holds, whatever became of the click.
    shown = "";
    await list();
    if (problem) $("pairing-error").textContent = problem;
  }

  $("pairing").append(el("h2", "Claude Code sessions"));
  for (const id of ["pairing-state", "pairing-error", "pairing-list"]) {
    const part = el("div", undefined, "hint"); part.setAttribute("id", id); $("pairing").append(part);
  }
  $("pairing").append(el("p", FOOT, "hint"));

  const cameBack = () => { closed = false; posted = null; viewChanged(); };
  window.addEventListener?.("focus", cameBack);
  window.addEventListener?.("pageshow", cameBack);
  window.addEventListener?.("pagehide", () => {
    if (!state.db) return;
    closed = true; again = false;
    post("/api/view", {tab:TAB, view:null}, {keepalive:true}).catch(() => {});
  });

  window.hadesPairing = {viewChanged, onRefresh(run) { after.push(run); }};
})();
