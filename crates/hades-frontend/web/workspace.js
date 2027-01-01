/* Starting points, reading, and bounded conversation references over viewer state. */
(() => {
  const M = window.HadesWorkspaceModel;
  const $ = id => document.getElementById(id);
  let mode = "all", selected = null, refs = [], listSequence = 0, searchSequence = 0, selectionSequence = 0;
  const START = "Open a document, a file or a search hit to start.";
  // The two sets that can be listed: the collection of their rows, and what a row is.
  const CORPORA = {
    default: {rows:"documents", one:"document", many:"documents"},
    codebase: {rows:"codebase_files", one:"file", many:"code files"},
  };
  // What a list or the text route has shown, by document id.
  const labels = new Map(), texts = new Map();
  const el = (tag, text, className) => {
    const node = document.createElement(tag); if (text !== undefined) node.textContent = text;
    if (className) node.className = className; return node;
  };
  function snapshot() {
    const nodes = graph.nodes().map(id => ({id, ...graph.getNodeAttributes(id)}));
    const edges = graph.edges().map(id => ({id, source:graph.source(id), target:graph.target(id), ...graph.getEdgeAttributes(id)}));
    return {nodes, edges};
  }
  const scope = () => ({db:state.db,graph:state.graphName});
  function renderLibrary() {
    const rows = M.library(snapshot(), mode, $("library-filter").value);
    $("library-count").textContent = rows.length;
    $("library").replaceChildren();
    for (const {node,depth} of rows) {
      const button = el("button", node.label, "library-item");
      button.dataset.depth = Math.min(depth, 3); button.dataset.id = node.id;
      button.classList.toggle("selected", selected?.id === node.id);
      button.setAttribute("aria-current", selected?.id === node.id ? "true" : "false");
      if (mode !== "outline") button.append(el("small", M.kind(node)));
      button.onclick = () => open(node.id);
      $("library").append(button);
    }
    if (!rows.length) $("library").append(el("p", graph.order
      ? "Nothing on the map matches. Try another tab."
      : START, "empty-state"));
  }
  // Which text route a document's text comes from, or null.
  const corpusOf = id => Object.keys(CORPORA).find(name => id.startsWith(`${CORPORA[name].rows}/`)) || null;
  const keyOf = id => id.slice(id.indexOf("/") + 1);
  // The document or file that a chunk or a symbol is part of, or null.
  function parentOf(item) {
    const a = item.attrs || {};
    if (corpusOf(item.id)) return null;
    if (typeof a.file_key === "string") return {id:`${CORPORA.codebase.rows}/${a.file_key}`, one:CORPORA.codebase.one};
    if (item.collection === "chunks" && typeof a.parent_key === "string") return {id:`${CORPORA.default.rows}/${a.parent_key}`, one:CORPORA.default.one};
    return null;
  }
  function notice(message = "") { $("notice").textContent = message; $("notice").hidden = !message; }
  /// Put one object on the map and show it. Gives false when it did not come, or
  /// when the person has picked something else since.
  async function open(id) {
    const selection = ++selectionSequence;
    notice();
    try { await loadNode(id); }
    catch (error) { if (selection === selectionSequence) notice(error.message); return false; }
    if (selection !== selectionSequence) return false;
    focusNode(id); $("reader").scrollTop = 0;
    return true;
  }
  /// The text of a document or a file, in the reader.
  async function readText(id) {
    if (graph.hasNode(id)) {
      const parent = parentOf({id, ...graph.getNodeAttributes(id)});
      if (parent) id = parent.id;
    }
    const corpus = corpusOf(id);
    if (!corpus) { if (state.selected !== id) selectNode(id); notice("This object has no text of its own to read."); return; }
    if ((state.selected !== id || state.selectedEdge) && !await open(id)) return;
    if (texts.has(id)) return;
    // Not by the sequence: the object itself may still be loading, and is then
    // selected a second time.
    const here = () => state.selected === id && !state.selectedEdge;
    notice("Loading the text…");
    try {
      const reply = await api("/api/text", {corpus, parent:keyOf(id)});
      texts.set(id, {text:reply.text, note:inexact(reply)});
      if (!here()) return;
      notice(reply.text ? "" : "No text is stored for this one.");
      show("node", {id, ...graph.getNodeAttributes(id)});
    } catch (error) { if (here()) notice(error.message); }
  }
  /// What the stored passages do not tell about the text, in words.
  const inexact = ({whole, gap, overlap, spacing}) => [
    whole ? "" : "This text is longer than one reply can hold. Some parts are missing.",
    gap ? "[…] stands where a part may be missing." : "",
    overlap ? "Some passages may overlap, so words can be here twice." : "",
    spacing ? "Blank lines and spaces between passages may differ from the original." : "",
  ].filter(Boolean).join(" ");
  // --- the original PDF, which the reader shows in the place of the text ---
  // What is open: the document's key, and the PDF once it is there.
  let pdf = {key:null, shown:null}, pdfSequence = 0, asText = false, atItem = null;
  // Documents that have no PDF here, and why, when a person should know.
  const without = new Map();
  function closePdf() {
    pdfSequence++; pdf.shown?.close(); pdf = {key:null, shown:null}; atItem = null;
    $("reader-pdf").hidden = true; $("reader-body").hidden = false; $("reader").classList.toggle("as-pdf", false);
  }
  function facePdf() {
    $("reader-pdf").hidden = false; $("reader-body").hidden = !asText; $("pdf-pages").hidden = asText;
    $("reader").classList.toggle("as-pdf", !asText);
    $("pdf-toggle").textContent = asText ? "Show the PDF" : "Show the text that the agent sees";
    if (asText) $("pdf-place").textContent = "";
  }
  async function placePdf(item, parent) {
    if (!pdf.shown || asText || atItem === item.id) return;
    atItem = item.id;
    const passage = parent && (item.attrs?.text || item.attrs?.body), of = `of ${pdf.shown.pages}`, at = pdfSequence;
    $("pdf-place").textContent = `${pdf.shown.pages} pages`;
    if (!passage) return;
    $("pdf-place").textContent = "Looking for the passage…";
    const page = await pdf.shown.find(passage).catch(() => null);
    if (at !== pdfSequence || atItem !== item.id || asText) return;
    $("pdf-place").textContent = page ? `The passage is on page ${page} ${of}.` : `The page of the passage was not found. ${pdf.shown.pages} pages.`;
    if (page) pdf.shown.go(page);
  }
  /// The PDF of this document, or of the one that this passage is part of.
  async function showPdf(kind, item) {
    const parent = kind === "node" ? parentOf(item) : null, id = parent?.id || item.id;
    const key = kind === "node" && state.folders && window.HadesOriginal && corpusOf(id) === "default" ? keyOf(id) : null;
    if (!key || without.has(key)) {
      closePdf();
      if (key && without.get(key)) { $("reader-note").textContent = [without.get(key), $("reader-note").textContent].filter(Boolean).join(" "); }
      return;
    }
    if (pdf.key !== key) {
      closePdf(); pdf.key = key;
      const at = pdfSequence;
      try {
        let name = "";
        const bytes = await api("/api/original", {parent:key}, response => {
          name = decodeURIComponent(response.headers.get("x-hades-file-name") || ""); return response.arrayBuffer();
        });
        if (at !== pdfSequence) return;
        if (!bytes.byteLength) { closePdf(); without.set(key, ""); return; }
        facePdf(); $("pdf-place").textContent = "Opening the PDF…";
        const shown = await HadesOriginal.open($("pdf-pages"), new Uint8Array(bytes));
        if (at !== pdfSequence) { shown.close(); return; }
        pdf.shown = shown; pdf.name = name;
      } catch (error) {
        if (at !== pdfSequence) return;
        closePdf();
        // Anything but these two can go well next time.
        const why = error.code?.startsWith("ORIGINAL_") ? error.message : `The PDF cannot be shown. ${error.message}`;
        if (error.code?.startsWith("ORIGINAL_")) without.set(key, why);
        $("reader-note").textContent = why;
        if (!parent && !texts.has(id)) readText(id);
        return;
      }
    }
    if (!pdf.shown) return;
    if (pdf.name) { $("reader-title").textContent = pdf.name; $("view-title").textContent = pdf.name; }
    facePdf(); await placePdf(selected.item, parentOf(selected.item));
  }
  $("pdf-toggle").onclick = () => {
    asText = !asText; facePdf(); atItem = null;
    if (!selected) return;
    const {item} = selected;
    if (!asText) { placePdf(item, parentOf(item)); return; }
    if (corpusOf(item.id) && !texts.has(item.id)) readText(item.id);
  };
  function renderActions(kind, item) {
    const actions = $("reader-actions"); actions.replaceChildren();
    $("reader-note").textContent = item.sourceNote || "";
    if (kind !== "node") return;
    const act = (name, run, kind) => { const button = el("button", name, kind); button.onclick = run; actions.append(button); };
    const parent = parentOf(item);
    if (corpusOf(item.id) && !texts.has(item.id)) act("Read the text", () => readText(item.id), "for-text");
    if (parent) act(`Read the whole ${parent.one}`, () => readText(parent.id), "for-text");
    if (!grown.has(item.id)) act("Show what it connects to", () => expandNode(item.id));
  }
  function show(kind, item) {
    const stored = kind === "node" ? texts.get(item.id) : undefined;
    item = {...item, sourceText:stored?.text, sourceNote:stored?.note};
    selected = {kind, id:item.id, item};
    $("add-context").disabled = false;
    $("reader-kind").textContent = kind === "edge" ? "Relationship" : M.kind(item).replaceAll("_", " ");
    $("reader-title").textContent = item.label || M.relation(item);
    $("view-title").textContent = item.label || M.relation(item);
    const a = item.attrs || {};
    $("reader-meta").replaceChildren();
    for (const value of [a.source_version && `Version ${a.source_version}`, a.source_node_id, a.assertion_origin,
      a.non_normative && "Illustration · non-normative"]) {
      if (value) $("reader-meta").append(el("span", value, "badge"));
    }
    if (a.standing_text) $("reader-meta").append(el("span", a.standing_text, "badge standing"));
    const body = M.text(item);
    $("reader-body").classList.toggle("derived-text", !body);
    $("reader-body").textContent = body || (kind === "edge"
      ? `${item.source}\n${M.relation(item)}\n${item.target}`
      : texts.has(item.id) ? "No text is stored for this one."
      : corpusOf(item.id) ? "The text is not loaded yet."
      : "This object has no text of its own. Its fields are under Object details.");
    renderActions(kind, item);
    showPdf(kind, item);
    if (kind === "edge" && a.evidence) {
      $("reader-body").append(el("p", "Source evidence\n" + JSON.stringify(a.evidence, null, 2), "derived-text"));
    }
    $("reader-links").replaceChildren(el("div", "Connected objects · on the map", "eyebrow"));
    const connections = [];
    if (kind === "node") {
      graph.forEachEdge(item.id, (id, attrs, source, target) => {
        connections.push({id, other:source === item.id ? target : source, relation:M.relation(attrs), outgoing:source === item.id});
      });
    } else {
      connections.push({other:item.source, relation:"From"}, {other:item.target, relation:"To"});
    }
    connections.sort((x,y) => x.relation.localeCompare(y.relation));
    for (const connection of connections.slice(0, 60)) {
      const row = el("div", undefined, "relation-row");
      const label = el("span", `${connection.outgoing === false ? "← " : ""}${connection.relation}`, "relation-name");
      const button = el("button", graph.getNodeAttribute(connection.other, "label") || connection.other);
      button.onclick = () => open(connection.other); row.append(label,button);
      if (connection.id) {
        const inspect = el("button", "↗"); inspect.style.flex = "0 0 30px";
        inspect.setAttribute("aria-label", `Inspect ${connection.relation} relationship`);
        inspect.onclick = () => inspectEdge(connection.id); row.append(inspect);
      }
      $("reader-links").append(row);
    }
    if (connections.length > 60) $("reader-links").append(el("p", `Showing 60 of ${connections.length} connections. Use the graph to explore further.`, "hint"));
    if (!connections.length) $("reader-links").append(el("p", "No connections on the map yet.", "hint"));
    for (const button of $("library").querySelectorAll(".library-item")) {
      const current = kind === "node" && button.dataset.id === item.id;
      button.classList.toggle("selected", current);
      button.setAttribute("aria-current", current ? "true" : "false");
    }
  }
  function renderContext() {
    $("context-items").replaceChildren();
    refs.forEach((ref,i) => {
      const card = el("div", undefined, "context-card");
      card.append(el("strong",ref.title), el("small",`${ref.kind} · ${ref.db}`,"muted"));
      if (ref.excerpt) card.append(el("p", ref.excerpt.slice(0,160) + (ref.excerpt.length > 160 ? "…" : "")));
      const remove = el("button","Remove","remove"); remove.onclick = () => { refs.splice(i,1); renderContext(); };
      card.append(remove); $("context-items").append(card);
    });
    $("copy-context").disabled = $("clear-context").disabled = !refs.length;
    $("copy-context").textContent = `Copy ${refs.length || ""} reference${refs.length === 1 ? "" : "s"} for agent`;
  }
  $("add-context").onclick = () => {
    if (!selected || refs.length >= 6) { $("context-status").textContent = "The tray holds up to six references. Remove one to add another."; return; }
    const selection = window.getSelection();
    const excerpt = selection?.rangeCount && $("reader-body").contains(selection.getRangeAt(0).commonAncestorContainer) ? selection.toString() : "";
    try {
      const ref = M.reference(scope(),selected.item,selected.kind,excerpt);
      if (refs.some(r => r.db === ref.db && r.graph === ref.graph && r.id === ref.id && r.excerpt === ref.excerpt)) {
        $("context-status").textContent = "That reference is already in the tray."; return;
      }
      M.contextPacket([...refs,ref]); refs.push(ref); renderContext(); $("context-status").textContent = "Added to the tray."; }
    catch (error) { $("context-status").textContent = error.message; }
  };
  $("add-context").onmousedown = event => event.preventDefault();
  $("copy-context").onclick = () => { try { copyText(M.contextPacket(refs), "Conversation context"); } catch(error) { $("context-status").textContent = error.message; } };
  $("clear-context").onclick = () => {refs=[];renderContext();};
  $("library-filter").oninput = renderLibrary;
  $("library-tabs").onclick = event => {
    if (!event.target.dataset.library) return;
    mode = event.target.dataset.library;
    for (const button of $("library-tabs").children) button.classList.toggle("active",button === event.target);
    renderLibrary();
  };
  $("view-tabs").onclick = event => {
    if (!event.target.dataset.view) return;
    $("stage").className = `${event.target.dataset.view}-mode`;
    for (const button of $("view-tabs").children) button.classList.toggle("active",button === event.target);
    requestAnimationFrame(() => renderer?.resize());
  };
  const layoutPicker = $("workspace-layout");
  function applyLayout(value) {
    const layout = ["auto", "wide", "compact"].includes(value) ? value : "auto";
    document.body.dataset.layout = layout;
    layoutPicker.value = layout;
    requestAnimationFrame(() => renderer?.resize());
  }
  try { applyLayout(localStorage.getItem("hades-workspace-layout")); }
  catch (_) { applyLayout("auto"); }
  layoutPicker.onchange = () => {
    applyLayout(layoutPicker.value);
    try { localStorage.setItem("hades-workspace-layout", layoutPicker.value); } catch (_) {}
  };
  /// A row that opens one object: its name, and a smaller line under it.
  function startRow(name, detail, run) {
    const button = el("button", name, "search-hit");
    if (detail) button.append(el("small", detail));
    button.onclick = run; return button;
  }
  async function showList(corpus) {
    const request = ++listSequence, {many} = CORPORA[corpus];
    for (const button of $("start-tabs").children) button.classList.toggle("active", button.dataset.list === corpus);
    $("start-status").textContent = `Loading ${many}…`; $("start-list").replaceChildren();
    try {
      const {rows, total} = await api("/api/list", {corpus});
      if (request !== listSequence) return;
      for (const row of rows) {
        labels.set(row.id, row.label);
        $("start-list").append(startRow(row.label, "", () => open(row.id)));
      }
      $("start-status").textContent = total > rows.length
        ? `Showing ${rows.length} of ${total}. Search may find others.` : `${total} ${many}.`;
    } catch (error) { if (request === listSequence) $("start-status").textContent = error.message; }
  }
  $("start-tabs").onclick = event => { if (event.target.dataset.list) showList(event.target.dataset.list); };
  /// A hit names its document and a place in it. The chunk's id is asked for when
  /// a person opens the hit, and the document opens when no chunk is found.
  async function openHit(hit) {
    const selection = ++selectionSequence;
    let id = null, problem = "";
    if (hit.index !== null) {
      notice();
      try { ({id} = await api("/api/passage", {corpus:hit.corpus, parent:hit.parent, index:hit.index})); }
      catch (error) {
        if (selection !== selectionSequence) return;
        if (error.code !== "NO_PASSAGE_INDEX") { notice(error.message); return; }
        // No passage of this database can be found, but its documents can.
        problem = error.message;
      }
    }
    if (selection === selectionSequence && await open(id || hit.parent_id) && problem) notice(problem);
  }
  $("search-form").onsubmit = async event => {
    event.preventDefault(); const request = ++searchSequence;
    const text = $("search-query").value.trim(); if (!text) return;
    const corpus = $("search-profile").value;
    $("search-status").textContent = "Searching…";
    $("search-results").replaceChildren();
    try {
      const {hits} = await api("/api/search", {corpus, text});
      if (request !== searchSequence) return;
      $("search-status").textContent = hits.length
        ? `${hits.length} matches in ${CORPORA[corpus].many}. They come from the whole database, not just the map.`
        : `No matches in ${CORPORA[corpus].many}. Only embedded text can be found.`;
      for (const hit of hits) {
        const part = hit.text.length > 180 ? hit.text.slice(0, 180) + "…" : hit.text;
        $("search-results").append(startRow(labels.get(hit.parent_id) || hit.title, part, () => openHit(hit)));
      }
    } catch (error) { if (request === searchSequence) $("search-status").textContent = error.message; }
  };
  function nothingOpened() {
    selected = null; closePdf(); $("add-context").disabled = true;
    $("reader-kind").textContent = "A shared point of reference"; $("reader-title").textContent = "Knowledge, in context.";
    $("view-title").textContent = "Explore your knowledge";
    $("reader-body").textContent = START;
    for (const part of ["reader-meta", "reader-links", "reader-actions"]) $(part).replaceChildren();
    $("reader-note").textContent = "";
  }
  window.workspace = {
    open, readText, notice,
    unavailable(message) { nothingOpened(); $("reader-title").textContent = "Workspace unavailable"; $("reader-body").textContent = message; },
    /// The counts are in the first reply, so an empty database is told at once.
    started(data) {
      const count = name => data.collections.find(c => c.name === name)?.count || 0;
      let total = 0;
      for (const button of $("start-tabs").children) {
        const {rows, many} = CORPORA[button.dataset.list], held = count(rows);
        button.textContent = `${many[0].toUpperCase()}${many.slice(1)} (${held})`; button.disabled = !held; total += held;
      }
      $("search-submit").disabled = !total;
      $("collections").replaceChildren(...data.collections.map(c => el("div", `${c.name} · ${c.count}`)));
      nothingOpened(); renderLibrary();
      if (!total) $("reader-body").textContent = "This database holds no documents and no code files yet.";
    },
    changed() { renderLibrary(); },
    node(id, again) { if (!again) selectionSequence++; notice(); if (id) show("node",{id,...graph.getNodeAttributes(id)}); else nothingOpened(); },
    edge(id) { selectionSequence++; notice(); show("edge",{id,source:graph.source(id),target:graph.target(id),...graph.getEdgeAttributes(id)}); },
  };
  renderContext();
})();
