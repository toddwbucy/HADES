/* hades-viewer — a graph that grows from what a person opens (g9 step 2).
 *
 * The page asks the seven /api/ routes of its own viewer process and nothing
 * else. It starts empty: a row of a list or a search hit puts one node on the
 * map, and a node grows by its neighbors in the chosen graph.
 *
 * Rendering is sigma.js (WebGL); topology is a graphology MultiDirectedGraph;
 * layout is ForceAtlas2 in a Web Worker. All styling is driven by attributes
 * found on the loaded nodes and edges — nothing about any particular graph's
 * domain is hard-coded. That is what makes the viewer work on any HADES graph. */

const Graph = window.graphology.MultiDirectedGraph;
const { forceAtlas2, FA2Layout } = window.HadesFA2;

// What the map is drawn with, for each theme: the colors of the kinds, what steps back
// behind a selection or an emphasis, the ring of the picked node, and the names. Every
// color of a dot or a line has a contrast of 3 or more on the map, and of a name 7.
const COLORS = {
  dark: {
    map: "#0f0f0f", dim: "#8b8b8b", dimEdge: "#707070", ring: "#ffd75e", name: "#ececec", box: "#262626",
    kinds: [
      "#7cc4ff", "#f5a66b", "#6fd7a8", "#d2a8ff", "#e3b341", "#ff7b72",
      "#39c5cf", "#a5d65b", "#f48fc0", "#bc8cff", "#7ee787", "#ffab70",
      "#a5d6ff", "#f0883e", "#d29922", "#db61a2", "#56b6c2", "#8ddb8c",
    ],
  },
  light: {
    map: "#ffffff", dim: "#757575", dimEdge: "#8a8a8a", ring: "#161616", name: "#161616", box: "#ffffff",
    kinds: [
      "#1f5fd6", "#b55a10", "#1a8a5b", "#8b3fc7", "#8a6a00", "#c9302c",
      "#0b7285", "#4a7d12", "#b0306a", "#5b4bd1", "#2e7d32", "#9c4a1a",
      "#3a6ea5", "#7a5c00", "#a8457f", "#00796b", "#6d4c9f", "#546e7a",
    ],
  },
};
let colors = COLORS[window.HadesTheme.name()];

// ---- Live UI/render state read by the sigma reducers. ----
const state = {
  db: null,                // the user's one database, as /api/start names it
  graphName: null,         // the named graph a node grows by, or null
  colorBy: "collection",   // node attribute (or "collection")
  sizeBy: "degree",        // "degree" or a numeric node attribute
  edgeColorBy: "collection", // edge attribute (or "collection") driving persistent edge colour
  edgeAttr: "collection",  // edge attribute for the emphasis focus
  edgeVal: "",             // value to emphasize; "" = emphasize nothing
  hidden: new Set(),       // hidden collections
  selected: null,          // selected node id
  selectedEdge: null,
  neighbors: new Set(),    // neighbors of the selected node
  colorMap: new Map(),     // node category value -> colour, for current colorBy
  edgeColorMap: new Map(), // edge category value -> colour, for current edgeColorBy
};

let graph = new Graph();
let renderer = null;
let layout = null;

// Nodes that /api/node has answered for. A neighbor comes without its text.
const full = new Set();
// Nodes that /api/neighbors has answered for.
const grown = new Set();
// Nodes that are being asked for now, so a double click asks once.
const asking = new Map();

// ---------- the viewer's own API ----------

// `open.js` puts it there when the one-time link is opened.
const PAGE_KEY = "hades.viewer.pageKey";
const STALE = "This page was opened on another database. Reload it.";
const TEXTS = {
  401: "This page has no access. Open the link that hades-viewer printed when it started. If that link was used already, restart hades-viewer and open its new link.",
  409: STALE,
  413: "This is too large to show here.",
  503: "The library is busy. Try again.",
};

function failure(message, code) {
  const error = new Error(message);
  error.code = code;
  return error;
}

/// Every request of the page goes through here. It names the database the page
/// was opened on, so a page that outlived a change gets a refusal and no rows.
/// An error holds a text that can be shown as it is, and the viewer's code. `read`
/// takes the body of an answer that is not JSON.
async function api(path, params = {}, read = (response) => response.json()) {
  const headers = {};
  // Without a key the viewer answers 401, and the person reads what to do.
  try { headers["x-hades-page-key"] = localStorage.getItem(PAGE_KEY) || ""; } catch (_) { /* 401 */ }
  if (state.db) headers["x-hades-database"] = state.db;
  const query = new URLSearchParams(params).toString();
  let response;
  try {
    response = await fetch(query ? `${path}?${query}` : path, { headers });
  } catch (_) {
    throw failure("hades-viewer does not answer. If it has stopped, start it again and open the link it prints.", "VIEWER_GONE");
  }
  let body = null;
  try { body = await (response.ok ? read(response) : response.json()); } catch (_) { /* a refusal can be plain text */ }
  if (response.ok && body) return body;
  const code = body?.code || `HTTP ${response.status}`;
  throw failure(TEXTS[response.status] || `${body?.error || "The request failed."} (${code})`, code);
}

// ---------- deep links ----------
//
// Every view is addressable: ?db=&graph=&node=&edge=&expand=1. The address bar
// always holds a link to what you're currently looking at. It holds the viewer's
// port too, so it opens the view until the viewer restarts.

const deepLink = (() => {
  const p = new URLSearchParams(location.search);
  return {
    db: p.get("db"),
    graph: p.get("graph"),
    node: p.get("node"),
    edge: p.get("edge"),
    expand: p.get("expand") === "1",
  };
})();

/// Build a shareable URL for the current view (optionally focused on a node).
function currentLink(nodeId, edgeId) {
  const u = new URL(location.origin + location.pathname);
  if (state.db) u.searchParams.set("db", state.db);
  if (state.graphName) u.searchParams.set("graph", state.graphName);
  if (nodeId) {
    u.searchParams.set("node", nodeId);
    // An edge is in a view only once one of its ends has grown.
    if (edgeId || grown.has(nodeId)) u.searchParams.set("expand", "1");
  }
  if (edgeId) u.searchParams.set("edge", edgeId);
  return u.toString();
}

/// Keep the address bar in sync with the current view (no page reload).
function syncUrl(nodeId, edgeId) {
  history.replaceState(null, "", currentLink(nodeId, edgeId));
}

// ---------- data loading ----------

/// One request, and then the person decides what to open.
async function start() {
  let data;
  try {
    data = await api("/api/start");
  } catch (error) {
    setStats("Not connected.");
    window.workspace?.unavailable(error.message);
    return;
  }
  state.db = data.database;
  state.folders = !!data.folders;
  document.getElementById("db-name").textContent = data.database;
  // A viewer started with --no-folders has no folder screen to link to.
  document.getElementById("folders-link").hidden = !data.folders;
  document.title = `${data.database} · HADES`;
  const names = data.graphs.map((g) => g.name);
  state.graphName = names.includes(deepLink.graph) ? deepLink.graph : names[0] || null;
  const picker = document.getElementById("graph-picker");
  picker.innerHTML = names.map((g) => `<option value="${esc(g)}">${esc(g)}</option>`).join("")
    || '<option value="">no named graph</option>';
  picker.value = state.graphName || "";
  picker.disabled = !names.length;
  render();
  reportStats();
  window.workspace?.started(data);
  await followLink();
}

async function followLink() {
  const { db, node, edge, expand } = deepLink;
  if (db && db !== state.db) {
    window.workspace?.notice(STALE);
    // The address now names this database, so a reload opens it.
    syncUrl();
    return;
  }
  if (!node) { syncUrl(); return; }
  if (!await window.workspace?.open(node) || !expand) return;
  await expandNode(node);
  if (!edge || state.selected !== node) return;
  if (graph.hasEdge(edge)) inspectEdge(edge);
  else window.workspace?.notice("The relationship in this link is not among the connections that were loaded.");
}

/// Ask for one node with its text, once, and put it on the map.
async function loadNode(id) {
  if (full.has(id)) return;
  if (!asking.has(id)) {
    asking.set(id, api("/api/node", { id }).finally(() => asking.delete(id)));
  }
  const node = await asking.get(id);
  // Two callers can wait for one answer.
  if (full.has(id)) return;
  full.add(id);
  if (graph.hasNode(id)) {
    graph.setNodeAttribute(id, "label", node.label);
    graph.setNodeAttribute(id, "attrs", node.attrs);
    changed();
  } else {
    mergeDelta({ nodes: [node], edges: [] }, { x: 0, y: 0 });
  }
}

/// Move the camera to a node. A small map is shown whole: close to one of a few
/// nodes, the others are outside the view.
function frame(id) {
  const dd = graph.order > 30 && renderer.getNodeDisplayData(id);
  renderer.getCamera().animate(dd ? { x: dd.x, y: dd.y, ratio: 0.3 } : { x: 0.5, y: 0.5, ratio: 1 }, { duration: 400 });
}

function focusNode(id) {
  frame(id);
  selectNode(id);
}

// ---------- attribute helpers ----------

// Flatten a value to a display category string.
function asCategory(v) {
  if (v == null) return "(none)";
  if (Array.isArray(v)) return v.length ? String(v[0]) : "(empty)";
  if (typeof v === "object") return "(object)";
  return String(v);
}

// The category value used for a node under the current colorBy.
function nodeCategory(id) {
  if (state.colorBy === "collection") return graph.getNodeAttribute(id, "collection");
  const attrs = graph.getNodeAttribute(id, "attrs") || {};
  return asCategory(attrs[state.colorBy]);
}

// Edge category under an arbitrary attribute key (or "collection").
function edgeCategoryBy(edge, key) {
  if (key === "collection") return graph.getEdgeAttribute(edge, "collection");
  const attrs = graph.getEdgeAttribute(edge, "attrs") || {};
  return asCategory(attrs[key]);
}
const edgeCategory = (edge) => edgeCategoryBy(edge, state.edgeAttr);        // for emphasis
const edgeColorCategory = (edge) => edgeCategoryBy(edge, state.edgeColorBy); // for colouring

function recomputeColors() {
  const values = new Set();
  graph.forEachNode((id) => values.add(nodeCategory(id)));
  state.colorMap = new Map(
    [...values].sort().map((v, i) => [v, colors.kinds[i % colors.kinds.length]])
  );
  buildLegend();
}

function recomputeEdgeColors() {
  const values = new Set();
  graph.forEachEdge((edge) => values.add(edgeColorCategory(edge)));
  // Offset into the palette so edge colours don't collide with node colours at a glance.
  state.edgeColorMap = new Map(
    [...values].sort().map((v, i) => [v, colors.kinds[(i + 7) % colors.kinds.length]])
  );
  buildEdgeLegend();
}

function recomputeSizes() {
  if (state.sizeBy === "degree") {
    graph.forEachNode((id, a) => graph.setNodeAttribute(id, "size", 7 + Math.sqrt(a.degree) * 1.6));
    return;
  }
  // Numeric attribute: min-max normalise across nodes that carry a number.
  let min = Infinity, max = -Infinity;
  graph.forEachNode((id, a) => {
    const v = Number((a.attrs || {})[state.sizeBy]);
    if (Number.isFinite(v)) { min = Math.min(min, v); max = Math.max(max, v); }
  });
  const span = max - min || 1;
  graph.forEachNode((id, a) => {
    const v = Number((a.attrs || {})[state.sizeBy]);
    const t = Number.isFinite(v) ? (v - min) / span : 0;
    graph.setNodeAttribute(id, "size", 7 + t * 12);
  });
}

// ---------- rendering ----------

// Longer names run over the dots and names beside them.
const NAME_LENGTH = 28;
const shortName = (name) => name.length > NAME_LENGTH ? `${name.slice(0, NAME_LENGTH - 1)}…` : name;

/// Draws the picked node, or the one under the pointer: a ring, and its name on a box
/// in the colors of the theme. The box of sigma is white in both.
function drawNamed(context, data, settings) {
  context.beginPath();
  context.arc(data.x, data.y, data.size + 3, 0, Math.PI * 2);
  context.strokeStyle = colors.ring;
  context.lineWidth = 2;
  context.stroke();
  if (!data.label) return;
  const size = settings.labelSize, pad = 5;
  context.font = `${settings.labelWeight} ${size}px ${settings.labelFont}`;
  const x = data.x + data.size + 3, top = data.y - size / 2 - pad;
  const width = context.measureText(data.label).width + 2 * pad;
  context.fillStyle = colors.box;
  context.fillRect(x, top, width, size + 2 * pad);
  context.lineWidth = 1;
  context.strokeRect(x, top, width, size + 2 * pad);
  context.fillStyle = colors.name;
  context.fillText(data.label, x + pad, data.y + size / 3);
}

function render() {
  if (renderer) renderer.kill();
  renderer = new Sigma(graph, document.getElementById("graph"), {
    allowInvalidContainer: true,
    defaultEdgeColor: colors.dimEdge,
    renderEdgeLabels: false,
    labelColor: { color: colors.name },
    labelSize: 16,
    labelFont: '"Atkinson Hyperlegible Next", system-ui, sans-serif',
    labelDensity: 1,
    labelRenderedSizeThreshold: 4,
    defaultDrawNodeHover: drawNamed,
    zIndex: true,
    nodeReducer,
    edgeReducer,
  });
  wireInteraction();
}

/// Draw the map, its legend and its filters in the colors of the theme.
window.HadesTheme.onChange(() => {
  colors = COLORS[window.HadesTheme.name()];
  if (!renderer) return;
  renderer.setSetting("labelColor", { color: colors.name });
  renderer.setSetting("defaultEdgeColor", colors.dimEdge);
  recomputeColors();
  recomputeEdgeColors();
  buildControls();
  renderer.refresh();
});

function nodeReducer(id, data) {
  const res = { ...data };
  if (state.hidden.has(data.collection)) { res.hidden = true; return res; }
  res.color = state.colorMap.get(nodeCategory(id)) || colors.dim;
  if (id !== state.selected) res.label = shortName(String(data.label ?? ""));
  if (state.selected) {
    if (id === state.selected) { res.zIndex = 2; res.highlighted = true; }
    else if (state.neighbors.has(id)) { res.zIndex = 1; }
    else { res.color = colors.dim; res.label = ""; res.zIndex = 0; }
  }
  return res;
}

function edgeReducer(edge, data) {
  const res = { ...data };
  const [s, t] = graph.extremities(edge);
  if (state.hidden.has(graph.getNodeAttribute(s, "collection")) ||
      state.hidden.has(graph.getNodeAttribute(t, "collection"))) {
    res.hidden = true; return res;
  }
  // Selection focus: only edges touching the selected node stay lit.
  if (state.selected && s !== state.selected && t !== state.selected) {
    res.hidden = true; return res;
  }
  // Persistent colour by edge category (collection = relation type by default).
  res.color = state.edgeColorMap.get(edgeColorCategory(edge)) || colors.dimEdge;
  // Emphasis overlay: matching edges pop, non-matching step back.
  if (state.edgeVal) {
    if (edgeCategory(edge) === state.edgeVal) {
      res.size = 4; res.zIndex = 1;
    } else {
      res.color = colors.dimEdge; res.size = 1;
    }
  }
  return res;
}

// ---------- layout ----------

function runLayout() {
  if (layout) { layout.kill(); layout = null; }
  // One node has no layout.
  if (graph.order < 2) return;
  const settings = forceAtlas2.inferSettings(graph);
  layout = new FA2Layout(graph, { settings });
  layout.start();
  setLayoutButton(true);
  // Auto-settle: stop after a bounded run so the CPU frees itself.
  clearTimeout(runLayout._t);
  runLayout._t = setTimeout(() => stopLayout(), 6000);
}

function stopLayout() { if (layout && layout.isRunning()) { layout.stop(); setLayoutButton(false); } }
function setLayoutButton(running) {
  const b = document.getElementById("layout-toggle");
  b.textContent = running ? "Pause layout" : "Resume layout";
  b.classList.toggle("active", running);
}

// ---------- neighborhood expansion ----------

// The most that one request for neighbors gives.
const EXPAND_LIMIT = 100;

/// Pull a node's neighbors in the chosen graph onto the map. Gives how many came.
async function expandNode(id) {
  if (!graph.hasNode(id)) return 0;
  const params = { id }, asked = state.graphName;
  if (asked) params.graph = asked;
  setOverlay("expanding…");
  try {
    const delta = await api("/api/neighbors", params);
    // The person can change the graph while the answer is on its way.
    if (state.graphName === asked) grown.add(id);
    const anchor = { x: graph.getNodeAttribute(id, "x"), y: graph.getNodeAttribute(id, "y") };
    const added = mergeDelta(delta, anchor);
    // The endpoint gives no more than this and does not say whether it stopped.
    const cut = delta.rows >= EXPAND_LIMIT ? ` · one request loads at most ${EXPAND_LIMIT} connections. There may be more.` : "";
    setOverlay((added ? `+${added} nodes` : `nothing new in ${asked || "this database"}`) + cut);
    if (added) { frame(id); runLayout(); }
    if (state.selected === id && !state.selectedEdge) selectNode(id, true);
    return added;
  } catch (error) {
    setOverlay(error.message);
    window.workspace?.notice(error.message);
    return 0;
  }
}

// Merge an expansion delta into the live graph; returns the count of new nodes.
// New nodes are seeded near their anchor so the layout grows outward from it.
function mergeDelta(delta, anchor) {
  let added = 0;
  for (const n of delta.nodes) {
    if (graph.hasNode(n.id)) continue;
    graph.addNode(n.id, {
      x: anchor.x + (Math.random() - 0.5) * 40,
      y: anchor.y + (Math.random() - 0.5) * 40,
      size: 7,
      label: n.label,
      collection: n.collection,
      degree: 0,
      attrs: n.attrs,
    });
    added++;
  }
  for (const e of delta.edges) {
    if (graph.hasNode(e.source) && graph.hasNode(e.target) && !graph.hasEdge(e.id)) {
      graph.addEdgeWithKey(e.id, e.source, e.target, { collection: e.collection, attrs: e.attrs, size: 2.5 });
    }
  }
  if (added || delta.edges.length) changed();
  return added;
}

/// Everything that is worked out from the nodes and edges on the map.
function changed() {
  recomputeDegrees();
  recomputeColors();
  recomputeEdgeColors();
  buildControls();
  recomputeSizes();
  reportStats();
  renderer.refresh();
  window.workspace?.changed();
}

// Recompute degree from the live (possibly merged) graph.
function recomputeDegrees() {
  graph.forEachNode((id) => graph.setNodeAttribute(id, "degree", graph.degree(id)));
}

// ---------- shared reference: node briefing + deep links ----------
//
// Right-click a node to copy a briefing: identity, attributes, connections and a
// deep link back into this view. It holds facts and no command. Clipboard-based
// on purpose — it works anywhere and needs no server state.

// Total characters a briefing may occupy. Spent where the information is,
// rather than as fixed per-field caps that cut mid-structure.
const PAYLOAD_BUDGET = 12000;
// Above this many connections, list them grouped by relation instead of flat.
const CONN_GROUP_THRESHOLD = 60;
const CONN_SAMPLES_PER_GROUP = 8;

/// Render one attribute value within `budget` chars.
///
/// Key rule: when a value doesn't fit, degrade to a STRUCTURAL SUMMARY rather
/// than slicing the bytes. A JSON array cut mid-token is actively misleading —
/// it looks like data but isn't parseable and hides how much is missing.
/// "[13 objects, 8421 chars — fields: id, name, statement, …]" tells the reader
/// exactly what's there.
function briefValue(v, budget) {
  if (v === null || v === undefined) return String(v);
  if (Array.isArray(v) && v.length > 12 && v.every((x) => typeof x === "number")) {
    return `[${v.length} numbers — vector]`;
  }
  if (typeof v === "string") {
    if (v.length <= budget) return v;
    // Cut on a line/word boundary when one is reasonably close to the limit.
    const head = v.slice(0, budget);
    const brk = Math.max(head.lastIndexOf("\n"), head.lastIndexOf(" "));
    const at = brk > budget * 0.6 ? brk : budget;
    return v.slice(0, at) + ` …[+${v.length - at} chars]`;
  }
  if (typeof v !== "object") return String(v);

  const json = JSON.stringify(v, null, 1);
  if (json.length <= budget) return json;
  if (Array.isArray(v)) {
    const keys = new Set();
    for (const item of v) {
      if (item && typeof item === "object" && !Array.isArray(item)) {
        Object.keys(item).forEach((k) => keys.add(k));
      }
    }
    return keys.size
      ? `[${v.length} objects, ${json.length} chars — fields: ${[...keys].join(", ")}]`
      : `[${v.length} items, ${json.length} chars]`;
  }
  const keys = Object.keys(v);
  return `{${keys.length} fields, ${json.length} chars — keys: ${keys.join(", ")}}`;
}

/// Max-min fair allocation: each item first gets what it needs up to an even
/// share, and whatever the small items don't use flows to the large ones. Keeps
/// a few huge attributes from starving all the small readable ones.
function allocateBudgets(sizes, total) {
  const out = new Array(sizes.length).fill(0);
  let remaining = Math.max(0, total);
  let left = sizes.length;
  const order = sizes.map((len, i) => ({ len, i })).sort((a, b) => a.len - b.len);
  for (const { len, i } of order) {
    const share = Math.floor(remaining / Math.max(1, left));
    const give = Math.min(len, share);
    out[i] = give;
    remaining -= give;
    left--;
  }
  return out;
}

/// Collect a node's connections from the live graph.
function collectConnections(id) {
  const conns = [];
  graph.forEachEdge(id, (edge, ea, source, target) => {
    const outbound = source === id;
    const other = outbound ? target : source;
    conns.push({
      rel: ea.collection,
      dir: outbound ? "->" : "<-",
      other,
      label: graph.hasNode(other) ? graph.getNodeAttribute(other, "label") : other,
    });
  });
  return conns;
}

/// Render connections. Flat when few; grouped by relation when many, so a
/// high-degree node still communicates its *shape* (which relations, how many)
/// instead of an arbitrary first-N slice.
function renderConnections(conns) {
  const line = (c) => `- \`${c.rel}\` ${c.dir} \`${c.other}\` — ${c.label}`;
  if (conns.length <= CONN_GROUP_THRESHOLD) {
    return [`### Connections (${conns.length})`, ...conns.map(line)];
  }
  const groups = new Map();
  for (const c of conns) {
    const k = `${c.rel} ${c.dir}`;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(c);
  }
  const out = [
    `### Connections (${conns.length}) — grouped by relation, ` +
      `up to ${CONN_SAMPLES_PER_GROUP} shown per group`,
  ];
  for (const [k, items] of [...groups].sort((a, b) => b[1].length - a[1].length)) {
    out.push("", `**${k}** (${items.length})`);
    for (const c of items.slice(0, CONN_SAMPLES_PER_GROUP)) {
      out.push(`- \`${c.other}\` — ${c.label}`);
    }
    if (items.length > CONN_SAMPLES_PER_GROUP) {
      out.push(`- …${items.length - CONN_SAMPLES_PER_GROUP} more in this relation`);
    }
  }
  return out;
}

/// Build the briefing for a node (markdown), inside PAYLOAD_BUDGET.
function agentPayload(id) {
  const a = graph.getNodeAttributes(id);
  const db = state.db;
  const collection = id.split("/")[0];

  const header = [
    `## HADES node: ${a.label}`,
    "",
    `- **database**: \`${db}\``,
    ...(state.graphName ? [`- **graph**: \`${state.graphName}\``] : []),
    `- **_id**: \`${id}\``,
    `- **collection**: \`${collection}\``,
    `- **degree (in view)**: ${a.degree}`,
  ];
  const footer = [
    "",
    "### Link to this view",
    currentLink(id),
  ];
  const connBlock = renderConnections(collectConnections(id));

  // Whatever the fixed sections don't use is available to the attributes.
  const fixed = [...header, ...connBlock, ...footer].join("\n").length;
  const attrs = Object.entries(a.attrs || {});
  const natural = attrs.map(([k, v]) =>
    (typeof v === "object" && v !== null ? JSON.stringify(v, null, 1) : String(v)).length + k.length + 8
  );
  const budgets = allocateBudgets(natural, PAYLOAD_BUDGET - fixed - 200);

  const attrBlock = [];
  let elided = 0;
  if (attrs.length) {
    attrBlock.push("", "### Attributes");
    attrs.forEach(([k, v], i) => {
      const rendered = briefValue(v, Math.max(80, budgets[i]));
      if (natural[i] > budgets[i]) elided++;
      attrBlock.push(`- **${k}**: ${rendered}`);
    });
    if (elided) {
      attrBlock.push("", `> ${elided} attribute(s) shortened to fit.`);
    }
  }
  return [...header, ...attrBlock, ...connBlock, ...footer].join("\n");
}

/// Copy text, degrading gracefully: the Clipboard API needs a secure context,
/// and loopback is one only in some browsers — so fall back to execCommand, then to a
/// modal the user can copy from by hand.
async function copyText(text, what) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      setOverlay(`${what} copied`);
      return;
    }
  } catch (_) { /* fall through */ }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.cssText = "position:fixed;top:0;left:0;opacity:0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    if (ok) { setOverlay(`${what} copied`); return; }
  } catch (_) { /* fall through */ }
  showCopyModal(text, what);
}

function showCopyModal(text, what) {
  document.getElementById("modal-title").textContent = `${what} — select and copy (Ctrl+C)`;
  const ta = document.getElementById("modal-text");
  ta.value = text;
  document.getElementById("copy-modal").hidden = false;
  ta.focus();
  ta.select();
}

// ---------- context menu ----------

let ctxTarget = null;

function showContextMenu(x, y, nodeId) {
  ctxTarget = nodeId;
  const m = document.getElementById("ctxmenu");
  m.hidden = false;
  // Keep the menu inside the viewport.
  m.style.left = Math.min(x, window.innerWidth - m.offsetWidth - 8) + "px";
  m.style.top = Math.min(y, window.innerHeight - m.offsetHeight - 8) + "px";
}

function hideContextMenu() {
  document.getElementById("ctxmenu").hidden = true;
  ctxTarget = null;
}

function wireContextMenu() {
  document.getElementById("ctxmenu").onclick = async (e) => {
    const act = e.target.dataset && e.target.dataset.act;
    if (!act || !ctxTarget) return;
    const id = ctxTarget;
    hideContextMenu();
    if (act === "agent") await copyText(agentPayload(id), "Node briefing");
    else if (act === "link") await copyText(currentLink(id), "Deep link");
    else if (act === "expand") await expandNode(id);
    else if (act === "focus") focusNode(id);
    else if (act === "source") await window.workspace?.readText(id);
  };
  document.addEventListener("click", hideContextMenu);
  document.getElementById("modal-close").onclick = () => {
    document.getElementById("copy-modal").hidden = true;
  };
  document.getElementById("share-view").onclick = () => copyText(currentLink(state.selectedEdge ? graph.source(state.selectedEdge) : state.selected, state.selectedEdge), "View link");
}

// ---------- interaction: drag, click-to-inspect, neighbour focus ----------

function wireInteraction() {
  let dragging = null;
  renderer.on("downNode", ({ node }) => {
    dragging = node;
    graph.setNodeAttribute(node, "highlighted", true);
    renderer.getCamera().disable();
  });
  renderer.getMouseCaptor().on("mousemovebody", (e) => {
    if (!dragging) return;
    const p = renderer.viewportToGraph(e);
    graph.setNodeAttribute(dragging, "x", p.x);
    graph.setNodeAttribute(dragging, "y", p.y);
    e.preventSigmaDefault();
  });
  const drop = () => {
    if (dragging) graph.removeNodeAttribute(dragging, "highlighted");
    dragging = null;
    renderer.getCamera().enable();
  };
  renderer.getMouseCaptor().on("mouseup", drop);

  renderer.on("clickNode", ({ node }) => selectNode(node));
  renderer.on("clickEdge", ({ edge }) => inspectEdge(edge));
  renderer.on("clickStage", () => selectNode(null));
  // Double-click a node to pull its real neighborhood from the backend and
  // merge it in.
  renderer.on("doubleClickNode", (e) => {
    if (e.preventSigmaDefault) e.preventSigmaDefault(); // suppress the default zoom
    expandNode(e.node);
  });
  // Right-click a node -> shared-reference menu (send to agent, copy link, …).
  renderer.on("rightClickNode", (e) => {
    if (e.event && e.event.original) e.event.original.preventDefault();
    if (e.preventSigmaDefault) e.preventSigmaDefault();
    selectNode(e.node);
    const ev = e.event && e.event.original;
    showContextMenu(ev ? ev.clientX : 100, ev ? ev.clientY : 100, e.node);
  });
  // Suppress the browser menu over the canvas so ours is the only one.
  renderer.getContainer().addEventListener("contextmenu", (ev) => ev.preventDefault());
}

/// `again` is for showing the selected node anew, when no person picked it: an
/// object that the person is opening meanwhile still opens.
function selectNode(id, again = false) {
  if (!renderer || (id && !graph.hasNode(id))) return;
  state.selected = id;
  state.selectedEdge = null;
  state.neighbors = new Set();
  if (id) {
    graph.forEachNeighbor(id, (n) => state.neighbors.add(n));
    inspectNode(id);
  } else {
    setInspector('<div class="empty">Click a node or edge.</div>');
  }
  syncUrl(id); // the address bar always holds a link to what you're looking at
  renderer.refresh();
  window.workspace?.node(id, again);
  // A neighbor came without its text, so it is asked for when a person picks it.
  if (id && !full.has(id)) {
    loadNode(id).then(
      () => { if (state.selected === id && !state.selectedEdge) selectNode(id, true); },
      (error) => { if (state.selected === id) window.workspace?.notice(error.message); }
    );
  }
}

// ---------- inspector ----------

function inspectNode(id) {
  const a = graph.getNodeAttributes(id);
  rows(`${a.collection} · degree ${a.degree}`, a.label, id, a.attrs);
}
function inspectEdge(edge) {
  if (!graph.hasEdge(edge)) return;
  state.selectedEdge = edge;
  const a = graph.getEdgeAttributes(edge);
  const [s, t] = graph.extremities(edge);
  rows(a.collection, `${graph.getNodeAttribute(s, "label")} → ${graph.getNodeAttribute(t, "label")}`, edge, a.attrs);
  window.workspace?.edge(edge);
  syncUrl(s, edge);
}
function rows(kind, title, id, attrs) {
  let html = `<div class="kv"><div class="k">${esc(kind)}</div><div class="v"><b>${esc(title)}</b></div></div>`;
  html += `<div class="kv"><div class="k">_id</div><div class="v">${esc(id)}</div></div>`;
  for (const [k, v] of Object.entries(attrs || {})) {
    html += `<div class="kv"><div class="k">${esc(k)}</div><div class="v">${esc(fmtValue(v))}</div></div>`;
  }
  setInspector(html);
}
// Collapse embedding / large numeric arrays so they don't drown out readable fields.
function fmtValue(v) {
  if (Array.isArray(v) && v.length > 12 && v.every((x) => typeof x === "number")) {
    return `[${v.length} numbers — vector]`;
  }
  return typeof v === "object" && v !== null ? JSON.stringify(v, null, 1) : String(v);
}

// ---------- controls ----------

/// The collections on the map and the attribute names each one's items carry.
/// Every name in a picker comes from here, so no domain is assumed.
function discover() {
  const m = { node_collections: [], edge_collections: [], attribute_index: {} };
  const note = (list) => (_, a) => {
    if (!m.attribute_index[a.collection]) { m.attribute_index[a.collection] = new Set(); list.push(a.collection); }
    for (const k of Object.keys(a.attrs || {})) m.attribute_index[a.collection].add(k);
  };
  graph.forEachNode(note(m.node_collections));
  graph.forEachEdge(note(m.edge_collections));
  m.node_collections.sort();
  return m;
}

function buildControls() {
  const m = discover();
  // Node attribute keys = union across node collections.
  const nodeKeys = unionKeys(m.attribute_index, m.node_collections);
  const edgeKeys = unionKeys(m.attribute_index, m.edge_collections);

  fillSelect("color-by", ["collection", ...nodeKeys], state.colorBy);
  fillSelect("size-by", ["degree", ...numericKeys(nodeKeys)], state.sizeBy);
  fillSelect("edge-color-by", ["collection", ...edgeKeys], state.edgeColorBy);
  fillSelect("edge-attr", ["collection", ...edgeKeys], state.edgeAttr);
  refreshEdgeValues();

  // Collection filter toggles.
  const filters = document.getElementById("filters");
  const all = [...m.node_collections];
  filters.innerHTML = all.map((c) =>
    `<label><input type="checkbox" data-col="${esc(c)}"${state.hidden.has(c) ? "" : " checked"}>
       <span class="swatch" style="background:${state.colorMap.get(c) || colors.dim}"></span>${esc(c)}</label>`
  ).join("");
  filters.querySelectorAll("input").forEach((cb) =>
    cb.addEventListener("change", () => {
      if (cb.checked) state.hidden.delete(cb.dataset.col);
      else state.hidden.add(cb.dataset.col);
      renderer.refresh();
    }));

  // The styling controls depend on what is on the map, so they are (re)bound here.
  onChange("color-by", (v) => { state.colorBy = v; recomputeColors(); syncFilterSwatches(); renderer.refresh(); });
  onChange("size-by", (v) => { state.sizeBy = v; recomputeSizes(); renderer.refresh(); });
  onChange("edge-color-by", (v) => { state.edgeColorBy = v; recomputeEdgeColors(); renderer.refresh(); });
  onChange("edge-attr", (v) => { state.edgeAttr = v; refreshEdgeValues(); renderer.refresh(); });
  onChange("edge-val", (v) => { state.edgeVal = v; renderer.refresh(); });
}

/// The controls that work before anything is opened.
function wireStaticControls() {
  // The graph decides which edges a node grows by. What is on the map stays, and
  // every node can grow again, by the edges of the other graph.
  onChange("graph-picker", (v) => {
    state.graphName = v || null;
    grown.clear();
    reportStats();
    // An edge belongs to the graph before, so the reader goes to its node.
    const id = state.selected || (state.selectedEdge && graph.source(state.selectedEdge));
    if (id) selectNode(id, true); else syncUrl();
  });
  document.getElementById("layout-toggle").onclick = () => {
    if (layout && layout.isRunning()) stopLayout();
    else runLayout();
  };
}

function refreshEdgeValues() {
  const vals = new Set(["" /* none */]);
  graph.forEachEdge((edge) => vals.add(edgeCategory(edge)));
  const sel = document.getElementById("edge-val");
  sel.innerHTML = [...vals].map((v) =>
    `<option value="${esc(v)}">${v === "" ? "— emphasize none —" : esc(v)}</option>`).join("");
  sel.value = state.edgeVal;
}

function buildLegend() {
  const el = document.getElementById("legend");
  if (!el) return;
  el.innerHTML = [...state.colorMap].map(([v, c]) =>
    `<div class="legend-row"><span class="swatch" style="background:${c}"></span>${esc(v)}</div>`
  ).join("");
}

function buildEdgeLegend() {
  const el = document.getElementById("edge-legend");
  if (!el) return;
  el.innerHTML = [...state.edgeColorMap].map(([v, c]) =>
    `<div class="legend-row"><span class="swatch" style="background:${c};border-radius:0;height:3px"></span>${esc(v)}</div>`
  ).join("");
}

function syncFilterSwatches() {
  document.querySelectorAll("#filters .swatch").forEach((s) => {
    const col = s.parentElement.querySelector("input").dataset.col;
    s.style.background = state.colorMap.get(col) || colors.dim;
  });
}

// ---------- small helpers ----------

function unionKeys(index, collections) {
  const s = new Set();
  for (const c of collections) (index[c] || []).forEach((k) => s.add(k));
  return [...s].sort();
}
function numericKeys(keys) {
  // Keep keys that are numeric on at least one node.
  const numeric = new Set();
  graph.forEachNode((id, a) => {
    for (const k of keys) if (Number.isFinite(Number((a.attrs || {})[k]))) numeric.add(k);
  });
  return keys.filter((k) => numeric.has(k));
}
function fillSelect(id, options, current) {
  const el = document.getElementById(id);
  el.innerHTML = options.map((o) => `<option${o === current ? " selected" : ""}>${esc(o)}</option>`).join("");
}
// Assign (not addEventListener) so re-running buildControls after each merge
// replaces the handler instead of stacking duplicates.
function onChange(id, fn) { document.getElementById(id).onchange = (e) => fn(e.target.value); }
function setStats(t) { document.getElementById("stats").innerHTML = t; }
function reportStats() {
  setStats(graph.order ? `<b>${graph.order}</b> nodes · <b>${graph.size}</b> edges on the map` : "nothing opened yet");
}
function setInspector(html) { document.getElementById("inspect-body").innerHTML = html; }
function setOverlay(t) { const el = document.getElementById("overlay"); if (el) el.textContent = t; }
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

wireContextMenu();
wireStaticControls();
// After workspace.js, which comes next and shows what this finds.
document.addEventListener("DOMContentLoaded", start);
