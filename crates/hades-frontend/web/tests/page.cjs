/* The real page in Node, with no package: index.html and its own scripts, on a
 * small document of our own. The map library, the layout and the network are
 * fakes; graphology is the vendored one. */
const fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const web = path.join(__dirname, '..');
const read = file => fs.readFileSync(path.join(web, file), 'utf8');
const VOID = new Set(['meta', 'link', 'img', 'input', 'br']);
const ENTITIES = {'&amp;':'&', '&lt;':'<', '&gt;':'>', '&quot;':'"'};
const decode = text => text.replace(/&(amp|lt|gt|quot);/g, entity => ENTITIES[entity]);

class Element {
  constructor(tag) {
    this.tag = tag; this.attributes = {}; this.childNodes = []; this.parentElement = null; this.style = {setProperty(name, value) { this[name] = value; }, removeProperty(name) { delete this[name]; }};
    this.listeners = {}; this.own = {};
    this.dataset = new Proxy({}, {get:(_, key) => this.attributes[`data-${String(key)}`],
      set:(_, key, value) => { this.attributes[`data-${key}`] = String(value); return true; }});
    this.classList = {
      contains:name => this.className.split(' ').includes(name),
      toggle:(name, on = !this.classList.contains(name)) => {
        this.className = [...this.className.split(' ').filter(c => c && c !== name), ...(on ? [name] : [])].join(' ');
      }};
  }
  get children() { return this.childNodes.filter(node => node instanceof Element); }
  get firstChild() { return this.childNodes[0]; }
  get className() { return this.attributes.class || ''; }
  set className(value) { this.attributes.class = value; }
  get id() { return this.attributes.id; }
  get hidden() { return 'hidden' in this.attributes; }
  set hidden(value) { if (value) this.attributes.hidden = ''; else delete this.attributes.hidden; }
  get disabled() { return 'disabled' in this.attributes; }
  set disabled(value) { if (value) this.attributes.disabled = ''; else delete this.attributes.disabled; }
  get value() { return this.own.value ?? this.attributes.value ?? (this.tag === 'select' ? this.children[0]?.value ?? '' : this.tag === 'option' ? this.textContent : ''); }
  set value(value) { this.own.value = String(value); }
  get textContent() { return this.childNodes.map(node => node instanceof Element ? node.textContent : node).join(''); }
  set textContent(value) { this.childNodes = value === '' ? [] : [String(value)]; }
  set innerHTML(html) { this.childNodes = []; parse(html, this); delete this.own.value; }
  append(...nodes) { for (const node of nodes) { if (node instanceof Element) node.parentElement = this; this.childNodes.push(node); } }
  appendChild(node) { this.append(node); }
  removeChild(node) { this.childNodes = this.childNodes.filter(other => other !== node); }
  replaceChildren(...nodes) { this.childNodes = []; this.append(...nodes); }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name] ?? null; }
  addEventListener(name, run) { (this.listeners[name] ||= []).push(run); }
  all() { return this.children.flatMap(child => [child, ...child.all()]); }
  matches(one) {
    return one.startsWith('#') ? this.id === one.slice(1) : one.startsWith('.') ? this.classList.contains(one.slice(1)) : this.tag === one;
  }
  querySelectorAll(selector) {
    return selector.trim().split(/\s+/).reduce((from, one) => [...new Set(from.flatMap(node => node.all().filter(n => n.matches(one))))], [this]);
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  contains(node) { return node === this || this.all().includes(node); }
  focus() {} select() {}
  /// A click as a browser delivers it: on the element, then on those around it.
  click() {
    if (this.disabled) return;
    for (let at = this; at; at = at.parentElement) at.onclick?.({target:this});
  }
}

function parse(html, root) {
  const token = /<!--[\s\S]*?-->|<!doctype[^>]*>|<\/([a-z0-9]+)\s*>|<([a-z0-9]+)((?:\s+[^\s=>/]+(?:=(?:"[^"]*"|[^\s>]*))?)*)\s*\/?>|[^<]+|</gi;
  let at = root, match;
  while ((match = token.exec(html))) {
    const [text, close, open, attributes] = match;
    if (close) { at = at.parentElement || at; continue; }
    if (open) {
      const node = new Element(open.toLowerCase());
      for (const [, name, quoted, bare] of attributes.matchAll(/([^\s=]+)(?:=(?:"([^"]*)"|([^\s>]*)))?/g)) {
        node.attributes[name] = decode(quoted ?? bare ?? '');
      }
      at.append(node);
      if (!VOID.has(node.tag)) at = node;
      // Neither holds markup.
      if (['style', 'script'].includes(node.tag)) { token.lastIndex = html.indexOf(`</${node.tag}>`, token.lastIndex); }
    } else if (!text.startsWith('<!')) at.append(decode(text));
  }
}

class Sigma {
  constructor(graph, container) { this.graph = graph; this.container = container; this.on_ = {}; Sigma.last = this; }
  on(name, run) { this.on_[name] = run; }
  emit(name, event) { this.on_[name](event); }
  getMouseCaptor() { return {on() {}}; }
  getCamera() { return {animate() {}, enable() {}, disable() {}}; }
  getContainer() { return this.container; }
  getNodeDisplayData(id) { return this.graph.hasNode(id) ? {x:0, y:0} : undefined; }
  setSetting(name, value) { (this.set ||= {})[name] = value; }
  refresh() {} resize() {} kill() {}
}
class FA2Layout { start() { this.running = true; } stop() { this.running = false; } kill() {} isRunning() { return !!this.running; } }

/// `answer(path, query)` gives a value, or `{status, body}` for a refusal, or a
/// promise of either.
async function load({search = '', key = 'k'.repeat(64), answer}) {
  const root = new Element('html'), requests = [], ready = [];
  parse(read('index.html'), root);
  const document = {
    body:root.querySelector('body'), documentElement:root, title:'',
    getElementById:id => root.querySelector(`#${id}`),
    createElement:tag => new Element(tag),
    querySelectorAll:selector => root.querySelectorAll(selector),
    addEventListener:(name, run) => { if (name === 'DOMContentLoaded') ready.push(run); },
    execCommand:() => false,
  };
  const location = {origin:'http://127.0.0.1:4321', pathname:'/', search};
  const stored = new Map(key === null ? [] : [['hades.viewer.pageKey', key]]);
  const context = vm.createContext({
    document, location, URL, URLSearchParams, console, Sigma, FA2Layout, navigator:{},
    history:{replaceState:(_, __, url) => { location.search = new URL(url).search; }},
    localStorage:{getItem:name => stored.get(name) ?? null, setItem:(name, value) => stored.set(name, value)},
    getSelection:() => null, requestAnimationFrame() {}, setTimeout:() => 0, clearTimeout() {},
    HadesFA2:{forceAtlas2:{inferSettings:() => ({})}, FA2Layout},
    fetch:async (url, {headers = {}, method = 'GET'} = {}) => {
      const {pathname, searchParams} = new URL(url, location.origin);
      requests.push({path:pathname, query:Object.fromEntries(searchParams), headers, method});
      const reply = await answer(pathname, Object.fromEntries(searchParams));
      const refusal = reply && reply.status;
      const body = refusal ? reply.body : reply;
      return {ok:!refusal, status:refusal || 200, json:async () => {
        if (typeof body !== 'object') throw new SyntaxError('not JSON');
        return JSON.parse(JSON.stringify(body));
      }};
    },
  });
  context.window = context; context.innerWidth = context.innerHeight = 1000;
  for (const script of root.querySelectorAll('script')) {
    const file = script.attributes.src.slice(1);
    if (!/sigma|fa2/.test(file)) vm.runInContext(read(file), context, {filename:file});
  }
  const settle = async () => { for (let i = 0; i < 30; i++) await new Promise(resolve => setImmediate(resolve)); };
  for (const run of ready) run();
  await settle();
  const $ = id => document.getElementById(id);
  return {
    $, requests, settle, location, document, root,
    text:id => $(id).textContent,
    run:code => vm.runInContext(code, context),
    paths:() => requests.map(request => request.path),
    async click(element) { element.click(); await settle(); },
    async button(id, name) {
      const found = $(id).querySelectorAll('button').find(button => button.textContent.startsWith(name));
      if (!found) throw new Error(`no button ${name} in #${id}: ${$(id).textContent}`);
      await this.click(found);
    },
    async doubleClick(node) { Sigma.last.emit('clickNode', {node}); Sigma.last.emit('clickNode', {node}); Sigma.last.emit('doubleClickNode', {node}); await settle(); },
    async search(text, corpus = 'default') {
      $('search-query').value = text; $('search-profile').value = corpus;
      $('search-form').onsubmit({preventDefault() {}}); await settle();
    },
  };
}
// folders.test.cjs loads its own page on the same small document.
module.exports = {load, Element, parse};
