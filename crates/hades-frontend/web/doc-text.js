/* The text model of the page /doc (g10 step 1, s51): a stored text, given part by
   part, becomes blocks that each know their bytes. A block holds the stored text
   as it is, so that a byte position in the store is a position in the page. */
(function (root) {
  // In UTF-8 bytes. One huge line must not become one huge element.
  const BLOCK_LIMIT = 64 * 1024;
  // A line ends at \n only. A \r before it stays in the line.
  const BLANK = /^[ \t\r\n\f\v]*$/;
  const IMAGE = /^[ \t]*<!-- image -->[ \t\r\n]*$/;
  const HEADING = /^(#{1,6}) /;
  // As in Markdown, a backtick after a backtick fence makes the line inline code.
  // Without this, one such line would hide every later heading from the outline.
  const FENCE = /^ {0,3}(```+(?=[^`]*$)|~~~+)/;
  const FENCE_END = /^ {0,3}(`{3,}|~{3,})[ \t\r\n]*$/;
  const QUOTE = /^ {0,3}>/;
  const TABLE = /^[ \t]*\|/;
  const LIST = /^[ \t]*(?:[-*+]|\d{1,9}[.)])(?:[ \t\r\n]|$)/;
  // Each of these is one element of its own, never a run of lines.
  const SINGLE = new Set(['heading', 'image']);

  const width = code => code < 0x80 ? 1 : code < 0x800 ? 2 : code < 0x10000 ? 3 : 4;

  // Cuts a line between characters into pieces of at most BLOCK_LIMIT bytes.
  function pieces(line) {
    const found = [];
    let from = 0, size = 0;
    for (let unit = 0; unit < line.length;) {
      const code = line.codePointAt(unit), next = width(code);
      if (size + next > BLOCK_LIMIT) {
        found.push({text: line.slice(from, unit), size});
        from = unit; size = 0;
      }
      size += next;
      unit += code < 0x10000 ? 1 : 2;
    }
    found.push({text: line.slice(from), size});
    return found;
  }

  class TextModel {
    blocks = [];
    // The parts of a line whose end has not arrived. They are joined once, so a
    // line over many parts is not read again for each part.
    #waiting = [];
    // The block that the next line may still join.
    #open = null;
    // The mark that opened the fence we are inside, or null.
    #fence = null;
    #end = 0;
    #finished = false;

    /* The next part of the text. Returns the blocks that are now complete. A
       returned block never changes. */
    push(text) {
      const before = this.blocks.length;
      let from = 0;
      for (let at = text.indexOf('\n'); at >= 0; at = text.indexOf('\n', from)) {
        this.#waiting.push(text.slice(from, at + 1));
        this.#line(this.#waiting.join(''));
        this.#waiting = [];
        from = at + 1;
      }
      if (from < text.length) this.#waiting.push(text.slice(from));
      return this.blocks.slice(before);
    }

    // The last blocks: the text has no more parts.
    finish() {
      const before = this.blocks.length;
      const last = this.#waiting.join('');
      this.#waiting = [];
      if (last) this.#line(last);
      this.#close();
      this.#finished = true;
      return this.blocks.slice(before);
    }

    outline() {
      return this.blocks.filter(block => block.kind === 'heading').map(block => (
        {level: block.level, title: block.text.replace(HEADING, '').trim(), start: block.start}));
    }

    /* The block and the UTF-16 position in it for a byte of the stored text,
       among the complete blocks. A byte inside a character is not a position:
       null. The end of the text is one, the end of the last block, but only
       after finish(): before that the byte belongs to a block still to come,
       and gives null like any byte not yet here. A byte past the end, below 0
       or not a whole number gives null. An empty text has no block, so even
       byte 0 gives null. */
    locate(byte) {
      const blocks = this.blocks;
      if (!Number.isInteger(byte) || byte < 0 || !blocks.length) return null;
      let low = 0, high = blocks.length - 1;
      while (low < high) {
        const middle = (low + high) >> 1;
        if (byte < blocks[middle].end) high = middle;
        else low = middle + 1;
      }
      const {text, start, end} = blocks[low];
      if (byte >= end) return byte === end && this.#finished ? {block: low, unit: text.length} : null;
      let at = start, unit = 0;
      while (at < byte) {
        const code = text.codePointAt(unit);
        at += width(code);
        unit += code < 0x10000 ? 1 : 2;
      }
      return at === byte ? {block: low, unit} : null;
    }

    // What the next line is. It also moves into and out of a fence.
    #kind(line) {
      if (this.#fence) {
        const mark = FENCE_END.exec(line)?.[1];
        // At least as long as the opening run, and of the same character.
        if (mark?.startsWith(this.#fence)) this.#fence = null;
        return {kind: 'fence', level: 0, closes: !this.#fence};
      }
      const plain = kind => ({kind, level: 0});
      if (BLANK.test(line)) return plain('blank');
      if (IMAGE.test(line)) return plain('image');
      const mark = FENCE.exec(line)?.[1];
      if (mark) {
        this.#fence = mark;
        // A new fence never joins the fence before it.
        return {kind: 'fence', level: 0, opens: true};
      }
      const heading = HEADING.exec(line);
      if (heading) return {kind: 'heading', level: heading[1].length};
      if (QUOTE.test(line)) return plain('quote');
      if (TABLE.test(line)) return plain('table');
      return plain(LIST.test(line) ? 'list' : 'text');
    }

    #line(line) {
      const {kind, level, opens, closes} = this.#kind(line);
      if (opens) this.#close();
      pieces(line).forEach((piece, index) => {
        // The rest of a cut heading or image line is plain text: one entry in the
        // outline, one figure.
        const rest = index > 0 && SINGLE.has(kind);
        this.#add(rest ? 'text' : kind, rest ? 0 : level, piece);
      });
      if (closes || SINGLE.has(this.#open.kind)) this.#close();
    }

    #add(kind, level, {text, size}) {
      const open = this.#open;
      if (open && open.kind === kind && !SINGLE.has(kind) && open.size + size <= BLOCK_LIMIT) {
        open.lines.push(text);
        open.size += size;
        return;
      }
      this.#close();
      this.#open = {kind, level, lines: [text], size};
    }

    #close() {
      if (!this.#open) return;
      const {kind, level, lines, size} = this.#open;
      this.blocks.push({kind, text: lines.join(''), start: this.#end, end: this.#end + size, level});
      this.#end += size;
      this.#open = null;
    }
  }

  const api = {TextModel};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.hadesDocText = api;
})(typeof window === 'undefined' ? globalThis : window);
