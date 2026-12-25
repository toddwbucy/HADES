/* The page's model of a mark (s53): a selection to a byte range, and a mark to what is painted and what its card says.
   Pure: no document and no request. Every offset outside the page is a byte of UTF-8, and a position inside one text
   node is a UTF-16 unit. This script is the one place that turns one into the other. */
(function (root) {
  // Counted here rather than encoded, so that a long block is walked without a copy of it.
  const width = code => code < 0x80 ? 1 : code < 0x800 ? 2 : code < 0x10000 ? 3 : 4;
  const units = code => code > 0xffff ? 2 : 1;

  function byteLength(text) {
    let bytes = 0;
    for (const character of text) bytes += width(character.codePointAt(0));
    return bytes;
  }

  const insidePair = (text, unit) => text.codePointAt(unit - 1) > 0xffff;

  function rangeOf(blocks, from, to) {
    const backwards = from.block > to.block || (from.block === to.block && from.unit > to.unit);
    const [first, last] = backwards ? [to, from] : [from, to];
    // Before the places move outward: a caret inside a character selects nothing.
    if (first.block === last.block && first.unit === last.unit) return null;
    const head = blocks[first.block], tail = blocks[last.block];
    const low = insidePair(head.text, first.unit) ? first.unit - 1 : first.unit;
    const high = insidePair(tail.text, last.unit) ? last.unit + 1 : last.unit;
    const exact = first.block === last.block ? head.text.slice(low, high)
      : head.text.slice(low) + blocks.slice(first.block + 1, last.block).map(b => b.text).join("") + tail.text.slice(0, high);
    if (!exact.trim()) return null;
    return { start: head.start + byteLength(head.text.slice(0, low)), end: tail.start + byteLength(tail.text.slice(0, high)), exact };
  }

  /** For each byte offset in a block, the unit at or before it and the unit at or after it. They differ only inside a
      character, which no offset from the server is: a start then takes the first and an end the second, so the character
      stays whole. One walk serves all offsets, because a text may be one block of some MiB with hundreds of marks. */
  function unitsAt(block, offsets) {
    const found = new Map();
    // As many bytes as units means that every character is one of each.
    if (block.end - block.start === block.text.length) {
      for (const offset of offsets) found.set(offset, { before: offset, after: offset });
      return found;
    }
    let byte = 0, unit = 0, previous = 0;
    for (const offset of [...offsets].sort((a, b) => a - b)) {
      while (byte < offset && unit < block.text.length) {
        const code = block.text.codePointAt(unit);
        previous = unit;
        byte += width(code);
        unit += units(code);
      }
      found.set(offset, { before: byte > offset ? previous : unit, after: unit });
    }
    return found;
  }

  /** The index of the first block that ends after a byte. */
  function blockAfter(blocks, byte) {
    let low = 0, high = blocks.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (blocks[middle].end > byte) high = middle; else low = middle + 1;
    }
    return low;
  }

  /** The part of each block that a byte range covers, as [block index, start, end] with bytes counted in the block. */
  function partsOf(blocks, start, end) {
    const parts = [];
    for (let i = blockAfter(blocks, start); i < blocks.length && blocks[i].start < end; i++) {
      const from = Math.max(start, blocks[i].start), to = Math.min(end, blocks[i].end);
      if (from < to) parts.push([i, from - blocks[i].start, to - blocks[i].start]);
    }
    return parts;
  }

  function textAt(blocks, start, end) {
    return partsOf(blocks, start, end).map(([index, from, to]) => {
      const found = unitsAt(blocks[index], [from, to]);
      return blocks[index].text.slice(found.get(from).before, found.get(to).after);
    }).join("");
  }

  // Where the words are now. The stored offsets are where they were when the mark was made.
  const placed = mark => Number.isInteger(mark.anchor?.start) && Number.isInteger(mark.anchor?.end);

  /** Marks are split by their place alone. Whether one is painted at all is `look(...).painted`, so the caller leaves
      out a declined mark first. */
  function segments(blocks, marks) {
    const covers = new Map();
    for (const mark of marks) {
      if (!placed(mark)) continue;
      for (const [index, start, end] of partsOf(blocks, mark.anchor.start, mark.anchor.end)) {
        if (!covers.has(index)) covers.set(index, []);
        covers.get(index).push({ id: mark.id, start, end });
      }
    }
    const split = new Map();
    for (const index of [...covers.keys()].sort((a, b) => a - b)) {
      const cover = covers.get(index);
      const found = unitsAt(blocks[index], cover.flatMap(c => [c.start, c.end]));
      const spans = cover.map(c => ({ id: c.id, from: found.get(c.start).before, to: found.get(c.end).after }));
      const edges = [...new Set(spans.flatMap(s => [s.from, s.to]))].sort((a, b) => a - b);
      const list = [];
      for (let i = 1; i < edges.length; i++) {
        const from = edges[i - 1], to = edges[i];
        const ids = spans.filter(s => s.from <= from && s.to >= to).map(s => s.id);
        if (ids.length) list.push({ from, to, ids });
      }
      split.set(index, list);
    }
    return split;
  }

  // Strict, as the server compares: nothing is trimmed, folded or normalized.
  const fits = (mark, shown) => placed(mark) && mark.exact === shown;

  const kindOf = (palette, label) => palette?.kinds?.find(kind => kind.label === label);
  const doesTheSame = (a, b) => ["effect", "type", "relation", "field"].every(key => (a[key] ?? null) === (b[key] ?? null));

  /** The color and the words of a mark's kind. Gray says one thing: these colors belong to another palette, or to a
      version of this one that did something else. It is no fault and it blocks nothing. */
  function colorOf(mark, current, palettes) {
    const samePalette = current?.palette === mark.palette;
    const sameVersion = samePalette && current.version === mark.palette_version;
    const madeWith = sameVersion ? current
      : palettes?.find(p => p.palette === mark.palette && p.version === mark.palette_version);
    const then = kindOf(madeWith, mark.label);
    const now = samePalette ? kindOf(current, mark.label) : undefined;
    if (then && now && doesTheSame(then, now)) return { color: now.color, text: now.shown_as };
    const origin = samePalette ? `${mark.palette} v${mark.palette_version}` : mark.palette;
    return { color: "gray", text: `${then?.shown_as ?? mark.label}, ${origin}` };
  }

  function look(mark, current, palettes) {
    return { ...colorOf(mark, current, palettes),
      filled: mark.status === "committed",
      dashed: mark.status === "staged",
      painted: mark.status !== "declined" && mark.anchor?.result !== "no_longer_matches" };
  }

  const empty = value => value === undefined || value === null || value === "" || (Array.isArray(value) && !value.length);
  const shown = value => typeof value === "string" ? value : empty(value) ? "" : JSON.stringify(value);

  /** What a commit writes. A person commits on the strength of these lines, so whatever has no line of its own is shown
      as its name and its JSON, also inside a list. `evidence` alone is left out: the card shows the marked words. */
  function rows(draft) {
    if (!draft) return [];
    const lines = [], named = new Set(["kind", "evidence", "inferred"]);
    const line = (what, text) => lines.push({ what, text });
    const take = key => { named.add(key); return shown(draft[key]); };
    const field = (key, what) => { if (!empty(draft[key])) line(what, take(key)); };
    const each = (key, add) => { if (Array.isArray(draft[key])) { named.add(key); draft[key].forEach(add); } };
    const rest = (item, known) => {
      for (const key of Object.keys(item)) if (!known.has(key) && !empty(item[key])) line(key, JSON.stringify(item[key]));
    };
    // The server sends every key of an item, most of them empty. A filled one has its own line after the item's.
    const statement = what => item => {
      if (typeof item?.text !== "string") return line(what, JSON.stringify(item));
      line(what, item.text);
      rest(item, new Set(["text"]));
    };
    const link = item => {
      if (typeof item?.to !== "string" || typeof item.relation !== "string") return line("One link from the note", JSON.stringify(item));
      line(`One link from the note to ${item.to}`, item.relation);
      rest(item, new Set(["to", "relation"]));
    };

    if (draft.kind === "node") {
      line(`One note in ${take("graph")}`, `"${take("label")}"`);
      field("type", "Type");
      field("text", "Text");
      each("is", statement("Is"));
      each("is_not", statement("Is not"));
      each("links", link);
    } else if (draft.kind === "edge") {
      line(`One link in ${take("graph")} from ${take("from")} to ${take("to")}`, take("relation"));
      field("text", "Text");
    } else if (draft.kind === "field") {
      const name = take("field"), list = name === "is" ? "Is" : name === "is_not" ? "Is not" : name;
      line(`One statement in the ${list} list of ${take("node")}`, take("text"));
    } else {
      line(shown(draft.kind) || "Draft", JSON.stringify(draft));
      Object.keys(draft).forEach(key => named.add(key));
    }
    if (draft.inferred) named.add("rationale");
    rest(draft, named);
    if (draft.inferred) line("Inferred", shown(draft.rationale));
    return lines;
  }

  function fileLine(mark) {
    const changed = mark.anchor?.file_changed;
    if (changed === false) return "";
    return changed === true ? "The file changed since this was marked."
      : "It cannot be told whether the file changed since this was marked.";
  }

  const relationOk = name => typeof name === "string" && /^[a-z0-9_]{1,64}$/.test(name);

  const api = { rangeOf, textAt, look, segments, rows, fits, fileLine, relationOk };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.hadesMarks = api;
})(typeof window === "undefined" ? globalThis : window);
