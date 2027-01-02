/* The original PDF in the reader. PDF.js draws it from bytes that the viewer gave, a
   page when it comes near, and finds the page that holds a passage. */
(function () {
  "use strict";
  const el = (tag, name) => { const node = document.createElement(tag); if (name) node.className = name; return node; };
  // Letters and digits alone: the text that was read and the text of a page break their
  // lines, hyphens and spaces in different places.
  const bare = text => text.normalize("NFKC").toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");
  const PROBE = 32, PROBES = 12;
  let library = null;
  const pdfjs = () => library ||= import("/vendor/pdf.mjs").then(found => {
    found.GlobalWorkerOptions.workerSrc = "/vendor/pdf.worker.mjs"; return found;
  }).catch(error => { library = null; throw error; });

  /// Draws the PDF into `root`, and gives `{pages, find, go, close}`.
  async function open(root, bytes) {
    const {getDocument, TextLayer} = await pdfjs();
    const task = getDocument({data:bytes, isEvalSupported:false}), pdf = await task.promise;
    const first = (await pdf.getPage(1)).getViewport({scale:1}), slots = [];
    let closed = false, width = 0;
    const scaleOf = base => Math.max(0.2, width / base.width);

    async function draw(slot) {
      if (closed || slot.width === width || slot.busy || !width) return;
      slot.busy = true;
      const at = width;
      try {
        const page = await pdf.getPage(slot.number), base = page.getViewport({scale:1});
        const viewport = page.getViewport({scale:scaleOf(base)}), sharp = Math.min(devicePixelRatio || 1, 2);
        const canvas = el("canvas"), layer = el("div", "textLayer");
        canvas.width = Math.floor(viewport.width * sharp); canvas.height = Math.floor(viewport.height * sharp);
        await page.render({canvasContext:canvas.getContext("2d"), viewport, transform:[sharp, 0, 0, sharp, 0, 0]}).promise;
        // It can have left while it was being drawn.
        if (closed || !slot.near) return;
        slot.box.style.height = `${viewport.height}px`;
        slot.box.style.setProperty("--total-scale-factor", viewport.scale * viewport.userUnit);
        slot.box.replaceChildren(canvas, layer);
        slot.width = at;
        await new TextLayer({textContentSource:await page.getTextContent(), container:layer, viewport}).render();
      } catch (error) {
        if (!closed) { slot.width = at; slot.box.textContent = `Page ${slot.number} cannot be shown.`; }
      } finally {
        slot.busy = false;
        // The column was dragged while the page was being drawn.
        if (!closed && slot.near && slot.width !== width) draw(slot);
      }
    }
    // A box of its own: two PDFs can be here at once, when one comes late.
    const host = el("div"); root.append(host);
    for (let number = 1; number <= pdf.numPages; number++) {
      const box = el("div", "pdf-page"); box.dataset.page = number; box.setAttribute("aria-label", `Page ${number}`);
      slots.push({number, box, width:0, near:false}); host.append(box);
    }
    const seen = new IntersectionObserver(entries => {
      for (const entry of entries) {
        const slot = slots[entry.target.dataset.page - 1]; slot.near = entry.isIntersecting;
        if (slot.near) draw(slot);
        // A long PDF would else hold every page as a picture.
        else if (slot.width) { slot.width = 0; slot.box.replaceChildren(); }
      }
    }, {rootMargin:"1200px"});
    let later = 0;
    const fit = () => {
      const now = Math.floor(root.clientWidth); if (!now || now === width) return;
      width = now;
      for (const slot of slots) if (!slot.width) slot.box.style.height = `${first.height * scaleOf(first)}px`;
      for (const slot of slots) if (slot.near) draw(slot);
    };
    const sized = new ResizeObserver(() => { clearTimeout(later); later = setTimeout(fit, 120); });
    fit(); sized.observe(root); for (const {box} of slots) seen.observe(box);

    const texts = [];
    const textOf = async number => texts[number] ??= bare((await (await pdf.getPage(number)).getTextContent()).items.map(item => item.str || "").join(""));
    return {
      pages:pdf.numPages,
      /// The page that holds the most of this passage, or null.
      async find(passage) {
        const whole = bare(passage), probes = [];
        for (let i = 0; i < PROBES; i++) {
          const from = Math.floor(i * Math.max(0, whole.length - PROBE) / (PROBES - 1));
          const probe = whole.slice(from, from + PROBE); if (probe.length >= 12 && !probes.includes(probe)) probes.push(probe);
        }
        let best = null, most = 0;
        for (let number = 1; probes.length && number <= pdf.numPages && !closed; number++) {
          const text = await textOf(number), held = probes.filter(probe => text.includes(probe)).length;
          if (held > most) { most = held; best = number; }
          if (held === probes.length) break;
        }
        return best;
      },
      go(number) { slots[number - 1]?.box.scrollIntoView({block:"start"}); },
      close() { closed = true; seen.disconnect(); sized.disconnect(); clearTimeout(later); task.destroy(); host.remove(); },
    };
  }
  window.HadesOriginal = {open};
})();
