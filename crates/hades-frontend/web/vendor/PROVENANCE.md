# Vendored frontend libraries

These are checked-in, pinned third-party JavaScript bundles. They are served
locally by `hades-viewer` (never fetched from a CDN at runtime — HADES forbids
runtime CDN dependencies). Re-vendor by repeating the steps below.

| File | Package | Version | License | Global |
|------|---------|---------|---------|--------|
| `graphology.min.js` | graphology | 0.26.0 | MIT | `window.graphology` (Graph classes) |
| `sigma.min.js` | sigma | 3.0.3 | MIT | `window.Sigma` (WebGL renderer) |
| `fa2.bundle.min.js` | graphology-layout-forceatlas2 | 0.10.1 | MIT | `window.HadesFA2.{forceAtlas2, FA2Layout}` |

## Re-vendoring

`graphology.min.js` and `sigma.min.js` are the packages' own UMD dist builds:

```
curl -o graphology.min.js https://cdn.jsdelivr.net/npm/graphology@0.26.0/dist/graphology.umd.min.js
curl -o sigma.min.js       https://cdn.jsdelivr.net/npm/sigma@3.0.3/dist/sigma.min.js
```

`graphology-layout-forceatlas2` ships no browser bundle (CommonJS only), so its
sync layout + Web Worker supervisor are bundled once with esbuild into an IIFE:

```
npm install graphology-layout-forceatlas2@0.10.1 graphology-utils
# entry.js:
#   import forceAtlas2 from 'graphology-layout-forceatlas2';
#   import FA2Layout   from 'graphology-layout-forceatlas2/worker';
#   export { forceAtlas2, FA2Layout };
npx esbuild entry.js --bundle --format=iife --global-name=HadesFA2 --minify \
    --outfile=fa2.bundle.min.js
```

## Guided-reading PDF renderer

`pdf.mjs`, `pdf.worker.mjs`, and `pdf_viewer.css` are the unmodified build and
viewer assets from `pdfjs-dist` 5.4.296 (Apache-2.0). See `pdfjs-LICENSE`. They
are served locally, with no runtime CDN dependency. Re-vendor from the pinned
package's `build/` and `web/` directories. The source version and selection
serialization are recorded in `docs/guided-reading.md`.

## Typeface

`fonts/atkinson-hyperlegible-next-latin-wght-normal.woff2` is the Latin part of
Atkinson Hyperlegible Next, a typeface made to be easy to read, under the SIL Open
Font License 1.1. See `fonts/atkinson-hyperlegible-next-LICENSE.txt`. SHA-256:
`18b2a1a39a2fa298b0ba5390aca68462669826c90925656f1c1f6796e0e1bbaf`. Letters outside
it come from a font of the system.
