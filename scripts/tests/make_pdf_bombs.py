"""Write the hostile PDFs used by the s13 deployment check (docs/archive/evidence/extractor-deployment-checks-2026-12-17.json). Usage: make_pdf_bombs.py <outdir>"""
import sys, zlib
from pathlib import Path

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)


def zstream(chunk: bytes, total: int) -> bytes:
    c = zlib.compressobj(9)
    parts, n = [], 0
    while n < total:
        k = min(len(chunk), total - n)
        parts.append(c.compress(chunk[:k])); n += k
    parts.append(c.flush())
    return b"".join(parts)


def write_pdf(path: Path, objs: dict[int, bytes], root: int = 1):
    """objs: number -> body bytes (without 'n 0 obj'/'endobj')."""
    buf = bytearray(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
    offs = {}
    for num in sorted(objs):
        offs[num] = len(buf)
        buf += b"%d 0 obj\n" % num + objs[num] + b"\nendobj\n"
    size = max(objs) + 1
    xref = len(buf)
    buf += b"xref\n0 %d\n0000000000 65535 f \n" % size
    for i in range(1, size):
        buf += (b"%010d 00000 n \n" % offs[i]) if i in offs else b"0000000000 65535 f \n"
    buf += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (size, root, xref)
    path.write_bytes(bytes(buf))


def stream(dict_extra: bytes, data: bytes) -> bytes:
    return b"<< /Length %d %s >>\nstream\n" % (len(data), dict_extra) + data + b"\nendstream"


def one_page(content: bytes, resources: bytes = b"<< >>", extra: dict | None = None) -> dict:
    objs = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        3: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources %s >>" % resources,
        4: content,
    }
    objs.update(extra or {})
    return objs


# 1. 2 GiB of newlines in one Flate content stream (~2 MB on disk).
write_pdf(out / "flate_content_2gib.pdf",
          one_page(stream(b"/Filter /FlateDecode", zstream(b"\n" * (1 << 20), 2 << 30))))

# 2. 200,000 pages sharing one small content stream.
N = 200_000
objs = {1: b"<< /Type /Catalog /Pages 2 0 R >>",
        3: stream(b"", b"BT /F1 12 Tf 72 720 Td (page) Tj ET")}
kids = b" ".join(b"%d 0 R" % (10 + i) for i in range(N))
objs[2] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, N)
for i in range(N):
    objs[10 + i] = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 3 0 R /Resources << >> >>"
write_pdf(out / "pages_200k.pdf", objs)

# 3. A 50,000 x 50,000 8-bit grey image (2.5 GB decoded) drawn full page.
W = 50_000
img = stream(b"/Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode" % (W, W),
             zstream(b"\x80" * (1 << 20), W * W))
write_pdf(out / "image_2_5_gigapixel.pdf",
          one_page(stream(b"", b"q 612 0 0 792 0 0 cm /Im0 Do Q"), b"<< /XObject << /Im0 5 0 R >> >>", {5: img}))

# 4. Form XObject fan-out: X0 draws X1 ten times, ... X29 draws X30: 10^30 leaf draws.
D = 30
objs = one_page(stream(b"", b"/X0 Do"), b"<< /XObject << /X0 10 0 R >> >>")
for i in range(D):
    body = b" ".join([b"q 0.5 0 0 0.5 1 1 cm /Xn Do Q"] * 10)
    objs[10 + i] = stream(b"/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /XObject << /Xn %d 0 R >> >>" % (11 + i), body)
objs[10 + D] = stream(b"/Type /XObject /Subtype /Form /BBox [0 0 612 792]", b"BT /F1 12 Tf 72 720 Td (leaf) Tj ET")
write_pdf(out / "form_fanout_1e30.pdf", objs)

# 5. A Form XObject that draws itself.
write_pdf(out / "form_self_reference.pdf",
          one_page(stream(b"", b"/X0 Do"), b"<< /XObject << /X0 5 0 R >> >>",
                   {5: stream(b"/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << /XObject << /X0 5 0 R >> >>", b"/X0 Do")}))

# 6. A 100,000-deep nested array in the page dictionary (parser recursion).
deep = b"[" * 100_000 + b"]" * 100_000
# The page names it before write_pdf computes offsets, so the xref stays exact
# and a reader reaches the array rather than rejecting the table.
objs = one_page(stream(b"", b"BT /F1 12 Tf 72 720 Td (deep) Tj ET"), extra={5: deep})
objs[3] = objs[3].replace(b"/Contents 4 0 R", b"/Contents 4 0 R /Deep 5 0 R", 1)
write_pdf(out / "nested_array_100k.pdf", objs)

# 7. A truncated file: the first 4 KiB of a valid PDF.
(out / "truncated.pdf").write_bytes((out / "form_self_reference.pdf").read_bytes()[:300])

for f in sorted(out.iterdir()):
    print(f"{f.name}\t{f.stat().st_size}")
