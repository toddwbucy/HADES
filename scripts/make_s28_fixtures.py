#!/usr/bin/env python3
"""Write the two s28 check documents: a DOCX and a PPTX, one picture each.

The names differ in their stem as well as their extension: two files that
reduce to one document key are refused at ingest.

The s28 check opens a picture stored from a document that has no pages
(db_figure re-converts the source and keeps the crop whose hash matches).
The s14 corpus has no DOCX or PPTX, so these two are made for it.

Usage: services/.venv/bin/python scripts/make_s28_fixtures.py <out_dir>

Needs python-docx, python-pptx and Pillow. The pictures are drawn here, so
the files carry nothing from outside the repository.
"""

import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw

WIDTH, HEIGHT = 400, 300


def bar_chart() -> bytes:
    """A four-bar chart on white, with axes."""
    img = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(img)
    draw.line([(40, 260), (380, 260)], fill="black", width=2)
    draw.line([(40, 260), (40, 20)], fill="black", width=2)
    for i, (height, colour) in enumerate(
        [(120, "#1f77b4"), (200, "#ff7f0e"), (80, "#2ca02c"), (160, "#d62728")]
    ):
        left = 70 + i * 75
        draw.rectangle([(left, 260 - height), (left + 45, 259)], fill=colour)
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def pie_chart() -> bytes:
    """A three-slice pie chart on white."""
    img = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(img)
    box = [(80, 30), (320, 270)]
    start = 0
    for share, colour in [(50, "#9467bd"), (30, "#8c564b"), (20, "#e377c2")]:
        end = start + share * 360 // 100
        draw.pieslice(box, start, end, fill=colour, outline="white")
        start = end
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def write_docx(path: Path) -> None:
    from docx import Document
    from docx.shared import Inches

    doc = Document()
    doc.add_heading("Quarterly throughput by site", level=1)
    doc.add_paragraph(
        "The bar chart below compares four sites. The second site ran the most "
        "jobs in the quarter and the third the fewest."
    )
    doc.add_picture(io.BytesIO(bar_chart()), width=Inches(4))
    doc.save(path)


def write_pptx(path: Path) -> None:
    from pptx import Presentation
    from pptx.util import Inches

    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    slide.shapes.title.text = "Storage by tier"
    slide.shapes.add_picture(io.BytesIO(pie_chart()), Inches(2), Inches(2), width=Inches(5))
    deck.save(path)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.strip().splitlines()[-4], file=sys.stderr)
        return 2
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    write_docx(out / "s28-figures.docx")
    write_pptx(out / "s28-deck.pptx")
    for name in ("s28-figures.docx", "s28-deck.pptx"):
        print(f"{name} {(out / name).stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
