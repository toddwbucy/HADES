#!/usr/bin/env python3
"""Acceptance run for hades-extractor against the s8 corpus.

Calls ``Extract`` on a running hades-extractor through its gRPC socket, with
the Python stubs ``make -C services proto-gen`` generates, and applies every
gate in the "Acceptance gates" section of docs/specs/rust-extractor.md:

- text recall per PDF, at least its s7 value minus 0.005;
- glued words on Latour, at most 10% of what a text-layer-only conversion
  (``docling-rs --no-ocr``, run here in the same run) has;
- scanned detection: Latour scanned, the six born-digital papers not;
- the named strings in the diagram and chart images, a near-empty photo;
- the LaTeX archive's title and at least one formula;
- the service's peak RSS (``VmHWM``) under the 12 GiB worker budget.

Every corpus file must also extract successfully, since no gate can be scored
on a failed request.

It writes a JSON record and exits 1 if any gate fails (2 on a setup error).
The record carries numbers and corpus basenames only: no document text, no
paths, no host names. Two of the papers are copyrighted.

This is an operator tool run on the acceptance machine, not a unit test; its
name keeps it out of CI's ``test_*.py`` discovery.

Usage:
    extractor_acceptance.py --socket SOCK --corpus DIR --out JSON \\
        --service-pid PID --docling-rs BIN --models-dir DIR \\
        [--clients N] [--passes N]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# --- Gates, copied from docs/specs/rust-extractor.md "Acceptance gates" -----

# s7 recall per paper (docling.rs 2.100.1, INT8, OCR off; Latour full-page
# OCR). Each paper must reach its value minus RECALL_MARGIN.
S7_RECALL = {
    "2607.08716v1.pdf": 0.997,
    "2608.17528v1.pdf": 0.954,
    "2611.06500v1.pdf": 0.851,
    "BourdieuTechandTech.pdf": 0.961,
    "Geometric_Signatures_of_Reasoning_2607.01571v1.pdf": 0.948,
    "Latour_Mixing.pdf": 0.884,
    "Tapered_Language_Models_2606.23670v1.pdf": 0.975,
}
RECALL_MARGIN = 0.005
# Rounded to the s7 values' three places so float subtraction cannot move a
# threshold by an ulp.
RECALL_THRESHOLD = {k: round(v - RECALL_MARGIN, 3) for k, v in S7_RECALL.items()}

# Glued words: on Latour the service may have at most this share of the glued
# words a text-layer-only (--no-ocr) conversion has in the same run.
GLUED_FILE = "Latour_Mixing.pdf"
GLUED_MAX_RATIO = 0.10
GLUED_MIN_LEN = 5

SCANNED = {name: name == "Latour_Mixing.pdf" for name in S7_RECALL}

IMAGE_STRINGS = {
    "diagram-agent.png": ["Memory Agent", "Should trigger?"],
    "chart-tapered-p9.png": ["Relative Layer Depth"],
}
PHOTO = "photo-lake.jpg"
# "Empty or near-empty text": the spec gives no number. At most this many
# tokens (the spec's tokenizer), fixed before the first run, which leaves room
# for a picture placeholder and a stray OCR fragment, not for real prose.
PHOTO_MAX_TOKENS = 5

ARCHIVE = "tapered.tar.gz"
ARCHIVE_TITLE = "Tapered Language Models"
# A display formula: $$ ... $$ with something inside.
DISPLAY_FORMULA = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)

# The worker budget: the peak stays under 12 GiB, 4 GiB below MemoryMax=16G.
PEAK_LIMIT_GIB = 12
PEAK_LIMIT_KIB = PEAK_LIMIT_GIB * 1024 * 1024

OTHER_FILES = ["page-render-tapered-p2.png"]
CORPUS = sorted(
    [*S7_RECALL, *IMAGE_STRINGS, PHOTO, ARCHIVE, *OTHER_FILES]
)

# The HADES client's own request timeout.
REQUEST_TIMEOUT_S = 600

# --- Tokenizer, recall and glued words, as the spec defines them -----------

TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> Counter:
    """Lowercase [a-z0-9]+ runs of 2 or more characters, as a multiset."""
    return Counter(t for t in TOKEN.findall(text.lower()) if len(t) >= 2)


def recall(reference: Counter, got: Counter) -> float | None:
    """Share of the reference tokens (multiset) that appear in ``got``."""
    total = sum(reference.values())
    if not total:
        return None
    return sum((reference & got).values()) / total


def glued_count(got: Counter, vocabulary: set[str]) -> int:
    """Occurrences of tokens of GLUED_MIN_LEN or more characters that are not
    in the vocabulary but split into two vocabulary words."""
    n = 0
    for tok, count in got.items():
        if len(tok) < GLUED_MIN_LEN or tok in vocabulary:
            continue
        if any(tok[:i] in vocabulary and tok[i:] in vocabulary for i in range(1, len(tok))):
            n += count
    return n


def pdftotext(path: Path) -> str:
    return subprocess.run(
        ["pdftotext", "-q", str(path), "-"], capture_output=True, text=True, check=True
    ).stdout


# --- The service ------------------------------------------------------------


def load_stubs(stubs: Path):
    sys.path.insert(0, str(stubs))
    try:
        import grpc  # noqa: F401
        from persephone.extraction import extraction_pb2, extraction_pb2_grpc
    except ImportError as e:
        raise SystemExit(
            f"error: cannot import the extraction stubs ({e}); "
            "run `make -C services proto-gen` with grpcio-tools installed"
        )
    return extraction_pb2, extraction_pb2_grpc


def proc_status(pid: int, key: str) -> int | None:
    """A ``kB`` field from /proc/<pid>/status, in KiB."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(key + ":"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def service_workers(pid: int) -> int | None:
    """HADES_EXTRACTOR_WORKERS from the service's environment, if set."""
    try:
        env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return None
    for item in env:
        if item.startswith(b"HADES_EXTRACTOR_WORKERS="):
            try:
                return int(item.split(b"=", 1)[1])
            except ValueError:
                return None
    return None


def run_client(socket: str, corpus: Path, pb, rpc, verbose: bool) -> dict:
    """Extract every corpus file in order over one channel."""
    import grpc

    out = {}
    with grpc.insecure_channel(
        f"unix://{socket}",
        options=[
            # grpc-python's default :authority for a unix target is the
            # socket path, which tonic's HTTP/2 layer refuses as malformed
            # (RST_STREAM, PROTOCOL_ERROR). The HADES client sends a host
            # name, as this does.
            ("grpc.default_authority", "localhost"),
            ("grpc.max_receive_message_length", 16 * 1024 * 1024),
            ("grpc.max_send_message_length", 16 * 1024 * 1024),
        ],
    ) as channel:
        stub = rpc.ExtractionServiceStub(channel)
        for name in CORPUS:
            req = pb.ExtractRequest(
                file_path=str((corpus / name).resolve()),
                extract_tables=True,
                extract_equations=True,
                extract_images=True,
                use_ocr=True,
            )
            start = time.monotonic()
            try:
                resp = stub.Extract(req, timeout=REQUEST_TIMEOUT_S)
            except grpc.RpcError as e:
                seconds = time.monotonic() - start
                # The status detail can name the request's path; only the
                # code goes into the record.
                if verbose:
                    print(f"{name}: {e.code().name}: {e.details()}", file=sys.stderr)
                out[name] = {"ok": False, "seconds": seconds, "error": e.code().name}
                continue
            seconds = time.monotonic() - start
            print(f"{name}: ok in {seconds:.1f}s", file=sys.stderr)
            out[name] = {
                "ok": True,
                "seconds": seconds,
                "full_text": resp.full_text,
                "metadata": dict(resp.metadata),
                "tables": len(resp.tables),
                "equations": len(resp.equations),
                "images": len(resp.images),
            }
    return out


def no_ocr_baseline(binary: Path, models: Path, pdf: Path) -> tuple[str, float]:
    """Markdown from ``docling-rs --no-ocr``: the text layer only."""
    env = dict(os.environ, DOCLING_RS_MODELS_DIR=str(models))
    # A scratch cwd, so the CLI cannot pick up a .models directory beside it.
    with tempfile.TemporaryDirectory() as cwd:
        start = time.monotonic()
        res = subprocess.run(
            [str(binary), "--no-ocr", "--no-progress", str(pdf)],
            cwd=cwd, env=env, capture_output=True, text=True,
        )
        seconds = time.monotonic() - start
    if res.returncode != 0:
        raise SystemExit(f"error: docling-rs --no-ocr exited {res.returncode} on {pdf.name}")
    return res.stdout, seconds


# --- Scoring ----------------------------------------------------------------


class Gates:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def check(self, name: str, file: str | None, measured, threshold, passed: bool) -> None:
        self.rows.append({
            "gate": name, "file": file, "measured": measured,
            "threshold": threshold, "passed": bool(passed),
        })

    @property
    def failed(self) -> list[dict]:
        return [r for r in self.rows if not r["passed"]]


def score_run(
    tag: str, results: dict, refs: dict, vocab: set[str], gates: Gates,
    baseline_glued: int,
) -> dict:
    """Apply the per-file gates to one pass of one client; return its record."""
    files = {}
    tag = f"{tag}:"
    for name in CORPUS:
        r = results[name]
        row = {"ok": r["ok"], "seconds": round(r["seconds"], 2)}
        gates.check("extract_succeeds", f"{tag}{name}", r["ok"], True, r["ok"])
        if not r["ok"]:
            row["error"] = r["error"]
            files[name] = row
            continue
        text = r["full_text"]
        got = tokens(text)
        meta = r["metadata"]
        row.update({
            "tokens": sum(got.values()),
            "tables": r["tables"],
            "equations": r["equations"],
            "images": r["images"],
            "scanned": meta.get("scanned"),
            "ocr_mode": meta.get("ocr_mode"),
            "num_pages": meta.get("num_pages"),
            "extractor": meta.get("extractor"),
        })
        if name in S7_RECALL:
            rc = recall(refs[name], got)
            row["recall"] = None if rc is None else round(rc, 4)
            th = RECALL_THRESHOLD[name]
            gates.check("recall", f"{tag}{name}", row["recall"], th, rc is not None and rc >= th)
            want = "true" if SCANNED[name] else "false"
            gates.check("scanned", f"{tag}{name}", meta.get("scanned"), want, meta.get("scanned") == want)
        if name == GLUED_FILE:
            g = glued_count(got, vocab)
            row["glued"] = g
            limit = GLUED_MAX_RATIO * baseline_glued
            row["glued_ratio"] = round(g / baseline_glued, 4) if baseline_glued else None
            gates.check(
                "glued_words", f"{tag}{name}", g,
                f"<= {GLUED_MAX_RATIO} x {baseline_glued} = {limit:g}", g <= limit,
            )
        if name in IMAGE_STRINGS:
            found = {s: s in text for s in IMAGE_STRINGS[name]}
            row["strings_found"] = found
            for s, ok in found.items():
                gates.check("image_string", f"{tag}{name}", ok, f"contains {s!r}", ok)
        if name == PHOTO:
            n = sum(got.values())
            gates.check("photo_near_empty", f"{tag}{name}", n, f"<= {PHOTO_MAX_TOKENS} tokens",
                        n <= PHOTO_MAX_TOKENS)
        if name == ARCHIVE:
            title = ARCHIVE_TITLE.lower() in " ".join(text.split()).lower()
            formulas = sum(1 for m in DISPLAY_FORMULA.finditer(text) if m.group(1).strip())
            row["title_found"] = title
            row["display_formulas"] = formulas
            gates.check("archive_title", f"{tag}{name}", title, f"contains {ARCHIVE_TITLE!r}", title)
            gates.check("archive_formula", f"{tag}{name}", formulas, ">= 1 display formula",
                        formulas >= 1)
        files[name] = row
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--socket", required=True, help="hades-extractor Unix socket")
    ap.add_argument("--corpus", required=True, type=Path, help="directory holding the corpus")
    ap.add_argument("--out", required=True, type=Path, help="JSON record to write")
    ap.add_argument("--service-pid", required=True, type=int,
                    help="PID of the hades-extractor process, for VmHWM")
    ap.add_argument("--docling-rs", required=True, type=Path,
                    help="upstream docling-rs CLI, for the --no-ocr glued-word baseline")
    ap.add_argument("--models-dir", required=True, type=Path,
                    help="docling.rs models directory, for the baseline CLI")
    ap.add_argument("--clients", type=int, default=1,
                    help="concurrent clients, each extracting the whole corpus (default 1)")
    ap.add_argument("--passes", type=int, default=1,
                    help="times each client extracts the corpus, in sequence; more than one "
                    "shows memory a worker keeps between conversions (default 1)")
    ap.add_argument("--stubs", type=Path, default=REPO / "services" / "generated",
                    help="generated Python stubs (default services/generated)")
    ap.add_argument("--verbose", action="store_true",
                    help="print gRPC error details (may name paths) to stderr")
    args = ap.parse_args()

    if args.clients < 1 or args.passes < 1:
        ap.error("--clients and --passes must be at least 1")
    missing = [n for n in CORPUS if not (args.corpus / n).is_file()]
    if missing:
        print(f"error: corpus is missing {', '.join(missing)}", file=sys.stderr)
        return 2
    if proc_status(args.service_pid, "VmHWM") is None:
        print("error: --service-pid has no readable /proc status", file=sys.stderr)
        return 2
    pb, rpc = load_stubs(args.stubs)

    refs = {n: tokens(pdftotext(args.corpus / n)) for n in S7_RECALL}
    vocab = set(refs[GLUED_FILE])
    base_md, base_s = no_ocr_baseline(args.docling_rs, args.models_dir, args.corpus / GLUED_FILE)
    baseline_glued = glued_count(tokens(base_md), vocab)
    print(f"{GLUED_FILE}: --no-ocr baseline has {baseline_glued} glued words", file=sys.stderr)

    results: list[list[dict] | None] = [None] * args.clients
    errors: list[BaseException] = []

    def worker(i: int) -> None:
        try:
            results[i] = [
                run_client(args.socket, args.corpus, pb, rpc, args.verbose)
                for _ in range(args.passes)
            ]
        except BaseException as e:  # noqa: BLE001 - reported below
            errors.append(e)

    start = time.monotonic()
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(args.clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - start
    if errors:
        print(f"error: a client failed: {type(errors[0]).__name__}", file=sys.stderr)
        return 2

    hwm = proc_status(args.service_pid, "VmHWM")
    # Resting RSS once the work is done: memory a worker keeps between
    # conversions shows here, not only in the peak.
    time.sleep(5)
    rss_after = proc_status(args.service_pid, "VmRSS")
    gates = Gates()
    runs = [
        score_run(f"client{i}/pass{j}", r, refs, vocab, gates, baseline_glued)
        for i, passes in enumerate(results)
        for j, r in enumerate(passes)
    ]
    gates.check("peak_rss", "service", hwm, f"< {PEAK_LIMIT_KIB} KiB ({PEAK_LIMIT_GIB} GiB)",
                hwm is not None and hwm < PEAK_LIMIT_KIB)

    version = next(
        (f["metadata"]["docling_rs_version"] for c in results for r in c for f in r.values()
         if f.get("ok") and f["metadata"].get("docling_rs_version")),
        None,
    )
    record = {
        "schema": "hades-extractor-acceptance-v1",
        "date": dt.date.today().isoformat(),
        "docling_rs_version": version,
        "workers": service_workers(args.service_pid),
        "clients": args.clients,
        "passes": args.passes,
        "wall_seconds": round(wall, 2),
        "service_vmhwm_kib": hwm,
        "service_vmhwm_gib": None if hwm is None else round(hwm / 1024 / 1024, 3),
        "service_vmrss_after_kib": rss_after,
        "service_vmrss_after_gib": None if rss_after is None else round(rss_after / 1024 / 1024, 3),
        "thresholds": {
            "recall": RECALL_THRESHOLD,
            "recall_rule": f"s7 value minus {RECALL_MARGIN}",
            "glued_max_ratio": GLUED_MAX_RATIO,
            "photo_max_tokens": PHOTO_MAX_TOKENS,
            "peak_limit_gib": PEAK_LIMIT_GIB,
        },
        "glued_baseline": {
            "file": GLUED_FILE,
            "no_ocr_glued": baseline_glued,
            "no_ocr_seconds": round(base_s, 2),
        },
        "pdftotext_tokens": {n: sum(c.values()) for n, c in refs.items()},
        "files": runs[0],
        "other_runs": runs[1:],
        "gates": gates.rows,
        "failed_gates": len(gates.failed),
        "passed": not gates.failed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + "\n")

    for row in gates.failed:
        print(f"FAIL {row['gate']} {row['file']}: {row['measured']} (want {row['threshold']})",
              file=sys.stderr)
    print(
        f"{'PASS' if record['passed'] else 'FAIL'}: {len(gates.rows) - len(gates.failed)}"
        f"/{len(gates.rows)} gates, wall {wall:.1f}s, VmHWM {record['service_vmhwm_gib']} GiB",
        file=sys.stderr,
    )
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
