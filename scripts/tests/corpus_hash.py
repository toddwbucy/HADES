"""Extract each file through the live hades-extractor and record a hash of its output.
Usage: corpus_hash.py <stubs> <socket> <out.json> <file>...   (run as root: the socket is 0770 hades:hades)"""
import hashlib, json, sys, time
import grpc

sys.path.insert(0, sys.argv[1])
from persephone.extraction import extraction_pb2 as pb, extraction_pb2_grpc as rpc  # noqa: E402

sock, out, files = sys.argv[2], sys.argv[3], sys.argv[4:]
rows = []
with grpc.insecure_channel(f"unix://{sock}", options=[("grpc.default_authority", "localhost"),
                                                       ("grpc.max_receive_message_length", 256 << 20)]) as ch:
    stub = rpc.ExtractionServiceStub(ch)
    for f in files:
        t = time.monotonic()
        try:
            r = stub.Extract(pb.ExtractRequest(file_path=f, extract_tables=True, extract_equations=True,
                                               extract_images=True, use_ocr=False), timeout=900)
            row = {"file": f.rsplit("/", 1)[-1], "outcome": "ok", "secs": round(time.monotonic() - t, 1),
                   "chars": len(r.full_text), "full_text_sha256": hashlib.sha256(r.full_text.encode()).hexdigest(),
                   "tables": len(r.tables), "equations": len(r.equations), "images": len(r.images),
                   "num_pages": dict(r.metadata).get("num_pages")}
        except grpc.RpcError as e:
            row = {"file": f.rsplit("/", 1)[-1], "outcome": e.code().name, "secs": round(time.monotonic() - t, 1),
                   "detail": (e.details() or "")[:300]}
        rows.append(row)
        print(json.dumps(row), flush=True)
json.dump(rows, open(out, "w"), indent=1)
