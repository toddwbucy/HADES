"""Send the 200,000-page PDF to the live extractor by path, under another name, and as an upload.
Usage: cap_check.py <stubs> <socket> <pdf> <bin-copy> <out.json>   (run as root)"""
import json, subprocess, sys, time
import grpc

sys.path.insert(0, sys.argv[1])
from persephone.extraction import extraction_pb2 as pb, extraction_pb2_grpc as rpc  # noqa: E402

sock, pdf, binc, out = sys.argv[2:6]
def unit():
    o = subprocess.run(["systemctl", "show", "hades-extractor.service", "-p", "ActiveState,NRestarts,MainPID,MemoryPeak"],
                       capture_output=True, text=True).stdout
    return dict(l.split("=", 1) for l in o.strip().splitlines())
rows = []
with grpc.insecure_channel(f"unix://{sock}", options=[("grpc.default_authority", "localhost"),
                                                       ("grpc.max_send_message_length", 256 << 20),
                                                       ("grpc.max_receive_message_length", 256 << 20)]) as ch:
    stub = rpc.ExtractionServiceStub(ch)
    reqs = [("path .pdf", pb.ExtractRequest(file_path=pdf, use_ocr=False)),
            ("path .bin", pb.ExtractRequest(file_path=binc, use_ocr=False)),
            ("upload .pdf", pb.ExtractRequest(file_path="pages_200k.pdf", content=open(pdf, "rb").read(), use_ocr=False))]
    for name, req in reqs:
        t = time.monotonic()
        try:
            stub.Extract(req, timeout=30)
            row = {"request": name, "outcome": "ok"}
        except grpc.RpcError as e:
            row = {"request": name, "outcome": e.code().name, "detail": e.details()}
        row["seconds"] = round(time.monotonic() - t, 3)
        row["unit_after"] = unit()
        rows.append(row)
        print(json.dumps(row), flush=True)
json.dump(rows, open(out, "w"), indent=1)
