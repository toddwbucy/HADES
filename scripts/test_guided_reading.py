#!/usr/bin/env python3
"""Real extraction/daemon/browser test. Invoke only through the isolated DB runner."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request
import zipfile


def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def pdf_fixture(path):
    # A small real PDF, no third-party author content and no model-generated argument.
    stream = b'BT /F1 18 Tf 50 740 Td (Guided reading fixture) Tj 0 -40 Td /F1 12 Tf (The human selects a source passage.) Tj 0 -24 Td (The model proposes a note for human review.) Tj ET'
    objects = [b'<< /Type /Catalog /Pages 2 0 R >>', b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
               b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',
               b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
               b'<< /Length ' + str(len(stream)).encode() + b' >>\nstream\n' + stream + b'\nendstream']
    data = bytearray(b'%PDF-1.4\n')
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f'{i} 0 obj\n'.encode() + obj + b'\nendobj\n')
    xref = len(data)
    data.extend(b'xref\n0 6\n0000000000 65535 f \n')
    for offset in offsets[1:]:
        data.extend(f'{offset:010d} 00000 n \n'.encode())
    data.extend(f'trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode())
    path.write_bytes(data)


W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
RELS = 'http://schemas.openxmlformats.org/package/2006/relationships'


def docx_fixture(path):
    # Written with the standard library: python-docx reached the services
    # environment only through Python Docling, which s9 removed. A title, one
    # passage and a one-row table, as the python-docx fixture had.
    def para(text, style=None):
        props = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ''
        return f'<w:p>{props}<w:r><w:t>{text}</w:t></w:r></w:p>'
    body = (para('Structured reading fixture', 'Title')
            + para('The human selects a source passage.')
            + '<w:tbl><w:tblGrid><w:gridCol/><w:gridCol/></w:tblGrid><w:tr>'
            + '<w:tc>' + para('A table cell') + '</w:tc><w:tc><w:p/></w:tc></w:tr></w:tbl>')
    parts = {
        '[Content_Types].xml': '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
        '_rels/.rels': f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{RELS}"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>',
        'word/document.xml': f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{W}"><w:body>{body}</w:body></w:document>',
        'word/_rels/document.xml.rels': f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{RELS}"></Relationships>',
    }
    with zipfile.ZipFile(path, 'w') as package:
        for name, text in parts.items():
            package.writestr(name, text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'node', 'playwright', 'chromium', 'models-dir'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    if os.environ.get('ARANGO_SOCKET') != str(root/'arango.sock') or not (root/'hades.yaml').is_file():
        raise RuntimeError('Use the isolated runner. No ambient database is permitted.')
    repo = Path(__file__).resolve().parents[1]
    target = Path(os.environ['CARGO_TARGET_DIR'])/'debug'
    hades = target/'hades'
    viewer = target/'hades-viewer'
    # The Rust extractor (s8) replaced `python -m extraction.server`, which s9
    # removed. One worker bounds memory. The graph cache stays in the private
    # root rather than under $HOME/.cache.
    extractor_bin = target/'hades-extractor'
    env = dict(os.environ)
    env.update(HADES_EXTRACTOR_SOCKET=str(root/'extractor.sock'), HADES_EXTRACTOR_DEVICE='cpu',
               HADES_EXTRACTOR_OCR='false', HADES_EXTRACTOR_WORKERS='1',
               DOCLING_RS_MODELS_DIR=str(a.models_dir.resolve()),
               DOCLING_RS_GRAPH_CACHE_DIR=str(root/'docling-graph-cache'), OMP_NUM_THREADS='4')
    config = json.loads((root/'hades.yaml').read_text())
    config['extraction']['service']['socket'] = str(root/'extractor.sock')
    (root/'hades.yaml').write_text(json.dumps(config))
    subprocess.run([str(hades),'--db','_system','db','create-database','reading_e2e'],env=env,check=True,capture_output=True)
    pdf_fixture(root/'fixture.pdf')
    docx_fixture(root/'fixture.docx')
    mcp_port, viewer_port = port(), port()
    # The endpoint serves only HTTPS with one credential per client (s11): a
    # throwaway certificate, and a clients file holding the token's hash.
    token = 'isolated-reading-fixture-token'
    (root/'mcp-clients.yaml').write_text(
        'clients:\n  - name: reading-e2e\n    tier: provision\n'
        f'    token_sha256: {hashlib.sha256(token.encode()).hexdigest()}\n')
    subprocess.run(['openssl','req','-x509','-newkey','ec','-pkeyopt','ec_paramgen_curve:prime256v1',
                    '-nodes','-days','1','-subj','/CN=localhost',
                    '-addext','subjectAltName=IP:127.0.0.1,DNS:localhost',
                    '-keyout',str(root/'mcp-tls.key'),'-out',str(root/'mcp-tls.crt')],
                   check=True,capture_output=True)
    (root/'mcp-tls.key').chmod(0o600)
    processes = []
    logs = []
    def spawn(name, command, cwd=repo):
        log=(root/(name+'.log')).open('w'); logs.append(log)
        child=subprocess.Popen(command,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
        processes.append(child)
        return child
    try:
        extractor = spawn('extractor',[str(extractor_bin)])
        deadline=time.monotonic()+30
        while not (root/'extractor.sock').exists():
            # A refused setting or missing model exits 2 at once; say so now.
            if extractor.poll() is not None:
                raise RuntimeError(f'extractor exited {extractor.returncode}; see extractor.log')
            if time.monotonic()>deadline: raise RuntimeError('extractor did not bind')
            time.sleep(.1)
        daemon_args=[str(hades),'daemon','--database','reading_e2e','--socket',str(root/'hades.sock'),
                     '--mcp-bind',f'127.0.0.1:{mcp_port}','--mcp-clients-file',str(root/'mcp-clients.yaml'),
                     '--mcp-tls-cert',str(root/'mcp-tls.crt'),'--mcp-tls-key',str(root/'mcp-tls.key'),
                     '--mcp-guided-reading','--mcp-dbs','reading_e2e','--mcp-db-prefix','reading_','--mcp-ingest-root',str(root)]
        spawn('daemon',daemon_args)
        deadline=time.monotonic()+30
        while not (root/'hades.sock').exists():
            if time.monotonic()>deadline: raise RuntimeError('daemon did not bind')
            time.sleep(.1)
        spawn('viewer',[str(viewer),'serve','--db','reading_e2e','--hades-bin',str(hades),
                        '--reading-db','reading_e2e','--reading-socket',str(root/'hades.sock'),
                        '--bind',f'127.0.0.1:{viewer_port}'])
        url=f'http://127.0.0.1:{viewer_port}'
        deadline=time.monotonic()+30
        while True:
            try:
                with urllib.request.urlopen(url+'/api/reading/config',timeout=1) as response:
                    assert json.load(response)['enabled']
                break
            except Exception:
                if time.monotonic()>deadline: raise
                time.sleep(.1)
        # Node trusts the throwaway certificate through NODE_EXTRA_CA_CERTS. It
        # needs OpenSSL 3.5 or later (Node 24.5.0+) for the post-quantum key exchange.
        browser_env=dict(env,PLAYWRIGHT_MODULE=str(a.playwright),CHROMIUM_PATH=str(a.chromium),
                         NODE_EXTRA_CA_CERTS=str(root/'mcp-tls.crt'))
        subprocess.run([str(a.node),str(repo/'scripts/test_guided_reading.cjs'),str(root),url,
                        f'https://127.0.0.1:{mcp_port}/mcp'],env=browser_env,check=True,timeout=600)
        # Saved sessions must remain usable with the real extractor stopped.
        extractor.terminate()
        extractor.wait(timeout=20)
        subprocess.run([str(a.node),str(repo/'scripts/test_reading_offline.cjs'),str(root),url],
                       env=browser_env,check=True,timeout=120)
    finally:
        for child in reversed(processes):
            child.terminate()
            try: child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill(); child.wait()
        for log in logs: log.close()


if __name__ == '__main__':
    main()
