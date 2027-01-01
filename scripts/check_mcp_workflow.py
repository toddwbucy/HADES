#!/usr/bin/env python3
"""Exercise a deployed MCP endpoint using a NEW database and synthetic document.

Requires explicit endpoint, token file, database name, and host-side fixture root.
Leaves its isolated database and fixture in place for inspection. Never drops data.

An endpoint that requires client certificates also needs --client-cert-file and
--client-key-file. The other check scripts share that code from here (s46).

The check creates a database. A client with its own database account creates
none, so the check stops at once for such a client and says so.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import ssl
import stat
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener

MAX_RESPONSE = 4 * 1024 * 1024
MAX_TOOL_PAGES = 32
MODERN = '2026-07-28'
LEGACY = '2025-11-25'
META = 'io.modelcontextprotocol/'
REQUIRED = {'create_database', 'db_schema_init', 'kg_create', 'kg_add_node',
            'kg_add_edge', 'db_get', 'db_count', 'graph_traverse', 'ingest_start',
            'ingest_status', 'db_query'}
FIXTURE = ('The amber archive stores research notes. Every note has a stable source '
           'identifier. The archive preserves source revisions when a note changes.\n')
# The endpoint's own words to an account client (crates/hades-core/src/service.rs).
ACCOUNT_REFUSAL = 'holds one database and creates none'
TIER_REFUSAL = 'session cannot invoke Provisioning-tier command'
# TLS alerts by which the endpoint turns a client certificate away.
CERTIFICATE_ALERTS = ('ACCESS_DENIED', 'BAD_CERTIFICATE', 'CERTIFICATE_UNKNOWN', 'DECRYPT_ERROR',
                      'ILLEGAL_PARAMETER', 'UNKNOWN_CA')


def certificate_pair(cert, key):
    """(cert, key), or None when neither is given. ValueError for one alone."""
    if not cert and not key:
        return None
    if not cert or not key:
        missing = '--client-key-file' if cert else '--client-cert-file'
        raise ValueError(missing + ' is missing. A client certificate needs both files')
    return Path(cert), Path(key)


def _check_file(option, path, secret):
    """A regular file that can be read. A key is also closed to group and others."""
    try:
        # O_NONBLOCK: a pipe opens at once, and the type check then refuses it.
        handle = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except FileNotFoundError:
        raise ValueError(option + ': the file does not exist') from None
    except OSError as error:
        raise ValueError('%s: cannot read the file (%s)' % (option, type(error).__name__)) from None
    try:
        mode = os.fstat(handle).st_mode
    finally:
        os.close(handle)
    if not stat.S_ISREG(mode):
        raise ValueError(option + ': not a regular file')
    if secret and mode & (stat.S_IRGRP | stat.S_IROTH):
        raise ValueError(option + ': group or others can read the key file. Run chmod 600 on it')


def _no_passphrase():
    # Without a callback OpenSSL asks on the terminal, and a scripted run hangs.
    raise ValueError('--client-key-file: the key has a passphrase, and this check asks for none')


def load_client_certificate(context, identity):
    """Put (cert, key) on a TLS context. No message holds a path or file content."""
    cert, key = identity
    _check_file('--client-cert-file', cert, secret=False)
    _check_file('--client-key-file', key, secret=True)
    try:
        context.load_cert_chain(cert, key, password=_no_passphrase)
    except OSError:  # ssl.SSLError is one.
        raise ValueError('--client-cert-file and --client-key-file do not load as a certificate '
                         'and its key, in PEM form') from None


def handshake_refusal(error, has_certificate):
    """A plain message for a failure that is about the client certificate, else None.

    In TLS 1.3 the endpoint judges the certificate after the client is done, so
    the alert arrives at the first read, and sometimes only a closed connection.
    """
    cause = error.reason if isinstance(error, URLError) else error
    if isinstance(cause, ssl.SSLError):
        words = str(cause).upper().replace(' ', '_')
        if 'ALERT_CERTIFICATE_REQUIRED' in words:
            return ('the endpoint requires a client certificate and got none. Give '
                    '--client-cert-file and --client-key-file')
        if any('ALERT_' + name in words for name in CERTIFICATE_ALERTS):
            return ('the endpoint refused the client certificate. No entry lists it, or the key '
                    'is not the one of that certificate')
    if not has_certificate and isinstance(cause, (BrokenPipeError, ConnectionResetError)):
        return ('the endpoint closed the connection before a reply (%s). If it requires a client '
                'certificate, give --client-cert-file and --client-key-file' % type(cause).__name__)
    return None


def create_database(client, name, instead):
    """create_database, with a plain reason for a client that can never do it."""
    try:
        return client.call('create_database', {'name': name})
    except RuntimeError as error:
        if ACCOUNT_REFUSAL in str(error):
            reason = ('this client has its own database account, so the endpoint creates no '
                      'database for it and takes no ingest by path')
        elif TIER_REFUSAL in str(error):
            reason = ('this client provisions nothing: its entry has tier read, or it is an agent '
                      'entry')
        else:
            raise
        raise RuntimeError('%s. %s Nothing was written.' % (reason, instead)) from None


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Prevent a redirect from forwarding the bearer credential elsewhere."""
        raise HTTPError(req.full_url, code, 'MCP redirects are refused', headers, fp)


class McpClient:
    def __init__(self, url, token, timeout=30, legacy=False, cafile=None, identity=None):
        """Accept HTTPS only, with a bounded socket wait per request.

        The endpoint serves only HTTPS (s11), with TLS 1.3 and post-quantum key
        exchange, so this needs Python built on OpenSSL 3.5 or later. `cafile`
        names the certificate to trust, for a self-signed endpoint. `identity` is
        the client's own (certificate file, key file), when the endpoint lists one.

        The endpoint is stateless in both eras: no Mcp-Session-Id is ever stored
        or sent. Modern (default) carries per-request metadata; legacy handshakes.
        """
        parsed = urlsplit(url)
        if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError('the MCP endpoint serves only https: give an https:// URL with no embedded credentials')
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('request timeout must be positive and finite')
        self.url, self.token, self.timeout = url, token, timeout
        self.sequence, self.legacy = 0, legacy
        self.protocol = None if legacy else MODERN
        # A loopback endpoint (an SSH tunnel) must not send its credential
        # through an environment proxy.
        context = ssl.create_default_context(cafile=cafile)
        if identity:
            load_client_certificate(context, identity)
        self.identity = identity
        handlers = [NoRedirect(), HTTPSHandler(context=context)]
        if parsed.hostname in ('localhost', '127.0.0.1', '::1'):
            handlers.append(ProxyHandler({}))
        self.opener = build_opener(*handlers)

    def request(self, method, params, notification=False):
        """Exchange one JSON-RPC message and decode a bounded JSON or SSE reply."""
        self.sequence += 1
        if not self.legacy:
            # Every modern request restates its protocol and capabilities in _meta.
            params = {**params, '_meta': {META + 'protocolVersion': MODERN,
                                          META + 'clientCapabilities': {}}}
        payload = {'jsonrpc': '2.0', 'method': method, 'params': params}
        if not notification:
            payload['id'] = self.sequence
        headers = {'Authorization': 'Bearer ' + self.token,
                   'Content-Type': 'application/json',
                   'Accept': 'application/json, text/event-stream'}
        if not self.legacy:
            headers['MCP-Protocol-Version'] = MODERN
            headers['Mcp-Method'] = method
            if method == 'tools/call':
                headers['Mcp-Name'] = params['name']
        elif self.protocol:
            headers['MCP-Protocol-Version'] = self.protocol
        req = Request(self.url, data=json.dumps(payload).encode(), headers=headers, method='POST')
        try:
            response = self.opener.open(req, timeout=self.timeout)
        except HTTPError as error:
            # urllib's message is only "HTTP Error 400: Bad Request"; the server's
            # body says which check refused the request, so keep a bounded slice.
            try:
                detail = error.read(512).decode('utf-8', 'replace').strip()
            finally:
                error.close()
            raise RuntimeError('MCP HTTP %s %s: %s' % (error.code, error.reason, detail)) from None
        except OSError as error:
            message = handshake_refusal(error, bool(self.identity))
            if message is None:
                raise
            raise RuntimeError(message) from None
        with response:
            if notification:
                if response.status != 202:
                    raise RuntimeError('MCP notification was not accepted')
                return None
            if response.headers.get_content_type() == 'text/event-stream':
                size, data = 0, []
                result = None
                while True:
                    line = response.readline(MAX_RESPONSE + 1)
                    size += len(line)
                    if size > MAX_RESPONSE:
                        raise RuntimeError('MCP response exceeds size limit')
                    if not line:
                        break
                    line = line.rstrip(b'\r\n')
                    if line.startswith(b'data:'):
                        data.append(line[5:].lstrip(b' '))
                    elif not line and data:
                        event_data = b'\n'.join(data)
                        data = []
                        if not event_data.strip():
                            continue  # rmcp opens streams with an empty retry event.
                        event = json.loads(event_data)
                        if not isinstance(event, dict):
                            raise RuntimeError('MCP SSE event must be a JSON object')
                        if event.get('id') == payload['id']:
                            result = event
                            break
                if result is None:
                    raise RuntimeError('MCP stream ended without the requested response')
            else:
                raw = response.read(MAX_RESPONSE + 1)
                if len(raw) > MAX_RESPONSE:
                    raise RuntimeError('MCP response exceeds size limit')
                result = json.loads(raw)
        if not isinstance(result, dict):
            raise RuntimeError('MCP response must be a JSON object')
        if result.get('id') != payload['id'] or 'error' in result or 'result' not in result:
            raise RuntimeError('MCP JSON-RPC request failed: ' + str(result))
        if not isinstance(result['result'], dict):
            raise RuntimeError('MCP result must be a JSON object')
        return result['result']

    def connect(self):
        """Open the connection for the selected era and collect all tool names."""
        if self.legacy:
            result = self.request('initialize', {'protocolVersion': LEGACY,
                                  'capabilities': {}, 'clientInfo': {'name': 'hades-mcp-check', 'version': '1'}})
            version = result['protocolVersion']
            if not isinstance(version, str) or not version:
                raise RuntimeError('MCP protocolVersion must be a nonempty string')
            self.protocol = version
            self.request('notifications/initialized', {}, notification=True)
        else:
            result = self.request('server/discover', {})
            versions = result.get('supportedVersions')
            if not isinstance(versions, list) or MODERN not in versions:
                raise RuntimeError('MCP server does not list protocol ' + MODERN
                                   + ' in supportedVersions; retry with --legacy')
        tools, cursor, seen_cursors = set(), None, set()
        for _ in range(MAX_TOOL_PAGES):
            page = self.request('tools/list', {'cursor': cursor} if cursor else {})
            entries = page.get('tools')
            if not isinstance(entries, list) or any(
                not isinstance(tool, dict)
                or not isinstance(tool.get('name'), str)
                or not tool['name']
                for tool in entries
            ):
                raise RuntimeError('MCP tools page must contain an array of objects with nonempty string names')
            tools.update(tool['name'] for tool in entries)
            cursor = page.get('nextCursor')
            if cursor is not None and not isinstance(cursor, str):
                raise RuntimeError('MCP tools page nextCursor must be a string')
            if not cursor:
                return tools
            if cursor in seen_cursors:
                raise RuntimeError('MCP tools pagination repeated a cursor')
            seen_cursors.add(cursor)
        raise RuntimeError('MCP tools pagination exceeds page limit')

    def call(self, name, arguments, expect_error=False):
        """Unwrap a HADES tool response, requiring success or an expected rejection."""
        result = self.request('tools/call', {'name': name, 'arguments': arguments})
        content = result.get('content')
        if not isinstance(content, list) or any(
            not isinstance(block, dict) or not isinstance(block.get('type'), str)
            for block in content
        ):
            raise RuntimeError(name + ': MCP content must be an array of typed objects')
        texts = [block.get('text') for block in content if block['type'] == 'text']
        if any(not isinstance(value, str) for value in texts):
            raise RuntimeError(name + ': MCP text content must be a string')
        if len(texts) != 1:
            raise RuntimeError(name + ': missing HADES response envelope')
        try:
            envelope = json.loads(texts[0])
        except ValueError:
            raise RuntimeError(name + ': ' + texts[0]) from None
        if not isinstance(envelope, dict):
            raise RuntimeError(name + ': HADES response envelope must be a JSON object')
        failed = result.get('isError') is True or envelope.get('success') is not True
        if expect_error:
            if not failed:
                raise RuntimeError(name + ': expected rejection, but operation succeeded')
            return envelope
        if failed:
            raise RuntimeError(name + ': ' + str(envelope))
        if not isinstance(envelope.get('data'), dict):
            raise RuntimeError(name + ': HADES response data must be a JSON object')
        return envelope['data']


def exercise(client, database, fixture_root, timeout, report):
    """Fail on old tool surfaces or existing databases before any corpus writes."""
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}', database):
        raise ValueError('database must be an explicit valid new database name')
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('ingestion timeout must be positive and finite')
    if not fixture_root.is_dir():
        raise ValueError('fixture root must exist on this host and be permitted by the MCP server')
    available = client.connect()
    if REQUIRED - available:
        raise RuntimeError('Endpoint missing tools: ' + ', '.join(sorted(REQUIRED - available)))
    report['tools'] = sorted(available)
    created = create_database(client, database, (
        'This check cannot run for it. Use the token of a `tier: provision` entry without an '
        '`arango_user`, or follow "Check an account client" in docs/mcp-deployment.md.'))
    if created.get('created') is not True or created.get('name') != database:
        raise RuntimeError('Endpoint did not confirm creation of the requested new database')
    report['created_database'] = database
    scoped = lambda **values: {'db': database, **values}
    client.call('db_schema_init', scoped(seed='empty'))
    client.call('kg_create', scoped(name='research'))
    for key, title in [('human', 'Human note'), ('agent', 'Agent note')]:
        client.call('kg_add_node', scoped(graph='research', key=key, data={'title': title}))
    client.call('kg_add_edge', scoped(graph='research', key='related', **{
        'from': 'research_nodes/human', 'to': 'research_nodes/agent', 'data': {'relation': 'related_to'}}))
    rejected = client.call('kg_add_node', scoped(graph='research', key='human', data={'title': 'Must not replace'}), expect_error=True)
    diagnostic = str(rejected.get('error', '')).lower()
    if rejected.get('error_code') != 'CONFLICT' and not any(word in diagnostic for word in ('duplicate', 'unique constraint')):
        raise RuntimeError('Duplicate check failed for a reason other than a key conflict')
    original = client.call('db_get', scoped(collection='research_nodes', key='human', fields=['_id', 'title']))
    if original.get('title') != 'Human note':
        raise RuntimeError('Duplicate insertion changed the existing node')
    report['authored_writes_and_duplicate_protection'] = True
    folder = Path(tempfile.mkdtemp(prefix='hades-mcp-check-', dir=fixture_root))
    fixture = folder / 'mcp_fixture.txt'
    fixture.write_text(FIXTURE, encoding='utf-8')
    # Only this newly created, non-sensitive fixture is made daemon-readable.
    # Explicit modes also work when the invoking operator has umask 0077.
    fixture.chmod(0o644)
    folder.chmod(0o755)
    report['fixture_path'] = str(fixture)
    job = client.call('ingest_start', scoped(path=str(fixture)))
    report['job_id'] = job['job_id']
    deadline = time.monotonic() + timeout
    while True:
        status = client.call('ingest_status', scoped(job_id=job['job_id']))
        report['ingest_status'] = status.get('status')
        if status.get('status') == 'completed':
            result = status.get('result', {})
            if not isinstance(result, dict) or not isinstance(result.get('data'), dict):
                raise RuntimeError('Ingestion result and data must be JSON objects')
            data = result.get('data', {})
            if type(data.get('failed')) is not int or data['failed'] < 0:
                raise RuntimeError('Ingestion failure count must be a non-negative integer, not a boolean')
            if result.get('success') is not True or data.get('failed') != 0 or data.get('enrichment_degraded') is not False:
                raise RuntimeError('Ingestion completed with failures or degraded enrichment')
            break
        if status.get('status') not in ('starting', 'running'):
            raise RuntimeError('Ingestion did not succeed: ' + str(status))
        if time.monotonic() >= deadline:
            raise RuntimeError('Ingestion wait timed out; job may still run; inspect recorded job_id')
        time.sleep(min(.5, max(0, deadline - time.monotonic())))
    found = client.call('db_query', scoped(text='How does the amber archive preserve source revisions?', collection='default', limit=3))
    hits = found.get('results', [])
    if not isinstance(hits, list) or any(
        not isinstance(hit, dict) or not isinstance(hit.get('text'), str) for hit in hits
    ):
        raise RuntimeError('Semantic results must be an array of objects with text')
    if not any(h.get('parent_key') == 'mcp_fixture' and 'amber archive' in h.get('text', '') for h in hits):
        raise RuntimeError('Semantic retrieval did not return the ingested fixture')
    report['semantic_retrieval'] = True
    client.call('kg_add_edge', scoped(graph='research', key='supported', **{
        'from': 'research_nodes/agent', 'to': 'documents/mcp_fixture', 'data': {'relation': 'supported_by'}}))
    traversed = client.call('graph_traverse', scoped(graph='research', start='research_nodes/human', max_depth=2, fields=['_id', 'title']))
    rows = traversed.get('results', [])
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or not isinstance(row.get('vertex'), dict)
        or not isinstance(row['vertex'].get('_id'), str) for row in rows
    ):
        raise RuntimeError('Traversal results must be an array of objects with vertex IDs')
    ids = {row['vertex']['_id'] for row in rows}
    if not {'research_nodes/agent', 'documents/mcp_fixture'} <= ids:
        raise RuntimeError('Traversal did not connect authored nodes to the ingested document')
    report['traversal_to_ingested_document'] = True
    report['counts'] = {col: client.call('db_count', scoped(collection=col)) for col in
                        ['research_nodes', 'research_edges', 'documents', 'chunks', 'embeddings']}
    counts = {col: row.get('count') for col, row in report['counts'].items()}
    if any(type(count) is not int or count < 0 for count in counts.values()):
        raise RuntimeError('Collection counts must be non-negative integers, not booleans')
    if counts['research_nodes'] != 2 or counts['research_edges'] != 2 or counts['documents'] != 1:
        raise RuntimeError('Unexpected authored or document row counts')
    if counts['chunks'] < 1 or counts['embeddings'] != counts['chunks']:
        raise RuntimeError('Stored chunks and embeddings are missing or inconsistent')
    report['success'] = True


def main():
    """Run the explicit deployment check and emit a JSON success or failure report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--token-file', required=True, type=Path, help="this client's bearer token")
    parser.add_argument('--ca-file', type=Path, help='certificate to trust, for a self-signed endpoint')
    parser.add_argument('--client-cert-file', type=Path,
                        help="this client's certificate, in PEM form. Needs --client-key-file")
    parser.add_argument('--client-key-file', type=Path,
                        help='the key of that certificate. Group and others must not read it')
    parser.add_argument('--database', required=True, help='NEW database in the configured provisioning namespace')
    parser.add_argument('--fixture-root', required=True, type=Path, help='existing local directory permitted for server ingestion')
    parser.add_argument('--legacy', action='store_true', help='speak protocol 2025-11-25 with an initialize handshake, for older servers')
    parser.add_argument('--timeout', type=float, default=120, help='ingestion polling budget in seconds')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = {'success': False, 'database': args.database}
    try:
        tokens = [line.strip() for line in args.token_file.read_text().splitlines()
                  if line.strip() and not line.lstrip().startswith('#')]
        if not tokens:
            raise ValueError('token file contains no tokens')
        client = McpClient(args.url, tokens[0], legacy=args.legacy, cafile=args.ca_file,
                           identity=certificate_pair(args.client_cert_file, args.client_key_file))
        exercise(client, args.database, args.fixture_root.resolve(), args.timeout, report)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        report['error'] = str(error)
    encoded = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.write_text(encoded)
    print(encoded, end='')
    return 0 if report['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
