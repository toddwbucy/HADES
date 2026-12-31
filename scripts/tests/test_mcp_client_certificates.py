"""The three MCP check scripts can present a client certificate (g9 step 4, s46).

The TLS tests use a server on 127.0.0.1 with certificates that each run makes
and throws away. Nothing here reaches a real endpoint.
"""
import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
from urllib.error import URLError

SCRIPTS = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


workflow = load('workflow', 'check_mcp_workflow.py')
evaluation = load('evaluation', 'check_retrieval_eval.py')
wall = load('wall', 'check_mcp_account_wall.py')


def certificate(folder, name, *extensions):
    """A throwaway self-signed P-256 certificate and its key, mode 0600."""
    cert, key = folder / (name + '.crt'), folder / (name + '.key')
    command = ['openssl', 'req', '-x509', '-newkey', 'ec', '-pkeyopt', 'ec_paramgen_curve:prime256v1',
               '-nodes', '-days', '1', '-subj', '/CN=' + name, '-keyout', str(key), '-out', str(cert)]
    for extension in extensions:
        command += ['-addext', extension]
    subprocess.run(command, check=True, capture_output=True)
    key.chmod(0o600)
    return cert, key


def client_certificate(folder, name):
    return certificate(folder, name, 'basicConstraints=critical,CA:FALSE', 'extendedKeyUsage=clientAuth')


def key_body(key):
    """A line of the key itself, which no output may hold."""
    return key.read_text().splitlines()[1]


def run_main(module, argv):
    """Run a script's main. Returns (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(sys, 'argv', [module.__name__ + '.py'] + argv), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = module.main()
        except SystemExit as error:
            code = error.code
    return code, out.getvalue(), err.getvalue()


@unittest.skipUnless(shutil.which('openssl'), 'needs the openssl program')
class Files(unittest.TestCase):
    """What the certificate and key files must be, the same in all three scripts."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name)
        cls.cert, cls.key = client_certificate(cls.folder, 'laptop')
        cls.other_cert, cls.other_key = client_certificate(cls.folder, 'reader')
        cls.token = cls.folder / 'client.token'
        cls.token.write_text('secret-token\n')
        cls.token.chmod(0o600)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def arguments(self, module, cert, key):
        """Full arguments of one script, with the given certificate and key or None."""
        if module is wall:
            argv = ['--url', 'https://127.0.0.1:1/mcp', '--client', 'laptop=laptop_kb=%s' % self.token,
                    '--also-refused', 'other_db']
            prefix = 'laptop='
        else:
            argv = ['--url', 'https://127.0.0.1:1/mcp', '--token-file', str(self.token),
                    '--database', 'example_smoke']
            if module is workflow:
                argv += ['--fixture-root', str(self.folder)]
            prefix = ''
        if cert is not None:
            argv += ['--client-cert-file', prefix + str(cert)]
        if key is not None:
            argv += ['--client-key-file', prefix + str(key)]
        return argv

    def refused(self, cert, key, message):
        """Every script stops before any request, says `message`, and leaks nothing."""
        for module in (workflow, evaluation, wall):
            with self.subTest(script=module.__name__, message=message), \
                    mock.patch('urllib.request.OpenerDirector.open') as sent:
                code, out, err = run_main(module, self.arguments(module, cert, key))
                sent.assert_not_called()
                self.assertEqual(code, 2 if module is wall else 1, out + err)
                text = out + err
                self.assertIn(message, text)
                self.assertNotIn('Traceback', text)
                self.assertNotIn('secret-token', text)
                self.assertNotIn(key_body(self.key), text)
                self.assertNotIn(str(self.folder), err if module is wall else json.loads(out)['error'])

    def test_one_of_the_two_without_the_other_is_refused(self):
        self.refused(self.cert, None, '--client-key-file is missing')
        self.refused(None, self.key, '--client-cert-file is missing')

    def test_a_file_that_is_not_there_is_named_by_its_option(self):
        self.refused(self.folder / 'none.crt', self.key, '--client-cert-file: the file does not exist')
        self.refused(self.cert, self.folder / 'none.key', '--client-key-file: the file does not exist')

    def test_a_key_that_group_or_others_can_read_is_refused(self):
        for mode in (0o640, 0o604, 0o644):
            loose = self.folder / 'loose.key'
            loose.write_bytes(self.key.read_bytes())
            loose.chmod(mode)
            with self.subTest(mode=oct(mode)):
                self.refused(self.cert, loose, 'group or others can read the key file')

    def test_a_key_of_another_certificate_is_refused(self):
        self.refused(self.cert, self.other_key, 'do not load as a certificate and its key')

    def test_a_key_given_as_the_certificate_is_refused_without_its_content(self):
        self.refused(self.key, self.key, 'do not load as a certificate and its key')

    def test_a_key_that_is_not_a_regular_file_is_refused(self):
        self.refused(self.cert, self.folder, '--client-key-file: not a regular file')

    def test_a_key_with_a_passphrase_is_refused_and_never_asked_for(self):
        locked = self.folder / 'locked.key'
        subprocess.run(['openssl', 'pkey', '-in', str(self.key), '-aes256', '-passout', 'pass:long-phrase',
                        '-out', str(locked)], check=True, capture_output=True)
        locked.chmod(0o600)
        self.refused(self.cert, locked, 'the key has a passphrase')

    def test_without_the_two_arguments_no_certificate_is_loaded(self):
        with mock.patch.object(workflow.ssl, 'create_default_context') as context, \
                mock.patch.object(workflow, 'build_opener'):
            workflow.McpClient('https://localhost/mcp', 'token')
        context.return_value.load_cert_chain.assert_not_called()


@unittest.skipUnless(shutil.which('openssl'), 'needs the openssl program')
class WallArguments(unittest.TestCase):
    """The account check has several clients, so each file names its client."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.cert, self.key = client_certificate(self.folder, 'laptop')
        token = self.folder / 'token'
        token.write_text('secret-token\n')
        token.chmod(0o600)
        self.base = ['--url', 'https://127.0.0.1:1/mcp', '--client', 'laptop=laptop_kb=%s' % token,
                     '--also-refused', 'other_db']

    def refused(self, extra, message):
        code, out, err = run_main(wall, self.base + extra)
        self.assertEqual((code, out), (2, ''), err)
        self.assertEqual(err.count('\n'), 1, err)
        self.assertIn(message, err)
        self.assertNotIn(str(self.folder), err)
        return err

    def test_a_certificate_names_a_client(self):
        self.refused(['--client-cert-file', 'other=%s' % self.cert, '--client-key-file', 'other=%s' % self.key],
                     '--client-cert-file names no client')

    def test_a_value_without_a_name_is_refused_and_not_repeated(self):
        err = self.refused(['--client-cert-file', 'a-pasted-token', '--client-key-file', 'laptop=x'],
                           '--client-cert-file needs NAME=FILE')
        self.assertNotIn('a-pasted-token', err)

    def test_one_client_takes_one_certificate(self):
        pair = 'laptop=%s' % self.cert
        self.refused(['--client-cert-file', pair, '--client-cert-file', pair,
                      '--client-key-file', 'laptop=%s' % self.key], 'names one client twice')

    def test_the_message_names_the_client(self):
        self.refused(['--client-cert-file', 'laptop=%s' % self.cert], 'client laptop: --client-key-file is missing')


class Endpoint(ThreadingHTTPServer):
    """A small MCP endpoint: each token has one database and, maybe, one certificate."""
    daemon_threads = True

    def __init__(self, context, entries):
        """`entries`: token -> (database, DER certificate that the entry lists, or None)."""
        super().__init__(('127.0.0.1', 0), Handler)
        self.context, self.entries, self.presented = context, entries, []

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(10)
        try:
            return self.context.wrap_socket(connection, server_side=True), address
        except OSError:
            connection.close()
            raise

    def handle_error(self, request, client_address):
        pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        presented = self.connection.getpeercert(binary_form=True)
        self.server.presented.append(presented)
        entry = self.server.entries.get(self.headers['Authorization'].removeprefix('Bearer '))
        if entry is None or entry[1] != presented:
            self.send_response(401)
            self.end_headers()
            return
        own = entry[0]
        if body['method'] == 'server/discover':
            result = {'supportedVersions': [workflow.MODERN]}
        elif body['method'] == 'tools/list':
            result = {'tools': [{'name': 'orient'}, {'name': 'db_collections'}]}
        else:
            name, asked = body['params']['name'], body['params']['arguments'].get('db', own)
            if asked != own:
                text = "database '%s' is not held for this client (held: %s)" % (asked, own)
                result = {'isError': True, 'content': [{'type': 'text', 'text': text}]}
            else:
                data = {'database': own}
                if name == 'db_collections':
                    data.update(collections=[{'name': 'hades_schema', 'count': 1}], total=1)
                result = {'content': [{'type': 'text', 'text': json.dumps({'success': True, 'data': data})}]}
        raw = json.dumps({'jsonrpc': '2.0', 'id': body['id'], 'result': result}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def der(cert):
    return ssl.PEM_cert_to_DER_cert(cert.read_text())


@unittest.skipUnless(shutil.which('openssl'), 'needs the openssl program')
class OverTls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temp.name)
        cls.server_cert, cls.server_key = certificate(cls.folder, 'server', 'subjectAltName=IP:127.0.0.1')
        cls.laptop = client_certificate(cls.folder, 'laptop')
        cls.reader = client_certificate(cls.folder, 'reader')
        cls.stranger = client_certificate(cls.folder, 'stranger')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def serve(self, verify, listed=True):
        """An endpoint that trusts laptop and reader. Returns (server, url)."""
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_3
        context.load_cert_chain(self.server_cert, self.server_key)
        context.verify_mode = verify
        if verify != ssl.CERT_NONE:
            context.load_verify_locations(cadata=self.laptop[0].read_text() + self.reader[0].read_text())
        server = Endpoint(context, {
            'token-laptop': ('laptop_kb', der(self.laptop[0]) if listed else None),
            'token-reader': ('reader_kb', der(self.reader[0]) if listed else None)})
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server, 'https://127.0.0.1:%d/mcp' % server.server_port

    def client(self, url, identity=None):
        return workflow.McpClient(url, 'token-laptop', timeout=10, cafile=self.server_cert, identity=identity)

    def test_the_certificate_is_presented(self):
        server, url = self.serve(ssl.CERT_REQUIRED)
        self.assertEqual(self.client(url, self.laptop).connect(), {'orient', 'db_collections'})
        self.assertEqual(set(server.presented), {der(self.laptop[0])})

    def test_without_the_arguments_no_certificate_is_sent(self):
        server, url = self.serve(ssl.CERT_OPTIONAL, listed=False)
        self.client(url).connect()
        self.assertEqual(set(server.presented), {None})

    def test_an_endpoint_that_requires_a_certificate_says_what_is_missing(self):
        _, url = self.serve(ssl.CERT_REQUIRED)
        with self.assertRaisesRegex(RuntimeError, '--client-cert-file and --client-key-file'):
            self.client(url).connect()

    def test_a_refused_certificate_is_named_as_the_reason(self):
        _, url = self.serve(ssl.CERT_REQUIRED)
        with self.assertRaisesRegex(RuntimeError, 'refused the client certificate'):
            self.client(url, self.stranger).connect()

    def test_the_workflow_report_says_what_is_missing(self):
        _, url = self.serve(ssl.CERT_REQUIRED)
        token = self.folder / 'token'
        token.write_text('token-laptop\n')
        code, out, err = run_main(workflow, [
            '--url', url, '--token-file', str(token), '--ca-file', str(self.server_cert),
            '--database', 'example_smoke', '--fixture-root', str(self.folder)])
        self.assertEqual(code, 1)
        self.assertIn('--client-cert-file', json.loads(out)['error'])
        self.assertNotIn('Traceback', out + err)

    def wall_arguments(self, url):
        argv = ['--url', url, '--ca-file', str(self.server_cert)]
        for name, pair in (('laptop', self.laptop), ('reader', self.reader)):
            token = self.folder / (name + '.token')
            token.write_text('token-%s\n' % name)
            token.chmod(0o600)
            argv += ['--client', '%s=%s_kb=%s' % (name, name, token),
                     '--client-cert-file', '%s=%s' % (name, pair[0]),
                     '--client-key-file', '%s=%s' % (name, pair[1])]
        retired = self.folder / 'retired.token'
        retired.write_text('token-old\n')
        retired.chmod(0o600)
        return argv + ['--retired-token-file', str(retired)]

    def test_each_client_presents_its_own_certificate(self):
        server, url = self.serve(ssl.CERT_REQUIRED)
        code, out, err = run_main(wall, self.wall_arguments(url))
        self.assertEqual(code, 0, out + err)
        report = json.loads(out)
        self.assertEqual(report['retired_tokens_refused'], [True])
        self.assertEqual(set(server.presented), {der(self.laptop[0]), der(self.reader[0])})
        for secret in ('token-laptop', 'token-reader', 'token-old', str(self.folder),
                       key_body(self.laptop[1]), key_body(self.reader[1])):
            self.assertNotIn(secret, out + err)

    def test_a_retired_token_that_still_lives_for_any_client_is_found(self):
        # The old token is still the reader's. With the laptop's certificate alone
        # the endpoint would answer 401, which proves nothing.
        server, url = self.serve(ssl.CERT_REQUIRED)
        server.entries['token-old'] = ('reader_kb', der(self.reader[0]))
        code, out, _ = run_main(wall, self.wall_arguments(url))
        self.assertEqual(code, 1)
        self.assertIn('retired token 1: it still connects', out)
        self.assertEqual(json.loads(out)['retired_tokens_refused'], [False])


class Alerts(unittest.TestCase):
    """Each alert that names the client certificate becomes a plain sentence."""

    def message(self, error, identity=None):
        with mock.patch.object(workflow, 'load_client_certificate'), \
                mock.patch.object(workflow.ssl, 'create_default_context'):
            client = workflow.McpClient('https://localhost/mcp', 'token', identity=identity)
        with mock.patch.object(client.opener, 'open', side_effect=error):
            try:
                client.connect()
            except (OSError, RuntimeError) as raised:
                return raised
        self.fail('no error')

    def test_alerts(self):
        for reason, identity, wanted in [
                ('TLSV13_ALERT_CERTIFICATE_REQUIRED', None, 'requires a client certificate'),
                ('TLSV1_ALERT_ACCESS_DENIED', ('c', 'k'), 'refused the client certificate'),
                ('TLSV1_ALERT_DECRYPT_ERROR', ('c', 'k'), 'refused the client certificate')]:
            for error in (ssl.SSLError(1, '[SSL: %s] alert' % reason),
                          URLError(ssl.SSLError(1, '[SSL: %s] alert' % reason))):
                with self.subTest(reason=reason, error=type(error).__name__):
                    raised = self.message(error, identity)
                    self.assertIsInstance(raised, RuntimeError)
                    self.assertIn(wanted, str(raised))

    def test_a_closed_connection_without_a_certificate_names_the_likely_cause(self):
        raised = self.message(BrokenPipeError(32, 'Broken pipe'))
        self.assertIn('--client-cert-file', str(raised))

    def test_other_errors_stay_as_they_are(self):
        for error, identity in [(URLError(ConnectionRefusedError(111, 'refused')), None),
                                (ssl.SSLCertVerificationError(1, 'CERTIFICATE_VERIFY_FAILED'), None),
                                (BrokenPipeError(32, 'Broken pipe'), ('c', 'k'))]:
            with self.subTest(error=error):
                self.assertIs(self.message(error, identity), error)


ACCOUNT = ("create_database: {'success': False, 'error': \"a client with its own database account "
           "holds one database and creates none; 'example_smoke' was not created\", "
           "'error_code': 'ACCESS_DENIED'}")
AGENT = ("create_database: {'success': False, 'error': 'Agent session cannot invoke Provisioning-tier "
         "command on this endpoint', 'error_code': 'ACCESS_DENIED'}")


class Refusing:
    def __init__(self, text):
        self.text, self.calls = text, []

    def connect(self):
        return set(workflow.REQUIRED)

    def call(self, name, arguments, expect_error=False):
        self.calls.append(name)
        raise RuntimeError(self.text)


class AccountClients(unittest.TestCase):
    """A client with its own database account stops at the first step, with the reason."""

    def test_the_workflow_check_says_why_and_writes_nothing(self):
        for text, wanted in [(ACCOUNT, 'its own database account'), (AGENT, 'provisions nothing')]:
            with self.subTest(wanted=wanted), tempfile.TemporaryDirectory() as root:
                peer = Refusing(text)
                with self.assertRaisesRegex(RuntimeError, wanted) as caught:
                    workflow.exercise(peer, 'example_smoke', Path(root), 1, {})
                self.assertIn('Check an account client', str(caught.exception))
                self.assertEqual(peer.calls, ['create_database'])
                self.assertEqual(os.listdir(root), [])

    def test_the_retrieval_check_says_to_leave_ingest_out(self):
        for text, wanted in [(ACCOUNT, 'its own database account'), (AGENT, 'provisions nothing')]:
            with self.subTest(wanted=wanted):
                peer = Refusing(text)
                with self.assertRaisesRegex(RuntimeError, wanted) as caught:
                    evaluation.ingest(peer, 'example_smoke', '/srv/corpus', 10, {})
                self.assertIn('--ingest', str(caught.exception))
                self.assertEqual(peer.calls, ['create_database'])

    def test_any_other_refusal_keeps_its_own_words(self):
        peer = Refusing('create_database: database already exists')
        with self.assertRaisesRegex(RuntimeError, '^create_database: database already exists$'):
            evaluation.ingest(peer, 'example_smoke', '/srv/corpus', 10, {})

    def test_the_words_matched_are_the_words_of_the_endpoint(self):
        source = (SCRIPTS.parent / 'crates/hades-core/src/service.rs').read_text()
        source = re.sub(r'\\\n\s*', '', source)
        self.assertIn(workflow.ACCOUNT_REFUSAL, source)
        self.assertIn('{session:?} session cannot invoke {tier:?}-tier command', source)


if __name__ == '__main__':
    unittest.main()
