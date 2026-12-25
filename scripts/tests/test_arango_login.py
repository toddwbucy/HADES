"""The login helper keeps every password off the command line and out of its output."""
import base64
import contextlib
import http.server
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / 'arango_login.py'
spec = importlib.util.spec_from_file_location('arango_login', SCRIPT)
login = importlib.util.module_from_spec(spec)
spec.loader.exec_module(login)

SECRET = 'Zq"7\\kV'
FAKE_CURL = '''#!/usr/bin/env python3
import json, os, sys
out = os.environ['FAKE_CURL_DIR']
with open(out + '/argv.json', 'w') as f:
    json.dump(sys.argv[1:], f)
with open(out + '/stdin.txt', 'w') as f:
    f.write(sys.stdin.read())
with open(out + '/reply.txt', 'rb') as f:
    sys.stdout.buffer.write(f.read())
code = out + '/exit.txt'
sys.exit(int(open(code).read()) if os.path.exists(code) else 0)
'''


class OverCurl(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        fake = self.root / 'bin' / 'curl'
        fake.parent.mkdir()
        fake.write_text(FAKE_CURL)
        fake.chmod(0o700)
        self.env = dict(os.environ, FAKE_CURL_DIR=str(self.root),
                        PATH=str(fake.parent) + os.pathsep + os.environ['PATH'])
        self.secret = self.root / 'root.password'
        self.secret.write_text(SECRET + '\n')
        self.secret.chmod(0o600)

    def tearDown(self):
        self.tmp.cleanup()

    def reply(self, status, body='{}', marker=False):
        head = 'HTTP/1.1 %d Reason\r\n' % status
        if marker:
            head += 'X-Arango-Proxy: refused\r\n'
        (self.root / 'reply.txt').write_bytes((head + '\r\n' + body).encode())

    def get(self, *extra):
        return subprocess.run(
            [sys.executable, '-I', str(SCRIPT), 'get', '--user', 'root',
             '--password-file', str(self.secret), '--socket', str(self.root / 'a.sock'),
             '--path', '/_api/database', *extra],
            env=self.env, capture_output=True, text=True)

    def test_password_reaches_curl_on_stdin_and_never_in_argv(self):
        self.reply(200, '{"result": ["_system"]}')
        done = self.get()
        self.assertEqual(done.returncode, 0, done.stderr)
        argv = json.loads((self.root / 'argv.json').read_text())
        self.assertEqual(argv[0], '-q')
        self.assertEqual(argv[argv.index('-K') + 1], '-')
        self.assertFalse(any('Zq' in word for word in argv))
        self.assertEqual((self.root / 'stdin.txt').read_text(), 'user = "root:Zq\\"7\\\\kV"\n')
        self.assertEqual(json.loads(done.stdout), {'result': ['_system']})
        self.assertNotIn('Zq', done.stdout + done.stderr)

    def test_status_only_prints_the_status_and_the_proxy_marker(self):
        self.reply(403, 'no', marker=True)
        self.assertEqual(self.get('--status-only').stdout.strip(), '403 proxy-refused')

    def test_a_password_file_others_can_read_is_refused_and_not_echoed(self):
        self.secret.chmod(0o604)
        done = self.get()
        self.assertNotEqual(done.returncode, 0)
        self.assertFalse((self.root / 'argv.json').exists())
        self.assertNotIn('Zq', done.stdout + done.stderr)

    def ask(self, raw):
        (self.root / 'reply.txt').write_bytes(raw)
        with mock.patch.dict(os.environ, self.env):
            return login.request('/d.sock', 'root', SECRET, '/_api/version')

    def test_the_final_head_counts_and_a_head_line_may_end_in_lf_alone(self):
        interim = b'HTTP/1.1 100 Continue\r\nX-Arango-Proxy: refused\r\n\r\n'
        self.assertEqual(self.ask(interim + b'HTTP/1.1 200 OK\r\nA: b\r\n\r\n{}'), (200, False, '{}'))
        self.assertEqual(self.ask(b'HTTP/1.1 403 No\nx-arango-proxy: refused\n\nno\r\n\r\nmore'),
                         (403, True, 'no\r\n\r\nmore'))
        # A body that looks like a head is still a body.
        self.assertEqual(self.ask(b'HTTP/1.1 500 E\r\n\r\nHTTP/1.1 200 OK\r\n\r\n'),
                         (500, False, 'HTTP/1.1 200 OK\r\n\r\n'))
        argv = json.loads((self.root / 'argv.json').read_text())
        self.assertEqual(argv, ['-q', '-sS','-i', '-K', '-', '--unix-socket', '/d.sock', '-X', 'GET',
                                'http://localhost/_api/version'])

    def test_only_the_value_refused_is_a_proxy_refusal(self):
        self.assertEqual(self.ask(b'HTTP/1.1 502 Bad\r\nX-Arango-Proxy: upstream-unavailable\r\n\r\n'), (502, False, ''))
        self.assertEqual(self.ask(b'HTTP/1.1 403 No\r\n\r\nX-Arango-Proxy: refused\r\n'),
                         (403, False, 'X-Arango-Proxy: refused\r\n'))

    def test_an_answer_without_a_whole_head_is_an_error(self):
        for raw in (b'', b'{}', b'HTTP/1.1 200 OK\r\nA: b\r\n', b'HTTP/1.1 100 Continue\r\n\r\n', b'HTTP/1.1 2000 X\r\n\r\n'):
            with self.subTest(raw=raw), self.assertRaises(RuntimeError):
                self.ask(raw)

    def test_a_path_that_curl_would_change_is_refused(self):
        with mock.patch.dict(os.environ, self.env):
            for path in ('_api/x', '@other/x', '/a{b,c}', '/a[1-9]', '/a b', '/a#b', '/a\n', '/_db/a/../b', '/a/%2E%2e/b'):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    login.request('/d.sock', 'root', SECRET, path)
        self.assertFalse((self.root / 'argv.json').exists())

    def test_get_exits_2_with_one_line_when_curl_fails(self):
        self.reply(200)
        (self.root / 'exit.txt').write_text('7')
        done = self.get()
        self.assertEqual(done.returncode, 2)
        self.assertEqual(len(done.stderr.splitlines()), 1, done.stderr)
        self.assertNotIn('Traceback', done.stderr)
        self.assertNotIn('Zq', done.stdout + done.stderr)

    def test_an_error_never_repeats_a_password_that_curl_printed(self):
        fake = self.root / 'bin' / 'curl'
        fake.write_text('#!/usr/bin/env python3\nimport sys\nsys.stderr.write(sys.stdin.read())\nsys.exit(2)\n')
        done = self.get()
        self.assertEqual(done.returncode, 2)
        self.assertNotIn('Zq', done.stdout + done.stderr)

    def test_an_error_never_repeats_the_login_in_base64(self):
        header = base64.b64encode(('root:' + SECRET).encode()).decode()
        fake = self.root / 'bin' / 'curl'
        fake.write_text('#!/usr/bin/env python3\nimport sys\nsys.stdin.read()\n'
                        'sys.stderr.write("> Authorization: Basic %s\\n")\nsys.exit(7)\n' % header)
        with mock.patch.dict(os.environ, self.env), self.assertRaisesRegex(RuntimeError, 'exit code 7') as caught:
            login.request('/d.sock', 'root', SECRET, '/_api/version')
        self.assertNotIn(header, str(caught.exception))

    def test_the_drop_command_reads_the_list_from_the_made_file(self):
        self.reply(200)
        made = self.root / 'made'
        made.write_text('zz_s36_check_a %s\n' % ID_A)
        made.chmod(0o600)
        done = subprocess.run(
            [sys.executable, '-I', str(SCRIPT), 'drop-check-db', '--made', str(made), '--name', 'zz_s36_check_b',
             '--password-file', str(self.secret), '--socket', str(self.root / 'a.sock')],
            env=self.env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)
        self.assertIn('zz_s36_check_b', done.stderr)
        self.assertNotIn('Traceback', done.stderr)
        self.assertFalse((self.root / 'argv.json').exists())

    def test_the_wall_command_prints_rows_without_a_password_or_its_file(self):
        self.reply(200)
        out = self.root / 'wall.json'
        done = subprocess.run(
            [sys.executable, '-I', str(SCRIPT), 'wall', '--socket', 'direct=/d.sock', '--socket', 'ro=/r.sock',
             '--login', 'laptop=%s=zz_a' % self.secret, '--login', 'reader=%s=zz_b' % self.secret,
             '--output', str(out)],
            env=self.env, capture_output=True, text=True)
        # The fake peer lets everyone in, so the refusal rows fail.
        self.assertEqual(done.returncode, 1, done.stderr)
        report = json.loads(done.stdout)
        self.assertIs(report['success'], False)
        self.assertEqual(len(report['rows']), 8)
        self.assertEqual(set(report['rows'][0]),
                         {'socket', 'login', 'database', 'own', 'status', 'proxy_refused', 'ok'})
        self.assertEqual(json.loads(out.read_text()), report)
        self.assertNotIn('Zq', done.stdout + done.stderr)
        self.assertNotIn('root.password', done.stdout + done.stderr)

    def test_the_wall_command_says_why_one_login_is_not_a_pass(self):
        self.reply(200)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, self.env), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = login.main(['wall', '--socket', 'direct=/d.sock', '--login', 'laptop=%s=zz_a' % self.secret])
        self.assertEqual(code, 1)
        self.assertIs(json.loads(out.getvalue())['success'], False)
        self.assertIn('shows no wall', err.getvalue())

    def test_the_wall_command_refuses_arguments_that_would_prove_nothing(self):
        good = ['wall', '--socket', 'direct=/d.sock', '--login', 'laptop=%s=zz_a' % self.secret]
        for extra in (['--rounds', '0'], ['--socket', 'direct=/r.sock'], ['--socket', '/r.sock'],
                      ['--login', 'laptop=%s=zz_b' % self.secret], ['--login', 'reader=zz_b'],
                      ['--login', 'reader=%s=zz_b/../zz_a' % self.secret], ['--login', 'reader=%s=' % self.secret]):
            with self.subTest(extra=extra), mock.patch.dict(os.environ, self.env), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(login.main(good + extra), 1)
                self.assertNotIn('root.password', err.getvalue())
        self.assertFalse((self.root / 'argv.json').exists())


class Peer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    """A fake ArangoDB that holds one mark. It records what reached it."""
    daemon_threads = True

    def __init__(self, path, handler, raw=None):
        super().__init__(path, handler)
        # raw: {method: the bytes to answer with}. The connection stays open after
        # a whole answer, so that a DELETE that is sent does arrive.
        self.raw, self.seen, self.sent_headers, self.connections = raw or {}, [], [], 0

    def handle_error(self, request, client_address):
        # A client that hangs up early is what some tests are about.
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def setup(self):
            super().setup()
            self.server.connections += 1

        def log_message(self, *args):
            pass

        def answer(self):
            peer = self.server
            peer.seen.append((self.command, self.path))
            peer.sent_headers.append(self.headers)
            raw = peer.raw.get(self.command)
            if raw is None:
                stale = self.command == 'GET' and self.headers.get('If-Match') != '"%s"' % peer.rev
                raw = http_answer(412 if stale else 200, json.dumps({'_rev': peer.rev}).encode())
            else:
                self.close_connection = not raw.startswith(b'HTTP/1.1 ') or b'cut' in raw
            self.wfile.write(raw)

        do_GET = do_DELETE = answer


def http_answer(status, body=b'{}'):
    """A whole HTTP answer. 204 and 304 have no body, by the HTTP rules."""
    if status in (204, 304):
        return b'HTTP/1.1 %d R\r\n\r\n' % status
    return b'HTTP/1.1 %d R\r\nContent-Length: %d\r\n\r\n%s' % (status, len(body), body)


class DropPeer(Peer):
    """A fake ArangoDB with one check database, for the whole drop command."""
    class Handler(Peer.Handler):
        def answer(self):
            peer = self.server
            if self.command in peer.raw:
                return super().answer()
            peer.seen.append((self.command, self.path))
            status, body = 404, {'error': True}
            if self.path == '/_api/database':
                status, body = 200, {'error': False, 'result': ['_system'] + ([] if peer.gone else ['zz_s36_check_a'])}
            elif self.path == login.MARK_PATH % 'zz_s36_check_a':
                wanted = self.headers.get('If-Match')
                status = 412 if wanted not in (None, '"%s"' % peer.rev) else 200
                body = {'_rev': peer.rev, 'format': login.MARK_FORMAT, 'owner': None, 'setup_id': ID_A}
            elif (self.command, self.path) == ('DELETE', '/_api/database/zz_s36_check_a'):
                peer.gone, status, body = True, 200, {'error': False, 'result': True}
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        do_GET = do_DELETE = answer


class GuardedDelete(unittest.TestCase):
    """Only an exact 200 with the mark's revision lets the DELETE go (s36)."""
    REV = '_jK2abc---'
    CHECK = ('GET', '/_db/zz_s36_check_a/_api/document/hades_user_mark/mark')

    def run_against(self, rev_on_the_peer=REV, **raw):
        """Return (result or RuntimeError, the peer) for one guarded delete."""
        with tempfile.TemporaryDirectory() as tmp:
            peer = Peer(tmp + '/a.sock', Peer.Handler, raw)
            peer.rev = rev_on_the_peer
            threading.Thread(target=peer.serve_forever, daemon=True).start()
            try:
                got = login.delete_if_mark_unchanged(tmp + '/a.sock', SECRET, 'zz_s36_check_a', self.REV)
            except RuntimeError as error:
                got = error
            finally:
                peer.shutdown()
                peer.server_close()
        # `assertNotIn` on both forms: the login travels as base64.
        for form in ('Zq', base64.b64encode(('root:' + SECRET).encode()).decode()):
            self.assertNotIn(form, str(got))
        return got, peer

    def test_the_check_and_the_delete_go_over_one_connection(self):
        got, peer = self.run_against()
        self.assertEqual(got, (200, 200, True))
        self.assertEqual(peer.seen, [self.CHECK, ('DELETE', '/_api/database/zz_s36_check_a')])
        self.assertEqual(peer.connections, 1)
        check, drop = peer.sent_headers
        self.assertEqual((check['If-Match'], drop['If-Match']), ('"_jK2abc---"', None))
        for sent in (check, drop):
            self.assertEqual(base64.b64decode(sent['Authorization'].removeprefix('Basic ')).decode(), 'root:' + SECRET)

    def test_a_changed_revision_sends_no_delete(self):
        got, peer = self.run_against('_another')
        self.assertEqual(got, (412, None, False))
        self.assertEqual(peer.seen, [self.CHECK])

    def test_every_answer_but_200_to_the_check_sends_no_delete(self):
        for status in (201, 202, 204, 206, 301, 302, 304, 399, 401, 404, 407, 412, 500, 503):
            with self.subTest(status=status):
                # The body holds the right revision, so the status alone must stop it.
                got, peer = self.run_against(GET=http_answer(status, b'{"_rev": "_jK2abc---"}'))
                self.assertEqual(peer.seen, [self.CHECK])
                self.assertEqual(got, (status, None, False))

    def test_an_interim_answer_is_not_the_answer(self):
        interim = b'HTTP/1.1 100 Continue\r\n\r\n'
        got, peer = self.run_against(GET=interim + http_answer(412))
        self.assertEqual((got, peer.seen), ((412, None, False), [self.CHECK]))

    def test_no_answer_or_a_broken_one_to_the_check_sends_no_delete(self):
        good = b'{"_rev": "_jK2abc---"}'
        for raw in (b'', b'junk\r\n\r\n', b'HTTP/1.1 200 cut\r\nContent-Le',
                    b'HTTP/1.1 200 cut\r\nContent-Length: 500\r\n\r\n' + good,
                    # http.client raises a bare ValueError at a chunk with a negative size.
                    b'HTTP/1.1 200 cut\r\nTransfer-Encoding: chunked\r\n\r\n-5\r\n' + good):
            with self.subTest(raw=raw):
                got, peer = self.run_against(GET=raw)
                self.assertEqual(peer.seen, [self.CHECK])
                self.assertRegex(str(got), 'check of the mark.*Nothing was dropped')

    def test_a_200_that_the_proxy_marked_as_refused_sends_no_delete(self):
        for line in (b'X-Arango-Proxy: refused', b'x-arango-proxy:  refused ',
                     b'X-Arango-Proxy: passed\r\nX-Arango-Proxy: refused'):
            with self.subTest(line=line):
                raw = b'HTTP/1.1 200 R\r\n' + line + b'\r\nContent-Length: 22\r\n\r\n{"_rev": "_jK2abc---"}'
                got, peer = self.run_against(GET=raw)
                self.assertEqual(peer.seen, [self.CHECK])
                self.assertRegex(str(got), 'proxy refused.*Nothing was dropped')

    def test_a_peer_that_goes_silent_does_not_hold_the_drop_for_ever(self):
        self.assertEqual(login.DROP_TIMEOUT, 30)
        self.assertIn('30 seconds', login.__doc__)
        # The connection stays open in each case, so only the time limit ends the wait.
        cut_head, cut_body = b'HTTP/1.1 ', b'HTTP/1.1 200 R\r\nContent-Length: 500\r\n\r\n{'
        with mock.patch.object(login, 'DROP_TIMEOUT', 0.2):
            for raw in (cut_head, cut_body):
                with self.subTest(check=raw):
                    got, peer = self.run_against(GET=raw)
                    self.assertEqual(peer.seen, [self.CHECK])
                    self.assertRegex(str(got), 'check of the mark.*Nothing was dropped')
            got, peer = self.run_against(DELETE=cut_head)
            self.assertEqual([method for method, _ in peer.seen], ['GET', 'DELETE'])
            self.assertRegex(str(got), 'DELETE.*not known')

    def test_the_link_may_not_open_itself_again(self):
        links, real = [], login.http.client.HTTPConnection

        def keep(*args):
            links.append(real(*args))
            return links[-1]
        with mock.patch.object(login.http.client, 'HTTPConnection', keep):
            self.run_against()
        self.assertEqual([link.auto_open for link in links], [0])

    def test_a_200_without_the_revision_in_its_body_sends_no_delete(self):
        for body in (b'', b'{}', b'[]', b'null', b'no', b'\xff', b'{"_rev": null}', b'{"_rev": "_another"}',
                     b'{"_rev": "_another", "_rev": "_jK2abc---"}', b'["_jK2abc---"]'):
            with self.subTest(body=body):
                got, peer = self.run_against(GET=http_answer(200, body))
                self.assertEqual(peer.seen, [self.CHECK])
                self.assertRegex(str(got), '200.*Nothing was dropped')

    def test_a_connection_that_closes_after_the_check_gets_no_second_one(self):
        raw = b'HTTP/1.1 200 R\r\nConnection: close\r\nContent-Length: 22\r\n\r\n{"_rev": "_jK2abc---"}'
        got, peer = self.run_against(GET=raw)
        self.assertEqual((peer.seen, peer.connections), ([self.CHECK], 1))
        self.assertRegex(str(got), 'closed the connection.*Nothing was dropped')

    def test_a_delete_with_another_answer_gives_its_status(self):
        for status in (202, 401, 404, 500):
            with self.subTest(status=status):
                self.assertEqual(self.run_against(DELETE=http_answer(status))[0], (200, status, True))

    def test_a_delete_with_no_answer_is_sent_once_and_its_outcome_is_unknown(self):
        got, peer = self.run_against(DELETE=b'')
        self.assertEqual([method for method, _ in peer.seen], ['GET', 'DELETE'])
        self.assertRegex(str(got), 'DELETE.*not known')

    def test_no_socket_is_an_error_that_says_nothing_was_dropped(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, 'Nothing was dropped'):
            login.delete_if_mark_unchanged(tmp + '/none.sock', SECRET, 'zz_a', '_abc')

    def test_a_bad_name_or_revision_is_refused_before_any_connection(self):
        with mock.patch.object(login.socket, 'socket', side_effect=AssertionError('a socket was opened')):
            for name, rev in (('_system', '_abc'), ('zz_a/../_system', '_abc'), ('zz_a\n', '_abc'),
                              ('zz_a', ''), ('zz_a', 'a"\r\nX: "b'), ('zz_a', '_abc\n')):
                with self.subTest(name=name, rev=rev), self.assertRaises(ValueError):
                    login.delete_if_mark_unchanged('/d.sock', SECRET, name, rev)

    def test_a_curlrc_has_no_part_in_the_drop(self):
        for line in ('parallel', 'skip-existing'):
            with self.subTest(line=line), tempfile.TemporaryDirectory() as home:
                Path(home, '.curlrc').write_text(line + '\n')
                with mock.patch.dict(os.environ, HOME=home, CURL_HOME=home):
                    got, peer = self.run_against('_another')
                self.assertEqual((got, peer.seen), ((412, None, False), [self.CHECK]))


@unittest.skipUnless(shutil.which('curl'), 'curl is not on PATH')
class RealCurl(unittest.TestCase):
    """Every read goes through curl, so the whole command is tried with a real one."""
    def test_the_whole_drop_command_fails_when_the_delete_does(self):
        for raw, why in (({'DELETE': http_answer(500)}, 'DELETE answered 500'), ({'DELETE': b''}, 'not known')):
            with self.subTest(why=why):
                done, peer = self.drop_command(([],), raw)
                self.assertEqual((done[0].returncode, done[0].stdout), (1, ''))
                self.assertIn(why, done[0].stderr)
                self.assertEqual([method for method, _ in peer.seen].count('DELETE'), 1)

    def drop_command(self, runs, raw=None):
        """Run the drop command once for each list of extra words, against one peer."""
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in (('made', 'zz_s36_check_a %s\n' % ID_A), ('password', SECRET + '\n')):
                Path(tmp, name).write_text(text)
                Path(tmp, name).chmod(0o600)
            peer = DropPeer(tmp + '/a.sock', DropPeer.Handler, raw)
            peer.rev, peer.gone = '_jK2abc---', False
            threading.Thread(target=peer.serve_forever, daemon=True).start()
            try:
                done = [subprocess.run(
                    [sys.executable, '-I', str(SCRIPT), 'drop-check-db', '--made', tmp + '/made',
                     '--name', 'zz_s36_check_a', '--password-file', tmp + '/password', '--socket', tmp + '/a.sock', *extra],
                    capture_output=True, text=True) for extra in runs]
            finally:
                peer.shutdown()
                peer.server_close()
        return done, peer

    def test_the_whole_drop_command_works_over_real_curl(self):
        done, peer = self.drop_command((['--dry-run'], [], []))
        self.assertEqual([run.returncode for run in done], [0, 0, 0], [run.stderr for run in done])
        dry, dropped, absent = [json.loads(run.stdout) for run in done]
        self.assertEqual((dry['would_drop'], dry['dropped']), (True, False))
        self.assertEqual(dropped, {'name': 'zz_s36_check_a', 'absent': False, 'would_drop': False, 'dropped': True,
                                   'listed_after': False, 'same_connection': True})
        self.assertTrue(absent['absent'])
        self.assertEqual([method for method, _ in peer.seen].count('DELETE'), 1)


def server(grants, marked=()):
    """A `do` over a table: (user, password) -> the databases that login may read."""
    def do(socket_path, user, password, path, method='GET'):
        database = path.split('/')[2]
        if (socket_path, user, database) in marked:
            return 403, True, ''
        allowed = grants.get((user, password), ())
        return (200, False, '{}') if database in allowed else (401, False, '{}')
    return do


SOCKETS = {'direct': '/d.sock', 'ro': '/r.sock'}
LOGINS = [('a', 'pw-a', 'db_a'), ('b', 'pw-b', 'db_b')]
GOOD = {('a', 'pw-a'): ['db_a'], ('b', 'pw-b'): ['db_b']}


class Wall(unittest.TestCase):
    def test_wall_passes_only_when_each_login_reads_its_own_database_alone(self):
        rows, ok = login.wall(SOCKETS, LOGINS, rounds=2, do=server(GOOD))
        self.assertTrue(ok)
        self.assertEqual(len(rows), 16)
        self.assertEqual({row['status'] for row in rows if row['database'] == row['own']}, {200})
        self.assertNotIn('pw-a', json.dumps(rows))

    def test_wall_fails_when_a_refusal_line_answers_200(self):
        open_grant = dict(GOOD)
        open_grant[('a', 'pw-a')] = ['db_a', 'db_b']
        rows, ok = login.wall(SOCKETS, LOGINS, rounds=1, do=server(open_grant))
        self.assertFalse(ok)
        bad = {(row['login'], row['database']) for row in rows if not row['ok']}
        self.assertEqual(bad, {('a', 'db_b')})

    def test_a_wrong_password_fails_every_line_of_that_login(self):
        rows, ok = login.wall(SOCKETS, [('a', 'wrong', 'db_a'), LOGINS[1]], rounds=1, do=server(GOOD))
        self.assertFalse(ok)
        self.assertTrue(all(not row['ok'] for row in rows if row['login'] == 'a'))

    def test_a_refusal_by_the_proxy_does_not_count(self):
        rows, ok = login.wall(SOCKETS, LOGINS, rounds=1, do=server(GOOD, {('/r.sock', 'a', 'db_b')}))
        self.assertFalse(ok)

    def test_wall_refuses_a_bad_database_name_before_any_request(self):
        for name in ('', '.', '..', 'a/b', '/', 'a%2fb', '%2e%2e', 'a\n', 'a\tb', 'a\0b', 'a\x7fb'):
            asked = []

            def do(*args):
                asked.append(args)
                return 200, False, '{}'
            # The good login comes first, so a check made row by row would show.
            with self.subTest(name=name), self.assertRaises(ValueError):
                login.wall(SOCKETS, [LOGINS[0], ('b', 'pw-b', name)], do=do)
            self.assertEqual(asked, [])

    def test_two_requests_in_a_row_on_a_socket_come_from_two_logins(self):
        rows, _ = login.wall(SOCKETS, LOGINS, rounds=2, do=server(GOOD))
        self.assertEqual([(row['socket'], row['database'], row['login']) for row in rows[:5]],
                         [('direct', 'db_a', 'a'), ('direct', 'db_a', 'b'),
                          ('direct', 'db_b', 'a'), ('direct', 'db_b', 'b'), ('ro', 'db_a', 'a')])

    def test_a_wall_with_no_rows_is_not_a_pass(self):
        for sockets, logins, rounds in (({}, LOGINS, 1), (SOCKETS, [], 1), (SOCKETS, LOGINS, 0)):
            self.assertEqual(login.wall(sockets, logins, rounds=rounds, do=server(GOOD)), ([], False))

    def test_a_wall_that_tested_no_refusal_is_not_a_pass(self):
        shared = {('a', 'pw-a'): ['db_a'], ('b', 'pw-b'): ['db_a']}
        for logins in (LOGINS[:1], [LOGINS[0], ('b', 'pw-b', 'db_a')]):
            rows, ok = login.wall(SOCKETS, logins, do=server(shared))
            with self.subTest(logins=len(logins)):
                self.assertTrue(rows and all(row['ok'] for row in rows))
                self.assertFalse(ok)

    def test_only_401_and_403_count_as_a_refusal(self):
        for status, good in ((401, True), (403, True), (404, False), (500, False), (302, False)):
            def do(socket_path, user, password, path, method='GET'):
                return (200 if path.split('/')[2] == 'db_' + user else status), False, ''
            with self.subTest(status=status):
                rows, ok = login.wall(SOCKETS, LOGINS, do=do)
                self.assertIs(ok, good)
                self.assertEqual({row['ok'] for row in rows if row['database'] != row['own']}, {good})

    def test_a_login_that_fails_on_one_socket_keeps_its_rows_on_the_other(self):
        def do(socket_path, user, password, path, method='GET'):
            if (socket_path, user) == ('/r.sock', 'a'):
                return 401, False, ''
            return server(GOOD)(socket_path, user, password, path)
        rows, ok = login.wall(SOCKETS, LOGINS, do=do)
        self.assertFalse(ok)
        self.assertEqual({(row['socket'], row['login']) for row in rows if not row['ok']}, {('ro', 'a')})
        self.assertEqual([row['ok'] for row in rows if (row['socket'], row['login']) == ('ro', 'a')], [False, False])


ID_A = 'ab12' * 8
MADE = {'zz_s36_check_a': ID_A}


class Arango:
    """A `do` and a `delete` over one database with a mark. Both record their calls."""
    def __init__(self, name='zz_s36_check_a', owner=None, setup_id=ID_A, mark_status=200,
                 fmt='hades-user-database-v1', delete_result=(200, 200, True), gone_after=True, listings=()):
        self.name, self.calls, self.deleted = name, [], False
        self.mark = {'_rev': '_jK2abc---', 'format': fmt, 'owner': owner, 'setup_id': setup_id}
        self.mark_status, self.delete_result, self.gone_after = mark_status, delete_result, gone_after
        self.listings = list(listings)   # forced answers to the listing, in order. None means the true one.

    def do(self, socket_path, user, password, path, method='GET'):
        self.calls.append((method, path))
        if path == '/_api/database':
            forced = self.listings.pop(0) if self.listings else None
            if forced is not None:
                return forced[0], False, forced[1]
            listed = [] if self.deleted and self.gone_after else [self.name]
            return 200, False, json.dumps({'error': False, 'code': 200, 'result': ['_system'] + listed})
        if path == login.MARK_PATH % self.name:
            return self.mark_status, False, json.dumps(self.mark if self.mark_status == 200 else {})
        return 404, False, '{}'

    def delete(self, socket_path, password, name, rev):
        self.calls.append(('GUARDED-DELETE', name, rev))
        self.deleted = self.delete_result[1] == 200
        return self.delete_result

    def drop(self, name=None, made=MADE, dry_run=False):
        return login.drop_check_db('/d.sock', 'pw', self.name if name is None else name, made, dry_run=dry_run,
                                   do=self.do, delete=self.delete)


class Drop(unittest.TestCase):
    def test_a_name_outside_the_pattern_or_off_the_list_is_refused_before_any_request(self):
        peer = Arango()
        # The last two match the pattern. They are refused because the list does not hold them.
        for name in ('laptop_kb', '_system', 'zz_', 'zz_A', 'zz_a/../_system', '', 'zz_s36_check_b', 'zz_other_step'):
            with self.assertRaises(ValueError):
                peer.drop(name)
        # On the list, and outside the pattern: the list alone is not enough.
        with self.assertRaises(ValueError):
            peer.drop('laptop_kb', made={'laptop_kb': ID_A})
        self.assertEqual(peer.calls, [])

    def test_drop_checks_the_mark_then_deletes_then_confirms_absence(self):
        peer = Arango()
        report = peer.drop()
        self.assertEqual((report['dropped'], report['listed_after'], report['same_connection']), (True, False, True))
        self.assertEqual(peer.calls, [('GET', '/_api/database'),
                                      ('GET', '/_db/zz_s36_check_a/_api/document/hades_user_mark/mark'),
                                      ('GUARDED-DELETE', 'zz_s36_check_a', '_jK2abc---'),
                                      ('GET', '/_api/database')])

    def test_drop_refuses_an_owner_another_setup_id_another_format_and_no_mark(self):
        for peer in (Arango(owner='laptop'), Arango(setup_id='cd34' * 8),
                     Arango(fmt='something-else'), Arango(mark_status=404)):
            with self.assertRaises(RuntimeError):
                peer.drop()
            self.assertNotIn('GUARDED-DELETE', [call[0] for call in peer.calls])

    def test_a_dry_run_checks_everything_and_deletes_nothing(self):
        peer = Arango()
        report = peer.drop(dry_run=True)
        self.assertEqual((report['would_drop'], report['dropped']), (True, False))
        self.assertNotIn('GUARDED-DELETE', [call[0] for call in peer.calls])

    def test_drop_stops_when_the_mark_changed_before_the_delete(self):
        peer = Arango(delete_result=(412, None, False))
        with self.assertRaises(RuntimeError):
            peer.drop()
        self.assertFalse(peer.deleted)

    def test_a_listing_that_fails_is_never_read_as_absent_or_as_gone(self):
        # Before the drop: a 500, an error body and a body with no list are failed steps, not "absent".
        for answer in ((500, '{}'), (200, '{"error": true, "code": 500}'), (200, '{"error": false, "result": null}')):
            peer = Arango(listings=[answer])
            with self.assertRaises(RuntimeError):
                peer.drop()
            self.assertEqual(peer.calls, [('GET', '/_api/database')])
        # After the drop: a failed listing is an error that says what is known.
        peer = Arango(listings=[None, (503, '{}')])
        with self.assertRaisesRegex(RuntimeError, 'dropped'):
            peer.drop()
        self.assertTrue(peer.deleted)

    def test_drop_of_an_absent_database_reports_absent(self):
        peer = Arango(listings=[(200, '{"error": false, "result": ["_system"]}')])
        self.assertIs(peer.drop()['absent'], True)
        self.assertEqual(peer.calls, [('GET', '/_api/database')])

    def command(self, peer, *extra):
        """The drop command as the operator runs it, over the fake server."""
        real = login.drop_check_db

        def over_peer(socket_path, password, name, made, dry_run=False):
            return real(socket_path, password, name, made, dry_run=dry_run, do=peer.do, delete=peer.delete)
        with tempfile.TemporaryDirectory() as tmp:
            for name, text in (('made', 'zz_s36_check_a %s\n' % ID_A), ('password', 'pw-fake\n')):
                Path(tmp, name).write_text(text)
                Path(tmp, name).chmod(0o600)
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(login, 'drop_check_db', over_peer), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = login.main(['drop-check-db', '--made', tmp + '/made', '--name', 'zz_s36_check_a',
                                   '--password-file', tmp + '/password', *extra])
        self.assertNotIn('pw-fake', out.getvalue() + err.getvalue())
        return code, out.getvalue(), err.getvalue()

    def test_drop_fails_when_the_database_is_still_listed(self):
        code, out, _ = self.command(Arango(gone_after=False))
        self.assertEqual(code, 1)
        self.assertIs(json.loads(out)['listed_after'], True)
        self.assertEqual(self.command(Arango())[0], 0)

    def test_a_failed_step_prints_one_line_with_the_status_and_exits_1(self):
        code, out, err = self.command(Arango(mark_status=404))
        self.assertEqual((code, out), (1, ''))
        self.assertEqual(len(err.splitlines()), 1)
        self.assertIn('404', err)

    def test_a_malformed_listing_is_a_failed_step(self):
        for body in ('', 'no', '[]', 'null', '"_system"', '{"result": []}', '{"error": 0, "result": []}',
                     '{"error": null, "result": []}', '{"error": false}', '{"error": false, "result": {}}',
                     '{"error": false, "result": "_system"}', '{"error": false, "result": ["_system", 1]}',
                     '{"error": true, "error": false, "result": []}'):
            peer = Arango(listings=[(200, body)])
            with self.subTest(body=body), self.assertRaises(RuntimeError):
                peer.drop()
            self.assertEqual(len(peer.calls), 1)
            # The same answer after the DELETE never counts as gone.
            peer = Arango(listings=[None, (200, body)])
            with self.subTest(after=body), self.assertRaisesRegex(RuntimeError, 'not confirmed'):
                peer.drop()

    def test_a_malformed_mark_is_a_failed_step(self):
        good = Arango().mark
        marks = [[], None, 'mark', {}, [good], dict(good, error=True)]
        marks += [dict(good, owner=value) for value in ('', False, 0, [], {})]
        marks += [dict(good, setup_id=value) for value in (None, 1, True, [ID_A], ID_A.upper(), ID_A + '\n', ID_A[:8])]
        marks += [dict(good, _rev=value) for value in (None, '', 5, 'a b', 'a"', 'a\n', 'a' * 65)]
        marks += [{key: value for key, value in good.items() if key != gone} for gone in ('format', 'setup_id', '_rev')]
        for mark in marks:
            peer = Arango()
            peer.mark = mark
            with self.subTest(mark=mark), self.assertRaises(RuntimeError):
                peer.drop()
            self.assertNotIn('GUARDED-DELETE', [call[0] for call in peer.calls])

    def test_a_refused_marker_beside_a_200_is_a_failed_step(self):
        for marked in ('/_api/database', login.MARK_PATH % 'zz_s36_check_a'):
            peer = Arango()

            def do(socket_path, user, password, path, method='GET'):
                status, _, body = peer.do(socket_path, user, password, path, method)
                return status, path == marked, body
            with self.subTest(marked=marked), self.assertRaisesRegex(RuntimeError, 'proxy refused'):
                login.drop_check_db('/d.sock', 'pw', peer.name, MADE, do=do, delete=peer.delete)
            self.assertNotIn('GUARDED-DELETE', [call[0] for call in peer.calls])

    def test_a_mark_with_no_owner_key_can_be_dropped(self):
        peer = Arango()
        del peer.mark['owner']
        self.assertIs(peer.drop()['dropped'], True)

    def test_a_mark_that_names_its_owner_twice_is_refused(self):
        peer = Arango()
        body = json.dumps(peer.mark)[:-1].replace('"owner": null', '"owner": "laptop"') + ', "owner": null}'

        def do(socket_path, user, password, path, method='GET'):
            return (200, False, body) if 'mark' in path else peer.do(socket_path, user, password, path)
        with self.assertRaises(RuntimeError):
            login.drop_check_db('/d.sock', 'pw', peer.name, MADE, do=do, delete=peer.delete)
        self.assertFalse(peer.deleted)

    def test_only_two_answers_of_200_count_as_a_drop(self):
        for result in ((404, None, False), (200, None, False), (200, 403, True), (200, 202, True), (302, 200, True)):
            with self.subTest(result=result), self.assertRaisesRegex(RuntimeError, str(result[1] or result[0])):
                Arango(delete_result=result).drop()

    def test_a_stopped_delete_says_that_nothing_was_dropped(self):
        for status, why in ((412, 'mark changed'), (404, 'second check')):
            with self.subTest(status=status), self.assertRaisesRegex(RuntimeError, '%d.*%s.*Nothing was dropped' % (status, why)):
                Arango(delete_result=(status, None, False)).drop()

    def test_a_failure_in_the_guarded_delete_names_its_step_and_adds_no_outcome(self):
        # Only the guarded delete knows whether the DELETE was sent, so its words stand.
        peer = Arango()
        with self.assertRaises(RuntimeError) as caught:
            login.drop_check_db('/d.sock', 'pw', peer.name, MADE, do=peer.do,
                                delete=mock.Mock(side_effect=RuntimeError('Nothing was dropped.')))
        self.assertEqual(str(caught.exception), 'Step "drop zz_s36_check_a" failed: Nothing was dropped.')

    def test_a_curl_failure_names_its_step(self):
        with self.assertRaisesRegex(RuntimeError, 'list the databases'):
            login.drop_check_db('/d.sock', 'pw', 'zz_s36_check_a', MADE,
                                do=mock.Mock(side_effect=RuntimeError('curl failed')), delete=None)


class Encoding(unittest.TestCase):
    """A name goes into a request path encoded, whatever the name check lets through (s36).

    Today that check admits only names that encoding does not change. So these
    tests open the check, to see that the second guard is there."""
    ODD = 'a/../b%2f?c#d e'
    ENCODED = 'a%2F..%2Fb%252f%3Fc%23d%20e'

    def setUp(self):
        for check in ('DATABASE', 'CHECK_DB'):
            opened = mock.patch.object(login, check, re.compile('.+'))
            opened.start()
            self.addCleanup(opened.stop)

    def test_the_wall_encodes_the_database(self):
        paths = []

        def do(socket_path, user, password, path, method='GET'):
            paths.append(path)
            return 200, False, '{}'
        login.wall({'direct': '/d.sock'}, [('a', 'pw-a', self.ODD)], do=do)
        self.assertEqual(paths, ['/_db/%s/_api/collection' % self.ENCODED])

    def test_the_mark_of_a_record_and_of_a_drop_is_read_at_the_encoded_name(self):
        mark = '/_db/%s/_api/document/hades_user_mark/mark' % self.ENCODED
        peer = Arango(name=self.ODD)
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            login.record_check_db('/d.sock', 'pw', tmp + '/made', self.ODD, 's36-check-a', do=peer.do)
        self.assertEqual(peer.calls, [('GET', mark)])
        peer = Arango(name=self.ODD)
        with self.assertRaises(RuntimeError):
            peer.drop(made={self.ODD: ID_A})
        self.assertEqual(peer.calls, [('GET', '/_api/database'), ('GET', mark)])

    def test_the_guarded_delete_encodes_the_name_in_both_urls(self):
        with tempfile.TemporaryDirectory() as tmp:
            peer = Peer(tmp + '/a.sock', Peer.Handler)
            peer.rev = '_abc'
            threading.Thread(target=peer.serve_forever, daemon=True).start()
            try:
                login.delete_if_mark_unchanged(tmp + '/a.sock', SECRET, self.ODD, '_abc')
            finally:
                peer.shutdown()
                peer.server_close()
        self.assertEqual(peer.seen, [('GET', '/_db/%s/_api/document/hades_user_mark/mark' % self.ENCODED),
                                     ('DELETE', '/_api/database/%s' % self.ENCODED)])


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.made = Path(self.tmp.name) / 'made'

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, raw, mode=0o600):
        self.made.write_bytes(raw)
        self.made.chmod(mode)
        return str(self.made)

    def record(self, peer, owner='s36-check-a'):
        return login.record_check_db('/d.sock', 'pw', str(self.made), peer.name, owner, do=peer.do)

    def test_one_trailing_newline_is_removed_and_an_inner_newline_is_refused(self):
        self.assertEqual(login.read_password(self.write(b'pw\n')), 'pw')
        with self.assertRaises(ValueError):
            login.read_password(self.write(b'p\nw\n'))

    def test_a_password_that_curl_cannot_carry_is_refused_without_repeating_it(self):
        for raw in (b'', b'\n', b'Zq\n\n', b'Zq\r\n', b'Zq\0x\n', b'Zq\xff\n'):
            with self.subTest(raw=raw), self.assertRaises(ValueError) as caught:
                login.read_password(self.write(raw))
            self.assertNotIn('Zq', repr(caught.exception))
            self.assertIsNone(caught.exception.__cause__)

    def test_a_user_name_cannot_add_a_config_line_or_move_the_colon(self):
        for user in ('', 'a:b', 'a\nurl = "x"', 'a\r', 'a\udcff'):
            with self.subTest(user=user), self.assertRaises(ValueError):
                login.curl_config(user, 'pw')

    def test_read_made_refuses_a_bad_line_a_bad_name_a_double_and_a_writable_file(self):
        line = b'zz_s36_check_a ' + ID_A.encode() + b'\n'
        self.assertEqual(login.read_made(self.write(line + b'zz_b 0123abcd\n')), dict(MADE, zz_b='0123abcd'))
        for raw, mode in ((b'zz_s36_check_a\n', 0o600), (b'laptop_kb ' + ID_A.encode() + b'\n', 0o600),
                          (line + line, 0o600), (line, 0o620), (line, 0o602)):
            with self.subTest(raw=raw, mode=mode), self.assertRaises(ValueError):
                login.read_made(self.write(raw, mode))

    def test_read_made_refuses_odd_spacing_and_odd_ids(self):
        name, setup = b'zz_s36_check_a', ID_A.encode()
        for raw in (b' ' + name + b' ' + setup + b'\n', name + b'  ' + setup + b'\n', name + b'\t' + setup + b'\n',
                    name + b' ' + setup + b' \n', name + b' ' + setup + b'\r\n', name + b' ' + setup + b'\n\n',
                    b'\n' + name + b' ' + setup + b'\n', name + b' ' + setup + b' x\n', name + b' AB12AB12\n',
                    name + b' ab12\n', b'zz_a/../_system ' + setup + b'\n', b'zz_\xc3\xa9 ' + setup + b'\n',
                    name + b' ' + setup + b'\x0bzz_b ' + setup + b'\n'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                login.read_made(self.write(raw))

    def test_record_adds_the_name_and_setup_id_once(self):
        peer = Arango(owner='s36-check-a')
        self.assertEqual(self.record(peer), {'name': 'zz_s36_check_a', 'setup_id': ID_A, 'recorded': True})
        self.assertEqual(self.record(peer), {'name': 'zz_s36_check_a', 'setup_id': ID_A, 'recorded': False})
        self.assertEqual(self.made.read_text(), 'zz_s36_check_a %s\n' % ID_A)
        self.assertEqual(self.made.stat().st_mode & 0o777, 0o600)

    def test_record_keeps_lines_apart_when_the_last_newline_is_missing(self):
        self.write(b'zz_b 0123abcd')
        self.record(Arango(owner='s36-check-a'))
        self.assertEqual(login.read_made(str(self.made)), dict(MADE, zz_b='0123abcd'))

    def test_record_refuses_a_mark_with_another_owner_and_a_missing_mark(self):
        for peer in (Arango(owner='laptop'), Arango(owner='s36-check-a', mark_status=404), Arango(owner=None),
                     Arango(owner='s36-check-a', fmt='other'), Arango(owner='s36-check-a', setup_id='AB12AB12')):
            with self.assertRaises(RuntimeError):
                self.record(peer)
            self.assertFalse(self.made.exists())

    def test_record_refuses_a_second_setup_id_for_a_listed_name(self):
        before = b'zz_s36_check_a ' + b'cd34' * 8 + b'\n'
        self.write(before)
        with self.assertRaises(RuntimeError):
            self.record(Arango(owner='s36-check-a'))
        self.assertEqual(self.made.read_bytes(), before)

    def test_record_refuses_a_name_outside_the_pattern_before_any_request(self):
        for name in ('laptop_kb', '_system', 'zz_a/../_system', 'zz_a\n'):
            peer = Arango(name=name, owner='s36-check-a')
            with self.assertRaises(ValueError):
                self.record(peer)
            self.assertEqual(peer.calls, [])
        self.assertFalse(self.made.exists())


if __name__ == '__main__':
    unittest.main()
