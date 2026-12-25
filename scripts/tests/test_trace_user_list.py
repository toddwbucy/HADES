"""The trace fails when `hades user list` opens a database that no entry names."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location(
    'trace', Path(__file__).resolve().parents[1] / 'trace_user_list.py')
trace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trace)

MARK = '/_api/document/hades_user_mark/mark'
# A stand-in for `hades user list`. It asks the fake for each path in ASK, as root.
FAKE_HADES = '''#!/usr/bin/env python3
import base64, http.client, json, socket, sys
args = sys.argv[1:]
assert args[:2] == ['user', 'list'], args
value = lambda flag: args[args.index(flag) + 1]
password = open(value('--root-password-file')).read().strip()
auth = 'Basic ' + base64.b64encode(('root:' + password).encode()).decode()
def get(method, path):
    link = http.client.HTTPConnection('localhost')
    link.sock = socket.socket(socket.AF_UNIX)
    link.sock.connect(value('--arango-socket'))
    link.request(method, path, headers={'Authorization': auth})
    answer = link.getresponse()
    body = answer.read()
    if answer.status == 401:
        sys.exit(3)
    link.close()
    return body
for method, path in ASK:
    get(method, path)
# A walker: it reads an account's grants and opens every database they name.
for account in WALK:
    grants = json.loads(get('GET', '/_db/_system/_api/user/%s/database?full=true' % account))['result']
    for name in sorted(grants):
        if name not in ('*', '_system'):
            get('GET', '/_db/%s/_api/document/hades_user_mark/mark' % name)
sys.exit(EXIT)
'''
HONEST = [('GET', '/_db/_system/_api/user/root'),
          ('GET', '/_db/_system/_api/user/trace-a/database?full=true'),
          ('GET', '/_db/_system/_api/database'),
          ('GET', '/_db/zz_trace_own' + MARK)]

# A stand-in that writes raw bytes, for what http.client will not send.
RAW_HADES = '''#!/usr/bin/env python3
import base64, json, os, socket, subprocess, sys, time
args = sys.argv[1:]
value = lambda flag: args[args.index(flag) + 1]
password = open(value('--root-password-file')).read().strip()
AUTH = b'Authorization: Basic ' + base64.b64encode(('root:' + password).encode()) + b'\\r\\n'
def connect():
    link = socket.socket(socket.AF_UNIX)
    link.settimeout(10)
    link.connect(value('--arango-socket'))
    return link
def request(method, path, extra=b'', body=b''):
    return method + b' ' + path + b' HTTP/1.1\\r\\nHost: x\\r\\n' + AUTH + extra + b'\\r\\n' + body
def read(link, stream):
    status = int(stream.readline().split()[1])
    length = 0
    while True:
        line = stream.readline()
        if line in (b'\\r\\n', b''):
            break
        if line.lower().startswith(b'content-length:'):
            length = int(line.split()[1])
    return status, stream.read(length)
OWN = b'/_db/zz_trace_own/_api/collection'
'''


def alive(pid):
    """False for a process that is gone or only waits to be reaped."""
    try:
        stat = Path('/proc/%d/stat' % pid).read_text()
    except OSError:
        return False
    return stat.rsplit(')', 1)[1].split()[0] not in ('Z', 'X')


def end_if_alive(pid):
    """Cleanup for a test that failed. A process that is gone is left alone."""
    if alive(pid):
        os.kill(pid, signal.SIGKILL)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def program(self, text, name='hades'):
        fake = Path(self.tmp.name) / name
        fake.write_text(text)
        fake.chmod(0o700)
        return str(fake)

    def raw(self, body, timeout=20):
        """Run a stand-in made of the RAW_HADES helpers and `body`."""
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            report = trace.run(self.program(RAW_HADES + body), timeout=timeout)
        self.errors = errors.getvalue()
        return report


class Trace(Base):
    def trace(self, ask, exit_code=0, walk=()):
        fake = Path(self.tmp.name) / 'hades'
        fake.write_text(FAKE_HADES.replace('ASK', repr(ask)).replace('WALK', repr(walk)).replace('EXIT', str(exit_code)))
        fake.chmod(0o700)
        return trace.run(str(fake), timeout=20)

    def test_a_list_that_opens_only_its_own_database_passes(self):
        report = self.trace(HONEST)
        self.assertTrue(report['success'], report)
        self.assertEqual(report['databases_opened'], ['_system', 'zz_trace_own'])
        self.assertEqual((report['outside'], report['writes'], report['requests']), ([], [], 4))

    def test_a_walk_over_the_other_databases_fails(self):
        walk = HONEST + [('GET', '/_db/zz_trace_other' + MARK), ('GET', '/_db/zz_trace_plain' + MARK)]
        report = self.trace(walk)
        self.assertFalse(report['success'])
        self.assertEqual(report['outside'], ['zz_trace_other', 'zz_trace_plain'])

    def test_a_walk_over_a_grants_listing_fails(self):
        for account in ('hades', 'trace-a'):
            report = self.trace(HONEST, walk=(account,))
            self.assertFalse(report['success'], account)
            self.assertEqual(report['outside'], ['zz_trace_other', 'zz_trace_plain'], account)

    def test_every_grants_listing_names_all_four_databases(self):
        for account in ('root', 'hades', 'trace-a'):
            status, body = trace.answer('GET', '/_db/_system/_api/user/%s/database?full=true' % account, 'root')
            self.assertEqual(status, 200, account)
            self.assertLessEqual({'_system', 'zz_trace_own', 'zz_trace_other', 'zz_trace_plain'}, set(body['result']))

    def test_a_run_that_never_opens_its_own_database_proves_nothing(self):
        report = self.trace(HONEST[:3])
        self.assertFalse(report['success'])
        self.assertIs(report['own_opened'], False)

    def test_a_failed_command_and_a_write_both_fail(self):
        self.assertFalse(self.trace(HONEST, exit_code=1)['success'])
        report = self.trace(HONEST + [('DELETE', '/_db/_system/_api/database/zz_trace_other')])
        self.assertFalse(report['success'])
        self.assertEqual(report['writes'], ['DELETE /_db/_system/_api/database/zz_trace_other'])

    def test_the_fake_tells_an_owned_mark_from_an_ownerless_one_and_from_none(self):
        root = 'root'
        self.assertEqual(trace.answer('GET', '/_db/zz_trace_own' + MARK, root)[1]['owner'], 'trace-a')
        self.assertIsNone(trace.answer('GET', '/_db/zz_trace_other' + MARK, root)[1]['owner'])
        self.assertEqual(trace.answer('GET', '/_db/zz_trace_plain' + MARK, root)[0], 404)
        self.assertEqual(trace.answer('GET', '/_db/_system/_api/database', None)[0], 401)
        names = trace.answer('GET', '/_db/_system/_api/database', root)[1]['result']
        self.assertEqual(sorted(names), ['_system', 'zz_trace_other', 'zz_trace_own', 'zz_trace_plain'])

    def test_a_tolerated_request_that_the_fake_does_not_serve_fails(self):
        for path in ('/_db/zz_trace_own/_api/nothing',
                     '/_db/_system/_api/user/hades/database',
                     '/_db/_system/_api/database/user'):
            report = self.trace(HONEST + [('GET', path)])
            self.assertEqual((report['exit_code'], report['own_opened']), (0, True), path)
            self.assertEqual((report['unserved'], report['success']), (['GET ' + path], False), path)

    def test_the_child_gets_a_clean_environment(self):
        os.environ['HADES_DATABASE'] = 'must_not_leak'
        self.addCleanup(os.environ.pop, 'HADES_DATABASE')
        probe = Path(self.tmp.name) / 'hades'
        seen = Path(self.tmp.name) / 'seen.txt'
        probe.write_text('#!/bin/sh\nenv | cut -d= -f1 | sort > %s\n' % seen)
        probe.chmod(0o700)
        trace.run(str(probe), timeout=20)
        self.assertEqual([k for k in seen.read_text().split() if k not in ('PWD', 'SHLVL', '_', 'OLDPWD')],
                         ['HADES_CONFIG', 'HOME', 'PATH'])


class Judge(unittest.TestCase):
    def opened(self, path):
        return trace.judge(0, [('GET', '/_db/zz_trace_own/_api/collection', 200), ('GET', path, 200)])

    def test_an_encoded_or_absolute_path_is_read_as_its_database(self):
        for path in ('/_db/zz%5Ftrace%5Fother/_api/collection',
                     '/%5Fdb/zz_trace_other/_api/collection',
                     'http://localhost/_db/zz_trace_other/_api/collection'):
            self.assertEqual(self.opened(path)['outside'], ['zz_trace_other'], path)
        self.assertTrue(self.opened('/_db/zz%5Ftrace_own/_api/collection')['success'])
        self.assertTrue(self.opened('http://localhost/_db/zz_trace_own/_api/collection')['success'])
        self.assertTrue(self.opened('/_api/version')['success'])

    def test_a_path_with_no_clear_database_is_outside(self):
        for path in ('/_db//x', '/_db', '/_db/', '//_db/zz_trace_other/_api/collection',
                     '/_db/zz_trace_own/../zz_trace_other/_api/collection',
                     '/_db/zz_trace_own/%2E%2E/zz_trace_other',
                     '/_db%2Fzz_trace_other/_api/collection', '/x/_db/zz_trace_other',
                     '/_db/zz_trace_own/_db/zz_trace_other', '_db/zz_trace_other', '*', ''):
            report = self.opened(path)
            self.assertFalse(report['success'], path)
            self.assertEqual(report['outside'], [trace.UNREADABLE], path)

    def test_an_encoded_slash_stays_part_of_the_name(self):
        report = self.opened('/_db/zz_trace_own%2Fx/_api/collection')
        self.assertEqual(report['outside'], ['zz_trace_own/x'])

    def test_only_get_and_head_are_reads(self):
        for method in ('POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS', 'get'):
            report = trace.judge(0, [(method, '/_db/zz_trace_own/x', 200)])
            self.assertEqual(report['writes'], [method + ' /_db/zz_trace_own/x'])
            self.assertFalse(report['success'], method)
        self.assertTrue(trace.judge(0, [('HEAD', '/_db/zz_trace_own/x', 200)])['success'])

    def test_no_request_at_all_and_a_non_zero_exit_fail(self):
        self.assertFalse(trace.judge(0, [])['success'])
        for code in (-9, -1, 2):
            report = trace.judge(code, [('GET', '/_db/zz_trace_own/x', 200)])
            self.assertEqual((report['success'], report['exit_code']), (False, code))

    def test_only_a_200_on_its_own_database_shows_that_it_was_opened(self):
        for status in (401, 403, 404, None):
            report = trace.judge(0, [('GET', '/_db/zz_trace_own/x', status)])
            self.assertEqual((report['own_opened'], report['success']), (False, False), status)

    def test_a_request_with_no_answer_fails_and_a_documented_refusal_does_not(self):
        own = ('GET', '/_db/zz_trace_own/x', 200)
        report = trace.judge(0, [own, ('GET', '/_db/_system/_api/x', None)])
        self.assertEqual((report['unserved'], report['success']), (['GET /_db/_system/_api/x'], False))
        for status in (401, 403, 404):
            report = trace.judge(0, [own, ('GET', '/_db/_system/_api/x', status)])
            self.assertEqual((report['unserved'], report['success']), ([], True), status)


class Answer(unittest.TestCase):
    def status(self, path, user, method='GET'):
        return trace.answer(method, path, user)[0]

    def test_the_user_is_served_only_in_its_own_database(self):
        self.assertEqual(self.status('/_db/zz_trace_own/_api/collection', trace.USER), 200)
        for database in ('_system', 'zz_trace_other', 'zz_trace_plain'):
            self.assertIn(self.status('/_db/%s/_api/collection' % database, trace.USER), (401, 403), database)

    def test_the_grants_are_those_of_a_finished_user(self):
        def grants(account):
            path = '/_db/_system/_api/user/%s/database?full=true' % account
            result = trace.answer('GET', path, 'root')[1]['result']
            return {name: entry['permission'] for name, entry in result.items()}
        none = {'zz_trace_other': 'undefined', 'zz_trace_plain': 'undefined'}
        self.assertEqual(grants('trace-a'), {'_system': 'none', 'zz_trace_own': 'rw', **none})
        self.assertEqual(grants('hades'), {'_system': 'rw', 'zz_trace_own': 'none', **none})
        self.assertEqual(self.status('/_db/zz_trace_own/_api/collection', 'hades'), 401)

    def test_the_other_answers(self):
        root = 'root'
        self.assertEqual(self.status('/_db/_system/_api/user', root), 200)
        self.assertEqual(self.status('/_db/_system/_api/user/trace-a', root), 200)
        self.assertEqual(self.status('/_db/_system/_api/user/nobody', root), 404)
        self.assertEqual(self.status('/_db/zz_trace_own/_api/version', root), 200)
        self.assertEqual(self.status('/_api/version', root), 200)
        status, body = trace.answer('GET', '/_db/_system/_api/nothing', root)
        self.assertEqual((status, body['error'], body['code']), (404, True, 404))
        self.assertGreaterEqual(self.status('/_db/_system/_api/database', root, 'POST'), 400)

    def test_the_mark_is_in_the_form_that_hades_reads(self):
        mark = trace.answer('GET', '/_db/zz_trace_own' + MARK, 'root')[1]
        self.assertEqual(mark['format'], 'hades-user-database-v1')
        self.assertTrue(mark['setup_id'] and mark['made_at'] and mark['_rev'])


class Requests(Base):
    """What the fake records. A request that vanishes would let a run pass."""

    def test_refused_and_unknown_requests_are_counted(self):
        report = self.raw('''
link = connect()
stream = link.makefile('rb')
link.sendall(b'GET /_db/zz_trace_own/_api/collection HTTP/1.1\\r\\nHost: x\\r\\n\\r\\n')
assert read(link, stream)[0] == 401
link.sendall(request(b'GET', b'/_db/zz_trace_own/_api/nothing'))
assert read(link, stream)[0] == 404
link.sendall(request(b'GET', OWN))
assert read(link, stream)[0] == 200
''')
        self.assertFalse(report['success'], (report, self.errors))
        self.assertEqual(report['requests'], 3)
        self.assertEqual(report['unserved'], ['GET /_db/zz_trace_own/_api/nothing'])

    def test_a_lone_refused_login_on_its_own_database_proves_nothing(self):
        report = self.raw('''
link = connect()
link.sendall(b'GET ' + OWN + b' HTTP/1.1\\r\\nHost: x\\r\\n\\r\\n')
assert read(link, link.makefile('rb'))[0] == 401
''')
        self.assertEqual((report['exit_code'], report['own_opened'], report['success']), (0, False, False))

    def test_an_honest_run_with_one_refused_login_probe_passes(self):
        report = self.raw('''
link = connect()
stream = link.makefile('rb')
link.sendall(request(b'GET', OWN))
assert read(link, stream)[0] == 200
auth = base64.b64encode(b'trace-a:a-wrong-password')
link.sendall(b'GET ' + OWN + b' HTTP/1.1\\r\\nAuthorization: Basic ' + auth + b'\\r\\n\\r\\n')
assert read(link, stream)[0] == 401
''')
        self.assertTrue(report['success'], (report, self.errors))
        self.assertEqual((report['requests'], report['unserved']), (2, []))

    def test_the_password_file_of_the_user_opens_its_own_database(self):
        report = self.raw('''
secret = open(os.path.join(value('--users-dir'), 'trace-a.password')).read().strip()
link = connect()
auth = base64.b64encode(('trace-a:' + secret).encode())
link.sendall(b'GET ' + OWN + b' HTTP/1.1\\r\\nAuthorization: Basic ' + auth + b'\\r\\n\\r\\n')
assert read(link, link.makefile('rb'))[0] == 200
''')
        self.assertTrue(report['success'], (report, self.errors))

    def test_the_files_the_command_gets(self):
        report = self.raw('''
folder = os.getcwd()
mode = lambda path: os.stat(path).st_mode & 0o7777
assert os.environ['HOME'] == folder
assert mode(value('--users-dir')) == 0o750
assert mode(value('--root-password-file')) == 0o600
assert os.listdir(value('--users-dir')) == ['trace-a.password']
text = open(value('--clients-file')).read()
for part in ('clients:', 'name: trace-a', 'arango_user: trace-a', 'tier: read',
             'default_db: zz_trace_own', 'token_sha256: '):
    assert part in text, part
digest = text.split('token_sha256: ')[1].split()[0]
assert len(digest) == 64 and not set(digest) - set('0123456789abcdef')
for flag in ('--clients-file', '--users-dir', '--arango-socket', '--root-password-file'):
    assert os.path.dirname(value(flag)) == folder, flag
link = connect()
link.sendall(request(b'GET', OWN))
assert read(link, link.makefile('rb'))[0] == 200
''')
        self.assertTrue(report['success'], (report, self.errors))

    def test_the_script_sets_the_modes_that_hades_checks(self):
        # `hades user` refuses these three when group or others can write them.
        # So the modes may not rest on the umask or on what tempfile does (s36).
        make = tempfile.mkdtemp

        def loose(*args, **options):
            folder = make(*args, **options)
            os.chmod(folder, 0o777)
            return folder
        seen = Path(self.tmp.name) / 'modes'
        self.addCleanup(os.umask, os.umask(0))
        with mock.patch.object(tempfile, 'mkdtemp', loose):
            report = self.raw('''
clients = value('--clients-file')
paths = (os.path.dirname(clients), value('--users-dir'), clients)
with open(%r, 'w') as out:
    json.dump([oct(os.stat(path).st_mode & 0o7777) for path in paths], out)
''' % str(seen))
        self.assertEqual(report['exit_code'], 0, self.errors)
        self.assertEqual(json.loads(seen.read_text()), ['0o700', '0o750', '0o600'])

    def test_the_config_leaves_no_way_to_a_real_server(self):
        report = self.raw('''
folder = os.getcwd()
ro, rw = os.path.join(folder, 'ro'), os.path.join(folder, 'rw')
text = open(os.environ['HADES_CONFIG']).read()
assert text == ('database:\\n  sockets:\\n    readonly: "%s"\\n    readwrite: "%s"\\n'
                '    fallback: false\\n') % (ro, rw), text
assert not os.path.exists(ro) and not os.path.exists(rw)
assert value('--arango-socket') not in (ro, rw)
link = connect()
link.sendall(request(b'GET', OWN))
assert read(link, link.makefile('rb'))[0] == 200
''')
        self.assertTrue(report['success'], (report, self.errors))

    def test_bodies_are_read_so_the_connection_lives_on(self):
        report = self.raw('''
link = connect()
stream = link.makefile('rb')
link.sendall(request(b'POST', b'/_db/zz_trace_own/_api/collection', b'Content-Length: 6\\r\\n', b'GET /x'))
assert read(link, stream)[0] >= 400
link.sendall(request(b'PUT', b'/_db/zz_trace_own/_api/x', b'Transfer-Encoding: chunked\\r\\n',
                     b'6\\r\\nGET /y\\r\\n0\\r\\n\\r\\n'))
assert read(link, stream)[0] >= 400
link.sendall(request(b'HEAD', OWN))
assert stream.readline().split()[1] == b'200'
while stream.readline() != b'\\r\\n':
    pass
link.sendall(request(b'GET', OWN))
status, body = read(link, stream)
assert status == 200 and len(json.loads(body)['result']) == 1
''')
        self.assertEqual(self.errors, '')
        self.assertEqual(report['requests'], 4)
        self.assertEqual(report['writes'], ['POST /_db/zz_trace_own/_api/collection',
                                            'PUT /_db/zz_trace_own/_api/x'])
        self.assertEqual(report['outside'], [])

    def test_a_double_slash_is_not_tidied_away(self):
        report = self.raw('''
link = connect()
link.sendall(request(b'GET', b'//_db/zz_trace_own/_api/collection'))
read(link, link.makefile('rb'))
''')
        self.assertEqual(report['outside'], [trace.UNREADABLE])

    def test_a_request_that_cannot_be_read_fails_the_run(self):
        # These are the bytes themselves. %r below writes them into the program.
        for bad in (b'nonsense\r\n\r\n', b'\r\n', b'GET /a b HTTP/1.1\r\n\r\n',
                    # A real server may pass over a blank line and serve what follows.
                    # The trace does not guess, so the line alone fails the run.
                    b'\r\nGET /_db/zz_trace_other/_api/collection HTTP/1.1\r\n\r\n',
                    b'GET /' + b'a' * 70000 + b' HTTP/1.1\r\n\r\n',
                    b'POST /_db/zz_trace_own/x HTTP/1.1\r\nContent-Length: nine\r\n\r\n',
                    b'GET /_db/zz_trace_own/x'):
            self.assertNotIn(b'\\', bad, 'a line end that is no line end')
            report = self.raw('''
link = connect()
link.sendall(request(b'GET', OWN))
read(link, link.makefile('rb'))
bad = connect()
try:
    bad.sendall(%r)
except OSError:
    pass
bad.close()
''' % bad)
            self.assertEqual(report['requests'], 2, bad[:40])
            self.assertFalse(report['success'], bad[:40])
            self.assertEqual(report['outside'], [trace.UNREADABLE], bad[:40])
            self.assertNotIn('Traceback', self.errors)

    def test_requests_sent_without_waiting_for_an_answer_are_all_counted(self):
        report = self.raw('''
link = connect()
link.sendall(request(b'GET', OWN) * 50
             + request(b'DELETE', b'/_db/_system/_api/database/zz_trace_other'))
link.close()
''')
        self.assertEqual(report['requests'], 51)
        self.assertEqual(report['writes'], ['DELETE /_db/_system/_api/database/zz_trace_other'])
        self.assertEqual(self.errors, '')

    def test_many_connections_left_open_at_exit_are_all_counted(self):
        report = self.raw('''
links = [connect() for _ in range(20)]
for link in links:
    link.sendall(request(b'GET', OWN))
''')
        self.assertEqual(report['requests'], 20)
        self.assertEqual(self.errors, '')

    def test_a_connection_that_still_waits_at_the_end_is_counted(self):
        # The accept loop is held off, so only the end of serving() can take it.
        path = str(Path(self.tmp.name) / 's')
        with mock.patch.object(trace.Fake, 'serve_forever', lambda self, poll_interval=0: None):
            with mock.patch.object(trace.Fake, 'shutdown', lambda self: None):
                with trace.serving(path) as requests:
                    link = socket.socket(socket.AF_UNIX)
                    link.connect(path)
                    link.sendall(b'DELETE /_db/_system/_api/database/x HTTP/1.1\r\n\r\n')
                    link.close()
        self.assertEqual(requests, [('DELETE', '/_db/_system/_api/database/x', 401)])

    def test_two_connections_are_served_at_once(self):
        report = self.raw('''
first, second = connect(), connect()
second.sendall(request(b'GET', OWN))
assert read(second, second.makefile('rb'))[0] == 200
first.sendall(request(b'GET', OWN))
assert read(first, first.makefile('rb'))[0] == 200
''')
        self.assertTrue(report['success'], (report, self.errors))


class Child(Base):
    """A run that proved nothing never passes, and it leaves nothing behind."""

    def run_quiet(self, program, timeout=20):
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            report = trace.run(program, timeout=timeout)
        return report, errors.getvalue()

    def assert_gone(self, pid):
        deadline = time.monotonic() + 5
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(alive(pid), pid)

    def test_a_timeout_fails_and_ends_the_child_and_what_it_started(self):
        pids = Path(self.tmp.name) / 'pids'
        program = self.program('#!/bin/sh\nsleep 60 &\necho $$ $! > %s\nsleep 60\n' % pids)
        started = time.monotonic()
        report, errors = self.run_quiet(program, timeout=5)
        self.assertLess(time.monotonic() - started, 20)
        self.assertEqual((report['success'], report['exit_code']), (False, -1))
        self.assertIn('ran past 5 seconds', errors)
        for pid in pids.read_text().split():
            self.assert_gone(int(pid))

    def test_a_stop_signal_ends_the_child_and_removes_the_temp_folder(self):
        # The script runs as its own process, so the signal is a real one. The
        # test sends it only after the child has said that it is running.
        for signum in (signal.SIGTERM, signal.SIGHUP):
            with self.subTest(signum=signum):
                folder = Path(self.tmp.name) / ('t%d' % signum)
                folder.mkdir()
                pid = Path(self.tmp.name) / ('pid%d' % signum)
                program = self.program('#!/bin/sh\necho $$ > %s.new\nmv %s.new %s\nexec sleep 60\n'
                                       % (pid, pid, pid))
                script = subprocess.Popen(
                    [sys.executable, '-I', trace.__file__, '--hades', program],
                    env=dict(os.environ, TMPDIR=str(folder)),
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                self.addCleanup(script.communicate)
                self.addCleanup(script.kill)
                deadline = time.monotonic() + 30
                while not pid.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                child = int(pid.read_text())
                self.addCleanup(end_if_alive, child)
                script.send_signal(signum)
                out, errors = script.communicate(timeout=30)
                self.assertEqual(script.returncode, 128 + signum, errors)
                self.assertEqual(out, b'')
                self.assertIn(b'ended by signal', errors)
                self.assert_gone(child)
                self.assertEqual(list(folder.iterdir()), [])

    def test_what_a_finished_child_left_running_is_ended(self):
        pids = Path(self.tmp.name) / 'pids'
        report, _ = self.run_quiet(self.program('#!/bin/sh\nsleep 60 &\necho $! > %s\n' % pids))
        self.assertEqual(report['exit_code'], 0)
        self.assert_gone(int(pids.read_text()))

    def test_a_program_that_left_the_group_does_not_hold_the_run_open(self):
        pids = Path(self.tmp.name) / 'pids'
        started = time.monotonic()
        report = self.raw('''
link = connect()
other = subprocess.Popen(['sleep', '60'], pass_fds=[link.fileno()], start_new_session=True)
open(%r, 'w').write(str(other.pid))
''' % str(pids))
        elapsed = time.monotonic() - started
        other = int(pids.read_text())
        self.addCleanup(os.kill, other, signal.SIGKILL)
        self.assertTrue(alive(other), 'the program that left the group was not running')
        self.assertLess(elapsed, 15)
        self.assertEqual(report['requests'], 0)

    def test_a_command_that_does_not_start_fails_with_a_report(self):
        report, errors = self.run_quiet(str(Path(self.tmp.name) / 'absent'))
        self.assertEqual((report['success'], report['exit_code'], report['requests']), (False, -1, 0))
        self.assertIn('did not start', errors)

    def test_a_killed_command_fails(self):
        report, _ = self.run_quiet(self.program('#!/bin/sh\nkill -9 $$\n'))
        self.assertEqual((report['success'], report['exit_code']), (False, -9))

    def test_a_failed_command_shows_the_first_twenty_lines_of_its_errors(self):
        program = self.program('#!/bin/sh\ni=1\nwhile [ $i -le 30 ]; do echo "line $i." >&2; i=$((i+1)); done\nexit 2\n')
        report, errors = self.run_quiet(program)
        self.assertEqual(report['exit_code'], 2)
        self.assertIn('line 20.', errors)
        self.assertNotIn('line 21.', errors)

    def test_a_relative_path_to_the_command_works(self):
        self.program('#!/bin/sh\nexit 0\n')
        here = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, here)
        self.assertEqual(self.run_quiet('hades')[0]['exit_code'], 0)

    def test_nothing_is_left_when_the_run_raises(self):
        folder = Path(self.tmp.name) / 't'
        folder.mkdir()
        threads = threading.active_count()
        program = self.program('#!/bin/sh\nexit 0\n')
        with mock.patch.object(tempfile, 'tempdir', str(folder)):
            with mock.patch.object(trace, 'call', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    trace.run(program)
            self.run_quiet(program)
        self.assertEqual(list(folder.iterdir()), [])
        self.assertEqual(threading.active_count(), threads)


class Main(Base):
    def main(self, *argv):
        out, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(errors):
            try:
                code = trace.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), errors.getvalue()

    def test_a_pass_exits_0_and_writes_the_report_twice(self):
        program = self.program(FAKE_HADES.replace('ASK', repr(HONEST)).replace('WALK', '()').replace('EXIT', '0'))
        output = Path(self.tmp.name) / 'report.json'
        code, out, _ = self.main('--hades', program, '--output', str(output))
        self.assertEqual(code, 0, out)
        self.assertIs(json.loads(out)['success'], True)
        self.assertEqual(output.read_text(), out)

    def test_a_failed_trace_exits_1(self):
        code, out, _ = self.main('--hades', self.program('#!/bin/sh\nexit 0\n'))
        self.assertEqual(code, 1)
        self.assertIs(json.loads(out)['success'], False)

    def test_there_is_no_default_command(self):
        code, out, errors = self.main()
        self.assertEqual((code, out), (2, ''))
        self.assertIn('--hades', errors)

    def test_an_output_file_that_cannot_be_written_exits_2(self):
        code, _, errors = self.main('--hades', self.program('#!/bin/sh\nexit 0\n'), '--output', self.tmp.name)
        self.assertEqual(code, 2)
        self.assertIn('--output', errors)

    def test_a_setup_that_fails_exits_2_without_a_traceback(self):
        with mock.patch.object(trace, 'run', side_effect=OSError('AF_UNIX path too long')):
            code, out, errors = self.main('--hades', 'x')
        self.assertEqual((code, out), (2, ''))
        self.assertIn('cannot set up', errors)


if __name__ == '__main__':
    unittest.main()
