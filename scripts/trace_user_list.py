#!/usr/bin/env python3
"""Show which databases `hades user list` opens (s36).

`hades user list` once read a mark in every database, as the ArangoDB root
account. It must now open only the databases that a clients file entry names.
This script proves that on a built binary. It needs no ArangoDB.

It serves a fake ArangoDB on a Unix socket in a temp folder. It runs
`hades user list` against the fake and reports what the command asked for.
Every name and password in it is made up.

The exit code is 0 for a pass, 1 for a failed trace and 2 for a bad argument
or a run that could not be set up. A run ended by SIGTERM or SIGHUP exits
with 128 plus the signal number.
"""
import argparse
import base64
import contextlib
import http.server
import json
import os
from pathlib import Path
import select
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
from urllib.parse import parse_qs, unquote

OWN = 'zz_trace_own'                              # the one database the made-up clients file names
OTHERS = ('zz_trace_other', 'zz_trace_plain')     # two that no entry names
USER = 'trace-a'
SERVICE = 'hades'
DATABASES = ('_system', OWN) + OTHERS
PASSWORDS = {'root': 'made-up-root-password', USER: 'made-up-user-password'}
TOKEN_HASH = 'ab' * 32
# The owner of each mark. A database that is not here has no mark.
MARKS = {OWN: USER, OTHERS[0]: None}
# What a finished user holds. Every other pair is 'undefined'.
GRANTS = {(USER, OWN): 'rw', (USER, '_system'): 'none',
          (SERVICE, '_system'): 'rw', (SERVICE, OWN): 'none'}
# Stands for a database that a request does not clearly name (s36).
UNREADABLE = '(unreadable)'
# Recorded for a request the fake cannot parse. It is not a read, so it fails.
BROKEN = ('UNREADABLE', UNREADABLE, 400)
# The message of the 404 for a request that the fake has no answer for. A
# command can take that 404 for "nothing there" and exit 0, so it fails (s36).
NO_ANSWER = 'unknown path'
MAX_BODY = 1 << 20


def split_path(path):
    """(database, the parts after it) for a request path, or (None, []).

    None means the path does not clearly name one database. A server may tidy
    such a path in its own way, so the trace does not guess (s36)."""
    if not path.startswith('/'):
        scheme, separator, rest = path.partition('://')
        if not separator or scheme.lower() not in ('http', 'https'):
            return None, []
        path = '/' + rest.partition('/')[2]
    path = path.split('?', 1)[0].split('#', 1)[0]
    # Split first and decode after. An encoded slash stays part of a name.
    parts = [unquote(part) for part in path.split('/')][1:]
    pieces = '/'.join(parts).split('/')
    if '.' in pieces or '..' in pieces:
        return None, []
    if parts[0] == '_db':
        if len(parts) < 2 or not parts[1] or '_db' in '/'.join(parts[2:]).split('/'):
            return None, []
        return parts[1], parts[2:]
    if not parts[0] or '_db' in pieces:
        return None, []
    return '_system', parts


def _error(status, number, message):
    return status, {'error': True, 'code': status, 'errorNum': number, 'errorMessage': message}


def _ok(body):
    return 200, dict(body, error=False, code=200)


def _account(name):
    return {'user': name, 'active': True, 'extra': {}}


def answer(method, path, user):
    """The fake ArangoDB's answer to one request, as (status, dict). user is
    the account whose password the request carried, or None when it carried
    no login or a wrong password."""
    database, parts = split_path(path)
    accounts = ('root', SERVICE, USER)
    if user not in accounts:
        return _error(401, 401, 'not authorized')
    if user != 'root':
        served = OWN if user == USER else '_system'
        if database != served:
            return _error(401, 401, 'not authorized')
    if method not in ('GET', 'HEAD'):
        return _error(405, 405, 'the fake changes nothing')
    if database not in DATABASES:
        return _error(404, 1228, 'database not found')
    if parts[:1] != ['_api']:
        return _error(404, 404, NO_ANSWER)
    api = [part for part in parts[1:] if part]
    if api == ['version']:
        return _ok({'server': 'arango', 'version': '3.12.0', 'license': 'community'})
    if api == ['database']:
        if database != '_system':
            return _error(403, 1230, 'only allowed in the _system database')
        return _ok({'result': list(DATABASES)})
    if api == ['collection']:
        names = ['hades_user_mark'] if database in MARKS else []
        return _ok({'result': [{'name': name, 'type': 2, 'isSystem': False} for name in names]})
    if api == ['document', 'hades_user_mark', 'mark']:
        if database not in MARKS:
            return _error(404, 1203, 'collection or view not found')
        # The fields that HADES writes, so that its strict reader takes it.
        return _ok({'_key': 'mark', '_id': 'hades_user_mark/mark', '_rev': '1',
                    'format': 'hades-user-database-v1',
                    'made_by': 'hades user add', 'setup_id': 'cd' * 16, 'owner': MARKS[database],
                    'made_at': '2000-01-01T00:00:00Z'})
    if api[:1] == ['user']:
        return _user_answer(path, api[1:], user)
    return _error(404, 404, NO_ANSWER)


def _user_answer(path, rest, user):
    """The answers below _api/user. An account that is not root reads only itself."""
    if user != 'root' and rest[:1] != [user]:
        return _error(403, 11, 'forbidden')
    if not rest:
        return _ok({'result': [_account(name) for name in ('root', SERVICE, USER)]})
    name = rest[0]
    if name not in ('root', SERVICE, USER):
        return _error(404, 1703, 'user not found')
    if len(rest) == 1:
        return _ok(_account(name))
    full = parse_qs(path.partition('?')[2]).get('full') == ['true']
    if rest[1:] != ['database'] or not full:
        return _error(404, 404, NO_ANSWER)
    # All four databases, held or not, as ArangoDB answers. A command that
    # opens what such a listing names is caught by this (s36).
    result = {}
    for database in DATABASES:
        grant = 'rw' if name == 'root' else GRANTS.get((name, database), 'undefined')
        result[database] = {'permission': grant, 'collections': {'*': 'undefined'}}
    return _ok({'result': result})


def judge(exit_code, requests):
    """The report dict for a finished run.

    requests: [(method, path, status)]. status is the HTTP status the fake
    answered with, or None when the fake has no answer for the request."""
    names = [split_path(path)[0] for _, path, _ in requests]
    opened = sorted({UNREADABLE if name is None else name for name in names})
    outside = [name for name in opened if name not in ('_system', OWN)]
    writes = ['%s %s' % (method, path) for method, path, _ in requests if method not in ('GET', 'HEAD')]
    unserved = ['%s %s' % (method, path) for method, path, status in requests if status is None]
    # A refused or missing read shows nothing. Only a served one counts (s36).
    own_opened = any(name == OWN and status == 200
                     for name, (_, _, status) in zip(names, requests))
    return {'success': exit_code == 0 and not outside and own_opened and not writes and not unserved,
            'exit_code': exit_code, 'requests': len(requests), 'databases_opened': opened,
            'outside': outside, 'own_opened': own_opened, 'writes': writes, 'unserved': unserved}


def proven_user(header):
    """The account whose password the Authorization header carries, or None."""
    kind, _, value = (header or '').partition(' ')
    if kind.lower() != 'basic':
        return None
    try:
        name, _, password = base64.b64decode(value.strip(), validate=True).decode().partition(':')
    except ValueError:
        return None
    return name if name in PASSWORDS and PASSWORDS[name] == password else None


class Handler(http.server.BaseHTTPRequestHandler):
    """One connection. http.server parses, and this class records and answers."""
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def handle_one_request(self):
        # Every request that arrives is recorded once, also one that cannot be
        # parsed or whose sender left. A lost request could hide a walk (s36).
        try:
            self.raw_requestline = self.rfile.readline(65537)
        except OSError:
            self.raw_requestline = b''
        if not self.raw_requestline:
            self.close_connection = True
            return
        entry = BROKEN
        try:
            if (len(self.raw_requestline) <= 65536 and self.raw_requestline.endswith(b'\n')
                    and self.parse_request() and self.read_body()):
                # The path as it was sent. parse_request tidies a leading '//'.
                entry = (self.command, self.raw_requestline.decode('iso-8859-1').split()[1])
        except OSError:
            pass
        if entry == BROKEN:
            self.server.requests.append(BROKEN)
            self.close_connection = True
            return
        status, body = answer(entry[0], entry[1], proven_user(self.headers.get('Authorization')))
        # Recorded before it is sent, with what was answered.
        self.server.requests.append(
            entry + (None if body.get('errorMessage') == NO_ANSWER else status,))
        encoded = json.dumps(body).encode()
        head = 'HTTP/1.1 %d X\r\nContent-Type: application/json\r\nContent-Length: %d\r\n%s\r\n' % (
            status, len(encoded), 'Connection: close\r\n' if self.close_connection else '')
        # A sender that does not wait for the answer may have more requests
        # queued. Keep reading them.
        with contextlib.suppress(OSError):
            self.connection.sendall(head.encode() + (b'' if entry[0] == 'HEAD' else encoded))

    def read_body(self):
        """Take the body off the connection, so the next request starts clean."""
        try:
            encoding = self.headers.get('Transfer-Encoding')
            if encoding is None:
                length = int(self.headers.get('Content-Length', 0))
                return 0 <= length <= MAX_BODY and len(self.rfile.read(length)) == length
            if encoding.strip().lower() != 'chunked':
                return False
            total = 0
            while True:
                size = int(self.rfile.readline(1024).split(b';')[0], 16)
                if size == 0:
                    break
                total += size
                if size < 0 or total > MAX_BODY or len(self.rfile.read(size)) != size:
                    return False
                self.rfile.readline(1024)
            while self.rfile.readline(65537) not in (b'\r\n', b'\n', b''):
                pass
            return True
        except ValueError:
            return False


class Fake(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    request_queue_size = 64
    timeout = 0  # for handle_request: take what waits, do not wait for more

    def __init__(self, path):
        super().__init__(path, Handler)
        self.requests = []
        self.links = []

    def get_request(self):
        link, address = super().get_request()
        self.links.append(link)
        return link, address

    def handle_error(self, request, client_address):
        # A client that drops its connection is no fault. Anything else may
        # have lost a request, so it fails the run.
        error = sys.exc_info()[1]
        if not isinstance(error, OSError):
            self.requests.append(BROKEN)
            print('error: the fake failed (%s)' % type(error).__name__, file=sys.stderr)


@contextlib.contextmanager
def serving(path):
    """Run the fake on `path`. Yields the list of requests. It is complete once
    the block is left."""
    fake = Fake(path)
    thread = threading.Thread(target=fake.serve_forever, kwargs={'poll_interval': 0.05})
    try:
        thread.start()
        yield fake.requests
    finally:
        if thread.ident is not None:
            fake.shutdown()
            thread.join()
        # A command can send and exit at once. Take the connections that still
        # wait, so their requests are counted.
        while select.select([fake.socket], [], [], 0)[0]:
            fake.handle_request()
        # Read what has arrived, then end. This also ends a connection that a
        # program outside the child's group still holds.
        for link in fake.links:
            with contextlib.suppress(OSError):
                link.shutdown(socket.SHUT_RD)
        fake.server_close()  # waits for every connection thread


def call(argv, folder, environment, errors, timeout):
    """Run the command and return its exit code. -1 when it did not start or
    ran too long. Nothing it started is left running."""
    with open(errors, 'wb') as log:
        try:
            child = subprocess.Popen(argv, cwd=folder, env=environment, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=log, start_new_session=True)
        except OSError as error:
            print('error: the command did not start (%s)' % type(error).__name__, file=sys.stderr)
            return -1
        try:
            return child.wait(timeout)
        except subprocess.TimeoutExpired:
            print('error: the command ran past %s seconds and was ended' % timeout, file=sys.stderr)
            return -1
        finally:
            # The whole group, so that nothing the command started stays.
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def show_errors(path):
    """The first twenty lines the command wrote to standard error, as ASCII."""
    with open(path, 'rb') as log:
        lines = log.read(65536).decode('ascii', 'replace').split('\n')[:20]
    for line in lines:
        text = ''.join(char if ' ' <= char <= '~' else '?' for char in line.rstrip('\r'))
        if text:
            print('command: ' + text, file=sys.stderr)


def _write(path, text, mode):
    path.write_text(text)
    path.chmod(mode)  # not left to the umask: hades checks these modes


class Stopped(BaseException):
    """A stop signal. Not an Exception, so that no handler takes it for a fault."""

    def __init__(self, signum):
        super().__init__(signum)
        self.signum = signum


@contextlib.contextmanager
def stop_signals():
    """Turn SIGTERM and SIGHUP into Stopped, so that every `finally` runs.

    Without this the temp folder stays. The child also stays, because it is in
    its own session and the signal does not reach it (s36)."""
    signals = (signal.SIGTERM, signal.SIGHUP)

    def stop(signum, frame):
        for each in signals:  # a second signal must not cut the cleanup short
            signal.signal(each, signal.SIG_IGN)
        raise Stopped(signum)

    before = {each: signal.signal(each, stop) for each in signals}
    try:
        yield
    finally:
        for each, handler in before.items():
            signal.signal(each, handler)


def run(hades, timeout=60):
    """Make the temp folder, serve the fake on a Unix socket in it, run
    `hades user list` against it, and return judge()'s report."""
    # The child runs in the temp folder, so a relative path must be made whole.
    hades = os.path.abspath(hades)
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        # hades refuses a clients file whose folder others can write. So this
        # mode is set here too, and not left to tempfile (s36).
        folder.chmod(0o700)
        # Short names: the path of a Unix socket holds about 100 characters.
        sock, config, clients, users, root, errors = (
            folder / short for short in ('a', 'hades.yaml', 'clients.yaml', 'users', 'root.pw', 'err'))
        # A call that goes through the config and not through --arango-socket
        # must fail. These two sockets do not exist, and `fallback: false` stops
        # HADES from looking for a real server in other places (s36).
        _write(config, 'database:\n  sockets:\n    readonly: %s\n    readwrite: %s\n    fallback: false\n'
                       % (json.dumps(str(folder / 'ro')), json.dumps(str(folder / 'rw'))), 0o600)
        _write(clients, 'clients:\n  - name: %s\n    tier: read\n    token_sha256: %s\n'
                        '    default_db: %s\n    arango_user: %s\n' % (USER, TOKEN_HASH, OWN, USER), 0o600)
        users.mkdir()
        users.chmod(0o750)
        _write(users / (USER + '.password'), PASSWORDS[USER] + '\n', 0o640)
        _write(root, PASSWORDS['root'] + '\n', 0o600)
        # Nothing else of the caller's environment: no setting of this machine
        # may point the command at a real server.
        environment = {'PATH': os.environ.get('PATH', os.defpath), 'HOME': name,
                       'HADES_CONFIG': str(config)}
        argv = [hades, 'user', 'list', '--clients-file', str(clients), '--users-dir', str(users),
                '--arango-socket', str(sock), '--root-password-file', str(root)]
        with serving(str(sock)) as requests:
            code = call(argv, name, environment, errors, timeout)
        if code != 0 and errors.exists():
            show_errors(errors)
        return judge(code, requests)


def main(argv=None):
    """Read the arguments, run the trace, print the JSON report."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--hades', required=True, metavar='PATH', help='the hades binary to trace')
    parser.add_argument('--output', type=Path, metavar='FILE', help='also write the report to this file')
    args = parser.parse_args(argv)
    try:
        with stop_signals():
            report = run(args.hades)
    except Stopped as stopped:
        print('error: ended by signal %d. There is no report.' % stopped.signum, file=sys.stderr)
        return 128 + stopped.signum
    except OSError as error:
        print('error: cannot set up the run (%s: %s). A long TMPDIR can cause this.'
              % (type(error).__name__, error.strerror or error), file=sys.stderr)
        return 2
    encoded = json.dumps(report, indent=2) + '\n'
    print(encoded, end='')
    if args.output:
        try:
            args.output.write_text(encoded)
        except OSError as error:
            print('error: cannot write the --output file (%s)' % type(error).__name__, file=sys.stderr)
            return 2
    return 0 if report['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
