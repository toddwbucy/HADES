#!/usr/bin/env python3
"""Ask ArangoDB as one account, and keep every password off the command line (s36).

This file runs as root against a live server. It is installed as one file and run
with `python3 -I`, so it uses the standard library only and imports no neighbour.

The last check of a mark and the drop after it wait at most 30 seconds each time
that the server is silent. Then the command stops. It says that nothing was
dropped, or, when the DELETE was already sent, that the outcome is not known.
"""
import argparse
import base64
import http.client
import json
import os
import re
import socket
import subprocess
import sys
from urllib.parse import quote

DIRECT = '/run/arangodb3/arangodb.sock'
CHECK_DB = re.compile(r'zz_[a-z0-9_]{1,60}')     # used with fullmatch
MARK_FORMAT = 'hades-user-database-v1'
MARK_PATH = '/_db/%s/_api/document/hades_user_mark/mark'
DROP_TIMEOUT = 30     # seconds for each wait on the connection that drops

SETUP_ID = re.compile(r'[0-9a-f]{8,64}')
REVISION = re.compile(r'[A-Za-z0-9_-]{1,64}')
DATABASE = re.compile(r'[A-Za-z_][A-Za-z0-9_-]{0,127}')
# curl expands {} and [] in a URL, drops what follows '#', and folds '..'.
# A path with one of those would ask for something other than what was typed.
URL_PATH = re.compile(r"/[A-Za-z0-9_.~!$&'()*+,;=:@%/?-]*")
DOT_SEGMENT = re.compile(r'/(?:\.|%2e){1,2}(?:[/?]|$)', re.IGNORECASE)
STATUS_LINE = re.compile(rb'HTTP/[0-9.]+ ([0-9]{3})(?: .*)?')


def read_password(path):
    """The file's content less one trailing newline. Raises ValueError for a
    file others can read, an empty file, or a password with a newline in it."""
    with open(path, 'rb') as file:
        if os.fstat(file.fileno()).st_mode & 0o004:
            raise ValueError('Password file %r can be read by others. Set its mode to 0600.' % path)
        raw = file.read()
    try:
        password = raw.decode('utf-8')
    except UnicodeDecodeError:
        password = None
    # Raised outside the handler: a UnicodeDecodeError holds the whole password.
    if password is None:
        raise ValueError('Password file %r is not UTF-8 text.' % path)
    password = password.removesuffix('\n')
    if not password:
        raise ValueError('Password file %r is empty.' % path)
    if any(char in password for char in '\n\r\0'):
        raise ValueError('Password file %r holds more than one line, or a control character.' % path)
    return password


def _quoted(text):
    """One double-quoted value in curl's config syntax."""
    # Python keeps a byte that is not UTF-8 as a surrogate. Encoding it later would
    # raise an error object that holds the whole config, password included.
    if any(char in '\n\r\0' or '\ud800' <= char <= '\udfff' for char in text):
        raise ValueError('A value for curl holds a newline, a control character or a byte that is not UTF-8.')
    return '"%s"' % text.replace('\\', '\\\\').replace('"', '\\"')


def curl_config(user, password):
    """The text for `curl -K -`: one line, user = "name:password", with
    backslash and double quote escaped for curl's config syntax."""
    # curl splits at the first colon, so a colon in the name would move into the password.
    if not user or ':' in user:
        raise ValueError('The user name is empty or holds a colon.')
    return 'user = %s\n' % _quoted(user + ':' + password)


def _curl(arguments, config):
    """Run curl once with `config` on standard input."""
    # -q must come first. Without it curl reads .curlrc, and one line there, such as
    # `location` or `verbose`, changes what is asked or what is printed.
    try:
        return subprocess.run(['curl', '-q', *arguments], input=config.encode('utf-8'), capture_output=True)
    except OSError as error:
        raise RuntimeError('curl did not start: %s' % error.strerror) from None


def _curl_failure(done, user, password):
    """One line about a failed curl run, without the password."""
    raw = done.stderr.decode('utf-8', 'replace')
    text = ' '.join(raw.split())
    # curl can quote a config line that it does not like, and a verbose curl prints
    # the Authorization header, which is the login in base64.
    login = base64.b64encode((user + ':' + password).encode('utf-8')).decode('ascii')
    if any(form in raw for form in (password, _quoted(password)[1:-1], login)):
        text = 'its message is left out because it holds the password'
    return 'curl failed with exit code %d: %s' % (done.returncode, text or 'no message')


def request(socket_path, user, password, path, method='GET'):
    """One request through curl. Returns (status, proxy_refused, body).
    The password goes to curl on standard input and nowhere else."""
    if not URL_PATH.fullmatch(path) or DOT_SEGMENT.search(path):
        raise ValueError('The path %r does not start with "/", or curl would change it.' % path)
    done = _curl(['-sS', '-i', '-K', '-', '--unix-socket', socket_path, '-X', method, 'http://localhost' + path],
                 curl_config(user, password))
    if done.returncode != 0:
        raise RuntimeError(_curl_failure(done, user, password))
    rest = done.stdout
    while True:
        lines = []
        while True:
            line, newline, rest = rest.partition(b'\n')
            if not newline:
                raise RuntimeError('curl printed no complete HTTP answer.')
            line = line.removesuffix(b'\r')
            if not line:
                break
            lines.append(line)
        match = STATUS_LINE.fullmatch(lines[0]) if lines else None
        if not match:
            raise RuntimeError('curl printed an answer without an HTTP status line.')
        status = int(match.group(1))
        # `curl -i` also prints interim heads such as 100 Continue. Only the final one counts.
        if status >= 200:
            break
    refused = False
    for line in lines[1:]:
        name, _, value = line.partition(b':')
        if name.strip().lower() == b'x-arango-proxy' and value.strip() == b'refused':
            refused = True
    return status, refused, rest.decode('utf-8', 'replace')


def _segment(name):
    """`name` as one segment of a request path (s36).

    The name check comes first and admits only names that this does not change.
    This is the second guard: a looser check later still cannot let a name
    reach another path. It does not change '.' or '..', so the check stays."""
    return quote(name, safe='')


def wall(sockets, logins, rounds=1, do=request):
    """Every login against every login's own database, on every socket.
    sockets: {label: path}. logins: [(name, password, own_database)].
    Returns (rows, ok)."""
    databases = list(dict.fromkeys(own for _, _, own in logins))
    for database in databases:
        if not DATABASE.fullmatch(database):
            raise ValueError('%r is not a database name.' % database)
    rows, failed = [], set()
    for _ in range(rounds):
        for label, socket_path in sockets.items():
            for database in databases:
                for name, password, own in logins:
                    try:
                        status, refused, _ = do(socket_path, name, password,
                                                '/_db/%s/_api/collection' % _segment(database))
                    except RuntimeError as error:
                        raise RuntimeError('Login %s on socket %s: %s' % (name, label, error)) from None
                    if database == own:
                        ok = status == 200
                        if not ok:
                            failed.add((label, name))
                    else:
                        # A refusal by the proxy says nothing about the account's own rights.
                        ok = status in (401, 403) and not refused
                    rows.append({'socket': label, 'login': name, 'database': database, 'own': own,
                                 'status': status, 'proxy_refused': refused, 'ok': ok})
    # A wrong password answers 401 everywhere, which looks like a good refusal.
    for row in rows:
        if (row['socket'], row['login']) in failed:
            row['ok'] = False
    # A run that tested no refusal shows no wall, so it is not a pass.
    tested = any(row['database'] != row['own'] for row in rows)
    return rows, tested and all(row['ok'] for row in rows)


def read_made(path):
    """The check databases this run made, as {name: setup_id}. Raises
    ValueError for a file that group or others can write, a line that is not
    'NAME SETUP_ID', a name outside CHECK_DB, or a name listed twice."""
    with open(path, 'rb') as file:
        if os.fstat(file.fileno()).st_mode & 0o022:
            raise ValueError('The list %r can be written by group or others. Set its mode to 0600.' % path)
        text = file.read().decode('ascii', 'replace').removesuffix('\n')
    made = {}
    # The errors give the line number and not the line: the operator may have named a password file.
    for number, line in enumerate(text.split('\n') if text else [], 1):
        name, _, setup_id = line.partition(' ')
        if not CHECK_DB.fullmatch(name) or not SETUP_ID.fullmatch(setup_id):
            raise ValueError('Line %d of the list %r is not "NAME SETUP_ID" with a check database name.' % (number, path))
        if name in made:
            raise ValueError('Line %d of the list %r names a database a second time.' % (number, path))
        made[name] = setup_id
    return made


def _check_name(name):
    if not CHECK_DB.fullmatch(name):
        raise ValueError('%r is not a check database name. Such a name starts with zz_. No request was sent.' % name)


def _failed(step, status, why):
    return RuntimeError('Step "%s" failed with HTTP %s: %s' % (step, status, why))


def _single_keys(pairs):
    # json keeps the last of two equal keys. A second "owner": null must not hide the first.
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError('a key is there twice')
    return found


def _ask(step, do, socket_path, password, path):
    """One GET as root that must answer 200 with a JSON object."""
    try:
        status, refused, body = do(socket_path, 'root', password, path)
    except RuntimeError as error:
        raise RuntimeError('Step "%s" failed with no HTTP status: %s' % (step, error)) from None
    if status != 200 or refused:
        raise _failed(step, status, 'the proxy refused it.' if refused else 'the step needs 200.')
    try:
        answer = json.loads(body, object_pairs_hook=_single_keys)
    except (ValueError, RecursionError):
        answer = None
    if not isinstance(answer, dict):
        raise _failed(step, status, 'the answer is not a JSON object with single keys.')
    return answer


def _list_databases(step, do, socket_path, password):
    answer = _ask(step, do, socket_path, password, '/_api/database')
    names = answer.get('result')
    # `is False` on purpose: a missing key, null or 0 is not a clear answer.
    if answer.get('error') is not False or not isinstance(names, list) \
            or not all(isinstance(name, str) for name in names):
        raise _failed(step, 200, 'the answer holds no plain list of database names.')
    return names


def _read_mark(step, do, socket_path, password, name):
    mark = _ask(step, do, socket_path, password, MARK_PATH % _segment(name))
    if mark.get('error', False) is not False or mark.get('format') != MARK_FORMAT:
        raise _failed(step, 200, 'the mark does not have the format %s.' % MARK_FORMAT)
    setup_id = mark.get('setup_id')
    if not isinstance(setup_id, str) or not SETUP_ID.fullmatch(setup_id):
        raise _failed(step, 200, 'the mark holds no valid setup id.')
    return mark


def record_check_db(socket_path, password, made_path, name, owner, do=request):
    """Read the mark of `name` as root and add 'NAME SETUP_ID' to the list.
    Returns a report dict. Raises ValueError before any request for a name
    outside CHECK_DB."""
    _check_name(name)
    if not owner:
        raise ValueError('The owner is empty.')
    try:
        made = read_made(made_path)
    except FileNotFoundError:
        made = None
    step = 'read the mark of %s' % name
    mark = _read_mark(step, do, socket_path, password, name)
    if mark.get('owner') != owner:
        raise _failed(step, 200, 'the owner of the mark is not %s.' % owner)
    setup_id = mark['setup_id']
    if made and name in made:
        if made[name] != setup_id:
            raise _failed(step, 200, 'the list holds this name with another setup id.')
        return {'name': name, 'setup_id': setup_id, 'recorded': False}
    # O_EXCL: a list that appeared since the read above was never checked.
    flags = os.O_RDWR | os.O_APPEND | (os.O_CREAT | os.O_EXCL if made is None else 0)
    with os.fdopen(os.open(made_path, flags, 0o600), 'r+b', buffering=0) as file:
        line = '%s %s\n' % (name, setup_id)
        if file.seek(0, os.SEEK_END):
            file.seek(-1, os.SEEK_END)
            if file.read(1) != b'\n':
                line = '\n' + line
        file.write(line.encode('ascii'))
    return {'name': name, 'setup_id': setup_id, 'recorded': True}


def delete_if_mark_unchanged(socket_path, password, name, rev):
    """On one connection: GET the mark with If-Match: "<rev>", then DELETE the
    database. The DELETE goes out only after a whole answer of exactly 200 that
    holds that revision. Returns (mark_status, delete_status, same_connection).
    delete_status is None when no DELETE was sent.

    This does not use curl. curl can stop between two requests only at 400 and
    above, so 201 to 399 let the DELETE go (s36). Two curl runs would close that
    hole, but the start of a process would then stand between check and DELETE.

    What it guarantees: the server that answered the check gets the DELETE, on
    the same connection, with nothing but the reading of that answer in between.
    The DELETE is sent once and never again on a new connection.
    What it does not: ArangoDB has no conditional drop. A change of the mark in
    the time of one request, after the check and before the DELETE, is not seen.
    When the DELETE gets no answer, it is not known whether it worked."""
    # Checked here too, because both values go into requests that root sends.
    _check_name(name)
    if not REVISION.fullmatch(rev):
        raise ValueError('The revision of the mark is not valid. No request was sent.')
    login = {'Authorization': 'Basic ' + base64.b64encode(('root:' + password).encode('utf-8')).decode('ascii')}
    link = http.client.HTTPConnection('localhost')
    # Without this a closed link would open itself again, over TCP.
    link.auto_open = 0
    link.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    link.sock.settimeout(DROP_TIMEOUT)
    try:
        try:
            link.sock.connect(socket_path)
            link.request('GET', MARK_PATH % _segment(name), headers={'If-Match': '"%s"' % rev, **login})
            answer = link.getresponse()
            if answer.status != 200:
                return answer.status, None, False
            marks = answer.headers.get_all('X-Arango-Proxy', [])
            body = answer.read()
        # http.client raises a bare ValueError at a chunk with a negative size.
        except (OSError, http.client.HTTPException, ValueError) as error:
            raise RuntimeError('the second check of the mark got no whole HTTP answer (%s). Nothing was dropped.'
                               % _reason(error)) from None
        # Refused here as `_ask` does: a proxy that says no is not ArangoDB's answer.
        if any(mark.strip() == 'refused' for mark in marks):
            raise RuntimeError('the proxy refused the second check of the mark. Nothing was dropped.')
        try:
            mark = json.loads(body, object_pairs_hook=_single_keys)
        except (ValueError, RecursionError):
            mark = None
        if not isinstance(mark, dict) or mark.get('_rev') != rev:
            raise RuntimeError('the second check of the mark answered 200 without the revision that was read before. '
                               'Nothing was dropped.')
        if link.sock is None:
            raise RuntimeError('ArangoDB answered 200 to the second check of the mark and closed the connection. '
                               'Nothing was dropped.')
        try:
            link.request('DELETE', '/_api/database/' + _segment(name), headers=login)
            return 200, link.getresponse().status, True
        except (OSError, http.client.HTTPException) as error:
            raise RuntimeError('the DELETE got no HTTP answer (%s). It is not known whether the database was dropped.'
                               % _reason(error)) from None
    finally:
        link.close()


def _reason(error):
    # Not str(error): for a broken answer that repeats what the server sent.
    return getattr(error, 'strerror', None) or type(error).__name__


def drop_check_db(socket_path, password, name, made, dry_run=False, do=request, delete=delete_if_mark_unchanged):
    """Drop one check database as root. `made` is what read_made returned.
    Returns a report dict. Raises ValueError before any request for a name
    outside CHECK_DB or a name that `made` does not hold."""
    _check_name(name)
    if name not in made:
        raise ValueError('%s is not on the list of databases that this run made. No request was sent.' % name)
    report = {'name': name, 'absent': False, 'would_drop': False, 'dropped': False,
              'listed_after': None, 'same_connection': None}

    if name not in _list_databases('list the databases', do, socket_path, password):
        report['absent'] = True
        return report

    step = 'read the mark of %s' % name
    mark = _read_mark(step, do, socket_path, password, name)
    if mark.get('owner') is not None:
        raise _failed(step, 200, 'the mark has an owner. Nothing was dropped.')
    if mark['setup_id'] != made[name]:
        raise _failed(step, 200, 'the setup id is not the one on the list. Nothing was dropped.')
    rev = mark.get('_rev')
    if not isinstance(rev, str) or not REVISION.fullmatch(rev):
        raise _failed(step, 200, 'the mark holds no valid revision. Nothing was dropped.')
    if dry_run:
        report['would_drop'] = True
        return report

    # ArangoDB has no conditional drop. The time of one request stays between
    # the revision check and the DELETE, and one connection keeps it that short.
    step = 'drop %s' % name
    try:
        mark_status, delete_status, same_connection = delete(socket_path, password, name, rev)
    except RuntimeError as error:
        # The error itself says whether a DELETE was sent.
        raise RuntimeError('Step "%s" failed: %s' % (step, error)) from None
    if delete_status is None:
        why = 'the mark changed after it was read.' if mark_status == 412 else 'the second check of the mark failed.'
        raise _failed(step, mark_status, why + ' Nothing was dropped.')
    if (mark_status, delete_status) != (200, 200):
        raise _failed(step, delete_status, 'the check of the mark answered %s and the DELETE answered %s. '
                      'Look whether the database is still there.' % (mark_status, delete_status))
    report['dropped'], report['same_connection'] = True, same_connection

    try:
        report['listed_after'] = name in _list_databases('list the databases again', do, socket_path, password)
    except RuntimeError as error:
        raise RuntimeError('%s was dropped, but its absence is not confirmed. %s' % (name, error)) from None
    return report


def _parse_sockets(words):
    sockets = {}
    for word in words:
        label, _, path = word.partition('=')
        if not label or not path or label in sockets:
            raise ValueError('Each --socket is LABEL=PATH, and each label is used once.')
        sockets[label] = path
    return sockets


def _parse_logins(words):
    """The logins with their passwords. The errors do not repeat the word."""
    logins = {}
    for word in words:
        name, _, rest = word.partition('=')
        path, _, own = rest.rpartition('=')
        if not name or not path or not DATABASE.fullmatch(own) or name in logins:
            raise ValueError('Each --login is NAME=PASSWORD_FILE=OWN_DB, and each name is used once.')
        logins[name] = (name, path, own)
    return [(name, read_password(path), own) for name, path, own in logins.values()]


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='command', required=True)

    def command(name, text):
        # No abbreviation: `--password X` must not pass as --password-file.
        return commands.add_parser(name, help=text, description=text, allow_abbrev=False)

    get = command('get', 'Send one GET and print the answer.')
    get.add_argument('--user', required=True)
    get.add_argument('--password-file', required=True)
    get.add_argument('--path', required=True)
    get.add_argument('--socket', default=DIRECT)
    get.add_argument('--status-only', action='store_true')

    walls = command('wall', 'Check that each login reads its own database and no other.')
    walls.add_argument('--socket', action='append', required=True, metavar='LABEL=PATH')
    walls.add_argument('--login', action='append', required=True, metavar='NAME=PASSWORD_FILE=OWN_DB')
    walls.add_argument('--rounds', type=int, default=1)
    walls.add_argument('--output')

    record = command('record-check-db', 'Add one check database to the list of databases this run made.')
    drop = command('drop-check-db', 'Drop one check database that is on the list.')
    for check in (record, drop):
        check.add_argument('--made', required=True)
        check.add_argument('--name', required=True)
        check.add_argument('--password-file', required=True)
        check.add_argument('--socket', default=DIRECT)
    record.add_argument('--owner', required=True)
    drop.add_argument('--dry-run', action='store_true')
    return parser.parse_args(argv)


def _run(args):
    if args.command == 'get':
        password = read_password(args.password_file)
        try:
            status, refused, body = request(args.socket, args.user, password, args.path)
        except RuntimeError as error:
            print('arango_login: %s' % error, file=sys.stderr)
            return 2
        print(str(status) + (' proxy-refused' if refused else '') if args.status_only else body)
        return 0
    if args.command == 'wall':
        if args.rounds < 1:
            raise ValueError('--rounds must be 1 or more.')
        rows, ok = wall(_parse_sockets(args.socket), _parse_logins(args.login), args.rounds)
        text = json.dumps({'success': ok, 'rows': rows}, indent=2)
        print(text)
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as file:
                file.write(text + '\n')
        if not ok and all(row['ok'] for row in rows):
            print("arango_login: No login was tried on another login's database, so this run shows no wall.",
                  file=sys.stderr)
        return 0 if ok else 1
    if args.command == 'record-check-db':
        print(json.dumps(record_check_db(args.socket, read_password(args.password_file), args.made, args.name, args.owner)))
        return 0
    report = drop_check_db(args.socket, read_password(args.password_file), args.name, read_made(args.made),
                           dry_run=args.dry_run)
    print(json.dumps(report))
    if report['listed_after']:
        print('arango_login: The DELETE answered 200, but %s is still listed.' % args.name, file=sys.stderr)
    gone = report['dropped'] and report['listed_after'] is False
    return 0 if report['absent'] or report['would_drop'] or gone else 1


def main(argv=None):
    args = _arguments(argv)
    try:
        return _run(args)
    except (ValueError, OSError, RuntimeError) as error:
        print('arango_login: %s' % error, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
