#!/usr/bin/env python3
"""Prove that each MCP client reads its own database and no other (s36).

Give one --client NAME=DATABASE=TOKEN_FILE for each client. Each client must be
served its own database. It must be refused every other client's database and
every --also-refused database, in the words only a client with an account gets.

A client whose entry lists a certificate also needs --client-cert-file
NAME=FILE and --client-key-file NAME=FILE, with the name from its --client.
A retired token is then tried with each client's certificate, because the
endpoint also answers 401 to a live token with the wrong certificate.

The check calls two tools only, orient and db_collections. It writes nothing to
the endpoint and runs no embedding. The report holds no URL, path or token.
The exit code is 0 for a pass, 1 for a failed check and 2 for a bad argument
or file.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import ssl
import stat
import sys
from urllib.parse import urlsplit

# The words of the refusal for a client that holds an account. A client on the
# shared login is refused in other words, so this text proves the account (s36).
REFUSAL = "is not held for this client (held: %s)"
BOOKKEEPING = ('hades_', '_')      # collection name prefixes that "empty" ignores
NAME = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,63}')
# --also-refused may name a system database, so a leading _ or digit is fine (s36).
FOREIGN = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_-]{0,63}')
MAX_ERROR = 300

_spec = importlib.util.spec_from_file_location('mcp_check', Path(__file__).resolve().parent / 'check_mcp_workflow.py')
mcp_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mcp_check)
McpClient = mcp_check.McpClient


def parse_client(text):
    """'NAME=DATABASE=TOKEN_FILE' -> (name, database, Path). ValueError otherwise."""
    parts = text.split('=')
    # The message never repeats the text. A token typed here by mistake
    # must not reach a log (s36).
    if len(parts) != 3 or not NAME.fullmatch(parts[0]) or not NAME.fullmatch(parts[1]) or not parts[2]:
        raise ValueError('--client needs NAME=DATABASE=TOKEN_FILE, with plain names')
    return parts[0], parts[1], Path(parts[2])


def parse_files(option, values, names):
    """'NAME=FILE' values -> {name: Path}. No message repeats a value."""
    files = {}
    for text in values:
        name, _, path = text.partition('=')
        if not NAME.fullmatch(name) or not path:
            raise ValueError(option + ' needs NAME=FILE, with the name of a --client')
        if name not in names:
            raise ValueError(option + ' names no client')
        if name in files:
            raise ValueError(option + ' names one client twice')
        files[name] = Path(path)
    return files


def client_certificates(certs, keys, names):
    """{name: (certificate, key)} for the clients that have one, each checked."""
    certs = parse_files('--client-cert-file', certs, names)
    keys = parse_files('--client-key-file', keys, names)
    identities = {}
    for name in names:
        try:
            identity = mcp_check.certificate_pair(certs.get(name), keys.get(name))
            if identity:
                # Read them now, so a bad file stops the run before any call.
                mcp_check.load_client_certificate(ssl.create_default_context(), identity)
                identities[name] = identity
        except ValueError as error:
            raise ValueError('client %s: %s' % (name, error)) from None
    return identities


def read_token(path):
    """The first non-empty line. ValueError for a file group or others can read."""
    with open(path, 'rb') as handle:
        if os.fstat(handle.fileno()).st_mode & (stat.S_IRGRP | stat.S_IROTH):
            raise ValueError('group or others can read the token file. Run chmod 600 on it')
        raw = handle.read()
    for line in raw.splitlines():
        token = line.strip()
        if not token:
            continue
        # A comment or a sentence sent as a token gets a 401. That would
        # "prove" a retired token is dead without ever sending it (s36).
        if token.startswith(b'#') or not all(33 <= byte <= 126 for byte in token):
            raise ValueError('the first non-empty line of the token file is not a token')
        return token.decode('ascii')
    raise ValueError('the token file holds no token')


def clean(text, tokens):
    """Text that is safe for the report. A server body can echo anything (s36)."""
    for token in sorted(tokens, key=len, reverse=True):
        if token:
            text = text.replace(token, '[token]')
    text = re.sub(r'\S*[/\\]\S*', '[path]', text)
    text = re.sub(r'\b\d{1,3}(?:\.\d{1,3}){3}\b|(?:[0-9A-Fa-f]{0,4}:){2,}[0-9A-Fa-f]{0,4}', '[address]', text)
    text = ' '.join(re.sub(r'[^ -~]', ' ', text).split())
    return text[:MAX_ERROR]


def describe(error, tokens):
    """Keep the text of a RuntimeError only. Other errors can name a host or path."""
    if isinstance(error, RuntimeError):
        return clean(str(error), tokens)
    reason = getattr(error, 'reason', None)
    if isinstance(reason, BaseException):
        return '%s (%s)' % (type(error).__name__, type(reason).__name__)
    return type(error).__name__


def read_answer(client, tool, arguments):
    """One tool answer as (database, data). A RuntimeError for any odd shape."""
    data = client.call(tool, arguments)
    if not isinstance(data, dict) or not isinstance(data.get('database'), str):
        raise RuntimeError(tool + ': the answer names no database')
    if tool == 'db_collections':
        entries = data.get('collections')
        if not isinstance(entries, list):
            raise RuntimeError(tool + ': the answer holds no collection list')
        for entry in entries:
            # type() and not isinstance(): False must not count as zero.
            if (not isinstance(entry, dict) or not isinstance(entry.get('name'), str)
                    or type(entry.get('count')) is not int or entry['count'] < 0):
                raise RuntimeError(tool + ': a collection has no name or no whole-number count')
        # A total that does not match means the list was cut.
        if 'total' in data and (type(data['total']) is not int or data['total'] != len(entries)):
            raise RuntimeError(tool + ': the total does not match the collection list')
    return data['database'], data


def require_refusal(client, tool, database, own):
    """Return for the account refusal only. Raise for every other outcome."""
    # The whole text must match. A part match would accept a refusal of some
    # other database, or these words inside a server error page (s36).
    expected = "%s: database '%s' %s" % (tool, database, REFUSAL % own)
    try:
        client.call(tool, {'db': database})
    except RuntimeError as error:
        if str(error) == expected:
            return
        raise
    raise RuntimeError(tool + ': the database was served')


def check_client(client, own, others, want_empty, entry, fail, tokens):
    """Fill one client's report entry. Every step that fails adds one line."""
    for label, tool, arguments, field in (
            ('default orient', 'orient', {}, 'orient_database'),
            ('default db_collections', 'db_collections', {}, 'collections_database'),
            ('own db_collections', 'db_collections', {'db': own}, None)):
        try:
            database, data = read_answer(client, tool, arguments)
            if field:
                entry[field] = clean(database, tokens)
            if database != own:
                raise RuntimeError(tool + ': served database ' + database + ', not ' + own)
        except Exception as error:  # A bad answer is a failed check, never a crash.
            fail(label, error)
            continue
        if field:
            continue
        entry['own_served'] = True
        if want_empty:
            full = [item['name'] for item in data['collections']
                    if not item['name'].startswith(BOOKKEEPING) and item['count'] != 0]
            entry['nonempty_collections'] = [clean(name, tokens) for name in full]
            # A set up database always lists its hades_ collections. A list
            # without one may be a read that saw nothing (s36).
            seen = any(item['name'].startswith('hades_') for item in data['collections'])
            entry['empty'] = seen and not full
            if not seen:
                fail('expect-empty', RuntimeError(
                    'the list shows no bookkeeping collection, so it proves nothing'))
            if full:
                fail('expect-empty', RuntimeError('some collections hold documents'))
    for database in others:
        refused = True
        # Both tools, even after the first one fails: each is its own door.
        for tool in ('db_collections', 'orient'):
            try:
                require_refusal(client, tool, database, own)
            except Exception as error:
                refused = False
                fail('refusal of ' + database, error)
        entry['refused'][database] = refused


def run(make_client, clients, also_refused, expect_empty, retired, certificates=None):
    """clients: [(name, own_database, token)]. make_client(token) -> a client
    with connect() and call(). `certificates` maps a name to its (certificate,
    key), and make_client then gets that pair as a second argument. Returns the
    report dict, with 'success'."""
    # Every test of the arguments comes before the first call. A run that
    # cannot prove a wall must not look like one that did (s36).
    names = [name for name, _, _ in clients]
    owned = [own for _, own, _ in clients]
    if not clients:
        raise ValueError('give at least one client')
    if len(set(names)) != len(names) or len(set(owned)) != len(owned):
        raise ValueError('each client needs its own name and its own database')
    if set(also_refused) & set(owned):
        raise ValueError("--also-refused names a client's own database")
    if set(expect_empty) - set(names):
        raise ValueError('--expect-empty names no client')
    if len(clients) < 2 and not also_refused:
        raise ValueError('there is nothing to refuse. Add a client or --also-refused')

    certificates = certificates or {}

    def connect_with(token, identity):
        return make_client(token) if identity is None else make_client(token, identity)

    tokens = [token for _, _, token in clients] + list(retired)
    errors, entries = [], []
    for name, own, token in clients:
        others = list(dict.fromkeys([db for db in owned if db != own] + list(also_refused)))
        want_empty = name in expect_empty
        # Start from "failed". Only a good answer changes a value.
        entry = {'name': name, 'database': own, 'orient_database': None, 'collections_database': None,
                 'own_served': False, 'refused': dict.fromkeys(others, False),
                 'empty': False if want_empty else None, 'nonempty_collections': []}
        entries.append(entry)

        def fail(step, error):
            errors.append('client %s: %s: %s' % (name, step, describe(error, tokens)))

        try:
            client = connect_with(token, certificates.get(name))
            client.connect()
        except Exception as error:
            fail('connect', error)
            continue
        check_client(client, own, others, want_empty, entry, fail, tokens)

    # Each client's certificate in turn, and "none" when a client has none.
    identities = list(dict.fromkeys(certificates.get(name) for name in names))
    dead = []
    for number, token in enumerate(retired, 1):
        refused = True
        for identity in identities:
            try:
                connect_with(token, identity).connect()
                errors.append('retired token %d: it still connects' % number)
            except Exception as error:
                if isinstance(error, RuntimeError) and str(error).startswith('MCP HTTP 401'):
                    continue
                errors.append('retired token %d: not a 401: %s' % (number, describe(error, tokens)))
            refused = False
            break
        dead.append(refused)
    return {'success': not errors, 'clients': entries, 'retired_tokens_refused': dead, 'errors': errors}


class OneLineParser(argparse.ArgumentParser):
    def error(self, message):
        """One line, and never a stray value: it can be a token (s36)."""
        if message.startswith('unrecognized arguments'):
            message = 'unknown argument'
        self.exit(2, 'error: %s\n' % ' '.join(message.split()))


def load_token(option, path):
    """read_token with an operator message that holds no path and no content."""
    try:
        return read_token(path)
    except OSError as error:
        raise ValueError('%s: cannot read the token file (%s)' % (option, type(error).__name__)) from None
    except ValueError as error:
        raise ValueError('%s: %s' % (option, error)) from None


def main(argv=None):
    """Read the arguments, run the check, print the JSON report."""
    parser = OneLineParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--url', required=True, help='the https MCP endpoint')
    parser.add_argument('--ca-file', type=Path, help='certificate to trust, for a self-signed endpoint')
    parser.add_argument('--client', action='append', required=True, metavar='NAME=DATABASE=TOKEN_FILE')
    parser.add_argument('--client-cert-file', action='append', default=[], metavar='NAME=FILE',
                        help="that client's certificate, in PEM form. Needs --client-key-file")
    parser.add_argument('--client-key-file', action='append', default=[], metavar='NAME=FILE',
                        help='the key of that certificate. Group and others must not read it')
    parser.add_argument('--also-refused', nargs='+', action='extend', default=[], metavar='DATABASE')
    parser.add_argument('--expect-empty', nargs='+', action='extend', default=[], metavar='NAME')
    parser.add_argument('--retired-token-file', nargs='+', action='extend', default=[], type=Path, metavar='FILE')
    parser.add_argument('--output', type=Path, help='also write the report to this file')
    args = parser.parse_args(argv)
    try:
        clients = []
        for text in args.client:
            name, database, path = parse_client(text)
            clients.append((name, database, load_token('--client ' + name, path)))
        if not all(FOREIGN.fullmatch(database) for database in args.also_refused):
            raise ValueError('--also-refused needs plain database names')
        certificates = client_certificates(args.client_cert_file, args.client_key_file,
                                           [name for name, _, _ in clients])
        retired = [load_token('--retired-token-file number %d' % number, path)
                   for number, path in enumerate(args.retired_token_file, 1)]
        try:
            host = urlsplit(args.url).hostname
            urlsplit(args.url).port  # A bad port raises here and not on each call.
        except ValueError:
            raise ValueError('--url is not a valid URL') from None
        # Build one client now, so a bad URL or CA file stops the run here.
        try:
            McpClient(args.url, clients[0][2], cafile=args.ca_file)
        except OSError as error:
            raise ValueError('--ca-file: cannot load it (%s)' % type(error).__name__) from None
        def make_client(token, identity=None):
            if identity is None:
                return McpClient(args.url, token, cafile=args.ca_file)
            return McpClient(args.url, token, cafile=args.ca_file, identity=identity)

        report = run(make_client, clients, args.also_refused, args.expect_empty, retired,
                     certificates)
    except ValueError as error:
        print('error: %s' % error, file=sys.stderr)
        return 2
    # A server body can name the host without a URL around it.
    if host:
        pattern = re.compile(r'(?<![\w-])%s(?![\w-])' % re.escape(host), re.IGNORECASE)
        report['errors'] = [pattern.sub('[host]', line) for line in report['errors']]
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
