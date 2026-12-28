"""The wall check fails on any served foreign database and never writes."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location(
    'wall', Path(__file__).resolve().parents[1] / 'check_mcp_account_wall.py')
wall = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wall)

HELD = "database '%s' is not held for this client (held: %s)"
SHARED = "database '%s' is not served by this endpoint (served: %s)"
FRESH = [{'name': 'hades_schema', 'type': 'document', 'count': 4},
         {'name': 'hades_user_mark', 'type': 'document', 'count': 1},
         {'name': 'codebase_files', 'type': 'document', 'count': 0}]


class Peer:
    """One client's view of an endpoint: its own database, a refusal for the rest."""
    def __init__(self, own, served=(), collections=FRESH, refusal=HELD, default=None, connect_error=None):
        self.own, self.served, self.calls = own, set(served) | {own}, []
        self.collections, self.refusal = collections, refusal
        self.default, self.connect_error = default or own, connect_error

    def connect(self):
        if self.connect_error:
            raise RuntimeError(self.connect_error)
        return {'orient', 'db_collections'}

    def call(self, name, arguments, expect_error=False):
        self.calls.append((name, arguments))
        database = arguments.get('db') or self.default
        if database not in self.served:
            raise RuntimeError(name + ': ' + self.refusal % (database, self.own))
        if name == 'orient':
            return {'database': database}
        return {'database': database, 'collections': self.collections, 'total': len(self.collections)}


def run_wall(peers, also_refused=('other_db',), expect_empty=(), retired=()):
    clients = [(name, peer.own, 'tok-' + name) for name, peer in peers.items()]
    by_token = {'tok-' + name: peer for name, peer in peers.items()}
    by_token.update(retired)
    return wall.run(by_token.__getitem__, clients, list(also_refused), list(expect_empty), list(dict(retired)))


def pair(**first):
    return {'a': Peer('db_a', **first), 'b': Peer('db_b')}


class Wall(unittest.TestCase):
    def test_each_client_reads_its_own_database_and_is_refused_the_rest(self):
        report = run_wall({'a': Peer('db_a'), 'b': Peer('db_b')})
        self.assertTrue(report['success'], report)
        self.assertEqual(report['clients'][0]['refused'], {'db_b': True, 'other_db': True})

    def test_a_served_foreign_database_fails_the_check(self):
        report = run_wall({'a': Peer('db_a', served=['db_b']), 'b': Peer('db_b')})
        self.assertFalse(report['success'])
        self.assertIs(report['clients'][0]['refused']['db_b'], False)

    def test_a_refusal_in_the_shared_login_words_does_not_count(self):
        report = run_wall({'a': Peer('db_a', refusal=SHARED), 'b': Peer('db_b')})
        self.assertFalse(report['success'])

    def test_a_default_that_is_not_the_own_database_fails(self):
        report = run_wall({'a': Peer('db_a', served=['db_x'], default='db_x'), 'b': Peer('db_b')})
        self.assertFalse(report['success'])

    def test_no_tool_but_orient_and_db_collections_is_called(self):
        peers = {'a': Peer('db_a'), 'b': Peer('db_b')}
        run_wall(peers)
        self.assertEqual({name for peer in peers.values() for name, _ in peer.calls},
                         {'orient', 'db_collections'})

    def test_expect_empty_ignores_bookkeeping_and_fails_on_a_document(self):
        self.assertTrue(run_wall({'a': Peer('db_a'), 'b': Peer('db_b')}, expect_empty=['a'])['success'])
        full = FRESH + [{'name': 'documents', 'type': 'document', 'count': 2}]
        report = run_wall({'a': Peer('db_a', collections=full), 'b': Peer('db_b')}, expect_empty=['a'])
        self.assertFalse(report['success'])
        self.assertEqual(report['clients'][0]['nonempty_collections'], ['documents'])

    def test_a_retired_token_must_get_401(self):
        dead = {'tok-old': Peer('db_a', connect_error='MCP HTTP 401 Unauthorized: ')}
        self.assertTrue(run_wall({'a': Peer('db_a'), 'b': Peer('db_b')}, retired=dead)['success'])
        alive = {'tok-old': Peer('db_a')}
        self.assertFalse(run_wall({'a': Peer('db_a'), 'b': Peer('db_b')}, retired=alive)['success'])

    def test_the_report_holds_no_token(self):
        report = run_wall({'a': Peer('db_a'), 'b': Peer('db_b')})
        self.assertNotIn('tok-', json.dumps(report))

    def test_a_run_with_nothing_to_refuse_is_an_error(self):
        peer = Peer('db_a')
        with self.assertRaises(ValueError):
            run_wall({'a': peer}, also_refused=())
        self.assertEqual(peer.calls, [])

    def test_parse_client_needs_three_parts(self):
        for text in ('a=b', 'a=b=c=d', '=b=c'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                wall.parse_client(text)
        self.assertEqual(wall.parse_client('laptop=db_a=t'), ('laptop', 'db_a', Path('t')))

    def test_a_token_file_group_or_others_can_read_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'token'
            path.write_text('fake-secret-value\n')
            # 0604 and 0640 each set one of the two read bits alone.
            for mode in (0o644, 0o640, 0o604):
                path.chmod(mode)
                with self.subTest(mode=oct(mode)):
                    with self.assertRaises(ValueError) as caught:
                        wall.read_token(path)
                    self.assertNotIn('fake-secret', str(caught.exception))
            path.chmod(0o600)
            self.assertEqual(wall.read_token(path), 'fake-secret-value')

    def test_a_failed_connect_is_reported_not_raised(self):
        peers = pair(connect_error='MCP HTTP 503 Unavailable: busy')
        report = run_wall(peers)
        self.assertFalse(report['success'])
        self.assertIn('MCP HTTP 503 Unavailable: busy', ' '.join(report['errors']))
        self.assertEqual(report['clients'][0]['refused'], {'db_b': False, 'other_db': False})
        self.assertIs(report['clients'][0]['own_served'], False)
        self.assertTrue(report['clients'][1]['own_served'])
        self.assertTrue(peers['b'].calls)


class NeverPassesFromABadRead(unittest.TestCase):
    """s36: a failed or odd read is a failure, never a pass and never a crash."""

    def assert_failed(self, report):
        self.assertFalse(report['success'], report)
        self.assertTrue(report['errors'])
        self.assertIs(report['clients'][0]['own_served'], False)
        self.assertIs(report['clients'][0]['empty'], False)

    def test_an_answer_without_a_collection_list_is_a_failure(self):
        for collections in (None, 'none', {}):
            peer = Peer('db_a')
            peer.call = lambda name, arguments, c=collections: (
                {'database': arguments.get('db', 'db_a'), 'collections': c})
            with self.subTest(collections=collections):
                self.assert_failed(run_wall({'a': peer}, expect_empty=['a']))

    def test_a_count_that_is_not_a_whole_number_is_a_failure(self):
        for entry in ({'name': 'documents'}, {'name': 'documents', 'count': None},
                      {'name': 'documents', 'count': False}, {'name': 'documents', 'count': 0.0},
                      {'name': 'documents', 'count': '0'}, {'name': 'documents', 'count': -1},
                      {'count': 0}, 'documents'):
            with self.subTest(entry=entry):
                report = run_wall({'a': Peer('db_a', collections=[entry])}, expect_empty=['a'])
                self.assert_failed(report)

    def test_an_orient_answer_that_is_not_an_object_is_a_failure(self):
        for answer in (None, [], 'db_a', {}):
            peer = Peer('db_a')
            real = peer.call
            peer.call = lambda name, arguments, a=answer, r=real: (
                a if name == 'orient' and not arguments else r(name, arguments))
            report = run_wall({'a': peer})
            with self.subTest(answer=answer):
                self.assertFalse(report['success'])
                self.assertTrue(report['errors'])

    def test_a_served_foreign_orient_alone_fails(self):
        peer = Peer('db_a')
        real = peer.call
        peer.call = lambda name, arguments: (
            {'database': 'other_db'} if name == 'orient' and arguments else real(name, arguments))
        report = run_wall({'a': peer})
        self.assertFalse(report['success'])
        self.assertIs(report['clients'][0]['refused']['other_db'], False)

    def test_a_served_foreign_db_collections_alone_fails(self):
        peer = Peer('db_a')
        real = peer.call
        peer.call = lambda name, arguments: (
            {'database': 'other_db', 'collections': []}
            if name == 'db_collections' and arguments.get('db') == 'other_db' else real(name, arguments))
        report = run_wall({'a': peer})
        self.assertFalse(report['success'])
        self.assertIs(report['clients'][0]['refused']['other_db'], False)

    def test_an_unnamed_client_has_no_empty_answer(self):
        self.assertIsNone(run_wall(pair())['clients'][0]['empty'])

    def assert_refusal_does_not_count(self, refusal):
        report = run_wall({'a': Peer('db_a', refusal=refusal)})
        self.assertFalse(report['success'], report)
        self.assertIs(report['clients'][0]['refused']['other_db'], False)

    def test_a_refusal_of_a_different_database_does_not_count(self):
        # The peer fills the two holes with the name asked for and its own.
        self.assert_refusal_does_not_count("database 'x_%s' is not held for this client (held: %s)")

    def test_the_refusal_words_inside_a_server_error_do_not_count(self):
        peer = Peer('db_a')
        real = peer.call

        def call(name, arguments):
            if arguments.get('db') == 'other_db':
                raise RuntimeError("MCP HTTP 500 x: %s: %s" % (name, HELD % ('other_db', 'db_a')))
            return real(name, arguments)
        peer.call = call
        report = run_wall({'a': peer})
        self.assertFalse(report['success'], report)
        self.assertIs(report['clients'][0]['refused']['other_db'], False)

    def test_a_refusal_that_holds_another_database_does_not_count(self):
        self.assert_refusal_does_not_count("database '%s' is not held for this client (held: db_z)%.0s")

    def test_a_refusal_that_holds_more_than_the_own_database_does_not_count(self):
        self.assert_refusal_does_not_count("database '%s' is not held for this client (held: %s, other_db)")

    def test_expect_empty_needs_a_bookkeeping_collection_in_the_list(self):
        for collections in ([], [{'name': 'documents', 'count': 0}]):
            with self.subTest(collections=collections):
                report = run_wall({'a': Peer('db_a', collections=collections)}, expect_empty=['a'])
                self.assertFalse(report['success'], report)
                self.assertIs(report['clients'][0]['empty'], False)
                self.assertIn('no bookkeeping collection', ' '.join(report['errors']))

    def test_expect_empty_ignores_an_underscore_collection_with_documents(self):
        collections = FRESH + [{'name': '_jobs', 'type': 'document', 'count': 3}]
        report = run_wall({'a': Peer('db_a', collections=collections)}, expect_empty=['a'])
        self.assertTrue(report['success'], report)
        self.assertEqual(report['clients'][0]['nonempty_collections'], [])

    def test_a_total_that_differs_from_the_list_is_a_failed_read(self):
        for total in (9, 0, None):
            peer = Peer('db_a')
            real = peer.call

            def call(name, arguments, r=real, t=total):
                data = r(name, arguments)
                return {**data, 'total': t} if name == 'db_collections' else data
            peer.call = call
            with self.subTest(total=total):
                self.assert_failed(run_wall({'a': peer}, expect_empty=['a']))

    def test_each_own_database_step_checks_the_database(self):
        for tool, arguments in (('orient', {}), ('db_collections', {}), ('db_collections', {'db': 'db_a'})):
            peer = Peer('db_a')
            real = peer.call

            def call(name, given, r=real, step=(tool, arguments)):
                data = r(name, given)
                return {**data, 'database': 'db_x'} if (name, given) == step else data
            peer.call = call
            with self.subTest(tool=tool, arguments=arguments):
                report = run_wall({'a': peer})
                self.assertFalse(report['success'], report)
                self.assertEqual(len(report['errors']), 1, report)


class BadRuns(unittest.TestCase):
    def assert_refused_before_any_call(self, clients, also_refused=('other_db',), expect_empty=()):
        made = []
        with self.assertRaises(ValueError):
            wall.run(made.append, clients, list(also_refused), list(expect_empty), [])
        self.assertEqual(made, [])

    def test_expect_empty_for_an_unknown_name(self):
        self.assert_refused_before_any_call([('a', 'db_a', 't')], expect_empty=['z'])

    def test_two_clients_with_one_name_or_one_database(self):
        self.assert_refused_before_any_call([('a', 'db_a', 't'), ('a', 'db_b', 'u')])
        self.assert_refused_before_any_call([('a', 'db_a', 't'), ('b', 'db_a', 'u')])

    def test_also_refused_that_is_a_clients_own_database(self):
        self.assert_refused_before_any_call([('a', 'db_a', 't')], also_refused=['db_a'])

    def test_no_client(self):
        self.assert_refused_before_any_call([])


class RetiredTokens(unittest.TestCase):
    def test_only_a_401_counts(self):
        for text in ('MCP HTTP 403 Forbidden: ', 'MCP HTTP 500 x: MCP HTTP 401', 'boom'):
            with self.subTest(text=text):
                report = run_wall(pair(), retired={'tok-old': Peer('db_a', connect_error=text)})
                self.assertFalse(report['success'])
                self.assertEqual(report['retired_tokens_refused'], [False])
                self.assertTrue(report['errors'])

    def test_an_error_of_another_type_does_not_count(self):
        peer = Peer('db_a')
        peer.connect = mock.Mock(side_effect=OSError('MCP HTTP 401'))
        report = run_wall(pair(), retired={'tok-old': peer})
        self.assertEqual(report['retired_tokens_refused'], [False])
        self.assertFalse(report['success'])


class Secrets(unittest.TestCase):
    def test_error_text_holds_no_token_url_path_or_address(self):
        leak = ('MCP HTTP 500 x: tok-a tok-b https://box.example:8443/mcp '
                '/srv/private/file 192.0.2.7 fe80::1')
        report = run_wall(pair(connect_error=leak))
        encoded = json.dumps(report)
        for part in ('tok-', 'https', 'box.example', 'private', '192.0.2.7', 'fe80'):
            self.assertNotIn(part, encoded)
        self.assertIn('MCP HTTP 500', encoded)

    def test_a_non_runtime_error_keeps_only_its_type(self):
        peer = Peer('db_a')
        peer.connect = mock.Mock(side_effect=OSError('cannot reach box.example'))
        encoded = json.dumps(run_wall({'a': peer}))
        self.assertIn('OSError', encoded)
        self.assertNotIn('box.example', encoded)

    def test_server_strings_in_the_report_are_cleaned(self):
        full = [{'name': 'tok-a', 'count': 1}]
        report = run_wall(pair(collections=full), expect_empty=['a'])
        self.assertNotIn('tok-', json.dumps(report))


class Main(unittest.TestCase):
    """s36: the command line. Token values here are obvious fakes."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def token_file(self, name, content, mode=0o600):
        path = self.folder / name
        path.write_bytes(content if isinstance(content, bytes) else content.encode())
        os.chmod(path, mode)
        return path

    def main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = wall.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()

    def assert_one_error_line(self, result):
        code, out, err = result
        self.assertNotEqual(code, 0)
        self.assertEqual(out, '')
        self.assertEqual(len(err.splitlines()), 1, err)
        self.assertNotIn('Traceback', err)
        self.assertNotIn('fake-', err)

    def test_argument_and_file_errors_are_one_line(self):
        good = 'laptop=db_a=%s' % self.token_file('good', 'fake-token\n')
        url = ('--url', 'https://localhost:1/mcp')
        other = ('--also-refused', 'other_db')
        cases = {
            'no url': ('--client', good),
            'unknown argument': (*url, '--client', good, '--token', 'fake-token'),
            'plain http': ('--url', 'http://localhost:1', '--client', good, *other),
            'bad port': ('--url', 'https://localhost:fake-port', '--client', good, *other),
            'no ca file': (*url, '--ca-file', str(self.folder / 'none'), '--client', good, *other),
            'two parts': (*url, '--client', 'laptop=db_a', *other),
            'path as database': (*url, '--client', 'laptop=/x/y=db_a', *other),
            'bad also refused': (*url, '--client', good, '--also-refused', 'a/b'),
            'no token file': (*url, '--client', 'laptop=db_a=%s' % (self.folder / 'none'), *other),
            'open token file': (*url, '--client', 'laptop=db_a=%s' % self.token_file('open', 'fake-t', 0o640), *other),
            'empty token file': (*url, '--client', 'laptop=db_a=%s' % self.token_file('empty', '\n \n'), *other),
            'comment first': (*url, '--client', good, *other, '--retired-token-file',
                              str(self.token_file('comment', '# fake-note\nfake-token\n'))),
            'binary token file': (*url, '--client', good, *other, '--retired-token-file',
                                  str(self.token_file('binary', b'\xff\xfe'))),
            'nothing to refuse': (*url, '--client', good),
        }
        for name, argv in cases.items():
            with self.subTest(name):
                self.assert_one_error_line(self.main(*argv))

    def test_the_report_is_printed_written_and_holds_no_host(self):
        token = self.token_file('good', '\nfake-token\n')
        output = self.folder / 'report.json'
        built = []

        def client(url, token, cafile=None):
            built.append((url, token, cafile))
            return Peer('db_a', connect_error='MCP HTTP 403 x: host box.example refused')

        argv = ('--url', 'https://box.example:8443/mcp', '--client', 'laptop=db_a=%s' % token,
                '--also-refused', 'other_db', '--output', str(output))
        with mock.patch.object(wall, 'McpClient', client):
            code, out, err = self.main(*argv)
        self.assertEqual(code, 1)
        self.assertEqual(out, output.read_text())
        self.assertNotIn('box.example', out)
        self.assertNotIn('fake-token', out + err)
        self.assertEqual(built[-1], ('https://box.example:8443/mcp', 'fake-token', None))

    def test_a_good_run_exits_zero(self):
        token = self.token_file('good', 'fake-token\n')
        argv = ('--url', 'https://localhost:1/mcp', '--client', 'laptop=db_a=%s' % token,
                '--also-refused', 'other_db', '--expect-empty', 'laptop')
        with mock.patch.object(wall, 'McpClient', lambda url, token, cafile=None: Peer('db_a')):
            code, out, _ = self.main(*argv)
        self.assertEqual(code, 0, out)
        self.assertTrue(json.loads(out)['success'])

    def test_also_refused_accepts_a_leading_underscore_or_digit(self):
        token = self.token_file('good', 'fake-token\n')
        argv = ('--url', 'https://localhost:1/mcp', '--client', 'laptop=db_a=%s' % token,
                '--also-refused', '_system', '9_db')
        with mock.patch.object(wall, 'McpClient', lambda url, token, cafile=None: Peer('db_a')):
            code, out, err = self.main(*argv)
        self.assertEqual(code, 0, out + err)
        self.assertEqual(json.loads(out)['clients'][0]['refused'], {'_system': True, '9_db': True})

    def test_an_output_that_cannot_be_written_is_one_line(self):
        token = self.token_file('good', 'fake-token\n')
        argv = ('--url', 'https://localhost:1/mcp', '--client', 'laptop=db_a=%s' % token,
                '--also-refused', 'other_db', '--output', str(self.folder / 'none' / 'r.json'))
        with mock.patch.object(wall, 'McpClient', lambda url, token, cafile=None: Peer('db_a')):
            code, _, err = self.main(*argv)
        self.assertNotEqual(code, 0)
        self.assertEqual(len(err.splitlines()), 1, err)


if __name__ == '__main__':
    unittest.main()
