"""The proposal check must reject an agent that can commit, and print no token."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('workspace_ops', Path(__file__).resolve().parents[1] / 'check_workspace_ops.py')
ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ops)

PERSON, AGENT = 'fake-person-token', 'fake-agent-token'


class Server:
    """A deterministic endpoint: one graph, two credentials, and a chosen fault."""

    def __init__(self, fault=None):
        self.fault, self.calls, self.rows, self.committed, self.proposals = fault, [], {}, {}, 0

    def peer(self, who):
        server = self

        class Peer:
            def connect(self):
                return set(ops.REQUIRED)

            def call(self, name, arguments, expect_error=False):
                return server.call(who, name, arguments, expect_error)

        return Peer()

    def call(self, who, name, arguments, expect_error):
        self.calls.append((who, name, arguments))
        if name == 'workspace_create':
            return {'workspace': '0123456789abcdef'}
        if name == 'workspace_add':
            return {'entries': [{'id': '0123456789abcdef-1'}]}
        if name == 'workspace_propose':
            self.proposals += 1
            return {'proposal': '0123456789abcdef-p%d' % self.proposals}
        if name == 'workspace_commit':
            proposal = arguments['proposal']
            if who == 'agent':
                if self.fault == 'agent commits':
                    raise RuntimeError('workspace_commit: expected rejection, but operation succeeded')
                code = 'CONFLICT' if self.fault == 'other refusal' else 'ACCESS_DENIED'
                return {'success': False, 'error_code': code, 'error': 'refused ' + AGENT}
            repeat = proposal in self.committed
            ids = self.committed.setdefault(proposal, ['notes_nodes/' + proposal])
            if repeat and self.fault == 'other ids':
                return {'created_ids': ['notes_nodes/another']}
            self.rows[proposal] = ids
            return {'created_ids': ids}
        if name == 'workspace_retract':
            del self.rows[arguments['proposal']]
            return {}
        if name == 'db_count':
            return {'count': len(self.rows) if arguments['collection'] == 'notes_nodes' else 0}
        if name == 'graph_neighbors':
            return {'results': [{'vertex': {'_id': i}} for ids in self.rows.values() for i in ids]}
        if name == 'workspace_delete':
            finished = sum(n == name for _, n, _ in self.calls) > 1
            return {'finished': finished}
        if name == 'workspace_proposals':
            return {'proposals': [{'id': 'p', 'revision': 2, 'kind': 'node', 'proposed_by': {},
                                   'revised_by': {'name': 'reader'}, 'label': 'a model',
                                   'revisers': [{'name': 'reader'}], 'draft': {}, 'evidence': [{'entry': 'e'}], 'status': 'pending'}],
                    'more': None}
        return {}


class Roundtrip(unittest.TestCase):
    def run_main(self, server, *arguments):
        """Run the command line with both clients replaced by the fake endpoint."""
        with tempfile.TemporaryDirectory() as folder:
            person, agent = Path(folder, 'person'), Path(folder, 'agent')
            person.write_text(PERSON + '\n')
            agent.write_text('# the agent\n' + AGENT + '\n')

            def client(url, token, **_):
                return server.peer('person' if token == PERSON else 'agent')

            arguments = [str(agent) if a == 'AGENT_FILE' else a for a in arguments]
            out, err = io.StringIO(), io.StringIO()
            with patch.object(ops.mcp_check, 'McpClient', client), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    code = ops.main(['--url', 'https://example.invalid/mcp', '--token-file',
                                     str(person), *arguments])
                except SystemExit as stop:
                    code = stop.code
        return code, out.getvalue(), err.getvalue()

    def roundtrip(self, server):
        code, out, _ = self.run_main(server, 'roundtrip', '--agent-token-file', 'AGENT_FILE')
        return code, json.loads(out), out

    def test_a_whole_roundtrip_leaves_no_row(self):
        server = Server()
        code, report, _ = self.roundtrip(server)
        self.assertEqual(code, 0, report)
        self.assertTrue(report['success'])
        self.assertEqual(server.rows, {})
        # The delete is repeated until it says it is finished.
        self.assertEqual([name for _, name, _ in server.calls][-3:],
                         ['workspace_discard', 'workspace_delete', 'workspace_delete'])
        retracted = [a['proposal'][-2:] for _, n, a in server.calls if n == 'workspace_retract']
        self.assertEqual(retracted, ['p2', 'p1'])

    def test_an_agents_commit_that_passes_fails_the_check(self):
        code, report, _ = self.roundtrip(Server('agent commits'))
        self.assertEqual(code, 1)
        self.assertFalse(report['success'])
        self.assertIn('expected rejection', report['error'])
        self.assertEqual(report['left']['unsure'], '0123456789abcdef-p1')

    def test_a_refusal_for_another_reason_fails_the_check(self):
        server = Server('other refusal')
        code, report, _ = self.roundtrip(server)
        self.assertEqual(code, 1)
        self.assertIn('CONFLICT', report['error'])
        self.assertEqual(report['left']['workspace'], '0123456789abcdef')

    def test_a_repeat_with_other_ids_fails_the_check(self):
        server = Server('other ids')
        code, report, _ = self.roundtrip(server)
        self.assertEqual(code, 1)
        self.assertIn('other ids', report['error'])
        # What is committed is named, and nothing more is removed.
        self.assertEqual(report['left']['committed'], ['0123456789abcdef-p1'])
        self.assertFalse(any(name == 'workspace_retract' for _, name, _ in server.calls))

    def test_a_lost_answer_to_a_persons_commit_is_left_unsure(self):
        for lost, unsure in ((1, 'p1'), (2, 'p1'), (3, 'p2')):
            server = Server()
            original, commits = server.call, []

            def losing(who, name, arguments, expect_error, original=original, commits=commits):
                answer = original(who, name, arguments, expect_error)
                if name == 'workspace_commit' and who == 'person':
                    commits.append(1)
                    if len(commits) == lost:
                        raise RuntimeError('the reply was lost')
                return answer

            server.call = losing
            code, report, _ = self.roundtrip(server)
            self.assertEqual(code, 1)
            self.assertEqual(report['left']['unsure'], '0123456789abcdef-' + unsure, lost)

    def test_a_decision_names_its_revision(self):
        server = Server()
        code, _, _ = self.run_main(server, 'commit', 'p')
        self.assertEqual(code, 2)
        self.assertEqual(server.calls, [])

    def test_a_decision_and_the_pending_list(self):
        server = Server()
        code, out, _ = self.run_main(server, 'commit', 'p', '--revision', '3')
        self.assertEqual(code, 0, out)
        self.assertEqual(server.calls[0][2]['revision'], 3)
        code, out, _ = self.run_main(server, 'pending')
        self.assertEqual(json.loads(out)['proposals'],
                         [{'id': 'p', 'revision': 2, 'kind': 'node', 'proposed_by': {},
                           'revised_by': {'name': 'reader'}, 'label': 'a model', 'draft': {},
                           'evidence': [{'entry': 'e'}], 'revisers': [{'name': 'reader'}]}])

    def test_no_token_is_printed(self):
        server = Server()
        original = server.call

        def leaking(who, name, arguments, expect_error):
            if name == 'workspace_add':
                raise RuntimeError('MCP HTTP 500: %s %s' % (PERSON, AGENT))
            return original(who, name, arguments, expect_error)

        server.call = leaking
        code, out, err = self.run_main(server, 'roundtrip', '--agent-token-file', 'AGENT_FILE')
        self.assertEqual(code, 1)
        for token in (PERSON, AGENT):
            self.assertNotIn(token, out + err)


if __name__ == '__main__':
    unittest.main()
