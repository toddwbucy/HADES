"""The retrieval scorer must count only the expected passage, and never a near miss."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location(
    'retrieval_eval', Path(__file__).resolve().parents[1] / 'check_retrieval_eval.py')
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)

QUESTIONS = Path(__file__).resolve().parents[2] / 'docs' / 'evaluation' / 's14-questions.json'


def question(qid='q01', scored=True, expected=None):
    """A minimal valid question for the loader and the scorer."""
    return {'id': qid, 'text': 'What does the archive keep?', 'scored': scored,
            'expected': expected if expected is not None else [{'doc': 'paper', 'quote': 'keeps every revision'}]}


def write(rows):
    """Write a question file to a temporary path and return the path."""
    handle = tempfile.NamedTemporaryFile('w', suffix='.json', delete=False)
    json.dump({'questions': rows}, handle)
    handle.close()
    return Path(handle.name)


class Normalize(unittest.TestCase):
    def test_case_space_and_soft_hyphen_do_not_matter(self):
        self.assertEqual(evaluation.normalize('Keeps\n  EVERY­revision'), 'keeps everyrevision')

    def test_line_break_hyphenation_is_joined(self):
        self.assertEqual(evaluation.normalize('every revi-\nsion'), 'every revision')


class RankOf(unittest.TestCase):
    def test_first_matching_passage_gives_its_rank(self):
        hits = [{'parent_key': 'other', 'text': 'keeps every revision'},
                {'parent_key': 'paper', 'text': 'nothing here'},
                {'parent_key': 'paper', 'text': 'The archive keeps every\nrevision of a note.'}]
        self.assertEqual(evaluation.rank_of(hits, question()['expected']), 3)

    def test_right_text_in_the_wrong_document_is_a_miss(self):
        hits = [{'parent_key': 'other', 'text': 'keeps every revision'}]
        self.assertIsNone(evaluation.rank_of(hits, question()['expected']))

    def test_right_document_without_the_quote_is_a_miss(self):
        hits = [{'parent_key': 'paper', 'text': 'keeps some revisions'}]
        self.assertIsNone(evaluation.rank_of(hits, question()['expected']))

    def test_any_listed_source_counts(self):
        expected = [{'doc': 'pdf', 'quote': 'tapered'}, {'doc': 'archive', 'quote': 'tapered'}]
        self.assertEqual(evaluation.rank_of([{'parent_key': 'archive', 'text': 'Tapered'}], expected), 1)

    def test_malformed_hits_are_skipped_not_counted(self):
        hits = ['text', {'parent_key': 'paper'}, {'parent_key': 'paper', 'text': 'keeps every revision'}]
        self.assertEqual(evaluation.rank_of(hits, question()['expected']), 3)


class Summarize(unittest.TestCase):
    def test_scores_hits_at_one_and_five_and_reciprocal_rank(self):
        summary = evaluation.summarize([1, 2, 6, None])
        self.assertEqual(summary, {'scored': 4, 'hit_at_1': 1, 'hit_at_5': 2, 'mrr': round((1 + .5 + 1 / 6) / 4, 4)})

    def test_pass_needs_the_bar_at_five(self):
        self.assertTrue(evaluation.passes({'hit_at_5': 15}, bar=15))
        self.assertFalse(evaluation.passes({'hit_at_5': 14}, bar=15))


class LoadQuestions(unittest.TestCase):
    def test_valid_file_loads(self):
        rows = evaluation.load_questions(write([question('q01'), question('q02', scored=False)]))
        self.assertEqual([row['id'] for row in rows], ['q01', 'q02'])

    def test_duplicate_ids_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            evaluation.load_questions(write([question('q01'), question('q01')]))

    def test_a_scored_question_needs_an_expected_passage(self):
        with self.assertRaisesRegex(ValueError, 'expected'):
            evaluation.load_questions(write([question(expected=[])]))

    def test_an_empty_quote_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'quote'):
            evaluation.load_questions(write([question(expected=[{'doc': 'paper', 'quote': ' '}])]))

    def test_a_root_that_is_not_an_object_is_refused(self):
        path = write([])
        path.write_text('[]')
        with self.assertRaisesRegex(ValueError, 'object'):
            evaluation.load_questions(path)

    def test_a_question_that_is_not_an_object_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'object'):
            evaluation.load_questions(write([question('q01'), None]))

    def test_the_shipped_set_has_twenty_questions_and_nineteen_scored(self):
        rows = evaluation.load_questions(QUESTIONS)
        self.assertEqual(len(rows), 20)
        self.assertEqual(sum(row['scored'] for row in rows), 19)


class Peer:
    """A scripted MCP peer: db_query returns the hits listed for each query text."""

    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def call(self, name, args, expect_error=False):
        self.calls.append((name, args))
        # Like the server since s20: an omitted mode is hybrid here.
        return {'results': self.answers.get(args['text'], []), 'hybrid_applied': args.get('hybrid', True)}


class Score(unittest.TestCase):
    def test_each_question_is_asked_in_every_mode_and_unscored_ones_stay_out(self):
        rows = [question('q01'), question('q02', scored=False)]
        rows[1]['text'] = 'Where is the lake?'
        peer = Peer({'What does the archive keep?': [{'parent_key': 'paper', 'text': 'keeps every revision'}]})
        report = evaluation.score(peer, 'mcp_eval', rows)
        # The default mode sends no hybrid at all, so the server's own default is
        # what gets scored (s20).
        self.assertEqual({(args.get('hybrid', 'omitted'), args['text']) for _, args in peer.calls},
                         {(False, rows[0]['text']), (True, rows[0]['text']), ('omitted', rows[0]['text']),
                          (False, rows[1]['text']), (True, rows[1]['text']), ('omitted', rows[1]['text'])})
        self.assertEqual([report[mode]['hybrid_applied'] for mode in ('plain', 'hybrid', 'default')],
                         [[False], [True], [True]])
        self.assertTrue(all(args['db'] == 'mcp_eval' and args['limit'] == evaluation.LIMIT for _, args in peer.calls))
        self.assertEqual(report['plain']['summary']['scored'], 1)
        self.assertEqual(report['plain']['questions'][1]['rank'], None)
        self.assertFalse(report['plain']['questions'][1]['scored'])

    def test_the_top_hits_record_their_chunk_index(self):
        # db_query hits carry chunk_index, not a _key: the first live run logged
        # every chunk as null, which hid which passage each rank came from.
        peer = Peer({'What does the archive keep?': [
            {'parent_key': 'paper', 'chunk_index': 3, 'text': 'keeps every revision', 'score': 0.5}]})
        report = evaluation.score(peer, 'mcp_eval', [question('q01')])
        self.assertEqual(report['plain']['questions'][0]['top'],
                         [{'doc': 'paper', 'chunk': 3, 'score': 0.5}])

class Ingest(unittest.TestCase):
    class Jobs:
        """An MCP peer whose ingest job ends in the given status."""

        def __init__(self, final):
            self.final = final

        def call(self, name, args, expect_error=False):
            return {'create_database': {'created': True}, 'db_schema_init': {},
                    'ingest_start': {'job_id': 'j1'},
                    'ingest_status': {'status': self.final, 'result': {'data': {'outcome': self.final}}}}[name]

    def test_a_partial_ingest_is_recorded_and_scoring_goes_on(self):
        # The s14 folder stores 11 files and fails the photo: partial, not an error (s19).
        report = {}
        evaluation.ingest(self.Jobs('partial'), 'mcp_eval', '/srv/corpus', 10, report)
        self.assertEqual(report['ingest']['status'], 'partial')

    def test_a_failed_ingest_stops_the_run(self):
        with self.assertRaisesRegex(RuntimeError, 'did not succeed'):
            evaluation.ingest(self.Jobs('failed'), 'mcp_eval', '/srv/corpus', 10, {})


class Main(unittest.TestCase):
    def test_a_missing_question_file_fails_before_connecting(self):
        # A missing file used to become an empty list, so the run reported
        # success without asking one question (CodeRabbit on #273).
        connected = []

        class Client:
            def __init__(self, *args, **kwargs):
                connected.append(args)

        token = write([])
        token.write_text('secret\n')
        argv = ['check_retrieval_eval.py', '--url', 'http://127.0.0.1:1/mcp', '--token-file', str(token),
                '--database', 'mcp_eval', '--questions', str(token.with_name('no-such-questions.json'))]
        with mock.patch.object(sys, 'argv', argv), \
                mock.patch.object(evaluation.mcp_check, 'McpClient', Client), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = evaluation.main()
        report = json.loads(out.getvalue())
        self.assertEqual(code, 1)
        self.assertFalse(report['success'])
        self.assertIn('no-such-questions.json', report['error'])
        self.assertEqual(connected, [])


if __name__ == '__main__':
    unittest.main()
