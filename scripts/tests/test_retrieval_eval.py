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
S17_QUESTIONS = QUESTIONS.with_name('s17-questions.json')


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


def figure_question(qid='f01', scored=True, expected_figures=None):
    """A question answered only by a figure."""
    return {'id': qid, 'text': 'Find the photograph of a lake.', 'scored': scored, 'expected': [],
            'expected_figures': expected_figures if expected_figures is not None else [{'doc': 'photo'}]}


class RankOfFigure(unittest.TestCase):
    def test_first_matching_figure_gives_its_rank(self):
        figures = [{'parent_key': 'a', 'page_no': 2}, {'parent_key': 'paper', 'page_no': 4}]
        self.assertEqual(evaluation.rank_of_figure(figures, [{'doc': 'paper', 'page_no': 4}]), 2)

    def test_page_must_match_when_the_key_names_one(self):
        self.assertIsNone(evaluation.rank_of_figure([{'parent_key': 'paper', 'page_no': 3}],
                                                    [{'doc': 'paper', 'page_no': 4}]))
        # A whole image file has no page, so a key that names one never matches it.
        self.assertIsNone(evaluation.rank_of_figure([{'parent_key': 'photo'}], [{'doc': 'photo', 'page_no': 1}]))
        self.assertEqual(evaluation.rank_of_figure([{'parent_key': 'paper', 'page_no': 9}], [{'doc': 'paper'}]), 1)

    def test_any_listed_source_counts(self):
        expected = [{'doc': 'chart'}, {'doc': 'paper', 'page_no': 9}]
        self.assertEqual(evaluation.rank_of_figure([{'parent_key': 'chart'}], expected), 1)
        self.assertEqual(evaluation.rank_of_figure([{'parent_key': 'x'}, {'parent_key': 'paper', 'page_no': 9}],
                                                   expected), 2)

    def test_malformed_figures_are_skipped_not_counted(self):
        figures = ['x', {'page_no': 4}, {'parent_key': 'paper', 'page_no': 4}]
        self.assertEqual(evaluation.rank_of_figure(figures, [{'doc': 'paper', 'page_no': 4}]), 3)


class Summarize(unittest.TestCase):
    def test_scores_hits_at_one_and_five_and_reciprocal_rank(self):
        summary = evaluation.summarize([1, 2, 6, None])
        self.assertEqual(summary, {'scored': 4, 'hit_at_1': 1, 'hit_at_5': 2, 'mrr': round((1 + .5 + 1 / 6) / 4, 4)})

    def test_figure_summary_counts_hits_at_one_and_three(self):
        self.assertEqual(evaluation.summarize_figures([1, 3, None, 2]),
                         {'scored': 4, 'hit_at_1': 1, 'hit_at_3': 3, 'mrr': round((1 + 1 / 3 + 1 / 2) / 4, 4)})


def report_with(hit_at_5, figure_ranks):
    """A scored report whose plain mode has the given text bar and figure ranks."""
    rows = [{'id': 'f%02d' % i, 'scored': True, 'rank': None, 'figure_rank': rank, 'figure_scored': True}
            for i, rank in enumerate(figure_ranks)]
    return {'plain': {'summary': {'hit_at_5': hit_at_5}, 'questions': rows}}


class Passes(unittest.TestCase):
    def test_pass_needs_the_bar_at_five(self):
        self.assertTrue(evaluation.passes(report_with(15, []), bar=15))
        self.assertFalse(evaluation.passes(report_with(14, []), bar=15))

    def test_one_figure_miss_fails_the_run(self):
        self.assertFalse(evaluation.passes(report_with(19, [1, None]), bar=15))

    def test_figures_within_three_and_the_text_bar_pass(self):
        self.assertTrue(evaluation.passes(report_with(19, [1, 3]), bar=15))
        self.assertFalse(evaluation.passes(report_with(19, [1, 4]), bar=15))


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

    def test_a_figure_only_question_loads(self):
        rows = evaluation.load_questions(write([figure_question()]))
        self.assertEqual(rows[0]['expected_figures'], [{'doc': 'photo'}])

    def test_a_scored_question_needs_some_key(self):
        with self.assertRaisesRegex(ValueError, 'expected'):
            evaluation.load_questions(write([figure_question(expected_figures=[])]))

    def test_a_figure_key_with_a_bad_page_is_refused(self):
        for page in (True, 0, -1, '4'):
            with self.subTest(page=page), self.assertRaisesRegex(ValueError, 'f01'):
                evaluation.load_questions(write([figure_question(expected_figures=[{'doc': 'paper', 'page_no': page}])]))
        with self.assertRaisesRegex(ValueError, 'f01'):
            evaluation.load_questions(write([figure_question(expected_figures=[{'doc': ''}])]))

    def test_the_s17_set_has_nineteen_text_and_nine_figure_questions(self):
        rows = evaluation.load_questions(S17_QUESTIONS)
        s14 = [row for row in evaluation.load_questions(QUESTIONS) if row['scored']]
        text = [row for row in rows if row['scored'] and row['expected']]
        figures = [row for row in rows if row['scored'] and row.get('expected_figures')]
        self.assertEqual(len(rows), 28)
        self.assertTrue(all(row['scored'] for row in rows))
        # The text half is the s14 set, unchanged, so its scores stay comparable.
        self.assertEqual([(r['id'], r['text'], r['expected']) for r in text],
                         [(r['id'], r['text'], r['expected']) for r in s14])
        self.assertEqual([row['id'] for row in figures], ['q20'] + ['f%02d' % i for i in range(1, 9)])
        q20 = next(row for row in rows if row['id'] == 'q20')
        self.assertEqual((q20['expected'], q20['expected_figures']), ([], [{'doc': 'photo-lake'}]))
        self.assertEqual(evaluation.DEFAULT_QUESTIONS, S17_QUESTIONS)

    def test_the_s17_key_leaves_out_archive_copies_and_says_so(self):
        # db_figure cannot render a picture inside an archive, so the key names
        # only the copies an agent can open, and its rule must say that rather
        # than claim every copy is listed (CodeRabbit on #280).
        data = json.loads(S17_QUESTIONS.read_text())
        docs = {item['doc'] for row in data['questions'] for item in row.get('expected_figures', [])}
        self.assertNotIn('tapered_tar', docs)
        self.assertIn('inside an archive', data['key_rule'])
        self.assertNotIn('stores the same picture twice, both are listed', data['key_rule'])

    def test_the_shipped_set_has_twenty_questions_and_nineteen_scored(self):
        rows = evaluation.load_questions(QUESTIONS)
        self.assertEqual(len(rows), 20)
        self.assertEqual(sum(row['scored'] for row in rows), 19)


class Peer:
    """A scripted MCP peer: db_query returns the hits listed for each query text."""

    def __init__(self, answers, figures=None, extra=None):
        self.answers, self.figures, self.extra, self.calls = answers, figures, extra or {}, []

    def call(self, name, args, expect_error=False):
        self.calls.append((name, args))
        # Like the server since s20: an omitted mode is hybrid here.
        reply = {'results': self.answers.get(args['text'], []), 'hybrid_applied': args.get('hybrid', True)}
        if self.figures is not None:
            reply['figures'] = self.figures.get(args['text'], [])
        reply.update(self.extra)
        return reply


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

    def test_figure_questions_are_ranked_on_the_figures_list(self):
        rows = [question('q01'), figure_question('f01')]
        peer = Peer({'What does the archive keep?': [{'parent_key': 'paper', 'text': 'keeps every revision'}]},
                    figures={'Find the photograph of a lake.': [
                        {'figure_key': 'other_fig_0', 'parent_key': 'other', 'page_no': 2, 'score': 0.6},
                        {'figure_key': 'photo_fig_0', 'parent_key': 'photo', 'score': 0.5}]})
        report = evaluation.score(peer, 'mcp_eval', rows)
        plain = report['plain']
        self.assertEqual(plain['questions'][1]['figure_rank'], 2)
        self.assertIsNone(plain['questions'][0]['figure_rank'])
        self.assertEqual(plain['summary']['scored'], 1)
        self.assertEqual(plain['figure_summary']['scored'], 1)
        self.assertEqual(plain['figure_summary']['hit_at_3'], 1)
        self.assertEqual(plain['questions'][1]['top_figures'][1],
                         {'figure_key': 'photo_fig_0', 'doc': 'photo', 'page_no': None, 'score': 0.5})
        self.assertTrue(all(args['figure_limit'] == evaluation.FIGURE_TOP == 3 for _, args in peer.calls))

    def test_a_response_without_figures_scores_every_figure_question_as_a_miss(self):
        for peer in (Peer({}), Peer({}, figures={}, extra={'figures_state': 'unsupported_profile'})):
            with self.subTest(figures=peer.figures):
                report = evaluation.score(peer, 'mcp_eval', [figure_question()])
                self.assertIsNone(report['plain']['questions'][0]['figure_rank'])
                self.assertEqual(report['plain']['figure_summary']['scored'], 1)
                self.assertEqual(report['plain']['figure_summary']['hit_at_3'], 0)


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
