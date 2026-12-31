#!/usr/bin/env python3
"""Score HADES retrieval over MCP against a fixed question set (s14).

Each question names the document that should answer it and a short exact quote
from the answering passage. A question is a hit at rank k when one of the top k
passages db_query returns comes from that document and contains the quote. The
score is retrieval only: HADES returns passages, and the client composes the
answer, so a second model judging answers would measure that model too.

Runs from any machine that can reach the endpoint. The MCP client is the
deployment check's, so the same rules hold: HTTPS, or plain HTTP to loopback
only (an SSH tunnel to the server). Never drops data.

A question may also name figures (s17). It is then scored on the `figures`
list of the same db_query call, within its top FIGURE_TOP. A figure is named by
its document, plus its page when it sits inside a PDF: the figure index in
`figure_key` follows the extractor's picture order, which an extractor update
could shift, while the document and page cannot move. One figure question
outside the top FIGURE_TOP fails the run. With --ingest it creates
the database, seeds it, and ingests a folder the server may read.

An endpoint that requires client certificates also needs --client-cert-file and
--client-key-file. A client with its own database account can score its own
database, without --ingest: the endpoint creates no database for it.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
import unicodedata

LIMIT = 10
TOP = 5
PASS_AT_FIVE = 15
# The s14 text questions plus the figure questions (s17). The s14 file stays as
# the record of the s14 run.
DEFAULT_QUESTIONS = Path(__file__).resolve().parents[1] / 'docs' / 'evaluation' / 's17-questions.json'
# Figures listed per search, and the rank a figure question must reach (s17).
FIGURE_TOP = 3
# `default` sends no hybrid at all and scores whatever the server picks when a
# caller does not say (s20). Each mode records the hybrid_applied it got back.
MODES = {'plain': False, 'hybrid': True, 'default': None}

_spec = importlib.util.spec_from_file_location('mcp_check', Path(__file__).resolve().parent / 'check_mcp_workflow.py')
mcp_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mcp_check)


def normalize(text):
    """Fold the differences extraction and chunking introduce, and nothing else.

    A word broken across a line with a hyphen is joined, soft hyphens vanish,
    case and runs of whitespace do not count. Punctuation still counts, so a
    quote must still be the passage's own words.
    """
    text = unicodedata.normalize('NFKC', text).replace('­', '')
    text = re.sub(r'(\w)-\s*\n\s*(\w)', r'\1\2', text)
    return ' '.join(text.lower().split())


def rank_of(hits, expected):
    """1-based rank of the first hit holding an expected quote in its document, else None."""
    wanted = [(row['doc'], normalize(row['quote'])) for row in expected]
    for rank, hit in enumerate(hits, 1):
        if not isinstance(hit, dict) or not isinstance(hit.get('text'), str):
            continue
        text = normalize(hit['text'])
        if any(hit.get('parent_key') == doc and quote in text for doc, quote in wanted):
            return rank
    return None


def rank_of_figure(figures, expected):
    """1-based rank of the first figure matching an expected document, and page when one is named."""
    for rank, figure in enumerate(figures, 1):
        if not isinstance(figure, dict) or not isinstance(figure.get('parent_key'), str):
            continue
        for item in expected:
            if figure['parent_key'] == item['doc'] and ('page_no' not in item or figure.get('page_no') == item['page_no']):
                return rank
    return None


def summarize(ranks):
    """Hits at 1 and at TOP, and mean reciprocal rank over LIMIT, for the scored questions."""
    count = len(ranks)
    return {'scored': count,
            'hit_at_1': sum(1 for rank in ranks if rank == 1),
            'hit_at_5': sum(1 for rank in ranks if rank is not None and rank <= TOP),
            'mrr': round(sum(1 / rank for rank in ranks if rank) / count, 4) if count else 0.0}


def summarize_figures(ranks):
    """Hits at 1 and at FIGURE_TOP, and mean reciprocal rank, for the scored figure questions."""
    count = len(ranks)
    return {'scored': count,
            'hit_at_1': sum(1 for rank in ranks if rank == 1),
            'hit_at_3': sum(1 for rank in ranks if rank is not None and rank <= FIGURE_TOP),
            'mrr': round(sum(1 / rank for rank in ranks if rank) / count, 4) if count else 0.0}


def passes(report, bar=PASS_AT_FIVE):
    """s14's text bar in plain mode, and every scored figure question within the top FIGURE_TOP (s17)."""
    plain = report['plain']
    figures_found = all(row['figure_rank'] is not None and row['figure_rank'] <= FIGURE_TOP
                        for row in plain['questions'] if row.get('figure_scored'))
    return plain['summary']['hit_at_5'] >= bar and figures_found


def load_questions(path):
    """Read and check the question file, refusing anything the scorer could miscount."""
    document = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(document, dict):
        raise ValueError('question file must be a JSON object')
    rows = document.get('questions')
    if not isinstance(rows, list) or not rows:
        raise ValueError('question file must hold a nonempty "questions" list')
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('every question must be a JSON object')
        qid = row.get('id')
        if not isinstance(qid, str) or not qid:
            raise ValueError('every question needs an id')
        if qid in seen:
            raise ValueError('duplicate question id ' + qid)
        seen.add(qid)
        if not isinstance(row.get('text'), str) or not row['text'].strip():
            raise ValueError(qid + ': question text is empty')
        if not isinstance(row.get('scored'), bool):
            raise ValueError(qid + ': scored must be true or false')
        expected = row.get('expected')
        figures = row.get('expected_figures', [])
        if not isinstance(expected, list) or not isinstance(figures, list):
            raise ValueError(qid + ': expected and expected_figures must be lists')
        if row['scored'] and not expected and not figures:
            raise ValueError(qid + ': a scored question needs an expected passage or an expected figure')
        for item in figures:
            if not isinstance(item, dict) or not isinstance(item.get('doc'), str) or not item['doc']:
                raise ValueError(qid + ': each expected figure names its document')
            page = item.get('page_no')
            # bool is an int in Python, and `true` is no page number.
            if 'page_no' in item and (isinstance(page, bool) or not isinstance(page, int) or page < 1):
                raise ValueError(qid + ': an expected figure page must be a whole number from 1')
        for item in expected:
            if not isinstance(item, dict) or not isinstance(item.get('doc'), str) or not item['doc']:
                raise ValueError(qid + ': each expected passage names its document')
            if not isinstance(item.get('quote'), str) or not normalize(item['quote']):
                raise ValueError(qid + ': each expected passage needs a nonempty quote')
    return rows


def query(client, database, text, hybrid):
    """One db_query over the default profile: the hits, hybrid_applied, and the figures list."""
    params = {'db': database, 'text': text, 'collection': 'default', 'limit': LIMIT, 'figure_limit': FIGURE_TOP}
    if hybrid is not None:
        params['hybrid'] = hybrid
    found = client.call('db_query', params)
    hits = found.get('results', [])
    # No list at all (an older server, or a managed database's unsupported
    # profile) leaves every figure question a miss, never a skipped one.
    figures = found.get('figures', [])
    return (hits if isinstance(hits, list) else []), found.get('hybrid_applied'), \
        (figures if isinstance(figures, list) else [])


def score(client, database, questions):
    """Ask every question in each mode and score the scored ones."""
    report = {}
    for mode, hybrid in MODES.items():
        rows, applied = [], set()
        for row in questions:
            started = time.monotonic()
            hits, used, figures = query(client, database, row['text'], hybrid)
            applied.add(used)
            expected_figures = row.get('expected_figures', [])
            rank = rank_of(hits, row['expected']) if row['expected'] else None
            figure_rank = rank_of_figure(figures, expected_figures) if expected_figures else None
            rows.append({'id': row['id'], 'scored': row['scored'], 'rank': rank,
                         'text_scored': row['scored'] and bool(row['expected']),
                         'figure_scored': row['scored'] and bool(expected_figures),
                         'figure_rank': figure_rank,
                         'seconds': round(time.monotonic() - started, 2),
                         'top': [{'doc': hit.get('parent_key'), 'chunk': hit.get('chunk_index'),
                                  'score': hit.get('score')} for hit in hits[:TOP] if isinstance(hit, dict)],
                         'top_figures': [{'figure_key': figure.get('figure_key'), 'doc': figure.get('parent_key'),
                                          'page_no': figure.get('page_no'), 'score': figure.get('score')}
                                         for figure in figures if isinstance(figure, dict)]})
        report[mode] = {'summary': summarize([r['rank'] for r in rows if r['text_scored']]),
                        'figure_summary': summarize_figures([r['figure_rank'] for r in rows if r['figure_scored']]),
                        'hybrid_applied': sorted(applied, key=str), 'questions': rows}
    return report


def ingest(client, database, path, timeout, report):
    """Create and seed the database, ingest the folder, and wait for the job."""
    created = mcp_check.create_database(client, database, (
        'Leave --ingest out, and give --database a database that holds the corpus and that '
        'this client may read.'))
    if created.get('created') is not True:
        raise RuntimeError('endpoint did not confirm creation of ' + database)
    client.call('db_schema_init', {'db': database, 'seed': 'empty'})
    job = client.call('ingest_start', {'db': database, 'path': path})
    report['ingest'] = {'job_id': job['job_id'], 'path': path}
    started = time.monotonic()
    while True:
        status = client.call('ingest_status', {'db': database, 'job_id': job['job_id']})
        # partial: some files stored, others failed (the photo has no text
        # until g6). The stored files are what the questions are asked of (s19).
        if status.get('status') in ('completed', 'partial'):
            report['ingest'].update(status=status['status'], seconds=round(time.monotonic() - started),
                                    result=status.get('result'))
            return
        if status.get('status') not in ('starting', 'running'):
            raise RuntimeError('ingest did not succeed: ' + json.dumps(status)[:2000])
        if time.monotonic() - started > timeout:
            raise RuntimeError('ingest wait timed out; job may still run: ' + job['job_id'])
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--url', required=True)
    parser.add_argument('--token-file', required=True, type=Path, help="this client's bearer token")
    parser.add_argument('--ca-file', type=Path, help='certificate to trust, for a self-signed endpoint')
    parser.add_argument('--client-cert-file', type=Path,
                        help="this client's certificate, in PEM form. Needs --client-key-file")
    parser.add_argument('--client-key-file', type=Path,
                        help='the key of that certificate. Group and others must not read it')
    parser.add_argument('--database', required=True)
    parser.add_argument('--questions', type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument('--ingest', metavar='SERVER_PATH', help='create the database and ingest this server-side folder first')
    parser.add_argument('--timeout', type=float, default=3600, help='ingest wait in seconds')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = {'success': False, 'database': args.database}
    try:
        # Load before connecting: a missing or malformed file must fail the run,
        # not become an empty set that reports success with no question asked.
        questions = load_questions(args.questions)
        tokens = [line.strip() for line in args.token_file.read_text().splitlines()
                  if line.strip() and not line.lstrip().startswith('#')]
        if not tokens:
            raise ValueError('token file contains no tokens')
        client = mcp_check.McpClient(
            args.url, tokens[0], timeout=300, cafile=args.ca_file,
            identity=mcp_check.certificate_pair(args.client_cert_file, args.client_key_file))
        client.connect()
        if args.ingest:
            ingest(client, args.database, args.ingest, args.timeout, report)
        report.update(score(client, args.database, questions))
        report['pass_bar'] = {'mode': 'plain', 'hit_at_5': PASS_AT_FIVE}
        report['pass_bar']['figures'] = 'every scored figure question within the top %d figures' % FIGURE_TOP
        report['success'] = passes(report)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        report['error'] = str(error)
    encoded = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.write_text(encoded)
    print(encoded, end='')
    return 0 if report['success'] else 1


if __name__ == '__main__':
    sys.exit(main())
