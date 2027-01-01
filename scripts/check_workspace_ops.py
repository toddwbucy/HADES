#!/usr/bin/env python3
"""A person's commands on workspace proposals, and a check of the whole step (g8).

The token given by --token-file is the person's, the credential that owns the
database. `pending` lists what waits, and `commit`, `decline` and `retract` each
make one decision on a revision the caller has read. `roundtrip` needs the token
of an agent of the same person as well: the agent proposes, its own commit must
be refused and write nothing, and the person commits, takes back and deletes.

Everything runs in the caller's own database. The output is JSON and holds no
token. The exit code is 0 for success and 1 for a failure.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import uuid

_spec = importlib.util.spec_from_file_location('mcp_check', Path(__file__).resolve().parent / 'check_mcp_workflow.py')
mcp_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mcp_check)

REQUIRED = {'workspace_create', 'workspace_add', 'workspace_propose', 'workspace_proposals',
            'workspace_commit', 'workspace_decline', 'workspace_retract', 'workspace_discard',
            'workspace_delete', 'db_count', 'graph_neighbors'}
# A delete goes on in the next call, so this is a bound on a delete that never ends.
MAX_DELETE_CALLS = 100
MAX_PAGES = 100


def request_id():
    """One id for each call that writes: the endpoint remembers it per credential."""
    return uuid.uuid4().hex


def pending(client):
    """Every pending proposal, oldest first, with everything a commit of it would write:
    the draft, the copy of the evidence, who proposed and revised it, and its label."""
    found, after = [], None
    for _ in range(MAX_PAGES):
        data = client.call('workspace_proposals', {'after': after} if after else {})
        for row in data['proposals']:
            found.append({name: row.get(name) for name in (
                'id', 'revision', 'kind', 'proposed_by', 'revised_by', 'revisers', 'label',
                'draft', 'evidence')})
        after = data.get('more')
        if not after:
            return found
    raise RuntimeError('workspace_proposals did not reach its last page')


def decide(client, command, proposal, revision, reason=None):
    """One decision, under a request id of its own."""
    arguments = {'request_id': request_id(), 'proposal': proposal, 'revision': revision}
    if reason is not None:
        arguments['reason'] = reason
    return client.call('workspace_' + command, arguments)


def _counts(client):
    return [client.call('db_count', {'collection': name})['count']
            for name in ('notes_nodes', 'notes_edges')]


def exercise(person, agent, report):
    """The whole check. A failure names the step and what is left, and removes nothing."""
    report['steps'] = []
    report['left'] = left = {'workspace': None, 'committed': []}

    def step(name):
        report['steps'].append(name)

    step('connect')
    missing = (REQUIRED - person.connect()) | (REQUIRED - agent.connect())
    if missing:
        raise RuntimeError('Endpoint missing tools: ' + ', '.join(sorted(missing)))

    step('the agent creates a workspace and adds a note')
    created = agent.call('workspace_create', {'request_id': request_id(), 'name': 'proposal check'})
    workspace = left['workspace'] = created['workspace']
    added = agent.call('workspace_add', {
        'request_id': request_id(), 'workspace': workspace,
        'entries': [{'kind': 'note', 'text': 'Evidence of the proposal check.'}]})
    entry = added['entries'][0]['id']

    def propose(label, links):
        return agent.call('workspace_propose', {
            'request_id': request_id(), 'workspace': workspace, 'kind': 'node',
            'label': label, 'evidence': [entry], 'links': links})['proposal']

    step('the agent proposes a note')
    first = propose('Proposal check, first note', [])

    step('the agent is refused a commit, and the graph does not move')
    before = _counts(person)
    # An answer that is lost or wrong leaves open whether this one was written.
    left['unsure'] = first
    refusal = agent.call('workspace_commit', {
        'request_id': request_id(), 'proposal': first, 'revision': 1}, expect_error=True)
    if refusal.get('error_code') != 'ACCESS_DENIED':
        raise RuntimeError('the commit of the agent was refused as %s, not ACCESS_DENIED'
                           % refusal.get('error_code'))
    if _counts(person) != before:
        raise RuntimeError('the refused commit of the agent changed the graph')
    del left['unsure']

    step('the person commits, and a repeat returns the same ids')
    left['unsure'] = first
    ids = decide(person, 'commit', first, 1)['created_ids']
    left['committed'].append(first)
    if decide(person, 'commit', first, 1)['created_ids'] != ids:
        raise RuntimeError('a second commit returned other ids')
    del left['unsure']
    note = next(i for i in ids if i.startswith('notes_nodes/'))

    step('the agent proposes a linked note, and the person commits it')
    second = propose('Proposal check, second note', [{'to': note, 'relation': 'related'}])
    left['unsure'] = second
    linked = decide(person, 'commit', second, 1)['created_ids']
    left['committed'].append(second)
    del left['unsure']
    other = next(i for i in linked if i.startswith('notes_nodes/'))

    step('the first note reaches the second')
    near = person.call('graph_neighbors', {'vertex': note, 'graph': 'notes'})
    if other not in json.dumps(near):
        raise RuntimeError('graph_neighbors on %s does not return %s' % (note, other))

    step('the person retracts both, newest first')
    for proposal in (second, first):
        decide(person, 'retract', proposal, 1)
        left['committed'].remove(proposal)
    if _counts(person) != before:
        raise RuntimeError('rows are left in the graph after both retracts')

    step('the person discards and deletes the workspace')
    person.call('workspace_discard', {'request_id': request_id(), 'workspace': workspace})
    delete = {'request_id': request_id(), 'workspace': workspace}
    for _ in range(MAX_DELETE_CALLS):
        if person.call('workspace_delete', delete).get('finished') is True:
            break
    else:
        raise RuntimeError('the delete did not finish')
    report['left'] = {'workspace': None, 'committed': []}
    report['success'] = True


def read_token(path):
    tokens = [line.strip() for line in path.read_text().splitlines()
              if line.strip() and not line.lstrip().startswith('#')]
    if not tokens:
        raise ValueError('token file contains no tokens')
    return tokens[0]


def parser():
    top = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    top.add_argument('--url', required=True)
    top.add_argument('--token-file', required=True, type=Path, help="the person's bearer token")
    top.add_argument('--ca-file', type=Path, help='certificate to trust, for a self-signed endpoint')
    top.add_argument('--client-cert-file', type=Path,
                     help="the person's certificate, in PEM form. Needs --client-key-file")
    top.add_argument('--client-key-file', type=Path,
                     help='the key of that certificate. Group and others must not read it')
    commands = top.add_subparsers(dest='command', required=True)
    commands.add_parser('pending', help='list the pending proposals')
    for name, text in (('commit', 'write a pending proposal to the graph'),
                       ('decline', 'close a pending proposal'),
                       ('retract', 'remove what a commit wrote')):
        one = commands.add_parser(name, help=text)
        one.add_argument('proposal')
        one.add_argument('--revision', required=True, type=int, help='the revision that was read')
        if name == 'decline':
            one.add_argument('--reason')
    roundtrip = commands.add_parser('roundtrip', help='check propose, commit and retract with both credentials')
    roundtrip.add_argument('--agent-token-file', required=True, type=Path)
    roundtrip.add_argument('--agent-client-cert-file', type=Path)
    roundtrip.add_argument('--agent-client-key-file', type=Path)
    return top


def main(argv=None):
    args = parser().parse_args(argv)
    report = {'success': False, 'command': args.command}
    tokens = []

    def connect(token_file, cert, key):
        tokens.append(read_token(token_file))
        return mcp_check.McpClient(args.url, tokens[-1], cafile=args.ca_file,
                                   identity=mcp_check.certificate_pair(cert, key))

    try:
        person = connect(args.token_file, args.client_cert_file, args.client_key_file)
        if args.command == 'roundtrip':
            agent = connect(args.agent_token_file, args.agent_client_cert_file,
                            args.agent_client_key_file)
            exercise(person, agent, report)
        else:
            person.connect()
            if args.command == 'pending':
                report['proposals'] = pending(person)
            else:
                report['result'] = decide(person, args.command, args.proposal, args.revision,
                                          getattr(args, 'reason', None))
            report['success'] = True
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, StopIteration) as error:
        report['error'] = str(error) or type(error).__name__
    encoded = json.dumps(report, indent=2) + '\n'
    # A server's reply can be part of an error, so the tokens are taken out last.
    for token in tokens:
        encoded = encoded.replace(token, '[token]')
    sys.stdout.write(encoded)
    return 0 if report['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
