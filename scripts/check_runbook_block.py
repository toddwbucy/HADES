#!/usr/bin/env python3
"""Compare a block file with its fenced block in a runbook (s36).

A runner writes each block of the s36 runbook to a file and runs that file. The
checksum that is compared on the host says that the copy is whole. Only this
check says that the file is the block of the plan.

The plan comes out of the commit to deploy, through git, and not out of the
folder, where a file can differ with no word from git. It reads the plan and one
file and prints one line. It never prints a line of either, because a block file
could hold something that must not be shown. It never runs a block. "git show"
is the one process that it starts.

Exit 0: equal. Exit 1: not equal, with the first line that differs. Exit 2: the
block was not found, it was found more than once, or an input cannot be read.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

COMMIT = re.compile(r'[0-9a-f]{40}')
FENCE = re.compile(rb'^```([^\s`]*)[ \t]*$')
STEP = re.compile(rb'^- \[[ xX]\] \*\*Step (\d+):')
LABELS = ((b'**Rollback:**', 'rollback'), (b'**Last resort', 'last-resort'), (b'**Status look:**', 'status'),
          (b'**Lost token', 'lost-token'))
# A placeholder counts only as a whole word in single quotes. The quotes stay in
# the file, so a value never meets the shell bare, and shell text such as
# "< /dev/null" or "<<<" cannot be taken for a placeholder.
PLACEHOLDER = re.compile(rb"(?<=')<[A-Za-z][^<>'\n]*>(?=')")
# A digit first is no placeholder here. It is refused and not passed over: as
# plain text, a file that nobody filled in would be equal.
BARE = re.compile(rb'<[A-Za-z0-9][^<>\n]*>')
# No quote, blank, "$", backquote, semicolon or newline. A first "-" is refused
# as well, because ssh and git would read such a value as an option.
VALUE = rb'([A-Za-z0-9._/:=@+,][A-Za-z0-9._/:=@+,-]*)'


class Refused(Exception):
    """The question cannot be answered. This is never "equal"."""


def blocks_of(plan, task):
    """Return (block, nth, lines) for each shell block of one task."""
    if not re.fullmatch(r'[A-Z][0-9]+', task):
        raise Refused('a task is a letter and a number, such as D3')
    heading = b'### Task ' + task.encode() + b':'
    found, headings, labels = [], 0, set()
    inside, label, fence, body = False, None, None, []
    for line in plan.split(b'\n'):
        if line.startswith(b'````'):
            # A shell fence inside such a fence is an example. This reader does
            # not tell the two apart, so it does not guess.
            raise Refused('the plan has a fence of four backquotes or more')
        mark = FENCE.match(line)
        if fence is not None:
            if mark and not mark.group(1):
                if inside and fence == b'bash':
                    found.append((label, body))
                fence = None
            else:
                body.append(line)
            continue
        if mark:
            fence, body = mark.group(1), []
            continue
        if line.startswith((b'### ', b'## ')):
            inside, label = line.startswith(heading), None
            headings += inside
            continue
        if not inside:
            continue
        step = STEP.match(line)
        if step:
            new = str(int(step.group(1)))
        else:
            new = next((name for start, name in LABELS if line.startswith(start)), None)
            if new is None:
                continue
        if new in labels:
            raise Refused('task %s has more than one part "%s"' % (task, new))
        labels.add(new)
        label = new
    if fence is not None:
        raise Refused('a fenced block of the plan has no end')
    if headings != 1:
        raise Refused('the plan has %d headings for task %s' % (headings, task))
    counts, result = {}, []
    for name, lines in found:
        if name is None:
            raise Refused('task %s has a shell block before its first step' % task)
        counts[name] = counts.get(name, 0) + 1
        result.append((name, counts[name], lines))
    return result


def addresses(plan, task):
    """Return (block, nth) for each shell block of one task, in order."""
    return [(name, nth) for name, nth, _ in blocks_of(plan, task)]


def find_block(plan, task, block, nth):
    """Return the lines of the one block at this address."""
    same = [(n, lines) for name, n, lines in blocks_of(plan, task) if name == block]
    if nth is None and len(same) > 1:
        raise Refused('%d blocks have this address. Give --nth.' % len(same))
    wanted = 1 if nth is None else nth
    for n, lines in same:
        if n == wanted:
            return lines
    raise Refused('there is no such block')


def first_difference(want, have):
    """Return the number of the first line that differs, or None when equal."""
    for number, line in enumerate(want, 1):
        if BARE.search(PLACEHOLDER.sub(b'', line)):
            raise Refused('line %d of the block has a placeholder that is not plain and alone in single quotes'
                          % number)
    # The file ends with one newline, so its last piece is empty.
    want, have, values = want + [b''], have.split(b'\n'), {}
    for number, (line, text) in enumerate(zip(want, have), 1):
        names = PLACEHOLDER.findall(line)
        pattern = VALUE.join(re.escape(piece) for piece in PLACEHOLDER.split(line))
        match = re.fullmatch(pattern, text)
        if not match:
            return number
        for name, value in zip(names, match.groups()):
            if values.setdefault(name, value) != value:
                return number
    if len(have) > len(want):
        return len(want)
    return None if len(have) == len(want) else len(have) + 1


def read(path):
    """Return the bytes of a regular file. Anything else is refused."""
    if not path.is_file():
        raise Refused('not a file that can be read: %s' % path)
    return path.read_bytes()


def plan_at(commit, path):
    """Return the plan as the commit holds it, in the checkout this runs in."""
    # A variable such as GIT_DIR could point git at another repository. A
    # replace ref could give another plan for the same commit.
    clean = {name: value for name, value in os.environ.items() if not name.startswith('GIT_')}
    done = subprocess.run(['git', '--no-pager', '--no-replace-objects', 'show', '--no-textconv', commit + ':' + path],
                          capture_output=True, env=clean)
    if done.returncode != 0:
        raise Refused('git does not show that plan at that commit')
    return done.stdout


def main(argv=None, show=plan_at):
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    parser.add_argument('--commit', required=True, help='the commit to deploy, 40 hex digits')
    parser.add_argument('--plan', required=True, help='the runbook, as a path from the top of the repository')
    parser.add_argument('--task', required=True, help='such as D3')
    parser.add_argument('--block', required=True, help='a step number, "rollback", "last-resort", "status" or "lost-token"')
    parser.add_argument('--nth', type=int, help='which shell block, from 1, where a part has more than one')
    parser.add_argument('--file', type=Path, required=True, help='the block file')
    args = parser.parse_args(argv)
    try:
        # A name such as HEAD can move between two checks.
        if not COMMIT.fullmatch(args.commit):
            raise Refused('the commit must be 40 hex digits')
        if not args.plan:
            raise Refused('the plan has no path')
        want = find_block(show(args.commit, args.plan), args.task, args.block, args.nth)
        content = read(args.file)
        line = first_difference(want, content)
    except (Refused, OSError) as error:
        print('cannot compare: %s' % error, file=sys.stderr)
        return 2
    if line is not None:
        print('differs from the plan, first in line %d' % line)
        return 1
    part = 'step ' + args.block if args.block.isdigit() else args.block
    # "equal" says nothing about the values, so the line says that there are some.
    filled = len({name for text in want for name in PLACEHOLDER.findall(text)})
    print('equal: task %s %s, block %d, placeholders filled in: %d, sha256 %s'
          % (args.task, part, args.nth or 1, filled, hashlib.sha256(content).hexdigest()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
