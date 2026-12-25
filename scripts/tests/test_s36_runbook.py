"""The s36 runbook, read as text. Nothing of it is run here.

A runner writes each block of the deploy part to a file and starts that file
(s36). A here-document inside a block would carry a second script through a
shell, so the three host scripts are files in the repository, and no block may
hold one.
"""
from pathlib import Path
import re
import stat
import unittest

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / 'docs' / 'superpowers' / 'plans' / '2026-12-24-s36-deploy-g7.md'
DEPLOY_HEADING = '## Deploy tasks'
HOST_SCRIPTS = ('deploy/s36/rollback.sh', 'deploy/s36/switch.sh', 'deploy/s36/run.sh')
FENCE = re.compile(r'^[ \t]*(`{3,}|~{3,})[ \t]*(\S*)')


def deploy_part(text):
    """Return the lines after the deploy heading. A missing heading is an error."""
    lines = text.splitlines()
    if lines.count(DEPLOY_HEADING) != 1:
        raise ValueError('expected one heading %r' % DEPLOY_HEADING)
    return lines[lines.index(DEPLOY_HEADING) + 1:]


def fenced_blocks(lines):
    """Return (language, lines) for each fenced block. None at all is an error."""
    blocks, fence, language, body = [], None, '', []
    for line in lines:
        found = FENCE.match(line)
        if fence is None:
            if found:
                fence, language, body = found.group(1), found.group(2), []
        elif found and not found.group(2) and found.group(1).startswith(fence):
            blocks.append((language, body))
            fence = None
        else:
            body.append(line)
    if fence is not None:
        raise ValueError('a fenced block has no end')
    if not blocks:
        raise ValueError('there is no fenced block')
    return blocks


def without_arithmetic(line):
    """Drop each $(( )) that ends on its line, so that its shifts do not count.

    $((cat <<X) | y) is a subshell in a command substitution and stays: its two
    outer brackets do not close side by side.
    """
    start = line.find('$((')
    while start != -1:
        depth, at = 2, start + 3
        while at < len(line) and depth:
            if line[at] == '(':
                depth += 1
            elif line[at] == ')':
                if depth == 2 and line[at:at + 2] == '))':
                    break
                depth -= 1
                if depth < 2:
                    depth = 0
            at += 1
        if at < len(line) and depth == 2:
            line = line[:start] + line[at + 2:]
            start = line.find('$((', start)
        else:
            start = line.find('$((', start + 3)
    return line


def here_documents(lines):
    """Return the lines that hold <<, <<- or <<<, quoted end words included.

    A << inside a quoted text or a comment counts as well. That refuses too
    much and never too little.
    """
    return [line for line in lines if '<<' in without_arithmetic(line)]


def task_part(lines, task):
    """Return the lines of one deploy task. A missing task is an error."""
    starts = [n for n, line in enumerate(lines) if line.startswith('### Task %s:' % task)]
    if len(starts) != 1:
        raise ValueError('expected one heading for task %s' % task)
    rest = lines[starts[0] + 1:]
    ends = [n for n, line in enumerate(rest) if line.startswith(('### ', '## '))]
    return rest[:ends[0]] if ends else rest


class Finders(unittest.TestCase):
    def test_each_form_of_a_here_document_is_found(self):
        for line in ('cat <<END', "tee f <<'END'", 'cat <<"END"', 'cat <<-END', 'cat << END',
                     'cat 3<<\\END', 'read -r a <<<"$b"', 'x=$((cat <<END) | wc -l)',
                     'n=$((1 << 2)); cat <<END'):
            self.assertEqual(here_documents([line]), [line])

    def test_other_text_is_not_taken_for_a_here_document(self):
        for line in ('sort < file', 'n=$((1 << 2))', 'n=$(( (a << 1) + (b << 2) ))',
                     'a=$((i + 1)) b=$((1<<3))', 'cmd </dev/null 2>&1 >> log'):
            self.assertEqual(here_documents([line]), [])

    def test_a_missing_or_doubled_heading_is_an_error(self):
        for text in ('', '# Plan\n### Deploy tasks\n', '## Deploy tasks\n## Deploy tasks\n'):
            with self.assertRaises(ValueError):
                deploy_part(text)

    def test_only_the_part_after_the_heading_is_read(self):
        self.assertEqual(deploy_part('cat <<A\n## Deploy tasks\nafter\n'), ['after'])

    def test_blocks_are_split_with_their_language(self):
        lines = ['text', '```bash', 'one', '', 'two', '```', '  ~~~', 'three', '  ~~~']
        self.assertEqual(fenced_blocks(lines), [('bash', ['one', '', 'two']), ('', ['three'])])

    def test_no_block_and_a_block_with_no_end_are_errors(self):
        for lines in ([], ['only text'], ['```bash', 'one']):
            with self.assertRaises(ValueError):
                fenced_blocks(lines)

    def test_a_task_ends_at_the_next_heading(self):
        lines = ['### Task D3: a', 'in', '### Task D4: b', 'out', '## End']
        self.assertEqual(task_part(lines, 'D3'), ['in'])
        self.assertEqual(task_part(lines, 'D4'), ['out'])
        with self.assertRaises(ValueError):
            task_part(lines, 'D5')


class Runbook(unittest.TestCase):
    def setUp(self):
        self.deploy = deploy_part(PLAN.read_text(encoding='utf-8'))

    def test_no_deploy_block_holds_a_here_document(self):
        found = [line for _, body in fenced_blocks(self.deploy) for line in here_documents(body)]
        self.assertEqual(found, [])

    def test_the_host_scripts_are_files_that_task_d3_names(self):
        task = '\n'.join(task_part(self.deploy, 'D3'))
        for name in HOST_SCRIPTS:
            with self.subTest(name=name):
                self.assertIn(name, task)
                path = ROOT / name
                self.assertTrue(path.is_file(), 'the file is missing')
                # Nobody starts them from the repository. A checkout carries
                # git's executable bit, so the file's mode shows it.
                self.assertEqual(stat.S_IMODE(path.stat().st_mode) & 0o111, 0)


if __name__ == '__main__':
    unittest.main()
