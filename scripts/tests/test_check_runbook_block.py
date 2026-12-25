"""The check that a block file equals its block in the runbook (s36).

The plans here are made up and hold harmless words. One test loads the real
plan, as text. It compares in memory and writes no block of that plan to a
file. Nothing of any plan is run.
"""
import contextlib
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'check_runbook_block.py'
REAL_PLAN = ROOT / 'docs' / 'superpowers' / 'plans' / '2026-12-24-s36-deploy-g7.md'
CHECKED_TASKS = tuple('D%d' % number for number in range(11))
COMMIT = '0123456789' * 4

spec = importlib.util.spec_from_file_location('check_runbook_block', SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

PLAN = """# Plan

### Task D1: Fruit

- [ ] **Step 1: One block.** Text.

```bash
apple 'one'
pear </dev/null
fig <<<"$plum" < /dev/null
```

Expected shape:

```text
not a block to run
```

- [x] **Step 2: Two blocks.** Text.

```bash
first
```

Then the second.

```bash
second
```

- [ ] **Step 3: Placeholders.** Text.

```bash
A='<the red fruit, 3 words>'
B='<the green fruit>' C='<the red fruit, 3 words>'
```

- [ ] **Step 10: No block.** Text.

**Status look:** text.

```bash
look
```

**Last resort: by hand.** Text.

```bash
last
### Task D9: not a heading
**Rollback:** not a label
```

**Lost token: a new one.** Text.

```bash
new
```

```bash
restart
```

**Rollback:** text.

```bash
back
```

**The owner is shown:**

- A list.

### Task D2: Trees

- [ ] **Step 1: Another task.** Text.

```bash
oak

elm
```

### Task D10: Stones

- [ ] **Step 1: A task whose name begins like another.** Text.

```bash
flint
```
"""


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.file = self.dir / 'block.sh'
        self.plan = PLAN

    def show(self, commit, path):
        """Stand in for git. The made-up plan is in no commit."""
        self.assertEqual((commit, path), (COMMIT, 'plan.md'))
        return self.plan.encode()

    def run_main(self, argv, **how):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = check.main(argv, **how)
            except SystemExit as stopped:
                code = stopped.code
        self.out, self.err = out.getvalue(), err.getvalue()
        if code != 0:
            self.assertNotIn('equal', self.out)
        return code

    def run_check(self, content, task='D1', block='1', *more):
        if content is not None:
            self.file.write_bytes(content if isinstance(content, bytes) else content.encode())
        return self.run_main(['--commit', COMMIT, '--plan', 'plan.md', '--task', task, '--block', block,
                              '--file', str(self.file), *more], show=self.show)


FIRST = "apple 'one'\npear </dev/null\nfig <<<\"$plum\" < /dev/null\n"


class Compare(Case):
    def test_an_equal_file_gives_one_line_with_its_address_and_checksum(self):
        self.assertEqual(self.run_check(FIRST), 0, self.err)
        self.assertEqual(self.out.count('\n'), 1)
        for part in ('equal:', 'D1', 'step 1', 'placeholders filled in: 0'):
            self.assertIn(part, self.out)
        self.assertTrue(self.out.endswith(' ' + hashlib.sha256(FIRST.encode()).hexdigest() + '\n'))

    def test_a_difference_names_the_first_line_and_shows_no_content(self):
        for content, line in ((FIRST.replace('pear', 'SECRETWORD'), 2),
                              (FIRST.replace('apple', 'SECRETWORD').replace('fig', 'x'), 1),
                              (FIRST.replace("pear </dev/null\n", ''), 2),
                              (FIRST + 'SECRETWORD\n', 4), (FIRST + '\n', 4),
                              (FIRST[:-1], 4), ('', 1), (FIRST.replace('\n', '\r\n'), 1),
                              (FIRST.replace('pear ', 'pear  '), 2), ('\ufeff' + FIRST, 1),
                              (FIRST.encode() + b'\xff\x00', 4)):
            with self.subTest(line=line, content=content[:20]):
                self.assertEqual(self.run_check(content), 1)
                self.assertRegex(self.out, r'\bline %d\b' % line)
                self.assertNotIn('SECRETWORD', self.out + self.err)
                self.assertNotIn('pear', self.out + self.err)

    def test_an_empty_line_in_a_block_counts(self):
        self.assertEqual(self.run_check('oak\n\nelm\n', 'D2'), 0)
        self.assertEqual(self.run_check('oak\nelm\n', 'D2'), 1)


class Placeholders(Case):
    def filled(self, red, green='kiwi', other=None):
        return "A='%s'\nB='%s' C='%s'\n" % (red, green, red if other is None else other)

    def test_a_filled_placeholder_is_equal_and_counted_but_not_shown(self):
        for value in ('plum', '/a/b-c_d.e', 'x@y:z=1+2,3', '0' * 40):
            self.assertEqual(self.run_check(self.filled(value), 'D1', '3'), 0, value)
            self.assertIn('placeholders filled in: 2', self.out)
            self.assertNotIn(value + ' ', self.out)

    def test_an_unfilled_placeholder_is_a_failure(self):
        text = "A='<the red fruit, 3 words>'\nB='<the green fruit>' C='<the red fruit, 3 words>'\n"
        self.assertEqual(self.run_check(text, 'D1', '3'), 1)
        self.assertRegex(self.out, r'\bline 1\b')

    def test_no_unsafe_character_comes_in_through_a_placeholder(self):
        for bad in ('', 'a b', "a'b", 'a"b', 'a$b', 'a`b', 'a;b', 'a\nb', 'a\\b', 'a|b', 'a&b',
                    'a<b', 'a>b', 'a(b', 'a*b', 'a#b', 'a~b', 'a\tb', '\u00e9', 'a\0b',
                    "a'; plum '", '-oplum'):
            with self.subTest(bad=bad):
                self.assertEqual(self.run_check(self.filled(bad), 'D1', '3'), 1)

    def test_one_placeholder_has_one_value_in_a_block(self):
        self.assertEqual(self.run_check(self.filled('plum', other='pear'), 'D1', '3'), 1)
        self.assertRegex(self.out, r'\bline 2\b')

    def test_the_text_around_a_placeholder_must_be_equal(self):
        self.assertEqual(self.run_check(self.filled('plum').replace('B=', 'X='), 'D1', '3'), 1)

    def test_a_placeholder_that_is_not_plain_is_refused(self):
        # With no quotes, or with a digit first, it would pass as plain text,
        # and a file that nobody filled in would be equal.
        for word in ('<the small one>', "'<40 hex digits>'", '<2 words>'):
            self.plan = PLAN.replace("apple 'one'", 'apple ' + word)
            for text in (word, "'plum'"):
                with self.subTest(word=word, text=text):
                    self.assertEqual(self.run_check(FIRST.replace("'one'", text)), 2)
                    self.assertIn('placeholder', self.err)


class Address(Case):
    def test_each_kind_of_address_is_found(self):
        for text, task, block, more in (
                ('first\n', 'D1', '2', ('--nth', '1')), ('second\n', 'D1', '2', ('--nth', '2')),
                ('back\n', 'D1', 'rollback', ()), (FIRST, 'D1', '1', ('--nth', '1')),
                ('look\n', 'D1', 'status', ()), ('flint\n', 'D10', '1', ()),
                ('new\n', 'D1', 'lost-token', ('--nth', '1')), ('restart\n', 'D1', 'lost-token', ('--nth', '2')),
                ('last\n### Task D9: not a heading\n**Rollback:** not a label\n', 'D1', 'last-resort', ())):
            with self.subTest(task=task, block=block, more=more):
                self.assertEqual(self.run_check(text, task, block, *more), 0, self.err)

    def test_a_block_that_is_not_there_is_never_equal(self):
        for task, block, more in (('D3', '1', ()), ('D9', '1', ()), ('D1', '4', ()), ('D1', '10', ()),
                                  ('D2', 'rollback', ()), ('D2', 'status', ()), ('D1', '2', ('--nth', '3')),
                                  ('D1', '2', ('--nth', '0')), ('D1', '1', ('--nth', '-1')),
                                  ('D1', '1', ('--nth', '2')), ('D1', 'other', ()), ('', '1', ())):
            for content in ('', 'first\n'):
                with self.subTest(task=task, block=block, more=more):
                    self.assertEqual(self.run_check(content, task, block, *more), 2)

    def test_two_blocks_need_an_ordinal(self):
        self.assertEqual(self.run_check('first\n', 'D1', '2'), 2)

    def test_a_task_that_is_not_there_once_is_refused(self):
        for text, count in ((PLAN + '\n### Task D1: again\n', '2 headings'), (PLAN.replace('### Task D1:', '### Task E1:'), '0 headings')):
            self.plan = text
            self.assertEqual(self.run_check(FIRST, 'D1', '1', '--nth', '1'), 2)
            self.assertIn(count, self.err)

    def test_a_double_step_is_refused_also_with_an_ordinal(self):
        self.plan = PLAN.replace('**Step 2:', '**Step 1:')
        self.assertEqual(self.run_check(FIRST, 'D1', '1', '--nth', '1'), 2)
        self.assertIn('more than one part "1"', self.err)

    def test_a_block_before_the_first_step_is_refused(self):
        self.plan = PLAN.replace('- [ ] **Step 1: One block.** Text.', 'Text.')
        self.assertEqual(self.run_check('first\n', 'D1', '2', '--nth', '1'), 2)
        self.assertIn('before its first step', self.err)

    def test_a_block_with_no_end_is_refused(self):
        self.plan = PLAN + '\n```bash\nopen\n'
        self.assertEqual(self.run_check(FIRST), 2)
        self.assertIn('no end', self.err)

    def test_a_longer_fence_is_refused(self):
        # A shell fence inside a longer one is an example and no block to run.
        self.plan = PLAN.replace('Expected shape:', '````text\n```bash\nplum\n```\n````')
        self.assertEqual(self.run_check(FIRST, 'D1', '1', '--nth', '1'), 2)
        self.assertIn('four backquotes', self.err)

    def test_a_block_file_that_cannot_be_read_is_an_error(self):
        self.assertEqual(self.run_check(None), 2)
        self.file.mkdir()
        self.assertEqual(self.run_check(None), 2)

    def test_every_argument_is_needed(self):
        full = ['--commit', COMMIT, '--plan', 'plan.md', '--task', 'D1', '--block', '1', '--file', str(self.file)]
        self.file.write_text(FIRST)
        self.assertEqual(self.run_main(full, show=self.show), 0, self.err)
        for at in range(0, len(full), 2):
            self.assertEqual(self.run_main(full[:at] + full[at + 2:], show=self.show), 2, full[at])


class Commit(Case):
    """The plan comes out of the commit, and git is the only process."""

    def git(self, *words):
        # No configuration of the user is read, and none is written.
        env = {'PATH': os.environ['PATH'], 'HOME': str(self.dir), 'GIT_CONFIG_NOSYSTEM': '1',
               'GIT_CONFIG_GLOBAL': os.devnull}
        return subprocess.run(['git', '-C', str(self.repo), '-c', 'user.name=reader', '-c', 'user.email=reader@example',
                               *words], env=env, check=True, capture_output=True, text=True).stdout.strip()

    def setUp(self):
        super().setUp()
        self.repo = self.dir / 'repo'
        self.repo.mkdir()
        self.git('init', '-q')
        (self.repo / 'plan.md').write_text(PLAN)
        self.git('add', 'plan.md')
        self.git('commit', '-q', '-m', 'Add the plan')
        self.head = self.git('rev-parse', 'HEAD')
        before = os.getcwd()
        self.addCleanup(os.chdir, before)
        os.chdir(self.repo)

    def ask(self, content, commit, plan='plan.md'):
        self.file.write_text(content)
        return self.run_main(['--commit', commit, '--plan', plan, '--task', 'D1', '--block', '1',
                              '--file', str(self.file)])

    def test_the_plan_of_the_commit_counts_and_not_the_one_in_the_folder(self):
        changed = FIRST.replace('pear', 'plum')
        (self.repo / 'plan.md').write_text(PLAN.replace('pear', 'plum'))
        # git does not report a change of a file with this mark.
        self.git('update-index', '--assume-unchanged', 'plan.md')
        self.assertEqual(self.ask(FIRST, self.head), 0, self.err)
        self.assertEqual(self.ask(changed, self.head), 1)

    def test_only_a_full_commit_that_git_knows_is_taken(self):
        for commit in ('HEAD', self.head[:12], self.head.upper().replace('0', 'A'), self.head + '~0', '-p', '', 'f' * 40):
            with self.subTest(commit=commit):
                self.assertEqual(self.ask(FIRST, commit), 2)

    def test_a_plan_that_the_commit_does_not_hold_is_an_error(self):
        for plan in ('other.md', '../plan.md', str(self.repo / 'plan.md'), ''):
            with self.subTest(plan=plan):
                self.assertEqual(self.ask(FIRST, self.head, plan), 2)

    def test_git_is_started_once_with_a_list_and_no_shell(self):
        done = subprocess.CompletedProcess([], 0, stdout=PLAN.encode(), stderr=b'')
        with mock.patch.dict(os.environ, {'GIT_DIR': '/other', 'GIT_CONFIG_COUNT': '0'}), \
                mock.patch.object(check.subprocess, 'run', return_value=done) as run:
            clean = {name: value for name, value in os.environ.items() if not name.startswith('GIT_')}
            self.assertEqual(self.ask(FIRST, COMMIT), 0, self.err)
        # The whole call: no replace ref, no text conversion, no GIT_ variable.
        run.assert_called_once_with(
            ['git', '--no-pager', '--no-replace-objects', 'show', '--no-textconv', COMMIT + ':plan.md'],
            capture_output=True, env=clean)
        # The script has no other way to start something.
        text = SCRIPT.read_text()
        self.assertEqual(text.count('subprocess.'), 1)
        for word in ('os.system', 'popen', 'Popen', 'exec', 'eval', 'spawn', 'shell='):
            self.assertNotIn(word, text)

    def test_a_missing_git_is_an_error_and_not_equal(self):
        with mock.patch.object(check.subprocess, 'run', side_effect=FileNotFoundError(2, 'none')):
            self.assertEqual(self.ask(FIRST, COMMIT), 2)


class RealPlan(unittest.TestCase):
    def test_each_shell_block_is_found_by_its_address_and_equals_itself(self):
        text = REAL_PLAN.read_text(encoding='utf-8')
        plan = text.encode()
        for task in CHECKED_TASKS:
            # Count the fences without the script, so that a block that the
            # script overlooks is missed here and not passed over.
            part = text.split('\n### Task %s:' % task)[1].split('\n### ')[0].split('\n## ')[0]
            bodies = re.findall(r'^```bash\n(.*?)^```$', part, re.M | re.S)
            self.assertTrue(bodies, 'no shell block in task ' + task)
            found = check.addresses(plan, task)
            self.assertEqual(len(found), len(bodies), task)
            for (block, nth), body in zip(found, bodies):
                with self.subTest(task=task, block=block, nth=nth):
                    want = check.find_block(plan, task, block, nth)
                    body = re.sub(r"'<[A-Za-z][^<>'\n]*>'", "'kiwi'", body)
                    self.assertIsNone(check.first_difference(want, body.encode()))
                    self.assertIsNotNone(check.first_difference(want, (body + 'x').encode()))


if __name__ == '__main__':
    unittest.main()
