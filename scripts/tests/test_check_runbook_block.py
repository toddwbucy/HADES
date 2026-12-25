"""The check that a block file equals its block in the runbook (s36).

The plans here are made up and hold harmless words. One test loads the real
plan, as text. Nothing of any plan is run.
"""
import contextlib
import hashlib
import importlib.util
import io
from pathlib import Path
import re
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'check_runbook_block.py'
REAL_PLAN = ROOT / 'docs' / 'superpowers' / 'plans' / '2026-12-24-s36-deploy-g7.md'
CHECKED_TASKS = ('D0', 'D1', 'D2', 'D3')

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

**Last resort: by hand.** Text.

```bash
last
### Task D9: not a heading
**Rollback:** not a label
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
"""


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.plan = self.dir / 'plan.md'
        self.file = self.dir / 'block.sh'
        self.plan.write_bytes(PLAN.encode())

    def run_check(self, content, task='D1', block='1', *more):
        if content is not None:
            self.file.write_bytes(content if isinstance(content, bytes) else content.encode())
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = check.main(['--plan', str(self.plan), '--task', task, '--block', block,
                                   '--file', str(self.file), *more])
            except SystemExit as stopped:
                code = stopped.code
        self.out, self.err = out.getvalue(), err.getvalue()
        if code != 0:
            self.assertNotIn('equal', self.out)
        return code


FIRST = "apple 'one'\npear </dev/null\nfig <<<\"$plum\" < /dev/null\n"


class Compare(Case):
    def test_an_equal_file_gives_one_line_with_its_address_and_checksum(self):
        self.assertEqual(self.run_check(FIRST), 0, self.err)
        self.assertEqual(self.out.count('\n'), 1)
        for part in ('equal', 'D1', 'step 1', hashlib.sha256(FIRST.encode()).hexdigest()):
            self.assertIn(part, self.out)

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

    def test_a_filled_placeholder_is_equal(self):
        for value in ('plum', '/a/b-c_d.e', 'x@y:z=1+2,3', '0' * 40):
            self.assertEqual(self.run_check(self.filled(value), 'D1', '3'), 0, value)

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

    def test_a_placeholder_with_no_quotes_in_the_plan_is_refused(self):
        self.plan.write_text(PLAN.replace("apple 'one'", 'apple <the small one>'))
        for text in ('<the small one>', 'plum'):
            self.assertEqual(self.run_check(FIRST.replace("'one'", text)), 2)


class Address(Case):
    def test_each_kind_of_address_is_found(self):
        for text, block, more in (('first\n', '2', ('--nth', '1')), ('second\n', '2', ('--nth', '2')),
                                  ('back\n', 'rollback', ()), (FIRST, '1', ('--nth', '1')),
                                  ('last\n### Task D9: not a heading\n**Rollback:** not a label\n',
                                   'last-resort', ())):
            with self.subTest(block=block, more=more):
                self.assertEqual(self.run_check(text, 'D1', block, *more), 0, self.err)

    def test_a_block_that_is_not_there_is_never_equal(self):
        for task, block, more in (('D3', '1', ()), ('D9', '1', ()), ('D1', '4', ()), ('D1', '10', ()),
                                  ('D2', 'rollback', ()), ('D1', '2', ('--nth', '3')),
                                  ('D1', '2', ('--nth', '0')), ('D1', '1', ('--nth', '-1')),
                                  ('D1', '1', ('--nth', '2')), ('D1', 'other', ()), ('', '1', ())):
            for content in ('', 'first\n'):
                with self.subTest(task=task, block=block, more=more):
                    self.assertEqual(self.run_check(content, task, block, *more), 2)

    def test_two_blocks_need_an_ordinal(self):
        self.assertEqual(self.run_check('first\n', 'D1', '2'), 2)

    def test_a_double_task_or_step_is_refused(self):
        for text in (PLAN + PLAN, PLAN.replace('**Step 2:', '**Step 1:')):
            self.plan.write_text(text)
            self.assertEqual(self.run_check(FIRST), 2)

    def test_a_block_with_no_end_is_refused(self):
        self.plan.write_text(PLAN + '\n```bash\nopen\n')
        self.assertEqual(self.run_check(FIRST), 2)

    def test_input_that_cannot_be_read_is_an_error(self):
        self.assertEqual(self.run_check(None), 2)
        self.file.mkdir()
        self.assertEqual(self.run_check(None), 2)
        self.file.rmdir()
        self.plan.unlink()
        self.assertEqual(self.run_check(FIRST), 2)

    def test_every_argument_is_needed(self):
        full = ['--plan', str(self.plan), '--task', 'D1', '--block', '1', '--file', str(self.file)]
        self.file.write_text(FIRST)
        for at in range(0, len(full), 2):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                check.main(full[:at] + full[at + 2:])
            self.assertEqual(stopped.exception.code, 2)


class RealPlan(Case):
    def test_each_shell_block_is_found_by_its_address_and_equals_itself(self):
        text = REAL_PLAN.read_text(encoding='utf-8')
        self.plan = REAL_PLAN
        for task in CHECKED_TASKS:
            # Count the fences without the script, so that a block that the
            # script overlooks is missed here and not passed over.
            part = text.split('\n### Task %s:' % task)[1].split('\n### ')[0].split('\n## ')[0]
            bodies = re.findall(r'^```bash\n(.*?)^```$', part, re.M | re.S)
            self.assertTrue(bodies, 'no shell block in task ' + task)
            found = check.addresses(REAL_PLAN.read_bytes(), task)
            self.assertEqual(len(found), len(bodies), task)
            for (block, nth), body in zip(found, bodies):
                with self.subTest(task=task, block=block, nth=nth):
                    body = re.sub(r"'<[A-Za-z][^<>'\n]*>'", "'kiwi'", body)
                    self.assertEqual(self.run_check(body, task, block, '--nth', str(nth)), 0, self.err)
                    self.assertEqual(self.run_check(body + 'x', task, block, '--nth', str(nth)), 1)


if __name__ == '__main__':
    unittest.main()
