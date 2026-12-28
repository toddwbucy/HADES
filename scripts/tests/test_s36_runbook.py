"""The s36 runbook, read as text. Nothing of it is run here.

One rule needs a shell: that a block parses at all. `bash -n` reads each block
from a file in a temp folder and runs none of it. That proves the syntax and
not the behaviour. It does not look inside a quoted text either, such as a
command that a block hands to ssh.

A runner writes each block of the deploy part to a file and starts that file
(s36). A here-document inside a block would carry a second script through a
shell, so the three host scripts are files in the repository, and no block may
hold one. The runner has no terminal and goes by the last line of a block. So
each block stops at the first error, asks for no password, and says what it
proved.

Each rule is a function with a small failing example of its own. A rule that
was never seen to fail says nothing about the plan.
"""
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('check_runbook_block', ROOT / 'scripts' / 'check_runbook_block.py')
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

PLAN = ROOT / 'docs' / 'superpowers' / 'plans' / '2026-12-24-s36-deploy-g7.md'
DEPLOY_HEADING = '## Deploy tasks'
TASKS = tuple('D%d' % number for number in range(11))
HOST_SCRIPTS = ('deploy/s36/rollback.sh', 'deploy/s36/switch.sh', 'deploy/s36/run.sh')
SHELL_PATH = '/usr/bin:/bin'
FIRST_LINE_SHELL = re.compile(rb'#!(/bin/sh|/bin/bash|/usr/bin/bash)')
FENCE = re.compile(r'^[ \t>]*(`{3,}|~{3,})[ \t]*(\S*)')
FIRST_LINE = 'set -euo pipefail'
LABELS = ('**Gate:** go-ahead on the hub for this task.', '**Rollback:**', '**The owner is shown:**')
ENDING = re.compile(r'(?:^|[;)|&{]|\bthen|\belse|\bdo)[ \t]*echo "(?:PROVED|SHOWN): [^\s"]')
# What shows that a block with root runs on the backend host. The second is for
# the two blocks that must run while ArangoDB is down, and the third is for the
# status look, which changes nothing.
GUARDS = ('if systemctl is-active --quiet arangodb3; then',
          'if [ -e /usr/local/bin/hades.pre-s36 ]',
          'if [ -d "$HOME/s36-blocks" ]; then')
GUARD_END = re.compile(r'else echo "STOP: [^"]*Nothing ran\."; exit 1; fi')


def deploy_part(text):
    """Return the lines after the deploy heading. A missing heading is an error."""
    lines = text.splitlines()
    if lines.count(DEPLOY_HEADING) != 1:
        raise ValueError('expected one heading %r' % DEPLOY_HEADING)
    return lines[lines.index(DEPLOY_HEADING) + 1:]


def split_fences(lines):
    """Return ([(language, lines)], [line outside every block])."""
    blocks, outside, fence, language, body = [], [], None, '', []
    for line in lines:
        found = FENCE.match(line)
        if fence is None:
            if found:
                fence, language, body = found.group(1), found.group(2), []
            else:
                outside.append(line)
        elif found and not found.group(2) and found.group(1).startswith(fence):
            blocks.append((language, body))
            fence = None
        else:
            body.append(line)
    if fence is not None:
        raise ValueError('a fenced block has no end')
    return blocks, outside


def fenced_blocks(lines):
    """Return (language, lines) for each fenced block. None at all is an error."""
    blocks = split_fences(lines)[0]
    if not blocks:
        raise ValueError('there is no fenced block')
    return blocks


def without_arithmetic(line):
    """Drop each $(( )) that ends on its line, so that its shifts do not count.

    $((cat <<X) | y) is a subshell in a command substitution and stays: its two
    outer brackets do not close side by side. Arithmetic that runs a command of
    its own stays too, because that command could hold a here-document.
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
        inner = line[start + 3:at]
        if at < len(line) and depth == 2 and '$(' not in inner and '`' not in inner:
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


def task_names(lines):
    """Return the name of each task heading, in order."""
    return tuple(re.findall(r'^### Task ([^:]*):', '\n'.join(lines), re.M))


def stops_at_an_error(body):
    return body[:1] == [FIRST_LINE]


def loose_sudo(lines):
    """Return the lines with a sudo that could ask for a password.

    The word in a message counts as well, so that the rule needs no reader of
    shell text.
    """
    return [line for line in lines if re.search(r'\bsudo\b(?! -n(?![\w-]))', line)]


def has_ending(body):
    """Whether a command of the block prints the line that the runner looks for."""
    return any(ENDING.search(line) for line in body if not line.lstrip().startswith('#'))


def guard_fault(body):
    """Say what is wrong with the guard of a block, or return None.

    A block that calls the backend host over ssh runs on the laptop, and has no
    guard.
    """
    at = [n for n, line in enumerate(body) if line.startswith(GUARDS)]
    if not at:
        root = [line for line in body if 'sudo' in line and 'ssh "$BACKEND"' not in line]
        return 'root with no guard' if root else None
    allowed = {FIRST_LINE, 'set +e', "trap '' HUP INT TERM PIPE"}
    if not set(body[:at[0]]) <= allowed:
        return 'a command before the guard'
    # The last resort ends every bad way with one exit in its last line.
    if body[-1] == 'exit 1' and body[-2].startswith('else echo "STOP: ') and body[-2].endswith('Nothing ran."; fi'):
        return None
    return None if GUARD_END.fullmatch(body[-1]) else 'no exit when the guard is false'


def label_faults(part):
    """Return what is wrong with the labels of a task: each once, in order."""
    outside = split_fences(part)[1]
    places = [[n for n, line in enumerate(outside) if line.startswith(label)] for label in LABELS]
    faults = [label for label, found in zip(LABELS, places) if len(found) != 1]
    if not faults and places != sorted(places):
        faults.append('the labels are not in order')
    return faults


def commands_in_text(lines):
    """Return the root commands that stand in the text and in no block.

    The checker cannot compare them, so the runner may not run them.
    """
    code = re.findall(r'`([^`]*)`', '\n'.join(split_fences(lines)[1]))
    return [text for text in code if text.startswith('sudo ') and text != 'sudo -n']


SOURCED = ('"$HOME/.cache/hades-s36/vars"', '"$HOME/s36-vars"')
VARS_WRITE = re.compile(r'>\s*"[^"]*vars"')
VARS_PRINTF = re.compile(r"\s*printf '(?:[A-Z0-9_]+=%q\\n)+' ")


def vars_writers(body):
    """Return each line of a block that writes text to a vars file.

    For a group in braces these are the lines of the group. A group whose start
    is not found is an error.
    """
    found = []
    for n, line in enumerate(body):
        if not VARS_WRITE.search(line):
            continue
        if line.startswith('}'):
            start = max(at for at in range(n) if body[at] == '{')
            found += body[start + 1:n]
        else:
            found.append(line)
    return found


def loose_vars(blocks):
    """Return the lines that write a value to a vars file as it stands.

    A block sources the file, so a blank or a dollar sign in such a value would
    be read as shell text. No writer at all is an error.
    """
    lines = [line for body in blocks for line in vars_writers(body)]
    if not lines:
        raise ValueError('no block writes a vars file')
    return [line for line in lines if not VARS_PRINTF.match(line)]


def sourced(lines):
    """Return each file that a line reads with the dot command.

    A lone dot is common in a jq filter too. There an operator or "else" follows.
    """
    return set(re.findall(r'(?:^|[;&|{(]|\bthen|\bdo)[ \t]*(?:\.|source)[ \t]+(?!else\b)("[^"]*"|[$/~.\w]\S*)',
                          '\n'.join(lines), re.M))


def syntax_fault(shell, content):
    """Say why `shell -n` does not take these bytes, or return None.

    The shell gets no input and an environment with a PATH only. So no BASH_ENV,
    SHELLOPTS or exported function of the caller can make it run something. What
    the shell prints can hold a line of the file, so only its line number is told.
    """
    if shell is None:
        return 'the shell is missing'
    with tempfile.TemporaryDirectory() as folder:
        file = os.path.join(folder, 'block')
        with open(os.open(file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as out:
            out.write(content)
        try:
            done = subprocess.run([shell, '-n', file], stdin=subprocess.DEVNULL, capture_output=True,
                                  env={'PATH': SHELL_PATH}, cwd=folder, timeout=20)
        except FileNotFoundError:
            return 'the shell is missing'
        except subprocess.TimeoutExpired:
            return 'the shell did not end in time'
    if done.returncode == 0 and not done.stderr:
        return None
    line = re.search(rb'block: (?:line )?([0-9]+):', done.stderr)
    return 'exit %d, first complaint in line %s' % (done.returncode, line.group(1).decode() if line else 'unknown')


def bash():
    return shutil.which('bash', path=SHELL_PATH)


def block_syntax_faults(plan, tasks):
    """Return one text for each shell block that does not parse, and for each
    task with no shell block. The blocks come from the checker's own finder."""
    faults = []
    for task in tasks:
        blocks = check.blocks_of(plan, task)
        if not blocks:
            faults.append('task %s: no shell block was found' % task)
        for block, nth, lines in blocks:
            fault = syntax_fault(bash(), b'\n'.join(lines) + b'\n')
            if fault:
                faults.append('task %s, block %s, number %d: %s' % (task, block, nth, fault))
    return faults


def task_block(task, block, nth=None):
    """Return the lines of one block of the plan, at the checker's address."""
    return [line.decode('utf-8') for line in check.find_block(PLAN.read_bytes(), task, block, nth)]


class Syntax(unittest.TestCase):
    """The syntax check itself, on made-up text."""
    # Each holds the word "plum", which no message may repeat.
    BROKEN = {'an open quote': b'echo "plum\n', 'a missing fi': b'if true; then\n  echo plum\n',
              # bash only warns here and exits 0, so standard error must count.
              'a here-document with no end': b'cat <<END\nplum\n'}

    def plan(self, body):
        return b'### Task D0: a\n- [ ] **Step 1: b**\n```bash\necho kiwi\n```\n```bash\n%s```\n### Task D1: c\n' % body

    def test_a_good_text_passes(self):
        self.assertIsNone(syntax_fault(bash(), b'if true; then\n  echo "plum"\nfi\n'))

    def test_each_broken_text_fails_and_is_not_repeated(self):
        for name, body in self.BROKEN.items():
            with self.subTest(name=name):
                fault = syntax_fault(bash(), body)
                self.assertIsNotNone(fault)
                self.assertNotIn('plum', fault)
                self.assertNotIn('unknown', fault)

    def test_a_broken_block_is_named_by_its_task_and_address(self):
        for name, body in self.BROKEN.items():
            with self.subTest(name=name):
                faults = block_syntax_faults(self.plan(body), ['D0'])
                self.assertEqual(len(faults), 1)
                self.assertTrue(faults[0].startswith('task D0, block 1, number 2: '), faults)
                self.assertNotIn('plum', faults[0])

    def test_a_task_with_no_block_is_a_fault(self):
        self.assertEqual(block_syntax_faults(self.plan(b'echo plum\n'), ['D0', 'D1']),
                         ['task D1: no shell block was found'])

    def test_a_missing_shell_is_a_fault(self):
        self.assertEqual(syntax_fault(None, b'true\n'), 'the shell is missing')
        self.assertEqual(syntax_fault('/nonexistent/bash', b'true\n'), 'the shell is missing')

    def test_nothing_of_the_file_is_run(self):
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder, 'marker')
            # Without -n this one line makes the marker.
            self.assertIsNone(syntax_fault(bash(), b': > "%s"\n' % os.fsencode(marker)))
            self.assertFalse(marker.exists())

    def test_nothing_of_the_caller_reaches_the_shell(self):
        with tempfile.TemporaryDirectory() as folder:
            marker, start = Path(folder, 'marker'), Path(folder, 'start')
            start.write_text(': > "%s"\n' % marker)
            with mock.patch.dict(os.environ, BASH_ENV=str(start), ENV=str(start), SHELLOPTS='verbose', BASHOPTS='extglob'):
                # With SHELLOPTS=verbose the shell would print the line, and that would be a fault.
                self.assertIsNone(syntax_fault(bash(), b'true\n'))
            self.assertFalse(marker.exists())


class Finders(unittest.TestCase):
    def test_each_form_of_a_here_document_is_found(self):
        for line in ('cat <<END', "tee f <<'END'", 'cat <<"END"', 'cat <<-END', 'cat << END',
                     'cat 3<<\\END', 'read -r a <<<"$b"', 'x=$((cat <<END) | wc -l)',
                     'n=$((1 << 2)); cat <<END', 'n=$(( $(cat <<END) + 1 ))'):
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
        lines = ['text', '```bash', 'one', '', 'two', '```', '  ~~~', 'three', '  ~~~', '> ```sh', '> four', '> ```']
        self.assertEqual(split_fences(lines), ([('bash', ['one', '', 'two']), ('', ['three']),
                                                ('sh', ['> four'])], ['text']))

    def test_no_block_and_a_block_with_no_end_are_errors(self):
        for lines in ([], ['only text'], ['```bash', 'one']):
            with self.assertRaises(ValueError):
                fenced_blocks(lines)

    def test_a_task_ends_at_the_next_heading(self):
        lines = ['### Task D3: a', 'in', '### Task D4: b', 'out', '## End']
        self.assertEqual(task_part(lines, 'D3'), ['in'])
        self.assertEqual(task_part(lines, 'D4'), ['out'])
        self.assertEqual(task_names(lines), ('D3', 'D4'))
        with self.assertRaises(ValueError):
            task_part(lines, 'D5')

    def test_a_block_must_start_with_the_stop_at_the_first_error(self):
        self.assertTrue(stops_at_an_error(['set -euo pipefail', 'plum']))
        for body in ([], ['plum'], ['set -eu', 'plum'], ['', 'set -euo pipefail'],
                     ['plum', 'set -euo pipefail']):
            self.assertFalse(stops_at_an_error(body), body)

    def test_a_sudo_that_could_ask_is_found(self):
        for line in ('sudo plum', 'sudo -v', 'x=$(sudo plum)', 'sudo -n plum | sudo pear',
                     "ssh there 'sudo plum'", 'sudo', 'sudo -nv', 'sudo -u kiwi -n plum'):
            self.assertEqual(loose_sudo([line]), [line])
        for line in ('sudo -n plum', "ssh there 'sudo -n plum'", 'pseudo plum', 'sudo -n'):
            self.assertEqual(loose_sudo([line]), [])

    def test_an_ending_must_be_printed_by_a_command(self):
        for line in ('echo "PROVED: plum"', '  echo "SHOWN: the owner judges"', '401) echo "PROVED: plum" ;;',
                     'if a; then echo "PROVED: plum"; fi'):
            self.assertTrue(has_ending(['a', line]), line)
        for line in ('# echo "PROVED: plum"', 'echo "STOP: not PROVED: plum"', 'echo "PROVED"',
                     'x=PROVED: ', "note 'echo \"PROVED: plum\"'", 'echo "PROVED: "'):
            self.assertFalse(has_ending(['a', line]), line)

    def test_a_block_with_root_needs_a_guard_that_ends_with_an_error(self):
        end = 'else echo "STOP: not here. Nothing ran."; exit 1; fi'
        for guard in GUARDS:
            self.assertIsNone(guard_fault([FIRST_LINE, guard, 'sudo -n plum', end]))
        self.assertIsNone(guard_fault([FIRST_LINE, 'plum']))
        self.assertIsNone(guard_fault([FIRST_LINE, 'ssh "$BACKEND" \'sudo -n plum\'']))
        for body in ([FIRST_LINE, 'sudo -n plum'],
                     [FIRST_LINE, 'sudo -n plum', GUARDS[0], end],
                     [FIRST_LINE, GUARDS[0], 'sudo -n plum', 'else echo "STOP: not here. Nothing ran."; fi'],
                     [FIRST_LINE, GUARDS[0], 'sudo -n plum', 'fi']):
            self.assertIsNotNone(guard_fault(body), body)

    def test_a_task_needs_each_label_once_and_in_order(self):
        good = [LABELS[0] + ' More.', 'text', '**Rollback:** none.', '**The owner is shown:**']
        self.assertEqual(label_faults(good), [])
        self.assertEqual(label_faults(good[1:]), [LABELS[0]])
        self.assertEqual(label_faults(['**Gate:** later.'] + good[1:]), [LABELS[0]])
        self.assertEqual(label_faults(good + good[2:3]), [LABELS[1]])
        self.assertEqual(label_faults(good[:3] + ['```', good[3], '```']), [LABELS[2]])
        self.assertTrue(label_faults([good[0], good[3], good[2]]))

    def test_a_value_that_is_written_as_it_stands_is_found(self):
        good = ['{', "  printf 'PLUM=%q\\n' \"$a\"", "  printf 'PEAR=%q\\nKIWI_2=%q\\n' a b", '} > "$S36/vars"']
        self.assertEqual(loose_vars([good, ["printf 'PLUM=%q\\n' \"$a\" >> \"$HOME/s36-vars\""]]), [])
        for line in ("printf 'PLUM=%s\\n' \"$a\"", "printf 'PLUM=%q\\nPEAR=%s\\n' a b", 'echo "PLUM=$a"'):
            self.assertEqual(loose_vars([good[:1] + [line] + good[1:]]), [line])
            self.assertEqual(loose_vars([[line + ' >> "$S36/vars"']]), [line + ' >> "$S36/vars"'])
        for blocks in ([], [['printf plum > "$S36/pear"']]):
            with self.assertRaises(ValueError):
                loose_vars(blocks)

    def test_each_file_that_a_line_sources_is_found(self):
        self.assertEqual(sourced(['. "$A/plum"', 'x=1; . pear', 'a && source "kiwi"', 'if a; then . ~/lime; fi',
                                  'cat . "fig"', "jq 'if .a then . else (. == 1) end'"]),
                         {'"$A/plum"', 'pear', '"kiwi"', '~/lime;'})

    def test_a_value_written_with_q_comes_back_whole(self):
        # A made-up text in the form of Task D0 step 2, in the shell that runs the blocks.
        values = {'ONE': 'two words', 'TWO': "a 'quote' and \"another\"", 'THREE': '$HOME $(echo plum) `echo pear`',
                  'FOUR': 'plain-name_1', 'FIVE': 'https://192.0.2.1:1/mcp', 'SIX': 'a\nb\\', 'SEVEN': ''}
        text = ('set -euo pipefail\nfile=$1\nshift\n{\n'
                + ''.join("  printf '%s=%%q\\n' \"$%d\"\n" % (name, n) for n, name in enumerate(values, 1))
                + '} > "$file"\nunset ' + ' '.join(values) + '\n. "$file"\n'
                + 'printf \'%s\\0\' ' + ' '.join('"$%s"' % name for name in values) + '\n')
        with tempfile.TemporaryDirectory() as folder:
            script, written = Path(folder, 'made-up.sh'), Path(folder, 'vars')
            script.write_text(text)
            done = subprocess.run([bash(), str(script), str(written), *values.values()], stdin=subprocess.DEVNULL,
                                  capture_output=True, env={'PATH': SHELL_PATH}, cwd=folder, timeout=20)
            lines = written.read_text().splitlines()
        self.assertEqual((done.returncode, done.stderr), (0, b''))
        self.assertEqual(done.stdout.decode().split('\0')[:-1], list(values.values()))
        # A plain value stands as it is, so the patterns of the blocks still match
        # it. An empty one is two quotes, which "=." would take for a value.
        self.assertEqual(len(lines), len(values))
        self.assertIn('FOUR=plain-name_1', lines)
        self.assertIn('FIVE=https://192.0.2.1:1/mcp', lines)
        self.assertIn("SEVEN=''", lines)

    def test_a_root_command_in_the_text_is_found(self):
        self.assertEqual(commands_in_text(['Run `sudo plum` and', 'then `sudo -n pear`.']), ['sudo plum', 'sudo -n pear'])
        self.assertEqual(commands_in_text(['Each `sudo` is `sudo -n`.', '```bash', '`sudo plum`', '```']), [])


class Runbook(unittest.TestCase):
    def setUp(self):
        self.deploy = deploy_part(PLAN.read_text(encoding='utf-8'))

    def each_block(self):
        """Yield (name, lines) for each shell block of each of the eleven tasks."""
        for task in TASKS:
            blocks = [body for language, body in fenced_blocks(task_part(self.deploy, task)) if language == 'bash']
            self.assertTrue(blocks, 'no shell block in task ' + task)
            for number, body in enumerate(blocks, 1):
                yield '%s, shell block %d' % (task, number), body

    def test_the_deploy_part_has_the_eleven_tasks(self):
        self.assertEqual(task_names(self.deploy), TASKS)

    def test_no_deploy_block_holds_a_here_document(self):
        found = [line for _, body in fenced_blocks(self.deploy) for line in here_documents(body)]
        self.assertEqual(found, [])

    def test_a_block_is_a_shell_block_or_plain_text(self):
        self.assertEqual({language for language, _ in fenced_blocks(self.deploy)}, {'bash', 'text'})

    def test_every_block_stops_at_the_first_error(self):
        self.assertEqual([name for name, body in self.each_block() if not stops_at_an_error(body)], [])

    def test_no_block_can_ask_for_a_password(self):
        self.assertEqual([name for name, body in self.each_block() if loose_sudo(body)], [])

    def test_every_block_says_what_it_proved_or_who_judges(self):
        self.assertEqual([name for name, body in self.each_block() if not has_ending(body)], [])

    def test_every_block_with_root_has_its_guard(self):
        self.assertEqual([(name, guard_fault(body)) for name, body in self.each_block() if guard_fault(body)], [])

    def test_every_task_has_its_gate_its_way_back_and_what_the_owner_sees(self):
        faults = {task: label_faults(task_part(self.deploy, task)) for task in TASKS}
        self.assertEqual({task: found for task, found in faults.items() if found}, {})

    def test_no_root_command_stands_outside_a_block(self):
        self.assertEqual(commands_in_text(self.deploy), [])

    def test_every_block_parses(self):
        self.assertEqual(block_syntax_faults(PLAN.read_bytes(), TASKS), [])

    def test_the_drop_block_takes_one_answer_only_from_the_right_helper(self):
        block = [line.strip() for line in task_block('D9', '4')]
        # An open end here took a drop over a second connection for a good one.
        self.assertIn('"0 [\\"$d\\",true,false,true]") ;;', block)
        self.assertEqual([line for line in block if '"*)' in line and 'true' in line], [])
        compared = block.index('if [ "${#want}" -ne 40 ] || [ "$have" != "$want" ]; then')
        drops = [n for n, line in enumerate(block) if 'arango_login.py drop-check-db' in line]
        self.assertEqual(len(drops), 1)
        self.assertLess(compared, drops[0])

    def test_every_restart_knows_the_start_before_it_or_counts_no_answer(self):
        # A read that fails gives an empty id, and every start differs from that.
        # With a restart that fails too, the old start would pass for a new one.
        read = 'before=$(systemctl show -p InvocationID --value hades-daemon)'
        found = [(name, line.strip()) for name, body in self.each_block() for line in body if line.strip().startswith(read)]
        stop = read + ' || { echo "STOP: the daemon\'s state cannot be read. Nothing was restarted."; exit 1; }'
        self.assertEqual([line for _, line in found], [read + ' || known=no', stop, stop])
        restarts = [name for name, body in self.each_block() for line in body if 'systemctl restart hades-daemon' in line]
        self.assertEqual([name for name, _ in found], restarts)
        # The last resort goes on after a failed read, so it must remember it.
        block = [line.strip() for line in task_block('D3', 'last-resort')]
        steps = ['known=yes again=yes', read + ' || known=no',
                 'sudo -n systemctl restart hades-daemon || { again=no; echo "WARNING: the restart command failed"; }',
                 'i=0 n=0', 'if [ "$known" = no ] && [ "$again" = no ]; then', 'i=30', 'fi',
                 'while [ "$i" -lt 30 ]; do']
        places = [block.index(step) for step in steps[:6]]
        places.append(block.index('fi', places[-1]))
        places.append(block.index(steps[-1]))
        self.assertEqual(places, sorted(places))
        # Nothing between the two branches of that test and the loop.
        self.assertEqual(places[-1], places[-2] + 1)

    def test_every_value_in_a_file_that_a_block_sources_is_quoted(self):
        blocks = [body for _, body in self.each_block()]
        self.assertEqual(loose_vars(blocks), [])
        self.assertEqual(sorted(re.findall(r'([A-Z0-9_]+)=%q', '\n'.join(line for body in blocks for line in vars_writers(body)))),
                         ['BACKEND', 'CHECKOUT', 'CLONE', 'DEPLOY_REV', 'HADES_CA', 'HADES_MCP_URL', 'LAPTOP_DB',
                          'LAPTOP_USER', 'OLD_DEFAULT', 'S36'])
        # No block sources a file that these writers do not make.
        self.assertEqual(sourced([line for _, body in fenced_blocks(self.deploy) for line in body]), set(SOURCED))

    def test_an_empty_or_unfit_value_stops_before_the_vars_file_is_written(self):
        # The count of names cannot see an empty value, because %q writes quotes.
        block = task_block('D0', '2')
        write = block.index('} > "$S36/vars"')
        tested = block.index('for v in "$S36" "$BACKEND" "$top" "$DEPLOY_REV" "$url" "$ca"; do')
        self.assertLess(tested, write)
        self.assertTrue(block[tested + 1].startswith('  [ -n "$v" ] || { echo "STOP: '))
        for start in ('case "$HOME" in *[!', 'case "$url" in *[[:space:]]*) '):
            at = [n for n, line in enumerate(block) if line.startswith(start)]
            self.assertEqual(len(at), 1, start)
            self.assertLess(at[0], write)
            self.assertTrue(block[at[0]].endswith('Nothing was written."; exit 1 ;; esac'), start)

    def test_both_looks_at_the_code_name_the_commit_and_the_files_of_the_table(self):
        # Two blocks and one table hold the same list. A file that one of them
        # misses could change with nobody told.
        text = PLAN.read_text(encoding='utf-8')
        section = text.split('## The commit to deploy\n', 1)[1].split('\n## ', 1)[0]
        read = re.search(r'\*\*The commit that was read\*\* is `([0-9a-f]{40})`', section).group(1)
        table = sorted(re.findall(r'^\| `([^`]+)` \|', section, re.MULTILINE))
        self.assertGreater(len(table), 10)
        for block, nth in (('1', None), ('3', 2)):
            with self.subTest(block=block):
                lines = task_block('D0', block, nth)
                self.assertIn('READ_REV=' + read, lines)
                start = [n for n, line in enumerate(lines) if '"$READ_REV" "$DEPLOY_REV" --' in line]
                self.assertEqual(len(start), 1)
                paths = []
                for line in lines[start[0] + 1:]:
                    paths += re.findall(r"[\w./*-]+\.(?:rs|service)", line.split('||')[0])
                    if not line.endswith('\\'):
                        break
                self.assertEqual(sorted(paths), table)

    def test_every_call_of_hades_user_names_its_socket_and_its_config(self):
        # Without them a config in the login's own folder could choose the
        # socket that gets the root password.
        calls = [line for _, body in self.each_block() for line in body if line.startswith('hu() ')]
        self.assertEqual(len(calls), 8)
        for line in calls:
            with self.subTest(line=line):
                self.assertIn('sudo -n env -i PATH=/usr/bin:/bin HOME=/root HADES_CONFIG=/etc/hades/hades.yaml ', line)
                self.assertIn(' --arango-socket /run/arangodb3/arangodb.sock ', line)
        loose = [line for _, body in self.each_block() for line in body
                 if re.search(r'/hades(\.s36)? user ', line) and not line.startswith('hu() ') and '--help' not in line]
        self.assertEqual(loose, [])

    def test_a_list_that_found_something_is_shown_before_the_stop(self):
        # The command ends with an error when it finds a difference.
        for task, block in (('D4', '5'), ('D10', '1')):
            with self.subTest(task=task):
                lines = task_block(task, block)
                self.assertIn('out=$(hu list) || code=$?', lines)
                self.assertEqual([line for line in lines if 'hu list |' in line], [])

    def test_each_shipped_script_parses_in_the_shell_that_it_names(self):
        folder = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / 'deploy' / 's36').glob('*.sh'))
        self.assertEqual(folder, sorted(HOST_SCRIPTS))
        for name in (*folder, 'deploy/client/hades-mcp-headers'):
            with self.subTest(name=name):
                content = (ROOT / name).read_bytes()
                named = FIRST_LINE_SHELL.fullmatch(content.split(b'\n', 1)[0])
                self.assertIsNotNone(named, 'the first line names no shell that is known here')
                self.assertIsNone(syntax_fault(named.group(1).decode(), content))

    def test_the_host_scripts_are_files_that_task_d3_names(self):
        task = '\n'.join(task_part(self.deploy, 'D3'))
        listed = subprocess.run(['git', '-C', str(ROOT), 'ls-files', '-s', '--', *HOST_SCRIPTS],
                                capture_output=True, text=True, check=True).stdout.splitlines()
        # Nobody starts them from the repository, so git holds them as plain files.
        modes = {line.split('\t')[1]: line.split()[0] for line in listed}
        self.assertEqual(modes, dict.fromkeys(HOST_SCRIPTS, '100644'))
        for name in HOST_SCRIPTS:
            with self.subTest(name=name):
                self.assertIn(name, task)
                self.assertTrue((ROOT / name).is_file(), 'the file is missing')


if __name__ == '__main__':
    unittest.main()
