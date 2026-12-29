"""The end of deploy/s36/rollback.sh: when it may say that the daemon is back.

This is the one test that runs a part of a host script (s36). It takes the text
from the comment above listening() to the end of the file. That part writes no
file, and the test looks for that before each run. Its PATH holds one folder of
stand-ins and nothing else, so the real systemctl cannot be reached.
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROLLBACK = Path(__file__).resolve().parents[2] / 'deploy' / 's36' / 'rollback.sh'
START = '# The daemon listens when a start other than "$1" is active and has logged both\n'
MARKERS = (START, '\nlistening() {\n', '\nbefore=$(systemctl show ', '\nsystemctl restart "$unit" ')
WRITES = ('cp ', 'mv ', 'rm ', 'install', '>>', 'restorecon')
HEAD = '''set -u
unit=made-up-daemon
id=made-up-run
end() { echo "MADE-UP END $1"; exit "$1"; }
'''

# The stand-ins use what the shell has built in, because PATH holds nothing else.
# Each writes its call down. FOLDER is where the test keeps the made-up answers.
STAND_INS = {
    # The n-th "show" gives line n of the file "shows", and the last line goes on
    # for ever. "failed" is a read that ends with an error and prints nothing.
    'systemctl': '''#!/bin/sh
echo "systemctl $*" >> 'FOLDER/calls'
case "$1" in
  show)
    read -r n < 'FOLDER/count'
    n=$((n + 1))
    echo "$n" > 'FOLDER/count'
    i=0 answer=failed
    while [ "$i" -lt "$n" ] && read -r line; do answer=$line; i=$((i + 1)); done < 'FOLDER/shows'
    [ "$answer" != failed ] || exit 1
    [ "$answer" != empty ] || answer=
    echo "$answer" ;;
  reset-failed) ;;
  restart) read -r code < 'FOLDER/restart'; exit "$code" ;;
  is-active|is-failed) echo active ;;
  *) echo "a call that nobody expects" >> 'FOLDER/calls'; exit 99 ;;
esac
''',
    # Every start that systemd names has logged both listeners.
    'journalctl': '''#!/bin/sh
echo "journalctl $*" >> 'FOLDER/calls'
case "$1" in
  _SYSTEMD_INVOCATION_ID=?*) echo "mcp endpoint listening"; echo "daemon listening" ;;
  -u) echo "a last line" ;;
esac
''',
    'sleep': '''#!/bin/sh
echo "sleep $*" >> 'FOLDER/calls'
''',
    'cat': '''#!/bin/sh
echo "cat $*" >> 'FOLDER/calls'
echo made-up-revision
''',
    'sed': '''#!/bin/sh
while read -r line; do echo "$line"; done
''',
}


def tail(text):
    """Return the part that may run. Anything unexpected in it is an error."""
    for marker in MARKERS:
        if text.count(marker) != 1:
            raise ValueError('expected one %r' % marker)
    part = text[text.index(START):]
    for marker in MARKERS:
        if marker not in '\n' + part:
            raise ValueError('not in the part: %r' % marker)
    for word in WRITES:
        # A whole word, because "mcp endpoint" holds the letters of a copy.
        if re.search(r'(?<!\w)' + re.escape(word), part):
            raise ValueError('the part holds %r' % word)
    targets = set(re.findall(r'>\s*([^\s;)|]*)', part))
    if targets - {'/dev/null'}:
        raise ValueError('the part writes to %s' % sorted(targets))
    return part


class Rollback(unittest.TestCase):
    def rollback(self, shows, restart):
        """Run the end of the script. Return (exit code, output, calls)."""
        part = tail(ROLLBACK.read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            stubs = folder / 'stubs'
            stubs.mkdir()
            for tool, text in STAND_INS.items():
                (stubs / tool).write_text(text.replace('FOLDER', name))
                (stubs / tool).chmod(0o700)
            (folder / 'count').write_text('0\n')
            (folder / 'shows').write_text(''.join(line + '\n' for line in shows))
            (folder / 'restart').write_text('%d\n' % restart)
            (folder / 'calls').write_text('')
            script = folder / 'part.sh'
            script.write_text(HEAD + part)
            environment = {'PATH': str(stubs)}
            # The folder is the whole PATH, and it is no list of folders.
            self.assertNotIn(':', environment['PATH'])
            self.assertEqual(sorted(path.name for path in stubs.iterdir()), sorted(STAND_INS))
            for tool in STAND_INS:
                self.assertEqual(shutil.which(tool, path=environment['PATH']), str(stubs / tool))
            done = subprocess.run(['/bin/sh', str(script)], stdin=subprocess.DEVNULL, capture_output=True,
                                  text=True, env=environment, cwd=name, timeout=60)
            calls = (folder / 'calls').read_text().splitlines()
        self.assertEqual(done.stderr, '')
        self.assertNotIn('a call that nobody expects', calls)
        self.assertEqual(calls.count('systemctl restart made-up-daemon'), 1)
        self.assertEqual(done.stdout.splitlines()[-1], 'MADE-UP END %d' % done.returncode)
        return done.returncode, done.stdout, calls

    def assert_back(self, shows, restart):
        code, out, _ = self.rollback(shows, restart)
        self.assertEqual(code, 0, out)
        self.assertIn('rolled back: the daemon listens', out)
        self.assertNotIn('ROLLBACK INCOMPLETE', out)

    def assert_incomplete(self, shows, restart):
        code, out, calls = self.rollback(shows, restart)
        self.assertEqual(code, 1, out)
        self.assertNotIn('rolled back', out)
        self.assertIn('ROLLBACK INCOMPLETE: the files are restored', out)
        self.assertIn('a last line', out)
        return out, calls

    def test_a_failed_read_and_a_failed_restart_never_say_success(self):
        # The daemon from before the restart still runs, and the reads recover.
        out, calls = self.assert_incomplete(['failed', 'old'], 1)
        self.assertIn('cannot be told from a new one', out)
        # No answer can count any more, so the script does not wait for one.
        self.assertEqual([call for call in calls if call.startswith('sleep')], [])

    def test_a_failed_read_with_a_good_restart_takes_the_new_start(self):
        self.assert_back(['failed', 'new'], 0)

    def test_a_failed_restart_with_the_old_start_is_no_success(self):
        _, calls = self.assert_incomplete(['old', 'old'], 1)
        self.assertEqual(calls.count('sleep 1'), 60)

    def test_a_good_restart_with_the_old_start_is_no_success(self):
        self.assert_incomplete(['old', 'old'], 0)

    def test_a_start_that_comes_after_a_failed_restart_command_counts(self):
        self.assert_back(['old', 'old', 'failed', 'new'], 1)

    def test_an_empty_answer_is_a_known_state(self):
        for restart in (0, 1):
            with self.subTest(restart=restart):
                self.assert_back(['empty', 'empty', 'new'], restart)

    def test_the_normal_way(self):
        self.assert_back(['old', 'new'], 0)


class Tail(unittest.TestCase):
    def test_a_part_that_could_write_is_refused(self):
        good = ROLLBACK.read_text(encoding='utf-8')
        tail(good)
        for line in ('cp a b', 'mv a b', 'rm a', 'install a b', 'echo a >> b', 'restorecon a',
                     'echo a > b', 'echo a >b', 'echo a 2>b', 'echo a > "$b"'):
            with self.subTest(line=line), self.assertRaises(ValueError):
                tail(good + line + '\n')

    def test_a_missing_or_doubled_marker_is_refused(self):
        good = ROLLBACK.read_text(encoding='utf-8')
        for marker in MARKERS:
            for text in (good.replace(marker, '\n'), good + marker):
                with self.subTest(marker=marker), self.assertRaises(ValueError):
                    tail(text)

    def test_the_script_never_stops_at_an_error(self):
        # A read that fails must not stand between the restore and the restart.
        code = [line for line in ROLLBACK.read_text(encoding='utf-8').splitlines() if not line.startswith('#')]
        self.assertEqual([line for line in code if re.match(r'\s*set\b', line)], ['set -u'])


if __name__ == '__main__':
    unittest.main()
