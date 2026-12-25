"""The headers helper prints one header and never echoes what it refuses."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HELPER = Path(__file__).resolve().parents[2] / 'deploy' / 'client' / 'hades-mcp-headers'
TOKEN = 'ab12' * 16


class Headers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.file = Path(self.tmp.name) / 'mcp.token'

    def tearDown(self):
        self.tmp.cleanup()

    def run_helper(self, content, mode=0o600):
        self.file.write_text(content)
        self.file.chmod(mode)
        return subprocess.run(['sh', str(HELPER), str(self.file)], capture_output=True, text=True)

    def test_prints_one_json_object_with_the_bearer_header(self):
        done = self.run_helper(TOKEN + '\n')
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(done.stdout), {'Authorization': 'Bearer ' + TOKEN})

    def test_a_file_that_group_or_others_can_read_is_refused(self):
        for mode in (0o640, 0o604, 0o644, 0o610):
            done = self.run_helper(TOKEN + '\n', mode)
            self.assertNotEqual(done.returncode, 0, oct(mode))
            self.assertEqual(done.stdout, '')
            self.assertNotIn(TOKEN, done.stderr)

    def test_content_outside_the_token_alphabet_is_refused_and_not_echoed(self):
        for bad in ('', '\n', 'two words\n', 'a"b\n', 'a\\b\n', TOKEN + '\n' + TOKEN + '\n'):
            done = self.run_helper(bad)
            self.assertNotEqual(done.returncode, 0, repr(bad))
            self.assertEqual(done.stdout, '')
            if bad.strip():
                self.assertNotIn(bad.strip(), done.stderr)

    def test_a_missing_file_and_a_missing_argument_are_refused(self):
        gone = subprocess.run(['sh', str(HELPER), str(self.file)], capture_output=True, text=True)
        bare = subprocess.run(['sh', str(HELPER)], capture_output=True, text=True)
        self.assertNotEqual(gone.returncode, 0)
        self.assertNotEqual(bare.returncode, 0)
        self.assertEqual(gone.stdout + bare.stdout, '')


class EdgeCases(unittest.TestCase):
    """The cases the first four tests leave open (s36).

    `sh` fails by itself when a script is missing, with a code other than 1.
    So a refusal here must be exit 1 with the helper's own one-line reason.
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name='mcp.token', content=TOKEN.encode() + b'\n', mode=0o600):
        path = self.dir / name
        path.write_bytes(content)
        path.chmod(mode)
        return path

    def run_helper(self, *args, flags=(), **options):
        return subprocess.run([shutil.which('sh'), *flags, str(HELPER), *map(str, args)],
                              cwd=self.dir, capture_output=True, text=True, **options)

    def assert_accepted(self, done, token=TOKEN):
        self.assertEqual((done.returncode, done.stderr), (0, ''))
        self.assertEqual(done.stdout, '{"Authorization": "Bearer ' + token + '"}\n')

    def assert_refused(self, done, reason):
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertEqual(done.stdout, '')
        self.assertRegex(done.stderr, r'\Ahades-mcp-headers: [^\n]*\n\Z')
        self.assertRegex(done.stderr, reason)
        self.assertNotIn(TOKEN, done.stderr)

    def test_each_group_or_other_bit_alone_is_refused(self):
        for bit in (0o040, 0o020, 0o010, 0o004, 0o002, 0o001):
            with self.subTest(oct(bit)):
                self.assert_refused(self.run_helper(self.write(mode=0o600 | bit)), 'private')

    def test_a_read_only_file_is_accepted(self):
        self.assert_accepted(self.run_helper(self.write('read-only', mode=0o400)))

    def test_the_whole_alphabet_is_accepted_without_a_newline(self):
        token = 'azAZ09._~+/=-'
        self.assert_accepted(self.run_helper(self.write(content=token.encode())), token)

    def test_a_file_with_no_token_is_refused(self):
        for content in (b'', b'\n'):
            with self.subTest(content):
                self.assert_refused(self.run_helper(self.write(content=content)), 'empty')

    def test_more_than_one_line_is_refused(self):
        token = TOKEN.encode()
        for content in (token + b'\n\n', token + b'\n\n\n', b'\n' + token, token + b'\n' + token):
            with self.subTest(content):
                self.assert_refused(self.run_helper(self.write(content=content)), 'one line')

    def test_a_byte_outside_the_alphabet_is_refused(self):
        # dash uses the bytes 0x81 to 0x88 inside its own parser, so both ends are here.
        token = TOKEN.encode()
        for bad in (b'\r', b'\t', b' ', b'"', b'\\', b'$', b'%', b'*', b'\x7f', b'\x81', b'\x88',
                    b'\xc3\xa9', b'\xff'):
            for content in (bad + token, token + bad + token, token + bad + b'\n'):
                with self.subTest(content):
                    self.assert_refused(self.run_helper(self.write(content=content)), 'character')

    def test_a_nul_byte_is_refused(self):
        # Some shells drop NUL bytes when they read a file into a variable.
        # A shell that keeps them refuses the character instead.
        token = TOKEN.encode()
        for content in (b'\0' + token, token + b'\0' + token, token + b'\0', token + b'\0\n',
                        token + b'\n\0'):
            with self.subTest(content):
                done = self.run_helper(self.write(content=content))
                self.assert_refused(done, 'NUL|character')

    def test_a_file_over_4096_bytes_is_refused(self):
        self.assert_accepted(self.run_helper(self.write(content=b'a' * 4095 + b'\n')), 'a' * 4095)
        for content in (b'a' * 4097, b'a' * 4096 + b'\n'):
            with self.subTest(content[-1:]):
                self.assert_refused(self.run_helper(self.write(content=content)), '4096')

    def test_a_link_is_judged_by_the_file_it_leads_to(self):
        link = self.dir / 'link'
        link.symlink_to(self.write())
        self.assert_accepted(self.run_helper(link))
        self.write(mode=0o644)
        self.assert_refused(self.run_helper(link), 'private')

    def test_a_path_that_is_not_a_regular_file_is_refused(self):
        folder = self.dir / 'folder'
        folder.mkdir(mode=0o700)
        self.write('folder/mcp.token')
        pipe = self.dir / 'pipe'
        os.mkfifo(pipe, 0o600)
        for path in (folder, pipe, ''):
            with self.subTest(path):
                # The timeout matters: a read of the pipe would wait forever.
                self.assert_refused(self.run_helper(path, timeout=20), 'regular file')

    def test_a_missing_file_is_refused(self):
        (self.dir / 'broken').symlink_to(self.dir / 'gone')
        for name in ('gone', 'broken'):
            with self.subTest(name):
                self.assert_refused(self.run_helper(self.dir / name), 'no token file')

    def test_the_helper_takes_exactly_one_argument(self):
        path = self.write()
        self.assert_refused(self.run_helper(), 'one argument')
        self.assert_refused(self.run_helper(path, path), 'one argument')

    def test_a_token_given_in_place_of_the_path_is_not_echoed(self):
        self.assert_refused(self.run_helper(TOKEN), 'no token file')

    def test_unusual_file_names_are_accepted(self):
        for name in ('-mcp.token', '-', '-L', '!', '(', 'my  mcp *.token', 'new\nline'):
            with self.subTest(name):
                self.write(name)
                self.assert_accepted(self.run_helper(name))
                self.assert_accepted(self.run_helper(self.dir / name))

    @unittest.skipIf(os.geteuid() == 0, 'root can read every file')
    def test_a_file_the_user_cannot_read_is_refused(self):
        self.assert_refused(self.run_helper(self.write(mode=0o200)), 'Could not read')

    def tools(self, *names):
        folder = self.dir / 'bin'
        folder.mkdir()
        for name in names:
            (folder / name).symlink_to(shutil.which(name))
        return folder

    def test_find_and_cat_are_the_only_tools_it_needs(self):
        path = self.write()
        self.assert_accepted(self.run_helper(path, env={'PATH': str(self.tools('find', 'cat'))}))

    def test_a_find_that_fails_is_a_refusal(self):
        path = self.write()
        folder = self.tools('cat')
        env = {'PATH': str(folder)}
        self.assert_refused(self.run_helper(path, env=env), 'private')
        fake = folder / 'find'
        for body in ('echo noise >&2\nexit 1\n', 'echo match\nexit 1\n', 'exit 0\n'):
            with self.subTest(body):
                fake.write_text('#!/bin/sh\n' + body)
                fake.chmod(0o755)
                self.assert_refused(self.run_helper(path, env=env), 'private')

    def test_a_second_find_that_names_the_file_and_fails_is_a_refusal(self):
        folder = self.tools('cat')
        fake = folder / 'find'
        fake.write_text('#!/bin/sh\ncase "$*" in *-size*) echo match; exit 1 ;; esac\n'
                        f'exec "{shutil.which("find")}" "$@"\n')
        fake.chmod(0o755)
        self.assert_refused(self.run_helper(self.write(), env={'PATH': str(folder)}), 'changed')

    def assert_no_tool_sees_the_token(self, flags=(), **caller):
        """Run with a find and a cat that log their environment, then do the real work."""
        folder = self.dir / 'bin'
        folder.mkdir(exist_ok=True)
        log = self.dir / 'log'
        log.write_text('')
        for name in ('find', 'cat'):
            tool = folder / name
            tool.write_text(f'#!/bin/sh\n"{shutil.which("env")}" >> "{log}"\n'
                            f'exec "{shutil.which(name)}" "$@"\n')
            tool.chmod(0o755)
        env = {'PATH': str(folder), 'LOGGED': 'yes', **caller}
        done = self.run_helper(self.write(), flags=flags, env=env)
        self.assertEqual(done.returncode, 0)
        self.assertEqual(json.loads(done.stdout), {'Authorization': 'Bearer ' + TOKEN})
        self.assertNotIn(TOKEN, done.stderr)
        # Three entries show that the log works: find, cat, and find again.
        self.assertEqual(log.read_text().count('LOGGED=yes'), 3)
        self.assertNotIn(TOKEN, log.read_text())

    def test_a_variable_the_caller_exports_does_not_carry_the_token(self):
        # A shell keeps the export mark on a variable that it inherits.
        for name in ('token', 'content'):
            with self.subTest(name):
                self.assert_no_tool_sees_the_token(**{name: 'old'})

    def test_shell_options_do_not_reveal_the_token(self):
        # -a exports every variable, and -x prints every command.
        for flag in ('-a', '-x'):
            with self.subTest(flag):
                self.assert_no_tool_sees_the_token(flags=(flag,))

    def test_exported_bash_options_do_not_reveal_the_token(self):
        version = subprocess.run(['sh', '-c', 'echo "$BASH_VERSION"'], capture_output=True, text=True)
        if not version.stdout.strip():
            self.skipTest('sh is not bash here, and only bash reads SHELLOPTS')
        for option in ('allexport', 'xtrace'):
            with self.subTest(option):
                self.assert_no_tool_sees_the_token(SHELLOPTS=option)

    def test_git_records_the_helper_as_executable(self):
        # Git's own record is read, so the way a checkout sets modes does not matter.
        try:
            done = subprocess.run(['git', 'ls-files', '--stage', '--', str(HELPER)],
                                  cwd=Path(__file__).parent, capture_output=True, text=True)
        except FileNotFoundError:
            self.skipTest('git is not installed')
        if done.returncode != 0:
            self.skipTest('this is not a git checkout')
        self.assertEqual(done.stdout[:6], '100755')
