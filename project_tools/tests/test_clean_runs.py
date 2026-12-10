import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from project_tools import clean_runs as cleaner


class CleanRunsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ('README.md', 'configs/training.json', 'source.py', 'input.csv',
                     'notebook.ipynb', '.git/config', '.venv/file',
                     'artifacts/splits/file', 'artifacts/preparation/file',
                     'artifacts/final_test/holdout_receipt.json'):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'protected')
        for target in (*cleaner._TARGETS, cleaner._BACKUP):
            path = self.root / target / 'nested' / 'result'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'generated')

    def snapshot(self):
        return {p.relative_to(self.root).as_posix(): p.read_bytes()
                for p in self.root.rglob('*') if p.is_file()}

    def test_plan_is_read_only(self):
        before = self.snapshot()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            cleaner.clean(_root=self.root)
        self.assertEqual(self.snapshot(), before)
        self.assertIn(str(self.root / cleaner._TARGETS[0]), output.getvalue())

    def test_invalid_confirmation_never_writes(self):
        for kwargs in (dict(confirm='wrong', stopped=True),
                       dict(confirm=cleaner._TOKEN), dict(stopped=True)):
            with self.subTest(kwargs=kwargs):
                before = self.snapshot()
                with self.assertRaises(ValueError):
                    cleaner.clean(_root=self.root, **kwargs)
                self.assertEqual(self.snapshot(), before)

    def test_plan_with_backups_is_read_only(self):
        before = self.snapshot()
        with contextlib.redirect_stdout(io.StringIO()) as output:
            cleaner.clean(_root=self.root, include_backups=True)
        self.assertEqual(self.snapshot(), before)
        self.assertIn(str(self.root / cleaner._BACKUP), output.getvalue())

    def test_missing_training_marker_refuses(self):
        (self.root / 'configs/training.json').unlink()
        with self.assertRaisesRegex(ValueError, 'marker'):
            cleaner.clean(_root=self.root, confirm=cleaner._TOKEN, stopped=True)
        self.assertTrue((self.root / cleaner._TARGETS[0]).exists())

    def check_clean_and_repeat(self, backups):
        before = self.snapshot()
        for _ in range(2):
            cleaner.clean(_root=self.root, confirm=cleaner._TOKEN, stopped=True,
                          include_backups=backups)
        for target in cleaner._TARGETS:
            self.assertFalse((self.root / target).exists())
        self.assertEqual((self.root / cleaner._BACKUP).exists(), not backups)
        excluded = (*cleaner._TARGETS, *((cleaner._BACKUP,) if backups else ()))
        for name, data in before.items():
            if not any(Path(name).is_relative_to(p) for p in excluded):
                self.assertEqual((self.root / name).read_bytes(), data)

    def test_clean_preserves_backups(self):
        self.check_clean_and_repeat(False)

    def test_clean_includes_backups(self):
        self.check_clean_and_repeat(True)

    def test_missing_marker_refuses(self):
        (self.root / 'README.md').unlink()
        with self.assertRaisesRegex(ValueError, 'marker'):
            cleaner.clean(_root=self.root, confirm=cleaner._TOKEN, stopped=True)
        self.assertTrue((self.root / cleaner._TARGETS[0]).exists())

    def test_last_target_file_refuses_all(self):
        last = self.root / cleaner._TARGETS[-1]
        shutil.rmtree(last)
        last.write_text('file', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Expected directory'):
            cleaner.clean(_root=self.root, confirm=cleaner._TOKEN, stopped=True)
        self.assertTrue((self.root / cleaner._TARGETS[0]).exists())

    def test_reparse_point_refuses_all(self):
        original = Path.lstat
        for relative in ('.', 'artifacts', 'artifacts/final_test/recovery/nested/result'):
            with self.subTest(relative=relative):
                flagged = self.root / relative
                def lstat(path, *args, **kwargs):
                    info = original(path, *args, **kwargs)
                    if path == flagged:
                        return mock.Mock(st_mode=info.st_mode, st_file_attributes=0x400)
                    return info
                with mock.patch.object(Path, 'lstat', lstat):
                    with self.assertRaisesRegex(ValueError, 'reparse'):
                        cleaner.clean(_root=self.root, confirm=cleaner._TOKEN, stopped=True)
                self.assertTrue((self.root / cleaner._TARGETS[0]).exists())

    def test_last_target_symlink_refuses_all(self):
        last = self.root / cleaner._TARGETS[-1]
        shutil.rmtree(last)
        try:
            last.symlink_to(self.root / cleaner._TARGETS[0], target_is_directory=True)
        except OSError as exc:
            self.skipTest(f'Creating symbolic links requires privileges: {exc}')
        with self.assertRaisesRegex(ValueError, 'Unsafe link'):
            cleaner.clean(_root=self.root, confirm=cleaner._TOKEN, stopped=True)
        self.assertTrue((self.root / cleaner._TARGETS[0]).exists())

    def test_partial_permission_error_reports_target(self):
        real = shutil.rmtree
        second = self.root / cleaner._TARGETS[1]
        def remove(path):
            if path == second:
                raise PermissionError('denied')
            real(path)
        with mock.patch.object(cleaner.shutil, 'rmtree', remove):
            with self.assertRaises(RuntimeError) as error:
                cleaner.clean(_root=self.root, confirm=cleaner._TOKEN, stopped=True)
        self.assertIn(str(second), str(error.exception))
        self.assertIn(str(self.root / cleaner._TARGETS[0]), str(error.exception))
        self.assertIn('partial', str(error.exception))
        self.assertTrue(second.exists())

    def test_main_partial_error_exits_nonzero(self):
        real = shutil.rmtree
        second = self.root / cleaner._TARGETS[1]
        def remove(path):
            if path == second:
                raise PermissionError('denied')
            real(path)
        stderr = io.StringIO()
        with mock.patch.object(cleaner, '_ROOT', self.root), mock.patch.object(cleaner.shutil, 'rmtree', remove):
            with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                cleaner.main(['--confirm', cleaner._TOKEN, '--stopped'])
        self.assertNotEqual(error.exception.code, 0)
        self.assertIn(str(second), stderr.getvalue())
        self.assertIn(str(self.root / cleaner._TARGETS[0]), stderr.getvalue())
        self.assertIn('partial', stderr.getvalue())
        self.assertTrue(second.exists())

    def test_documented_cli_in_temporary_copy(self):
        package = self.root / 'project_tools'
        package.mkdir()
        (package / '__init__.py').write_text('', encoding='utf-8')
        shutil.copyfile(cleaner.__file__, package / 'clean_runs.py')
        command = [sys.executable, '-m', 'project_tools.clean_runs', '--confirm',
                   'DELETE_GENERATED_RUNS', '--stopped', '--include-backups']
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8',
                   PYTHONPATH=str(self.root))
        for _ in range(2):
            result = subprocess.run(command, cwd=self.root, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        for target in (*cleaner._TARGETS, cleaner._BACKUP):
            self.assertFalse((self.root / target).exists())
        self.assertEqual((self.root / 'artifacts/final_test/holdout_receipt.json').read_bytes(), b'protected')
        self.assertEqual((self.root / 'source.py').read_bytes(), b'protected')


if __name__ == '__main__':
    unittest.main()
