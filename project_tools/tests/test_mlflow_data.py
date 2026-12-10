import tempfile
import unittest
import zipfile
import io
import contextlib
import stat
from pathlib import Path
from unittest import mock

from project_tools import mlflow_data


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'README.md').write_text('fixture', encoding='utf-8')
        (self.root / 'configs').mkdir()
        (self.root / 'configs' / 'training.json').write_text('{}', encoding='utf-8')

    def test_plan_does_not_create_files(self):
        before = sorted(str(p.relative_to(self.root)) for p in self.root.rglob('*'))
        mlflow_data.reset(_root=self.root)
        after = sorted(str(p.relative_to(self.root)) for p in self.root.rglob('*'))
        self.assertEqual(before, after)

    def test_reset_requires_both_acknowledgements(self):
        with self.assertRaises(ValueError):
            mlflow_data.reset(confirm='wrong', stopped=True, _root=self.root)
        with self.assertRaises(ValueError):
            mlflow_data.reset(confirm='DELETE_MLFLOW_DATA', _root=self.root)

    def test_confirmed_reset_archives_only_targets(self):
        for name in ('training', 'rf_xgb_adjustments'):
            target = self.root / 'artifacts' / name
            target.mkdir(parents=True)
            (target / 'model.bin').write_bytes(name.encode())
        sentinel = self.root / 'source.txt'
        sentinel.write_text('protected', encoding='utf-8')
        archive = mlflow_data.reset(confirm='DELETE_MLFLOW_DATA', stopped=True, _root=self.root)
        self.assertTrue(archive.is_file())
        self.assertFalse((self.root / 'artifacts' / 'training').exists())
        self.assertFalse((self.root / 'artifacts' / 'rf_xgb_adjustments').exists())
        self.assertEqual(sentinel.read_text(encoding='utf-8'), 'protected')
        with zipfile.ZipFile(archive) as saved:
            self.assertEqual(set(n for n in saved.namelist() if not n.endswith('/')), {
                'artifacts/training/model.bin', 'artifacts/rf_xgb_adjustments/model.bin'})

    def test_archive_failure_preserves_targets(self):
        target = self.root / 'artifacts' / 'training'
        target.mkdir(parents=True)
        (target / 'model').write_bytes(b'data')
        with mock.patch.object(mlflow_data, '_archive', side_effect=OSError('failure')):
            with self.assertRaises(OSError):
                mlflow_data.reset(confirm='DELETE_MLFLOW_DATA', stopped=True, _root=self.root)
        self.assertTrue((target / 'model').exists())

    def test_changed_target_is_not_deleted(self):
        target = self.root / 'artifacts' / 'training'
        target.mkdir(parents=True)
        (target / 'model').write_bytes(b'before')
        original = mlflow_data._archive
        def change(root, snapshot):
            result = original(root, snapshot)
            (target / 'model').write_bytes(b'after')
            return result
        with mock.patch.object(mlflow_data, '_archive', side_effect=change):
            with self.assertRaisesRegex(ValueError, 'changed'):
                mlflow_data.reset(confirm='DELETE_MLFLOW_DATA', stopped=True, _root=self.root)
        self.assertTrue(target.exists())

    def test_target_file_refused(self):
        (self.root / 'artifacts').mkdir()
        (self.root / 'artifacts' / 'training').write_text('not a directory')
        with self.assertRaises(ValueError):
            mlflow_data.reset(confirm='DELETE_MLFLOW_DATA', stopped=True, _root=self.root)

    def test_reparse_point_refused(self):
        path = self.root / 'artifacts'
        path.mkdir()
        original = Path.lstat
        def flagged(p):
            info = original(p)
            if p == path:
                return mock.Mock(st_mode=info.st_mode, st_file_attributes=0x400)
            return info
        with mock.patch.object(Path, 'lstat', flagged):
            with self.assertRaisesRegex(ValueError, 'reparse'):
                mlflow_data.reset(_root=self.root)

    def populated(self):
        for name in ('training', 'rf_xgb_adjustments'):
            target = self.root / 'artifacts' / name
            target.mkdir(parents=True, exist_ok=True)
            (target / 'model').write_bytes(name.encode())
        sentinel = self.root / 'source.txt'
        sentinel.write_bytes(b'protected')

    def assert_sources_preserved(self):
        for name in ('training', 'rf_xgb_adjustments'):
            self.assertEqual((self.root / 'artifacts' / name / 'model').read_bytes(), name.encode())
        self.assertEqual((self.root / 'source.txt').read_bytes(), b'protected')

    def confirmed(self):
        return mlflow_data.reset(confirm='DELETE_MLFLOW_DATA', stopped=True, _root=self.root)

    def test_readable_archive_missing_file_refused(self):
        self.populated()
        original = zipfile.ZipFile.write
        def omit(archive, filename, arcname=None, *args, **kwargs):
            if str(arcname).startswith('artifacts/training/'):
                return
            return original(archive, filename, arcname, *args, **kwargs)
        with mock.patch.object(zipfile.ZipFile, 'write', omit):
            with self.assertRaisesRegex(ValueError, 'inventory mismatch'):
                self.confirmed()
        self.assert_sources_preserved()
        with zipfile.ZipFile(next((self.root / 'backups/mlflow').glob('*.zip'))) as archive:
            self.assertIsNone(archive.testzip())

    def test_corrupt_archive_refused(self):
        self.populated()
        original = zipfile.ZipFile.close
        def corrupt(archive):
            writing = archive.mode == 'x' and archive.fp is not None
            path = archive.filename
            original(archive)
            if writing:
                with open(path, 'wb') as output:
                    output.write(b'corrupt')
        with mock.patch.object(zipfile.ZipFile, 'close', corrupt):
            with self.assertRaises(zipfile.BadZipFile):
                self.confirmed()
        self.assert_sources_preserved()

    def test_crc_failure_refused(self):
        self.populated()
        with mock.patch.object(zipfile.ZipFile, 'testzip', return_value='bad'):
            with self.assertRaisesRegex(ValueError, 'CRC'):
                self.confirmed()
        self.assert_sources_preserved()

    def test_archive_read_failure_refused(self):
        self.populated()
        with mock.patch.object(zipfile.ZipFile, 'testzip', side_effect=OSError('read failure')):
            with self.assertRaisesRegex(OSError, 'read failure'):
                self.confirmed()
        self.assert_sources_preserved()

    def test_source_read_failure_refused(self):
        self.populated()
        original = Path.open
        def failing(path, *args, **kwargs):
            if path.name == 'model':
                raise PermissionError('source read denied')
            return original(path, *args, **kwargs)
        with mock.patch.object(Path, 'open', failing):
            with self.assertRaises(PermissionError):
                self.confirmed()
        self.assert_sources_preserved()

    def test_collision_does_not_overwrite(self):
        self.populated()
        directory = self.root / 'backups/mlflow'
        directory.mkdir(parents=True)
        existing = directory / 'fixed-123.zip'
        existing.write_bytes(b'existing')
        with mock.patch.object(mlflow_data, 'datetime') as clock, mock.patch.object(mlflow_data.uuid, 'uuid4') as uid:
            clock.now.return_value.strftime.return_value = 'fixed'
            uid.return_value.hex = '123'
            with self.assertRaises(FileExistsError):
                self.confirmed()
        self.assertEqual(existing.read_bytes(), b'existing')
        self.assert_sources_preserved()

    def test_backup_inside_target_refused(self):
        self.populated()
        with mock.patch.object(mlflow_data, '_BACKUPS', Path('artifacts/training/backups')):
            with self.assertRaisesRegex(ValueError, 'inside a target'):
                self.confirmed()
        self.assert_sources_preserved()
        self.assertFalse((self.root / 'artifacts/training/backups').exists())

    def test_missing_marker_refused(self):
        self.populated()
        (self.root / 'README.md').unlink()
        with self.assertRaisesRegex(ValueError, 'marker'):
            self.confirmed()
        self.assert_sources_preserved()

    def test_escaping_backup_refused(self):
        self.populated()
        with mock.patch.object(mlflow_data, '_BACKUPS', Path('../outside')):
            with self.assertRaisesRegex(ValueError, 'escapes'):
                self.confirmed()
        self.assert_sources_preserved()

    def test_backup_reparse_refused(self):
        self.populated()
        path = self.root / 'backups'
        path.mkdir()
        original = Path.lstat
        def flagged(p):
            info = original(p)
            return mock.Mock(st_mode=info.st_mode, st_file_attributes=0x400) if p == path else info
        with mock.patch.object(Path, 'lstat', flagged):
            with self.assertRaisesRegex(ValueError, 'reparse'):
                self.confirmed()
        self.assert_sources_preserved()

    def test_mocked_target_nested_and_backup_symlinks_refused(self):
        self.populated()
        (self.root / 'backups').mkdir()
        original = Path.lstat
        for relative in ('artifacts/training', 'artifacts/training/model', 'backups'):
            flagged_path = self.root / relative
            def flagged(p):
                info = original(p)
                return mock.Mock(st_mode=stat.S_IFLNK, st_file_attributes=0) if p == flagged_path else info
            with self.subTest(path=relative), mock.patch.object(Path, 'lstat', flagged):
                with self.assertRaisesRegex(ValueError, 'link or reparse'):
                    self.confirmed()
            self.assert_sources_preserved()

    def test_archive_content_hash_mismatch_refused(self):
        self.populated()
        original = zipfile.ZipFile.write
        def alter(archive, filename, arcname=None, *args, **kwargs):
            if str(arcname).startswith('artifacts/training/'):
                archive.writestr(arcname, b'X' * len(b'training'))
            else:
                original(archive, filename, arcname, *args, **kwargs)
        with mock.patch.object(zipfile.ZipFile, 'write', alter):
            with self.assertRaisesRegex(ValueError, 'content mismatch'):
                self.confirmed()
        self.assert_sources_preserved()

    def test_real_links_refused(self):
        self.populated()
        with tempfile.TemporaryDirectory() as other:
            external = Path(other)
            (external / 'sentinel').write_bytes(b'outside')
            link = self.root / 'artifacts/training/link'
            try:
                link.symlink_to(external, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f'OS cannot create symlinks: {exc}')
            with self.assertRaisesRegex(ValueError, 'link or reparse'):
                self.confirmed()
            link.unlink()
            (self.root / 'backups').symlink_to(external, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'link or reparse'):
                self.confirmed()
            self.assertEqual((external / 'sentinel').read_bytes(), b'outside')
            self.assert_sources_preserved()

    def test_status_and_plan_are_read_only(self):
        def snapshot():
            result = []
            for p in sorted(self.root.rglob('*')):
                info = p.stat()
                result.append((str(p.relative_to(self.root)), info.st_size, info.st_mtime_ns,
                               p.read_bytes() if p.is_file() else None))
            return result
        before = snapshot()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            mlflow_data.status(_root=self.root)
            mlflow_data.reset(_root=self.root)
        self.assertIn('not initialized', output.getvalue())
        self.assertEqual(before, snapshot())
        self.assertFalse((self.root / 'artifacts').exists())
        self.assertFalse((self.root / 'backups').exists())

    def test_added_file_after_verified_backup_refused(self):
        self.populated()
        original = mlflow_data._archive
        def change(root, snapshot):
            archive = original(root, snapshot)
            (root / 'artifacts/rf_xgb_adjustments/new').write_bytes(b'new')
            return archive
        with mock.patch.object(mlflow_data, '_archive', side_effect=change):
            with self.assertRaisesRegex(ValueError, 'changed'):
                self.confirmed()
        self.assert_sources_preserved()

    def test_redirect_after_verified_backup_refused(self):
        self.populated()
        original_archive = mlflow_data._archive
        original_lstat = Path.lstat
        redirected = self.root / 'artifacts/rf_xgb_adjustments'
        active = False
        def change(root, snapshot):
            nonlocal active
            archive = original_archive(root, snapshot)
            active = True
            return archive
        def flagged(p):
            info = original_lstat(p)
            return mock.Mock(st_mode=info.st_mode, st_file_attributes=0x400) if active and p == redirected else info
        with mock.patch.object(mlflow_data, '_archive', side_effect=change), mock.patch.object(Path, 'lstat', flagged):
            with self.assertRaisesRegex(ValueError, 'reparse'):
                self.confirmed()
        self.assert_sources_preserved()
