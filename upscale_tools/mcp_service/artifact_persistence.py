"""Save encoded results using a durable publication journal and atomic hard links."""

import errno
import hashlib
import logging
import os
import sqlite3
import stat
import time
import unicodedata
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import IO

from pydantic import BaseModel

from .jobs import Artifact, Job, JobError, JobStore

_LOG = logging.getLogger(__name__)
_EXTENSIONS = {'png': '.png', 'webp': '.webp', 'jpeg': '.jpeg'}
_IMAGE_SUFFIXES = {*_EXTENSIONS.values(), '.jpg', '.gif', '.bmp', '.tif', '.tiff', '.avif', '.heic', '.ico', '.svg'}
_DEVICES = {'CON', 'PRN', 'AUX', 'NUL', 'CONIN$', 'CONOUT$',
            *(f'{port}{number}' for port in ('COM', 'LPT') for number in '0123456789¹²³')}
_STAGING_PREFIX = '.upscaler-stage-'


def normalize_name(name: str, output_format: str) -> str:
    """Validate a portable label, returning the name without its output extension."""
    label = unicodedata.normalize('NFC', name)
    if (not label or label[-1] in ' .' or any(
        char in '<>:"/\\|?*' or unicodedata.category(char) in ('Cc', 'Cs') for char in label
    )):
        raise JobError('invalid_name', 'Use a design name without path separators, invalid characters or trailing spaces or periods.')
    label = label.lstrip()
    suffix = Path(label).suffix.casefold()
    if suffix == _EXTENSIONS[output_format] or (output_format == 'jpeg' and suffix == '.jpg'):
        label = label[:-len(suffix)]
    elif suffix in _IMAGE_SUFFIXES:
        raise JobError('invalid_name', 'The name extension must match the encoded output format.')
    if (not label or label.startswith('.') or label[-1] in ' .' or Path(label).suffix.casefold() in _IMAGE_SUFFIXES
            or label.split('.', 1)[0].rstrip().upper() in _DEVICES
            or len(label) > 100 or len(label.encode('utf-8')) > 180):
        raise JobError('invalid_name', 'Use a non-reserved design name within 100 characters and 180 UTF-8 bytes.')
    return label


class SavedImage(BaseModel):
    name: str
    path: Path
    artifact: Artifact


class ArtifactPersistence:
    def __init__(self, store: JobStore, output_directory: str | None) -> None:
        self.store = store
        self.output_directory = Path(output_directory) if output_directory is not None else None

    def require_directory(self) -> Path:
        if self.output_directory is None or not self.output_directory.is_absolute():
            raise JobError('output_directory_unavailable', 'Configure an absolute output_directory for named images.')
        try:
            root = self.output_directory.resolve()
            temporary = self.store.files.resolve()
            if root == temporary.parent or root.is_relative_to(temporary):
                raise JobError('output_directory_unavailable', 'Choose an output_directory outside temporary job storage.')
            root.mkdir(parents=True, exist_ok=True)
            return root
        except (OSError, RuntimeError, ValueError) as error:
            raise JobError('output_directory_unavailable', 'The output directory is unavailable. Check its path and permissions.') from error

    def saved(self, job: Job) -> tuple[SavedImage | None, bool]:
        """Return the preferred available saved copy and whether a copy was ever recorded."""
        with self.store.save_transaction(write=False) as connection:
            rows = connection.execute(
                'SELECT * FROM saved_images WHERE job_id=? AND saved_at IS NOT NULL '
                'ORDER BY name_key != ? , saved_at, name_key',
                (job.job_id, job.requested_name.casefold() if job.requested_name else ''),
            ).fetchall()
        for row in rows:
            saved = self._saved_image(row)
            if self._available(saved):
                return saved, True
        return None, bool(rows)

    def temporary_artifact(self, job: Job) -> Artifact | None:
        token = job.artifact_token
        if job.result is None or token is None or job.status == 'expired':
            return None
        artifact = Artifact.model_validate_json(job.result)
        path = self.store.result_path(job.job_id, token)
        return artifact if self._available(SavedImage(name='', path=path, artifact=artifact)) else None

    def save(self, job: Job, name: str, output_format: str) -> SavedImage:
        label = normalize_name(name, output_format)
        key = label.casefold()
        if job.status in ('queued', 'running') and (job.status != 'running' or job.result is None):
            raise JobError('job_not_ready', 'The image job is still processing. Poll its status before saving.')
        try:
            if (existing := self._publish(job.job_id, key)) is not None:
                return existing
            prior, _ = self.saved(job)
            artifact = self.temporary_artifact(job)
            token = job.artifact_token
            if artifact is not None and token is not None:
                source = self.store.result_path(job.job_id, token)
            elif prior is not None:
                source, artifact = prior.path, prior.artifact
            elif job.status == 'failed' and job.result is None and job.expires is None:
                raise JobError('processing_failed', 'The job failed before producing an image to save.')
            else:
                raise JobError('artifact_unavailable', 'The processed image has expired or is missing.')
            if artifact.mime_type != f'image/{output_format}':
                raise JobError('artifact_integrity', 'The encoded image format does not match the job output format.')
            root = self.require_directory()
            with NamedTemporaryFile(dir=root, prefix=_STAGING_PREFIX, suffix='.tmp', delete=False) as output:
                staging = Path(output.name)
                try:
                    self._copy(source, output.file, artifact)
                except BaseException:
                    output.close()
                    self._remove_staging(staging)
                    raise
            reserved = False
            try:
                with self.store.save_transaction() as connection:
                    row = self._lookup(connection, job.job_id, key)
                    if row is None or (row['staging'] is None and not self._available(self._saved_image(row))):
                        destination = self._allocate(connection, root, label, _EXTENSIONS[output_format])
                        connection.execute(
                            'INSERT INTO saved_images(job_id,name_key,name,path,staging,artifact) VALUES(?,?,?,?,?,?) '
                            'ON CONFLICT(job_id,name_key) DO UPDATE SET name=excluded.name,path=excluded.path, '
                            'staging=excluded.staging,artifact=excluded.artifact,saved_at=NULL',
                            (job.job_id, key, label, str(destination), str(staging), artifact.model_dump_json()),
                        )
                        reserved = True
                result = self._publish(job.job_id, key)
                if result is None:
                    raise JobError('persistence_interrupted', 'The production save was interrupted. Retry the save.')
                _LOG.info('Saved image job %s to %s', job.job_id, result.path)
                return result
            finally:
                if not reserved:
                    self._remove_staging(staging)
        except OSError as error:
            _LOG.warning('Image job %s could not write to %s: %s', job.job_id, self.output_directory, error)
            if error.errno == errno.ENOSPC or getattr(error, 'winerror', None) == 112:
                raise JobError('persistence_disk_full', 'The production drive is full. Free space and retry saving.') from error
            if isinstance(error, PermissionError):
                raise JobError('persistence_permission_denied', 'The service cannot write to the output directory. Check its permissions and retry.') from error
            if error.errno == errno.ENAMETOOLONG or getattr(error, 'winerror', None) == 206:
                raise JobError('output_path_too_long', 'The output path is too long. Use a shorter name or output directory.') from error
            raise JobError('persistence_failed', 'Saving failed. Check the output directory and worker or service logs, then retry.') from error

    def recover(self) -> None:
        with self.store.save_transaction(write=False) as connection:
            pending = connection.execute('SELECT job_id,name_key FROM saved_images WHERE staging IS NOT NULL').fetchall()
        for row in pending:
            try:
                self._publish(str(row['job_id']), str(row['name_key']))
            except (OSError, JobError):
                _LOG.exception('Could not recover production save for job %s', row['job_id'])
        if self.output_directory is None:
            return
        try:
            root = self.require_directory()
            cutoff = time.time() - 86_400
            with self.store.save_transaction(write=False) as connection:
                active = {row['staging'] for row in connection.execute('SELECT staging FROM saved_images WHERE staging IS NOT NULL')}
            for path in root.glob(f'{_STAGING_PREFIX}*.tmp'):
                if str(path) not in active and path.lstat().st_mtime < cutoff:
                    self._remove_staging(path)
        except (OSError, JobError):
            _LOG.warning('Could not check abandoned production staging files in %s', self.output_directory, exc_info=True)

    def _publish(self, job_id: str, key: str) -> SavedImage | None:
        while True:
            failure: OSError | None = None
            with self.store.save_transaction() as connection:
                row = self._lookup(connection, job_id, key)
                if row is None:
                    return None
                saved = self._saved_image(row)
                if row['staging'] is None:
                    if self._available(saved):
                        return saved
                    return None
                staging = Path(str(row['staging']))
                root = self.require_directory()
                if (saved.path.parent != root or staging.parent != root or not staging.name.startswith(_STAGING_PREFIX)
                        or not self._available(SavedImage(name='', path=staging, artifact=saved.artifact))):
                    connection.execute('DELETE FROM saved_images WHERE job_id=? AND name_key=?', (job_id, key))
                    return None
                try:
                    os.link(staging, saved.path)
                except FileExistsError:
                    if not self._same_file(staging, saved.path):
                        # Commit the new reservation before attempting the next link.
                        destination = self._allocate(connection, root, saved.name, saved.path.suffix)
                        connection.execute('UPDATE saved_images SET path=? WHERE job_id=? AND name_key=?',
                                           (str(destination), job_id, key))
                        continue
                except OSError as error:
                    if self._same_file(staging, saved.path):
                        # The link may have reached disk before the interruption. Preserve the journal for recovery.
                        raise
                    connection.execute('DELETE FROM saved_images WHERE job_id=? AND name_key=?', (job_id, key))
                    failure = error
                if failure is None:
                    connection.execute('UPDATE saved_images SET staging=NULL,saved_at=? WHERE job_id=? AND name_key=?',
                                       (time.time(), job_id, key))
            self._remove_staging(staging)
            if failure is not None:
                raise failure
            return saved

    @staticmethod
    def _lookup(connection: sqlite3.Connection, job_id: str, key: str) -> sqlite3.Row | None:
        return connection.execute('SELECT * FROM saved_images WHERE job_id=? AND name_key=?', (job_id, key)).fetchone()

    @staticmethod
    def _saved_image(row: sqlite3.Row) -> SavedImage:
        return SavedImage(name=str(row['name']), path=Path(str(row['path'])),
                          artifact=Artifact.model_validate_json(str(row['artifact'])))

    @staticmethod
    def _allocate(connection: sqlite3.Connection, root: Path, name: str, extension: str) -> Path:
        occupied = {entry.name.casefold() for entry in root.iterdir()}
        for row in connection.execute('SELECT path FROM saved_images WHERE staging IS NOT NULL'):
            path = Path(str(row['path']))
            if path.parent == root:
                occupied.add(path.name.casefold())
        number = 1
        while True:
            filename = f'{name}{extension}' if number == 1 else f'{name} ({number}){extension}'
            if filename.casefold() not in occupied:
                return root / filename
            number += 1

    @staticmethod
    def _available(saved: SavedImage) -> bool:
        try:
            info = saved.path.lstat()
            return stat.S_ISREG(info.st_mode) and info.st_size == saved.artifact.byte_length
        except OSError:
            return False

    @staticmethod
    def _same_file(staging: Path, destination: Path) -> bool:
        try:
            return stat.S_ISREG(destination.lstat().st_mode) and staging.samefile(destination)
        except OSError:
            return False

    @staticmethod
    def _copy(source: Path, output: IO[bytes], artifact: Artifact) -> None:
        checksum = hashlib.sha256()
        size = 0
        try:
            source_file = source.open('rb')
        except FileNotFoundError as error:
            raise JobError('artifact_unavailable', 'The processed image has expired or is missing.') from error
        with source_file:
            while chunk := source_file.read(1024 * 1024):
                output.write(chunk)
                checksum.update(chunk)
                size += len(chunk)
        output.flush()
        os.fsync(output.fileno())
        if size != artifact.byte_length or checksum.hexdigest() != artifact.sha256:
            raise JobError('artifact_integrity', 'The processed image no longer matches its recorded size and hash.')

    @staticmethod
    def _remove_staging(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            _LOG.warning('Could not remove production staging file %s', path, exc_info=True)
