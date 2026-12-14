"""Validate production saves, recovery, and isolation from temporary cleanup."""

import errno
import hashlib
import importlib.util
import io
import json
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from PIL import Image

if importlib.util.find_spec('mcp') is None:
    raise unittest.SkipTest('Install the mcp extra to run MCP tests.')

from upscale_tools.mcp_service.artifact_persistence import ArtifactPersistence, normalize_name
from upscale_tools.mcp_service.image_worker import ImageWorker
from upscale_tools.mcp_service.jobs import Artifact, JobError, JobStore
from upscale_tools.mcp_service.settings import BackgroundOptions, JobOptions, Operations, OutputOptions, ServiceSettings


class TestProductionSaves(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.ready = self.root / 'ready'
        self.store = JobStore(self.root / 'state')
        self.persistence = ArtifactPersistence(self.store, str(self.ready))
        self.settings = ServiceSettings(output_directory=str(self.ready), owner='owner')
        self.options = JobOptions(operations=Operations(remove_background=BackgroundOptions()))
        encoded = io.BytesIO()
        Image.new('RGBA', (16, 12), (20, 40, 80, 150)).save(encoded, 'PNG')
        self.payload = encoded.getvalue()
        self.artifact = Artifact(file_name='result.png', mime_type='image/png', width=16, height=12,
                                 byte_length=len(self.payload), sha256=hashlib.sha256(self.payload).hexdigest(),
                                 effective_settings={'model': 'fixture'})

    def submit(self, name=None, key=None):
        staged = self.root / 'source.png'
        staged.write_bytes(self.payload)
        return self.store.submit('owner', key, self.artifact.sha256, self.options, staged, 16, name=name)

    def render(self, name=None, ttl=60):
        queued = self.submit(name)
        claimed = self.store.claim(frozenset())
        assert claimed is not None
        self.assertEqual(queued.job_id, claimed.job_id)
        staged = self.root / 'render.png'
        staged.write_bytes(self.payload)
        return self.store.complete(claimed, staged, self.artifact, ttl)

    def test_filename_safety_and_extension(self):
        for name in ('', '   ', '../Ready', r'D:\Ready', r'\\host\dir', 'a/b', 'a\0b', 'a\t',
                     'CON.txt', 'COM¹.png', 'AUX.png', 'name.', 'name ', '.png', 'image.jpeg', 'x' * 101):
            with self.subTest(name=name), self.assertRaisesRegex(JobError, 'name'):
                normalize_name(name, 'png')
        self.assertEqual(normalize_name('This Is Fine.PNG', 'png'), 'This Is Fine')
        self.assertEqual(normalize_name('My Photo.jpg', 'jpeg'), 'My Photo')

    def test_name_in_idempotency_equivalence(self):
        first = self.submit('First', 'key')
        self.assertEqual(self.submit('First', 'key').job_id, first.job_id)
        with self.assertRaisesRegex(JobError, 'different image or request'):
            self.submit('Second', 'key')

    def test_migrate_old_queue_without_changing_existing_job(self):
        legacy = self.root / 'legacy'
        legacy.mkdir()
        with closing(sqlite3.connect(legacy / 'jobs.sqlite3')) as db, db:
            db.execute('''CREATE TABLE jobs (job_id TEXT PRIMARY KEY, owner TEXT NOT NULL,
                idem TEXT,input_hash TEXT NOT NULL,options TEXT NOT NULL,status TEXT NOT NULL,created REAL NOT NULL,
                stage TEXT, token TEXT, lease REAL, attempts INTEGER NOT NULL DEFAULT 0, result TEXT, expires REAL,
                error_code TEXT, error_message TEXT, UNIQUE(owner, idem))''')
            legacy_options = self.options.model_dump(mode='json')
            del legacy_options['output']['preview']
            db.execute('INSERT INTO jobs(job_id,owner,idem,input_hash,options,status,created) VALUES(?,?,?,?,?,?,?)',
                       ('legacy-job', 'owner', 'legacy-key', self.artifact.sha256, json.dumps(legacy_options), 'queued', 1))
        store = JobStore(legacy)
        job = store.get('owner', 'legacy-job')
        self.assertIsNone(job.requested_name)
        self.assertEqual(job.status, 'queued')
        self.assertEqual(store.submit('owner', 'legacy-key', self.artifact.sha256, self.options,
                                      self.root / 'unused', 16).job_id, 'legacy-job')

    def test_name_collisions_and_repeated_saves_across_instances(self):
        first, second = self.render(), self.render()
        barrier = Barrier(4)

        def save(args):
            job, name = args
            service = ArtifactPersistence(JobStore(self.root / 'state'), str(self.ready))
            barrier.wait(timeout=10)
            return service.save(job, name, 'png')

        with ThreadPoolExecutor(max_workers=4) as pool:
            first_a, first_b, second_a, second_b = pool.map(save, [
                (first, 'Design'), (first, 'design.png'), (second, 'Design.png'), (second, 'design'),
            ])
        self.assertEqual(first_a.path, first_b.path)
        self.assertEqual(second_a.path, second_b.path)
        self.assertEqual({first_a.path.name.casefold(), second_a.path.name.casefold()}, {'design.png', 'design (2).png'})
        self.assertEqual({path.read_bytes() for path in self.ready.iterdir()}, {self.payload})
        third = self.persistence.save(first, 'Another design', 'png')
        self.assertEqual(third.path.name, 'Another design.png')
        self.assertEqual(len(list(self.ready.iterdir())), 3)

    def test_atomic_publish_and_resume_interrupted_journal(self):
        job = self.render()
        original_link = os.link

        def interrupted(source, destination):
            self.assertFalse(destination.exists())
            self.assertEqual(source.read_bytes(), self.payload)
            original_link(source, destination)
            raise InterruptedError(errno.EINTR, 'interrupted after publication')

        with patch('upscale_tools.mcp_service.artifact_persistence.os.link', side_effect=interrupted):
            with self.assertRaises(JobError):
                self.persistence.save(job, 'Atomic', 'png')
        self.assertEqual(self.persistence.saved(job), (None, False))
        service = ArtifactPersistence(JobStore(self.root / 'state'), str(self.ready))
        service.recover()
        saved = service.save(job, 'Atomic', 'png')
        self.assertEqual(saved.path.read_bytes(), self.payload)
        self.assertEqual(list(self.ready.iterdir()), [saved.path])

    def test_saved_file_survives_expiry_and_missing_files_are_reported(self):
        job = self.render('Permanent', ttl=0)
        persisted = self.persistence.save(job, job.requested_name, 'png')
        self.store.finish_save(job)
        self.store.expire()
        self.store.clean_orphans()
        self.assertFalse(self.store.result_path(job.job_id, job.artifact_token).exists())
        reloaded = JobStore(self.root / 'state').get('owner', job.job_id)
        self.assertEqual(reloaded.status, 'expired')
        self.assertEqual(self.persistence.saved(reloaded), (persisted, True))
        self.assertEqual(self.persistence.save(reloaded, 'Second copy', 'png').path.read_bytes(), self.payload)
        for path in self.ready.iterdir():
            path.unlink()
        self.assertEqual(self.persistence.saved(reloaded), (None, True))
        with self.assertRaisesRegex(JobError, 'expired or is missing'):
            self.persistence.save(reloaded, 'Permanent', 'png')

    def test_worker_saves_automatically_and_does_not_rerender_on_disk_failure(self):
        queued = self.submit('Automatic')
        worker = ImageWorker(self.store, self.settings, 'cpu', None, None)

        def process(job, staging):
            self.assertEqual(job.job_id, queued.job_id)
            staging.write_bytes(self.payload)
            return self.artifact

        with (patch.object(worker, '_process', side_effect=process) as processor,
              patch('upscale_tools.mcp_service.artifact_persistence.os.link', side_effect=OSError(errno.ENOSPC, 'disk full'))):
            worker.run(once=True)
        processor.assert_called_once()
        failed = self.store.get('owner', queued.job_id)
        self.assertEqual(failed.error_code, 'persistence_disk_full')
        self.assertEqual(failed.status, 'failed')
        self.assertIsNotNone(self.persistence.temporary_artifact(failed))
        saved = self.persistence.save(failed, 'Automatic', 'png')
        self.store.finish_save(failed)
        self.assertEqual(self.store.get('owner', queued.job_id).status, 'succeeded')
        self.assertEqual(saved.path.read_bytes(), self.payload)

    def test_resumed_worker_skips_render_after_checkpoint(self):
        checkpoint = self.render('Resumed')
        self.assertEqual(checkpoint.status, 'running')
        with closing(sqlite3.connect(self.store.database)) as db, db:
            db.execute('UPDATE jobs SET lease=0 WHERE job_id=?', (checkpoint.job_id,))
        worker = ImageWorker(JobStore(self.root / 'state'), self.settings, 'cpu', None, None)
        with patch.object(worker, '_process') as processor:
            worker.run(once=True)
        processor.assert_not_called()
        job = self.store.get('owner', checkpoint.job_id)
        self.assertEqual(job.status, 'succeeded')
        self.assertEqual((self.ready / 'Resumed.png').read_bytes(), self.payload)

    def test_preview_failure_preserves_named_artifact(self):
        self.options = JobOptions(operations=self.options.operations, output=OutputOptions(preview=True))
        job = self.submit('Preview failure')
        worker = ImageWorker(self.store, self.settings, 'cpu', None, None)
        with (patch('upscale_tools.mcp_service.image_worker.BackgroundRemover'),
              patch('upscale_tools.mcp_service.image_worker.remove_background_pixels',
                    side_effect=lambda remover, image, alpha: (image, alpha)),
              patch('upscale_tools.mcp_service.image_worker.write_preview', side_effect=OSError('preview failure')) as preview):
            worker.run(once=True)
        preview.assert_called_once()
        completed = self.store.get('owner', job.job_id)
        self.assertEqual(completed.status, 'succeeded')
        self.assertEqual(self.persistence.saved(completed)[0].path.name, 'Preview failure.png')
        self.assertFalse(list(self.store.files.glob('*.preview.png')))

    def test_failed_expired_and_unconfigured_save_errors(self):
        self.submit()
        claimed = self.store.claim(frozenset())
        assert claimed is not None
        self.store.fail(claimed, 'test_error', 'Mock processing failure')
        failed = self.store.get('owner', claimed.job_id)
        with self.assertRaisesRegex(JobError, 'failed before producing'):
            self.persistence.save(failed, 'Failed', 'png')
        expiring = self.render(ttl=0)
        expired = self.store.get('owner', expiring.job_id)
        with self.assertRaisesRegex(JobError, 'expired or is missing'):
            self.persistence.save(expired, 'Expired', 'png')
        job = self.render()
        with self.assertRaisesRegex(JobError, 'Configure an absolute'):
            ArtifactPersistence(self.store, None).save(job, 'Unconfigured', 'png')
        with self.assertRaisesRegex(JobError, 'outside temporary job storage'):
            ArtifactPersistence(self.store, str(self.store.files / 'ready')).save(job, 'Unsafe', 'png')
