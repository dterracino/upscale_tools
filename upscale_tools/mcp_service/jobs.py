"""Persistent queue, transactional claims, and artifact ownership."""

import json
import sqlite3
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, JsonValue

from .settings import JobOptions

type JobState = Literal['queued', 'running', 'succeeded', 'failed', 'expired']
LEASE_SECONDS = 40

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY, owner TEXT NOT NULL, idem TEXT, input_hash TEXT NOT NULL,
    options TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL,
    stage TEXT, token TEXT, lease REAL, attempts INTEGER NOT NULL DEFAULT 0,
    result TEXT, expires REAL, error_code TEXT, error_message TEXT,
    UNIQUE(owner, idem)
);
CREATE INDEX IF NOT EXISTS job_queue ON jobs(status, created);
CREATE TABLE IF NOT EXISTS workers (id TEXT PRIMARY KEY, seen REAL NOT NULL, busy INTEGER NOT NULL, models TEXT NOT NULL);
"""


class JobError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class Artifact(BaseModel):
    file_name: str
    mime_type: str
    width: int
    height: int
    byte_length: int
    sha256: str
    effective_settings: dict[str, JsonValue]


class Job(BaseModel):
    job_id: str
    options: str
    status: JobState
    stage: str | None = None
    token: str | None = None
    result: str | None = None
    expires: float | None = None
    error_code: str | None = None
    error_message: str | None = None


class JobStore:
    def __init__(self, root: Path) -> None:
        self.files = root / 'files'
        self.files.mkdir(parents=True, exist_ok=True)
        self.database = root / 'jobs.sqlite3'
        with self._connect() as connection:
            connection.execute('PRAGMA journal_mode=WAL')
            connection.executescript(_SCHEMA)

    @contextmanager
    def _connect(self, *, write: bool = False) -> Generator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                if write:
                    connection.execute('BEGIN IMMEDIATE')
                yield connection
        finally:
            connection.close()

    def input_path(self, job_id: str) -> Path:
        return self.files / f'{job_id}.input'

    def result_path(self, job_id: str, token: str) -> Path:
        return self.files / f'{job_id}.{token}.output'

    def submit(self, owner: str, key: str | None, digest: str, options: JobOptions, staged: Path, capacity: int) -> Job:
        encoded = options.model_dump_json()
        with self._connect(write=True) as connection:
            if key is not None:
                prior = connection.execute('SELECT * FROM jobs WHERE owner=? AND idem=?', (owner, key)).fetchone()
                if prior is not None:
                    if (prior['input_hash'], prior['options']) != (digest, encoded):
                        raise JobError('idempotency_conflict', 'The key already belongs to a different image or request.')
                    return Job.model_validate(dict(prior))
            pending = connection.execute("SELECT count(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
            if pending >= capacity:
                raise JobError('queue_full', 'The image queue is full. Retry later with the same key.')
            job_id = str(uuid4())
            staged.replace(self.input_path(job_id))
            connection.execute(
                'INSERT INTO jobs(job_id,owner,idem,input_hash,options,status,created) VALUES(?,?,?,?,?,?,?)',
                (job_id, owner, key, digest, encoded, 'queued', time.time()),
            )
        return Job(job_id=job_id, options=encoded, status='queued')

    def get(self, owner: str, job_id: str) -> Job:
        with self._connect() as connection:
            row = connection.execute('SELECT * FROM jobs WHERE owner=? AND job_id=?', (owner, job_id)).fetchone()
        if row is None:
            raise JobError('job_not_found', 'No image job with that ID was found.')
        job = Job.model_validate(dict(row))
        if job.expires is not None and job.expires <= time.time():
            return job.model_copy(update={'status': 'expired', 'result': None})
        return job

    def readiness(self, capacity: int) -> dict[str, JsonValue]:
        with self._connect() as connection:
            pending = int(connection.execute("SELECT count(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0])
            workers = connection.execute('SELECT busy FROM workers WHERE seen>?', (time.time() - LEASE_SECONDS,)).fetchall()
        return {
            'accepting_jobs': pending < capacity, 'pending_jobs': pending, 'queue_capacity': capacity,
            'workers': ['busy' if row['busy'] else 'idle' for row in workers],
            'worker_state': 'offline' if not workers else 'idle' if any(not row['busy'] for row in workers) else 'busy',
        }

    def worker_supports(self, model: str) -> bool:
        with self._connect() as connection:
            rows = connection.execute('SELECT models FROM workers WHERE seen>?', (time.time() - LEASE_SECONDS,)).fetchall()
        return any(model in json.loads(row['models']) for row in rows)

    def heartbeat(self, worker: str, job: Job | None, models: frozenset[str] = frozenset()) -> None:
        now = time.time()
        with self._connect(write=True) as connection:
            connection.execute('INSERT OR REPLACE INTO workers VALUES(?,?,?,?)',
                               (worker, now, job is not None, json.dumps(sorted(models))))
            if job is not None:
                connection.execute('UPDATE jobs SET lease=? WHERE job_id=? AND token=? AND status=\'running\'',
                                   (now + LEASE_SECONDS, job.job_id, job.token))

    def stop_worker(self, worker: str) -> None:
        with self._connect(write=True) as connection:
            connection.execute('DELETE FROM workers WHERE id=?', (worker,))

    def claim(self, models: frozenset[str]) -> Job | None:
        now = time.time()
        with self._connect(write=True) as connection:
            exhausted = connection.execute(
                "UPDATE jobs SET status='failed', stage=NULL, error_code='worker_lost', "
                "error_message='The worker stopped during both attempts.' "
                "WHERE status='running' AND lease<? AND attempts>=2 RETURNING job_id", (now,),
            ).fetchall()
            connection.execute(
                "UPDATE jobs SET status='queued', stage=NULL, token=NULL WHERE status='running' AND lease<?", (now,),
            )
            rows = connection.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created,job_id").fetchall()
            selected: Job | None = None
            for row in rows:
                job = Job.model_validate(dict(row))
                upscale = JobOptions.model_validate_json(job.options).operations.upscale
                if upscale is not None and upscale.model not in models:
                    continue
                token = uuid4().hex
                connection.execute(
                    "UPDATE jobs SET status='running', stage='loading', token=?, lease=?, attempts=attempts+1 WHERE job_id=?",
                    (token, now + LEASE_SECONDS, job.job_id),
                )
                selected = job.model_copy(update={'status': 'running', 'token': token})
                break
        for row in exhausted:
            self._remove(self.input_path(str(row['job_id'])))
        return selected

    def stage(self, job: Job, stage: str) -> None:
        with self._connect(write=True) as connection:
            updated = connection.execute("UPDATE jobs SET stage=? WHERE job_id=? AND token=? AND status='running'",
                                         (stage, job.job_id, job.token))
            if updated.rowcount != 1:
                raise JobError('claim_lost', 'The worker no longer owns the job.')

    def complete(self, job: Job, staged: Path, artifact: Artifact, ttl: int) -> None:
        assert job.token is not None
        with self._connect(write=True) as connection:
            updated = connection.execute(
                "UPDATE jobs SET status='succeeded', result=?, expires=?, stage=NULL WHERE job_id=? AND token=? AND status='running'",
                (artifact.model_dump_json(), time.time() + ttl, job.job_id, job.token),
            )
            if updated.rowcount != 1:
                raise JobError('claim_lost', 'The worker no longer owns the job.')
            staged.replace(self.result_path(job.job_id, job.token))
        self._remove(self.input_path(job.job_id))

    def fail(self, job: Job, code: str, message: str) -> None:
        with self._connect(write=True) as connection:
            updated = connection.execute(
                "UPDATE jobs SET status='failed', stage=NULL, error_code=?, error_message=? WHERE job_id=? AND token=? AND status='running'",
                (code, message, job.job_id, job.token),
            )
        if updated.rowcount == 1:
            self._remove(self.input_path(job.job_id))

    def expire(self) -> None:
        now = time.time()
        with self._connect(write=True) as connection:
            connection.execute("UPDATE jobs SET status='expired', result=NULL WHERE status='succeeded' AND expires<=?", (now,))
            rows = connection.execute("SELECT job_id,token FROM jobs WHERE status='expired'").fetchall()
            connection.execute('DELETE FROM workers WHERE seen<?', (now - LEASE_SECONDS * 2,))
        for row in rows:
            self._remove(self.result_path(str(row['job_id']), str(row['token'])))

    def clean_orphans(self) -> None:
        with self._connect() as connection:
            rows = connection.execute("SELECT job_id, token, status FROM jobs WHERE status IN ('queued','running','succeeded')")
            keep: set[str] = set()
            for row in rows:
                job_id = str(row['job_id'])
                if row['status'] != 'succeeded':
                    keep.add(self.input_path(job_id).name)
                if row['token'] is not None:
                    keep.add(self.result_path(job_id, str(row['token'])).name)
        cutoff = time.time() - 86_400
        for path in self.files.iterdir():
            try:
                if path.name not in keep and path.is_file() and path.stat().st_mtime < cutoff:
                    self._remove(path)
            except FileNotFoundError:
                continue

    @staticmethod
    def _remove(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except PermissionError:
            # A Windows reader may still hold the file. Maintenance retries expired files.
            pass
