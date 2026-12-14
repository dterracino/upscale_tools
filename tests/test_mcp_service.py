"""Contract and persistence checks for the optional MCP service."""

import base64
import hashlib
import importlib.util
import json
import os
import sqlite3
import sys
import tempfile
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from PIL import Image

if importlib.util.find_spec('mcp') is None:
    raise unittest.SkipTest('Install the mcp extra to run MCP tests.')

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from upscale_tools.mcp_service.jobs import Artifact, JobError, JobStore
from upscale_tools.mcp_service.settings import BackgroundOptions, JobOptions, Operations, ServiceSettings


class TestImageLimits(unittest.TestCase):
    def test_large_tiled_models_keep_other_model_limits(self):
        settings = ServiceSettings(
            max_input_pixels=10_000_000, max_output_pixels=40_000_000, max_background_only_input_pixels=2_000_000,
            model_max_native_pixels={'RealESRGAN_x2plus': 4_000_000},
            model_max_output_pixels={'RealESRGAN_x2plus': 8_000_000},
        )
        self.assertEqual(settings.input_pixel_limit('swinir-classical-2x', 2), 10_000_000)
        self.assertEqual(settings.input_pixel_limit('nmkd-superscale-4x', 4), 2_500_000)
        self.assertEqual(settings.input_pixel_limit('RealESRGAN_x2plus', 2), 1_000_000)
        self.assertEqual(settings.input_pixel_limit('RealESRGAN_x2plus', 4), 500_000)
        self.assertEqual(settings.background_only_input_pixel_limit, 2_000_000)


class TestDurableQueue(unittest.TestCase):
    def test_capacity_claim_recovery_and_stale_worker_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = JobStore(root)
            options = JobOptions(operations=Operations(remove_background=BackgroundOptions()))
            payload = root / 'upload'
            payload.write_bytes(b'image')
            first = store.submit('owner', 'key', 'digest', options, payload, 1)
            payload.write_bytes(b'image')
            self.assertEqual(store.submit('owner', 'key', 'digest', options, payload, 1).job_id, first.job_id)
            with self.assertRaisesRegex(JobError, 'different image'):
                store.submit('owner', 'key', 'another hash', options, payload, 1)
            with self.assertRaisesRegex(JobError, 'queue is full'):
                store.submit('owner', None, 'digest', options, payload, 1)
            with self.assertRaisesRegex(JobError, 'No image job'):
                store.get('other', first.job_id)
            with ThreadPoolExecutor(max_workers=2) as pool:
                claims = [job for job in pool.map(store.claim, [frozenset(), frozenset()]) if job is not None]
            self.assertEqual(len(claims), 1)
            stale = claims[0]
            with closing(sqlite3.connect(store.database)) as connection, connection:
                connection.execute('UPDATE jobs SET lease=0 WHERE job_id=?', (stale.job_id,))
            retry = store.claim(frozenset())
            assert retry is not None
            self.assertNotEqual(retry.token, stale.token)
            manifest = Artifact(file_name='result.png', mime_type='image/png', width=1, height=1,
                                byte_length=5, sha256='digest', effective_settings={})
            with self.assertRaisesRegex(JobError, 'no longer owns'):
                store.complete(stale, payload, manifest, 1)
            store.complete(retry, payload, manifest, 0)
            self.assertFalse(store.input_path(first.job_id).exists())
            self.assertEqual(store.get('owner', first.job_id).status, 'expired')
            store.expire()
            assert retry.token is not None
            self.assertFalse(store.result_path(first.job_id, retry.token).exists())


class TestStdioContract(unittest.IsolatedAsyncioTestCase):
    async def test_submit_disconnect_and_fetch_multiple_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixtures = root / 'fixtures'
            fixtures.mkdir()
            fixture = fixtures / 'source.png'
            Image.new('RGB', (16, 12), 'blue').save(fixture)
            oversized = fixtures / 'oversized.png'
            Image.new('RGB', (32, 16), 'blue').save(oversized)
            (root / 'config.json').write_text(json.dumps({
                'fixture_directory': str(fixtures), 'max_background_only_input_pixels': 256,
            }), encoding='utf-8-sig')
            command = StdioServerParameters(command=sys.executable, args=['-m', 'upscale_tools.mcp_service', '--root', directory, 'serve'])
            async with Client(command, mode='legacy', read_timeout_seconds=15) as client:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', category=UserWarning)
                    self.assertIsNotNone(await client.send_ping())
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}
                self.assertEqual(tools['submit_image_job'].meta['openai/fileParams'], ['image'])
                health = await client.call_tool('get_service_status', {})
                self.assertEqual(health.structured_content['worker_state'], 'offline')
                arguments = {'image': {'file_id': 'fixture', 'download_url': fixture.as_uri()},
                             'operations': {'remove_background': {}}, 'idempotency_key': 'test'}
                rejected = await client.call_tool('submit_image_job', {
                    **arguments, 'image': {'file_id': 'example', 'download_url': 'https://files.example.test/sensitive?token=secret'},
                })
                self.assertTrue(rejected.is_error)
                self.assertIn('Attachment hostname: files.example.test.', repr(rejected.content))
                self.assertNotIn('sensitive?token=secret', repr(rejected.content))
                rejected_size = await client.call_tool('submit_image_job', {
                    **arguments, 'image': {'file_id': 'oversized', 'download_url': oversized.as_uri()},
                })
                self.assertTrue(rejected_size.is_error)
                message = rejected_size.content[0].text
                self.assertIn('32 × 16 (512 pixels)', message)
                self.assertIn('256 input pixels', message)
                queued = await client.call_tool('submit_image_job', arguments)
                self.assertFalse(queued.is_error, queued)
                job_id = queued.structured_content['job_id']
                duplicate = await client.call_tool('submit_image_job', arguments)
                self.assertEqual(duplicate.structured_content['job_id'], job_id)
                invalid = await client.call_tool('submit_image_job', {**arguments, 'operations': {'enhance': {}}})
                self.assertTrue(invalid.is_error)

            # Simulate a large result to exercise the transport above the tunnel's inline limit.
            store = JobStore(root)
            claimed = store.claim(frozenset())
            assert claimed is not None
            payload = os.urandom(11 * 1024 * 1024)
            staged = root / 'large-artifact'
            staged.write_bytes(payload)
            manifest = Artifact(file_name='result.png', mime_type='image/png', width=2000, height=2000,
                                byte_length=len(payload), sha256=hashlib.sha256(payload).hexdigest(), effective_settings={})
            store.complete(claimed, staged, manifest, 60)

            async with Client(command, mode='auto', read_timeout_seconds=15) as client:
                status = await client.call_tool('get_image_job_status', {'job_id': job_id})
                self.assertEqual(status.structured_content['status'], 'succeeded')
                artifact = await client.call_tool('get_image_job_result', {'job_id': job_id})
                self.assertEqual(artifact.structured_content['artifact']['sha256'], manifest.sha256)
                offset = 0
                digest = hashlib.sha256()
                while offset < len(payload):
                    chunk = await client.call_tool('read_image_chunk', {'job_id': job_id, 'offset': offset})
                    self.assertFalse(chunk.is_error, chunk.content)
                    decoded = base64.b64decode(chunk.meta['chunk_base64'], validate=True)
                    self.assertLessEqual(len(decoded), 256 * 1024)
                    digest.update(decoded)
                    offset = chunk.structured_content['next_offset']
                self.assertEqual(digest.hexdigest(), manifest.sha256)
