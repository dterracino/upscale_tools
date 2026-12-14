"""Contract and persistence checks for the optional MCP service."""

import base64
import hashlib
import importlib.util
import io
import json
import sqlite3
import sys
import tempfile
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from PIL import Image

if importlib.util.find_spec('mcp') is None:
    raise unittest.SkipTest('Install the mcp extra to run MCP tests.')

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from upscale_tools.model_registry import MODELS
from upscale_tools.upscale_session import UpscaleResult
from upscale_tools.mcp_service.image_worker import ImageWorker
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
    async def test_submit_disconnect_and_save_existing_image(self):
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
                'output_directory': str(root / 'ready'),
            }), encoding='utf-8-sig')
            command = StdioServerParameters(command=sys.executable, args=['-m', 'upscale_tools.mcp_service', '--root', directory, 'serve'])
            async with Client(command, mode='legacy', read_timeout_seconds=15) as client:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', category=UserWarning)
                    self.assertIsNotNone(await client.send_ping())
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}
                self.assertEqual(tools['submit_image_job'].meta['openai/fileParams'], ['image'])
                self.assertIn('save_image_job', tools)
                self.assertNotIn('read_image_chunk', tools)
                self.assertNotIn('ui', tools['get_image_job_result'].meta or {})
                health = await client.call_tool('get_service_status', {})
                self.assertEqual(health.structured_content['worker_state'], 'offline')
                arguments = {'image': {'file_id': 'fixture', 'download_url': fixture.as_uri()},
                             'operations': {'remove_background': {}}, 'idempotency_key': 'test'}
                invalid_name = await client.call_tool('submit_image_job', {
                    **arguments, 'name': '../unsafe', 'image': {'file_id': 'bad', 'download_url': 'https://example.test/'},
                })
                self.assertEqual(invalid_name.structured_content['error_code'], 'invalid_name')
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
                pending = await client.call_tool('save_image_job', {'job_id': job_id, 'name': 'Print design'})
                self.assertEqual(pending.structured_content['error_code'], 'job_not_ready')
                duplicate = await client.call_tool('submit_image_job', arguments)
                self.assertEqual(duplicate.structured_content['job_id'], job_id)
                invalid = await client.call_tool('submit_image_job', {**arguments, 'operations': {'enhance': {}}})
                self.assertTrue(invalid.is_error)

            store = JobStore(root)
            claimed = store.claim(frozenset())
            assert claimed is not None
            payload = fixture.read_bytes()
            staged = root / 'encoded-artifact'
            staged.write_bytes(payload)
            manifest = Artifact(file_name='result.png', mime_type='image/png', width=16, height=12,
                                byte_length=len(payload), sha256=hashlib.sha256(payload).hexdigest(), effective_settings={})
            store.complete(claimed, staged, manifest, 60)

            async with Client(command, mode='auto', read_timeout_seconds=15) as client:
                status = await client.call_tool('get_image_job_status', {'job_id': job_id})
                self.assertEqual(status.structured_content['status'], 'succeeded')
                artifact = await client.call_tool('get_image_job_result', {'job_id': job_id})
                self.assertEqual(artifact.structured_content['artifact']['sha256'], manifest.sha256)
                self.assertIsNotNone(artifact.structured_content['expires_at'])
                self.assertFalse(artifact.structured_content['artifact']['persisted'])
                self.assertIsNone(artifact.structured_content['artifact']['local_path'])
                self.assertFalse(artifact.structured_content['preview_available'])
                saved = await client.call_tool('save_image_job', {'job_id': job_id, 'name': 'Print design.png'})
                self.assertFalse(saved.is_error, saved.content)
                self.assertEqual(Path(saved.structured_content['artifact']['local_path']).read_bytes(), payload)
                self.assertEqual(saved.structured_content['artifact']['file_name'], 'Print design.png')
                self.assertIsNone(saved.structured_content['expires_at'])
                result = await client.call_tool('get_image_job_result', {'job_id': job_id})
                self.assertEqual(result.structured_content['persistence']['status'], 'saved')
                self.assertTrue(result.structured_content['artifact']['persisted'])
                self.assertNotIn('chunk_base64', result.meta or {})
                self.assertTrue(all(item.type == 'text' for item in result.content))
                self.assertNotIn('download_tool', result.structured_content)
                missing = await client.call_tool('save_image_job', {'job_id': 'unknown', 'name': 'Print design'})
                self.assertEqual(missing.structured_content['error_code'], 'job_not_found')

    async def test_preview_is_native_png_with_processed_color_and_source_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = root / 'source.png'
            Image.new('RGBA', (16, 12), (0, 0, 255, 255)).save(fixture)
            config = {'fixture_directory': str(root), 'output_directory': str(root / 'ready')}
            (root / 'config.json').write_text(json.dumps(config), encoding='utf-8')
            settings = ServiceSettings(**config)
            store = JobStore(root)
            command = StdioServerParameters(command=sys.executable, args=['-m', 'upscale_tools.mcp_service', '--root', directory, 'serve'])
            async with Client(command, mode='auto', read_timeout_seconds=15) as client:
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}
                native_meta = tools['get_image_job_preview'].meta or {}
                self.assertNotIn('openai/visibility', native_meta)
                self.assertNotIn('ui', native_meta)
                self.assertNotIn('show_image_job_preview', tools)
                self.assertNotIn('ui', tools['get_image_job_result'].meta or {})
                options = {'image': {'file_id': 'fixture', 'download_url': fixture.as_uri()}, 'name': 'WebP production',
                           'operations': {'upscale': {'model': 'swinir-classical-2x', 'scale': 2}},
                           'output': {'format': 'webp', 'preview': True}}
                submission = await client.call_tool('submit_image_job', options)
                self.assertFalse(submission.is_error, submission.content)
                job_id = submission.structured_content['job_id']
                not_ready = await client.call_tool('get_image_job_preview', {'job_id': job_id})
                self.assertEqual(not_ready.structured_content['error_code'], 'preview_unavailable')
                with patch('upscale_tools.mcp_service.image_worker.UpscaleSession') as session:
                    session.return_value.upscale.return_value = UpscaleResult(
                        Image.new('RGB', (32, 24), (255, 0, 0)), Image.new('L', (32, 24), 137),
                        MODELS['swinir-classical-2x'], 2, 'CPU',
                    )
                    ImageWorker(store, settings, 'cpu', None, None).run(once=True)
                result = await client.call_tool('get_image_job_result', {'job_id': job_id})
                self.assertEqual(result.structured_content['status'], 'succeeded')
                self.assertTrue(result.structured_content['preview_available'])
                self.assertEqual(result.structured_content['artifact']['mime_type'], 'image/webp')
                preview = await client.call_tool('get_image_job_preview', {'job_id': job_id})
                self.assertFalse(preview.is_error, preview.content)
                self.assertEqual(len(preview.content), 1)
                image = preview.content[0]
                self.assertEqual(image.type, 'image')
                self.assertEqual(image.mime_type, 'image/png')
                self.assertIsNone(preview.structured_content)
                self.assertNotIn('preview_png', preview.meta or {})
                self.assertEqual(preview.model_dump_json(by_alias=True).count(image.data), 1)
                with Image.open(io.BytesIO(base64.b64decode(image.data, validate=True))) as decoded:
                    self.assertEqual((decoded.format, decoded.size, decoded.mode), ('PNG', (16, 12), 'RGBA'))
                    self.assertEqual(decoded.getpixel((8, 6)), (255, 0, 0, 137))

                job = store.get(settings.owner, job_id)
                assert job.artifact_token is not None
                path = store.preview_path(job_id, job.artifact_token)
                with closing(sqlite3.connect(store.database)) as connection, connection:
                    connection.execute('UPDATE jobs SET expires=0 WHERE job_id=?', (job_id,))
                store.expire()
                self.assertFalse(path.exists())
                result = await client.call_tool('get_image_job_result', {'job_id': job_id})
                self.assertTrue(result.structured_content['artifact']['persisted'])
                self.assertFalse(result.structured_content['preview_available'])
