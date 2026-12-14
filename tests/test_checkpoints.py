"""Regression checks for checkpoint selection and on-disk integrity."""

import hashlib
import io
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from upscale_tools.checkpoints import Checkpoint
from upscale_tools.model_registry import resolve_model


class TestCheckpoints(unittest.TestCase):
    def test_valid_download_replaces_bad_cache_and_is_reused(self):
        payload = b'example checkpoint bytes'
        checkpoint = Checkpoint('model.pth', 'https://example.test/model.pth', hashlib.sha256(payload).hexdigest())
        with TemporaryDirectory() as directory, patch.dict(os.environ, UPSCALE_TOOLS_MODEL_CACHE=directory):
            destination = Path(directory) / checkpoint.filename
            destination.write_bytes(b'corrupt existing file')
            with patch('upscale_tools.checkpoints.urlopen', return_value=io.BytesIO(payload)) as download:
                self.assertEqual(checkpoint.cached_path(), destination)
                self.assertEqual(checkpoint.cached_path(), destination)
                download.assert_called_once_with(checkpoint.url, timeout=60)
            self.assertEqual(destination.read_bytes(), payload)

    def test_bad_download_is_discarded_before_loading(self):
        checkpoint = Checkpoint('model.pth', 'https://example.test/model.pth', hashlib.sha256(b'expected').hexdigest())
        with TemporaryDirectory() as directory, patch.dict(os.environ, UPSCALE_TOOLS_MODEL_CACHE=directory):
            with patch('upscale_tools.checkpoints.urlopen', return_value=io.BytesIO(b'bad')):
                with self.assertRaisesRegex(RuntimeError, 'Checkpoint hash mismatch'):
                    checkpoint.cached_path()
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_spandrel_checkpoint_requires_its_native_scale(self):
        self.assertEqual(resolve_model('spandrel', 'swinir-classical-2x', 2).native_scale, 2)
        self.assertEqual(resolve_model('spandrel', None, 4).model_id, 'swinir-real-4x')
        with self.assertRaisesRegex(ValueError, 'Scale must be 2'):
            resolve_model('spandrel', 'swinir-classical-2x', 4)
