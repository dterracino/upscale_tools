"""Regression coverage for shared configuration and CLI processing."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from upscale_tools.cli import main
from upscale_tools.upscale_session import UpscaleRequest, UpscaleSession


class TestUpscaleSession(unittest.TestCase):
    @patch('upscale_tools.upscaler.ImageUpscaler')
    def test_reuses_model_and_reports_native_and_output_scales(self, backend_class):
        backend = backend_class.return_value
        backend.get_device_info.return_value = 'GPU 0'
        backend.upscale.return_value = (Image.new('RGB', (22, 18)), Image.new('L', (22, 18)))
        session = UpscaleSession(UpscaleRequest(scale=2))

        source = Image.new('RGB', (11, 9))
        alpha = Image.new('L', source.size, 127)
        result = session.upscale(source, alpha)
        session.upscale(source, alpha)

        backend.load_model.assert_called_once_with()
        self.assertEqual(backend.upscale.call_count, 2)
        self.assertEqual(result.model.native_scale, 4)
        self.assertEqual(result.scale, 2)
        self.assertEqual(result.device, 'GPU 0')
        self.assertEqual(result.image.size, (22, 18))
        self.assertIs(result.alpha, backend.upscale.return_value[1])

    @patch('upscale_tools.upscaler.ImageUpscaler')
    def test_rejects_unexpected_output_dimensions(self, backend_class):
        backend_class.return_value.upscale.return_value = (Image.new('RGB', (21, 18)), None)
        session = UpscaleSession(UpscaleRequest(scale=2))

        with self.assertRaisesRegex(RuntimeError, 'expected'):
            session.upscale(Image.new('RGB', (11, 9)))


class TestCliTransparency(unittest.TestCase):
    @patch('upscale_tools.upscaler.ImageUpscaler')
    def test_4x_enhancement_saves_processed_colors_and_original_alpha(self, backend_class):
        with TemporaryDirectory() as workdir:
            source = Path(workdir) / 'source.png'
            output = Path(workdir) / 'output.png'
            Image.new('RGBA', (11, 9), (45, 60, 70, 90)).save(source)
            size = (44, 36)
            color = (110, 130, 150)
            backend_class.return_value.upscale.return_value = (
                Image.new('RGB', size, color), Image.new('L', size, 90),
            )
            args = ['upscale_tools', str(source), '--scale', '4x', '--mode', 'cpu', '--enhance', '--output', str(output)]
            with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()):
                main()

            with Image.open(output) as result:
                self.assertEqual(result.size, size)
                self.assertEqual(result.mode, 'RGBA')
                self.assertEqual(result.getchannel('A').getextrema(), (90, 90))
                self.assertNotEqual(result.convert('RGB').getpixel((22, 18)), color)

    @patch('upscale_tools.upscaler.ImageUpscaler')
    @patch('upscale_tools.bg_remove.rembg_remove')
    @patch('upscale_tools.bg_remove.new_session')
    def test_existing_alpha_is_kept_with_and_without_upscaling(self, _new_session, remove, backend_class):
        with TemporaryDirectory() as workdir:
            source = Path(workdir) / 'source.png'
            output = Path(workdir) / 'output.png'
            Image.new('RGBA', (11, 9), (128, 50, 30, 90)).save(source)

            for scale in (1, 2):
                with self.subTest(scale=scale):
                    size = (11 * scale, 9 * scale)
                    remove.return_value = Image.new('RGBA', size, (10, 20, 30, 200))
                    backend_class.return_value.upscale.return_value = (
                        Image.new('RGB', size), Image.new('L', size, 90),
                    )
                    args = ['upscale_tools', str(source), '--mode', 'cpu', '--remove-bg', '--output', str(output)]
                    if scale == 2:
                        args.extend(('--scale', '2x'))
                    with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()):
                        main()
                    with Image.open(output) as result:
                        self.assertEqual(result.size, size)
                        self.assertEqual(result.getchannel('A').getextrema(), (90, 90))
