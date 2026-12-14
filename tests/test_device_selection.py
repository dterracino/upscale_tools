"""Device policy regression tests without hardware dependencies."""

import unittest
from unittest.mock import Mock

from upscale_tools.device_selection import select_gpu_id


class TestDeviceSelection(unittest.TestCase):
    def test_cpu_never_probes_for_gpus(self):
        probe = Mock()
        self.assertIsNone(select_gpu_id('cpu', None, probe, 'CUDA'))
        probe.assert_not_called()

    def test_auto_selects_first_or_requested_gpu(self):
        probe = Mock(side_effect=lambda index: index < 2)
        self.assertEqual(select_gpu_id('auto', None, probe, 'CUDA'), 0)
        self.assertEqual(select_gpu_id('gpu', 1, probe, 'CUDA'), 1)

    def test_only_auto_falls_back_when_no_gpu_exists(self):
        probe = Mock(return_value=False)
        self.assertIsNone(select_gpu_id('auto', None, probe, 'CUDA'))
        self.assertIsNone(select_gpu_id('auto', 1, probe, 'CUDA'))
        with self.assertRaisesRegex(ValueError, 'GPU 0 is unavailable'):
            select_gpu_id('gpu', None, probe, 'CUDA')

    def test_auto_rejects_unavailable_explicit_index_when_other_gpu_exists(self):
        with self.assertRaisesRegex(ValueError, 'GPU 1 is unavailable'):
            select_gpu_id('auto', 1, lambda index: index == 0, 'CUDA')
