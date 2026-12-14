"""
Waifu2x-based image upscaler.

Waifu2x is an image super-resolution model originally designed for anime-style images
but works well on general images too. This implementation uses the waifu2x-python
package which wraps the waifu2x-ncnn-vulkan executable.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image

from .device_selection import CPU_DEVICE_ID, ComputeMode, select_gpu_id
from .constants import (
    SUPPORTED_SCALES,
    WAIFU2X_NOISE_LEVELS,
    ERROR_WAIFU2X_DEPS,
    ERROR_GPU_OOM
)

_waifu2x_error = ""
try:
    from waifu2x_python import Waifu2x, ProcessingConfig, ModelType
    class _TtaWaifu2x(Waifu2x):
        """Add the Vulkan flag omitted by waifu2x-python 2.0.4."""

        def _build_command(
            self, input_path: str | os.PathLike[str], output_path: str | os.PathLike[str], **overrides: object
        ) -> list[str]:
            return [*super()._build_command(input_path, output_path, **overrides), '-x']

    _tta_runner = _TtaWaifu2x
except ImportError as e:
    _waifu2x_error = str(e)
    Waifu2x = None
    ProcessingConfig = None
    ModelType = None
    _tta_runner = None

WAIFU2X_AVAILABLE = Waifu2x is not None
WAIFU2X_ERROR = _waifu2x_error
_CPU_MODE_UNSUPPORTED = (
    'Waifu2x does not support CPU mode. Use --mode gpu with a Vulkan GPU, '
    'or choose --upscaler realesrgan --mode cpu for CPU upscaling.'
)


class Waifu2xUpscaler:
    """
    Image upscaler using Waifu2x.
    
    Waifu2x was originally designed for anime/illustration upscaling but works
    on photographs too. It tends to produce sharper results than Real-ESRGAN
    but may over-sharpen in some cases.
    """
    
    def __init__(
        self, 
        scale: int = 2, 
        noise: int = 0,
        gpu_id: int | None = None,
        tta_mode: bool = False,
        *,
        mode: ComputeMode | None = None,
    ) -> None:
        """
        Initialize the Waifu2x upscaler.
        
        Args:
            scale: Upscaling factor (2 or 4, default 2)
            noise: Noise reduction level:
                   -1 = none
                   0 = none (default)
                   1 = low  
                   2 = medium
                   3 = high (most aggressive)
            gpu_id: Vulkan device index. Use None for the default device.
            tta_mode: Test-Time Augmentation mode (slower but higher quality)
                     Processes image 8 times with flips/rotations and averages
            mode: Device selection policy. Waifu2x requires a Vulkan GPU.
        
        Raises:
            ImportError: If waifu2x-python is not installed
            ValueError: If a setting is invalid or requests CPU mode
        """
        if mode == 'cpu' or gpu_id == CPU_DEVICE_ID:
            raise ValueError(_CPU_MODE_UNSUPPORTED)
        if not WAIFU2X_AVAILABLE:
            raise ImportError(ERROR_WAIFU2X_DEPS.format(error=WAIFU2X_ERROR))
        
        # Validate scale parameter (waifu2x supports 2x and 4x)
        if scale not in SUPPORTED_SCALES:
            raise ValueError(f"Scale must be {' or '.join(map(str, SUPPORTED_SCALES))}, got {scale}")
        
        # Validate noise parameter (waifu2x-python accepts -1 to 3)
        if noise not in WAIFU2X_NOISE_LEVELS:
            raise ValueError(f"Noise must be {'-'.join(map(str, WAIFU2X_NOISE_LEVELS))}, got {noise}")
        
        self.scale = scale
        self.noise = noise
        self._requested_gpu_id = gpu_id
        self._mode: ComputeMode | None = mode
        self.gpu_id = 0 if gpu_id is None else gpu_id
        self.tta_mode = tta_mode
        self.upsampler = None
        
        # Path to waifu2x-ncnn-vulkan executable
        # Look in the package directory first
        self.executable_path = self._find_executable()
    
    def _find_executable(self) -> Optional[Path]:
        """
        Find the waifu2x-ncnn-vulkan executable.
        
        Returns:
            Path to the executable, or None to use default search
        """
        # Check package directory first
        package_dir = Path(__file__).parent
        binary_path = package_dir / "waifu2x_ncnn_vulkan_binaries" / "windows" / "waifu2x-ncnn-vulkan.exe"
        
        if sys.platform == 'win32' and binary_path.is_file():
            return binary_path
        
        # Otherwise, let waifu2x-python search default locations
        return None
    
    def load_model(self) -> None:
        """
        Load the Waifu2x model.
        
        On first run, this will download the model files if needed.
        Subsequent runs will use the cached model.
        """
        runner = _tta_runner if self.tta_mode else Waifu2x
        if runner is None or ProcessingConfig is None or ModelType is None:
            raise ImportError(ERROR_WAIFU2X_DEPS.format(error=WAIFU2X_ERROR))

        config = ProcessingConfig(
            model=ModelType.CUNET,  # High-quality model
            scale=self.scale,
            noise=self.noise,
            gpu_id=self.gpu_id,
            tile_size=0,  # Auto tile size
            num_threads=4  # Number of CPU threads
        )
        
        # Initialize Waifu2x with executable path
        upsampler = runner(
            executable_path=str(self.executable_path) if self.executable_path else None,
            config=config
        )
        if self._mode is not None:
            selected = select_gpu_id(
                self._mode, self._requested_gpu_id,
                lambda index: _vulkan_device_available(upsampler.executable_path, index), 'Waifu2x Vulkan',
            )
            if selected is None:
                raise ValueError(f'No Vulkan GPU is available. {_CPU_MODE_UNSUPPORTED}')
            self.gpu_id = selected
            config.gpu_id = selected
        self.upsampler = upsampler
    
    def upscale(
        self, 
        img: Image.Image, 
        alpha_channel: Optional[Image.Image] = None
    ) -> Tuple[Image.Image, Optional[Image.Image]]:
        """
        Upscale an image using Waifu2x.
        
        Args:
            img: PIL Image in RGB mode to upscale
            alpha_channel: Optional alpha channel (will be upscaled using Lanczos)
        
        Returns:
            Tuple of (upscaled_image, upscaled_alpha_channel)
        
        Raises:
            RuntimeError: If model hasn't been loaded yet
        """
        if self.upsampler is None:
            raise RuntimeError("Model not loaded! Call load_model() first.")

        from waifu2x_python.exceptions import Waifu2xError
        
        with tempfile.TemporaryDirectory(prefix='waifu2x-') as workdir:
            input_path = Path(workdir) / 'input.png'
            output_path = Path(workdir) / 'output.png'
            img.save(input_path, 'PNG')
            try:
                result = self.upsampler.process(input_path, output_path)
            except Waifu2xError as error:
                raise self._processing_error(img.size, str(error)) from error
            if not result.success:
                message = str(result.error) if result.error is not None else 'Unknown error'
                raise self._processing_error(img.size, message) from result.error
            with Image.open(output_path) as output:
                upscaled_img = output.copy()

        upscaled_alpha = (
            alpha_channel.resize(upscaled_img.size, Image.Resampling.LANCZOS)
            if alpha_channel is not None else None
        )
        return upscaled_img, upscaled_alpha

    def _processing_error(self, size: tuple[int, int], message: str) -> RuntimeError:
        lowered = message.lower()
        if 'out of memory' in lowered or 'vkallocatememory' in lowered:
            return RuntimeError(ERROR_GPU_OOM.format(width=size[0], height=size[1], error=message))
        return RuntimeError(f'Waifu2x processing failed: {message}')
    
    def get_device_info(self) -> str:
        """Return the selected Vulkan GPU index as a display string."""
        return f'GPU {self.gpu_id}'


def _vulkan_device_available(executable_path: str, gpu_id: int) -> bool:
    # The native executable validates the GPU index even for an empty batch.
    executable = Path(executable_path).resolve()
    with tempfile.TemporaryDirectory(prefix='waifu2x-device-') as empty:
        result = subprocess.run(
            [str(executable), '-i', empty, '-o', empty, '-g', str(gpu_id), '-j', '1:1:1'],
            cwd=executable.parent, capture_output=True, encoding='utf-8', errors='replace', timeout=15,
        )
    if result.returncode == 0:
        return True
    if 'invalid gpu device' in result.stderr.lower():
        return False
    raise RuntimeError(f'Could not check Waifu2x Vulkan GPU {gpu_id}: {result.stderr.strip()}')
