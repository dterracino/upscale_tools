import numpy as np
from numpy.typing import NDArray
from torch import device
from torch.nn import Module

class RealESRGANer:
    def __init__(
        self, *, scale: int, model_path: str, model: Module,
        tile: int, tile_pad: int, pre_pad: int, half: bool, device: device,
    ) -> None: ...
    def enhance(self, img: NDArray[np.uint8], *, outscale: int) -> tuple[NDArray[np.uint8], str]: ...
