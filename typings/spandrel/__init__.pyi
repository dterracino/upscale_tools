from pathlib import Path
from typing import Self

from torch import Tensor, device, dtype

class ImageModelDescriptor:
    input_channels: int
    output_channels: int
    scale: int
    def to(self, *, device: device, dtype: dtype) -> Self: ...
    def eval(self) -> Self: ...
    def __call__(self, image: Tensor) -> Tensor: ...

class MaskedImageModelDescriptor: ...

class ModelLoader:
    def load_from_file(self, path: str | Path) -> ImageModelDescriptor | MaskedImageModelDescriptor: ...
