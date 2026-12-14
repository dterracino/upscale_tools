from enum import Enum
from os import PathLike

class ModelType(Enum):
    CUNET = 'models-cunet'

class ProcessingConfig:
    gpu_id: int
    def __init__(
        self, *, model: ModelType, scale: int, noise: int,
        gpu_id: int, tile_size: int, num_threads: int,
    ) -> None: ...

class ProcessResult:
    success: bool
    error: Exception | None

class Waifu2x:
    executable_path: str
    def __init__(self, *, executable_path: str | None, config: ProcessingConfig) -> None: ...
    def _build_command(
        self, input_path: str | PathLike[str], output_path: str | PathLike[str], **overrides: object,
    ) -> list[str]: ...
    def process(self, input_path: str | PathLike[str], output_path: str | PathLike[str]) -> ProcessResult: ...
