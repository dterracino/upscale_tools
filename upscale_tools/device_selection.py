"""Select a processing device using the active backend's GPU inventory."""

from collections.abc import Callable
from typing import Literal


type ComputeMode = Literal['cpu', 'gpu', 'auto']

# The existing adapters and the native Waifu2x executable use this internally.
CPU_DEVICE_ID = -1


def select_gpu_id(
    mode: ComputeMode, gpu_id: int | None, is_available: Callable[[int], bool], backend: str,
) -> int | None:
    """Return a GPU index, or None when the CPU is selected."""
    if mode == 'cpu':
        if gpu_id is not None:
            raise ValueError('A GPU ID cannot be selected in CPU mode.')
        return None

    selected = 0 if gpu_id is None else gpu_id
    if selected < 0:
        raise ValueError('GPU IDs must be non-negative. Select CPU mode to use the CPU.')
    if is_available(selected):
        return selected
    if mode == 'auto' and (selected == 0 or not is_available(0)):
        return None
    raise ValueError(f'GPU {selected} is unavailable for {backend}.')
