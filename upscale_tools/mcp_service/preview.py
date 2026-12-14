"""Encode and locate temporary, original-resolution previews."""

import stat
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image

from .jobs import Job, JobStore

# Leave room for base64 expansion and the MCP envelope within Secure MCP Tunnel's 10 MiB limit.
MAX_PREVIEW_BYTES = 7 * 1024 * 1024


def write_preview(destination: Path, image: Image.Image, alpha: Image.Image | None, size: tuple[int, int]) -> None:
    """Resize the final processed pixels and publish an alpha-preserving PNG atomically."""
    with NamedTemporaryFile(dir=destination.parent, prefix='preview-', delete=False) as target:
        staging = Path(target.name)
    try:
        with ExitStack() as stack:
            if alpha is not None:
                image = stack.enter_context(image.copy())
                if alpha.size != image.size:
                    alpha = stack.enter_context(alpha.resize(image.size, Image.Resampling.LANCZOS))
                image.putalpha(alpha)
            if image.size != size:
                image = stack.enter_context(image.resize(size, Image.Resampling.LANCZOS))
            image.save(staging, 'PNG', optimize=True)
        if staging.stat().st_size > MAX_PREVIEW_BYTES:
            raise ValueError('The original-resolution PNG exceeds the preview delivery limit.')
        staging.replace(destination)
    finally:
        staging.unlink(missing_ok=True)


def available_preview(store: JobStore, job: Job) -> Path | None:
    token = job.artifact_token
    if job.status not in ('succeeded', 'failed') or job.result is None or token is None:
        return None
    path = store.preview_path(job.job_id, token)
    try:
        info = path.lstat()
    except OSError:
        return None
    return path if stat.S_ISREG(info.st_mode) and 0 < info.st_size <= MAX_PREVIEW_BYTES else None
