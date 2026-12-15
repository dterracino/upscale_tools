"""Stage a bounded image from a public HTTPS attachment or an enabled test fixture."""

import asyncio
import hashlib
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import unquote, urlsplit

from PIL import Image

from .jobs import JobError
from .public_download import download_attachment
from .settings import Attachment, JobOptions, ServiceSettings

@contextmanager
def stage_attachment(
    image: Attachment, job: JobOptions, settings: ServiceSettings, directory: Path,
) -> Generator[tuple[Path, str]]:
    with NamedTemporaryFile(dir=directory, prefix='upload-', delete=False) as handle:
        staging = Path(handle.name)
    try:
        digest = hashlib.sha256()
        size = 0
        with staging.open('wb') as target:
            def write(chunk: bytes) -> None:
                nonlocal size
                size += len(chunk)
                if size > settings.max_input_bytes:
                    raise JobError('image_too_large', 'The attachment exceeds the input byte limit.')
                digest.update(chunk)
                target.write(chunk)
            fixture = _fixture_path(image.download_url, settings.fixture_directory)
            if fixture is not None:
                with fixture.open('rb') as source:
                    while chunk := source.read(64 * 1024):
                        write(chunk)
            else:
                origins = settings.attachment_origins if settings.attachment_policy == 'allowlist' else None
                asyncio.run(download_attachment(image.download_url, write, origins))
        _validate_image(staging, job, settings)
        yield staging, digest.hexdigest()
    finally:
        staging.unlink(missing_ok=True)


def _fixture_path(url: str, fixture_directory: str | None) -> Path | None:
    if fixture_directory is not None and url.startswith('file:'):
        parsed = urlsplit(url)
        if parsed.netloc:
            return None
        local_path = unquote(parsed.path)
        if os.name == 'nt' and len(local_path) > 2 and local_path[0] == '/' and local_path[2] == ':':
            local_path = local_path[1:]
        fixture_root = Path(fixture_directory).resolve()
        candidate = Path(local_path)
        source = candidate.resolve() if candidate.is_relative_to(fixture_root) else None
        if source is not None and source.is_relative_to(fixture_root) and source.is_file():
            return source
    return None


def _validate_image(path: Path, job: JobOptions, settings: ServiceSettings) -> None:
    try:
        with Image.open(path, formats=['PNG', 'JPEG', 'WEBP']) as image:
            if getattr(image, 'n_frames', 1) != 1:
                raise JobError('image_format', 'Submit a single-frame PNG, JPEG, or WebP image.')
            pixels = image.width * image.height
            upscale = job.operations.upscale
            limit = (settings.background_only_input_pixel_limit if upscale is None
                     else settings.input_pixel_limit(upscale.model, upscale.scale))
            if pixels > limit:
                raise JobError(
                    'image_too_large',
                    f'The image is {image.width:,} × {image.height:,} ({pixels:,} pixels). '
                    f'The requested operation allows up to {limit:,} input pixels. Resize the image and retry.',
                )
            if job.output.format == 'jpeg' and ('A' in image.getbands() or 'transparency' in image.info):
                raise JobError('alpha_output', 'Select PNG or WebP to preserve transparency.')
            image.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError) as error:
        raise JobError('image_format', 'Submit a valid, single-frame PNG, JPEG, or WebP image.') from error
