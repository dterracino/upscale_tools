"""Stage a bounded image from a configured attachment origin or test fixture."""

import hashlib
import logging
import os
import re
import time
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import unquote, urlsplit

import httpx2
from PIL import Image

from .jobs import JobError
from .settings import Attachment, JobOptions, ServiceSettings

_LOG = logging.getLogger(__name__)


@contextmanager
def stage_attachment(
    image: Attachment, job: JobOptions, settings: ServiceSettings, directory: Path,
) -> Generator[tuple[Path, str]]:
    with NamedTemporaryFile(dir=directory, prefix='upload-', delete=False) as handle:
        staging = Path(handle.name)
    try:
        digest = hashlib.sha256()
        size = 0
        with _attachment_bytes(image, settings) as chunks, staging.open('wb') as target:
            for chunk in chunks:
                size += len(chunk)
                if size > settings.max_input_bytes:
                    raise JobError('image_too_large', 'The attachment exceeds the input byte limit.')
                digest.update(chunk)
                target.write(chunk)
        _validate_image(staging, job, settings)
        yield staging, digest.hexdigest()
    finally:
        staging.unlink(missing_ok=True)


@contextmanager
def _attachment_bytes(image: Attachment, settings: ServiceSettings) -> Generator[Iterator[bytes]]:
    parsed = urlsplit(image.download_url)
    if parsed.scheme == 'file' and settings.fixture_directory and not parsed.netloc:
        local_path = unquote(parsed.path)
        if os.name == 'nt' and len(local_path) > 2 and local_path[0] == '/' and local_path[2] == ':':
            local_path = local_path[1:]
        fixture_root = Path(settings.fixture_directory).resolve()
        candidate = Path(local_path)
        source = candidate.resolve() if candidate.is_relative_to(fixture_root) else None
        if source is not None and source.is_relative_to(fixture_root) and source.is_file():
            with source.open('rb') as handle:
                yield iter(lambda: handle.read(64 * 1024), b'')
            return

    origin = f'{parsed.scheme}://{parsed.netloc.lower()}'
    if parsed.scheme != 'https' or parsed.username is not None or origin not in settings.attachment_origins:
        message = 'The attachment must come from a configured image source.'
        host = parsed.hostname or ''
        if parsed.scheme == 'https' and re.fullmatch(r'[a-z0-9.-]{1,253}', host):
            _LOG.info('Rejected attachment hostname: %s', host)
            message += f' Attachment hostname: {host}.'
        raise JobError('attachment_origin', message)
    deadline = time.monotonic() + 20
    try:
        with httpx2.Client(follow_redirects=False, trust_env=False, timeout=5) as client:
            with client.stream('GET', image.download_url, headers={'Accept-Encoding': 'identity'}) as response:
                response.raise_for_status()
                yield _timed_chunks(response, deadline)
    except httpx2.HTTPError:
        raise JobError('attachment_unavailable', 'Could not download the attachment. Reattach the image and retry.') from None


def _timed_chunks(response: httpx2.Response, deadline: float) -> Iterator[bytes]:
    for chunk in response.iter_raw():
        if time.monotonic() >= deadline:
            raise JobError('attachment_timeout', 'The attachment download exceeded its time budget.')
        yield chunk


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
