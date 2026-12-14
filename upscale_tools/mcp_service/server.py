"""Official MCP bindings for the durable image service."""

import asyncio
import base64
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Annotated

from mcp.server import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field, JsonValue

from .. import __version__
from ..constants import DEFAULT_BG_MODEL, DEFAULT_ENHANCE_STRENGTH, DEFAULT_JPEG_QUALITY, DEFAULT_REALESRGAN_MODEL
from ..model_registry import MODELS
from .attachments import stage_attachment
from .jobs import Artifact, Job, JobError, JobStore
from .settings import Attachment, JobOptions, Operations, OutputOptions, ServiceSettings

_UI_URI = 'ui://upscaler/result.html'
_CHUNK_BYTES = 256 * 1024
_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)


def _out(data: dict[str, JsonValue], text: str, *, error: bool = False, meta: dict[str, JsonValue] | None = None) -> CallToolResult:
    result = CallToolResult(content=[TextContent(type='text', text=text)], structured_content=data, is_error=error)
    result.meta = meta
    return result


def _error(error: JobError) -> CallToolResult:
    return _out({'error_code': error.code, 'message': str(error)}, str(error), error=True)


def _status(job: Job) -> dict[str, JsonValue]:
    return {
        'job_id': job.job_id, 'status': job.status, 'stage': job.stage,
        'error_code': job.error_code, 'error_message': job.error_message,
        'poll_after_seconds': 2 if job.status in ('queued', 'running') else None,
    }


def _artifact(job: Job) -> Artifact | None:
    if job.status == 'succeeded' and job.result is not None:
        return Artifact.model_validate_json(job.result)
    return None


def serve(root: Path, settings: ServiceSettings) -> None:
    store = JobStore(root)
    server = MCPServer('upscaler-mcp', version=__version__)
    upload_slots = asyncio.BoundedSemaphore(2)

    @server.tool(annotations=_READ_ONLY)
    def get_image_capabilities() -> CallToolResult:
        """List enabled image models, native scales, operation settings, and size limits."""
        models: list[JsonValue] = [
            {'id': spec.model_id, 'label': spec.label, 'native_scale': spec.native_scale,
             'scales': list(spec.output_scales), 'supports_noise_tta': spec.engine == 'waifu2x',
             'max_input_pixels_by_scale': {str(scale): settings.input_pixel_limit(key, scale) for scale in spec.output_scales}}
            for key in settings.models if (spec := MODELS.get(key)) is not None
        ]
        return _out({
            'upscale_models': models, 'background_models': list(settings.background_models),
            'formats': ['png', 'webp', 'jpeg'], 'max_input_bytes': settings.max_input_bytes,
            'max_input_pixels': settings.max_input_pixels, 'max_output_pixels': settings.max_output_pixels,
            'max_background_only_input_pixels': settings.background_only_input_pixel_limit,
            'defaults': {'upscale_model': DEFAULT_REALESRGAN_MODEL if DEFAULT_REALESRGAN_MODEL in settings.models else None,
                         'background_model': DEFAULT_BG_MODEL if DEFAULT_BG_MODEL in settings.background_models else None,
                         'format': 'png', 'enhance_strength': DEFAULT_ENHANCE_STRENGTH,
                         'back_projection': True, 'jpeg_quality': DEFAULT_JPEG_QUALITY},
        }, 'Image processing capabilities.')

    @server.tool(annotations=_READ_ONLY)
    def get_service_status() -> CallToolResult:
        """Check whether the image queue is accepting jobs and whether a worker is online."""
        state = store.readiness(settings.queue_capacity)
        return _out(state, f"Image worker is {state['worker_state']}.")

    def submit(image: Attachment, options: JobOptions, key: str | None) -> CallToolResult:
        try:
            settings.validate_job(options)
            upscale = options.operations.upscale
            if upscale is not None and MODELS[upscale.model].engine == 'waifu2x' and not store.worker_supports(upscale.model):
                raise JobError('worker_unavailable', 'Waifu2x requires an online Vulkan worker.')
            with stage_attachment(image, options, settings, store.files) as (staged, digest):
                job = store.submit(settings.owner, key, digest, options, staged, settings.queue_capacity)
            return _out(_status(job), f'Image job {job.job_id} is {job.status}.')
        except ValueError as error:
            return _error(JobError('invalid_options', str(error)))
        except JobError as error:
            return _error(error)

    @server.tool(meta={'openai/fileParams': ['image']}, annotations=ToolAnnotations(destructive_hint=False))
    async def submit_image_job(
        image: Attachment, operations: Operations, output: OutputOptions | None = None,
        idempotency_key: Annotated[str, Field(min_length=1, max_length=128)] | None = None,
    ) -> CallToolResult:
        """Queue one attached image for upscaling, background removal, or both. Poll the returned job ID."""
        if upload_slots.locked():
            return _error(JobError('uploads_busy', 'Image uploads are busy. Retry with the same key.'))
        async with upload_slots:
            job = JobOptions(operations=operations, output=output or OutputOptions())
            return await asyncio.to_thread(submit, image, job, idempotency_key)

    @server.tool(annotations=_READ_ONLY)
    def get_image_job_status(job_id: str) -> CallToolResult:
        """Check the status of an image job using the ID returned by submit_image_job."""
        try:
            job = store.get(settings.owner, job_id)
            return _out(_status(job), f'Image job is {job.status}.')
        except JobError as error:
            return _error(error)

    @server.tool(meta={'ui': {'resourceUri': _UI_URI}}, annotations=_READ_ONLY)
    def get_image_job_result(job_id: str) -> CallToolResult:
        """Retrieve the full-resolution result of a succeeded image job."""
        try:
            job = store.get(settings.owner, job_id)
        except JobError as error:
            return _error(error)
        artifact = _artifact(job)
        if artifact is None:
            return _out(_status(job), f'Image job is {job.status}.')
        assert job.expires is not None
        return _out({
            **_status(job), 'artifact': artifact.model_dump(mode='json'),
            'expires_at': datetime.fromtimestamp(job.expires, tz=UTC).isoformat(), 'download_tool': 'read_image_chunk',
        }, f'{artifact.file_name} is ready to download.')

    @server.tool(meta={'ui': {'visibility': ['app']}}, annotations=_READ_ONLY)
    def read_image_chunk(job_id: str, offset: Annotated[int, Field(ge=0)]) -> CallToolResult:
        """Read a byte range from a completed image, with the bytes in private result metadata."""
        try:
            job = store.get(settings.owner, job_id)
            artifact = _artifact(job)
            if artifact is None or job.token is None:
                raise JobError('result_unavailable', f'The result is unavailable while the job is {job.status}.')
            if offset >= artifact.byte_length:
                raise JobError('invalid_offset', 'The offset is outside the image file.')
            with store.result_path(job.job_id, job.token).open('rb') as stream:
                stream.seek(offset)
                data = stream.read(_CHUNK_BYTES)
            if not data:
                raise JobError('result_unavailable', 'The image file is incomplete.')
            end = offset + len(data)
            return _out({'offset': offset, 'next_offset': end, 'eof': end == artifact.byte_length}, 'Image chunk.',
                        meta={'chunk_base64': base64.b64encode(data).decode('ascii')})
        except FileNotFoundError:
            return _error(JobError('result_unavailable', 'The image file is no longer available.'))
        except JobError as error:
            return _error(error)

    @server.resource(_UI_URI, mime_type='text/html;profile=mcp-app')
    def result_widget() -> str:
        return files('upscale_tools.mcp_service').joinpath('result.html').read_text(encoding='utf-8')

    server.run(transport='stdio')
