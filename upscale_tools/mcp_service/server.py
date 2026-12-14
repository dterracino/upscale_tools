"""Official MCP bindings for the durable image service."""

import asyncio
import base64
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from mcp.server import MCPServer
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations
from pydantic import Field, JsonValue

from .. import __version__
from ..constants import DEFAULT_BG_MODEL, DEFAULT_ENHANCE_STRENGTH, DEFAULT_JPEG_QUALITY, DEFAULT_REALESRGAN_MODEL
from ..model_registry import MODELS
from .artifact_persistence import ArtifactPersistence, SavedImage, normalize_name
from .attachments import stage_attachment
from .jobs import Artifact, Job, JobError, JobStore
from .preview import MAX_PREVIEW_BYTES, available_preview
from .settings import Attachment, JobOptions, Operations, OutputOptions, ServiceSettings

_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=False)
_LOG = logging.getLogger(__name__)


def _out(data: dict[str, JsonValue], text: str, *, error: bool = False) -> CallToolResult:
    return CallToolResult(content=[TextContent(type='text', text=text)], structured_content=data, is_error=error)


def _error(error: JobError) -> CallToolResult:
    return _out({'error_code': error.code, 'message': str(error)}, str(error), error=True)


def _status(job: Job) -> dict[str, JsonValue]:
    return {
        'job_id': job.job_id, 'status': job.status, 'stage': job.stage,
        'error_code': job.error_code, 'error_message': job.error_message,
        'poll_after_seconds': 2 if job.status in ('queued', 'running') else None,
    }


def _artifact_data(artifact: Artifact, name: str | None, saved: SavedImage | None) -> dict[str, JsonValue]:
    data: dict[str, JsonValue] = artifact.model_dump(mode='json')
    data.update(name=name, persisted=saved is not None, local_path=None)
    if saved is not None:
        data.update(name=saved.name, file_name=saved.path.name, local_path=str(saved.path))
    return data


def _job_details(job: Job, saved: SavedImage | None, had_saved: bool) -> dict[str, JsonValue]:
    data = _status(job)
    if had_saved and job.status == 'expired':
        data.update(status='succeeded', error_code=None, error_message=None)
    persistence: dict[str, JsonValue] = {'status': 'not_requested', 'error_code': None, 'error_message': None}
    if saved is not None:
        persistence['status'] = 'saved'
    elif had_saved:
        persistence.update(status='missing', error_code='saved_artifact_missing',
                           error_message='The recorded production file is missing or has changed size.')
    elif job.requested_name is not None:
        if job.status == 'failed' and job.expires is not None:
            persistence.update(status='failed', error_code=job.error_code, error_message=job.error_message)
        elif job.status in ('queued', 'running'):
            persistence['status'] = 'saving' if job.result is not None else 'pending'
    data['persistence'] = persistence
    return data


def serve(root: Path, settings: ServiceSettings) -> None:
    store = JobStore(root)
    persistence = ArtifactPersistence(store, settings.output_directory)
    persistence.recover()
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
            'local_persistence_enabled': settings.output_directory is not None,
            'preview': {'format': 'png', 'resolution': 'original_input', 'max_bytes': MAX_PREVIEW_BYTES},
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

    def submit(image: Attachment, options: JobOptions, key: str | None, name: str | None) -> CallToolResult:
        try:
            if name is not None:
                name = normalize_name(name, options.output.format)
                persistence.require_directory()
            settings.validate_job(options)
            upscale = options.operations.upscale
            if upscale is not None and MODELS[upscale.model].engine == 'waifu2x' and not store.worker_supports(upscale.model):
                raise JobError('worker_unavailable', 'Waifu2x requires an online Vulkan worker.')
            with stage_attachment(image, options, settings, store.files) as (staged, digest):
                job = store.submit(settings.owner, key, digest, options, staged, settings.queue_capacity, name=name)
            details = _job_details(job, *persistence.saved(job))
            return _out(details, f"Image job {job.job_id} is {details['status']}.")
        except ValueError as error:
            return _error(JobError('invalid_options', str(error)))
        except JobError as error:
            return _error(error)

    @server.tool(meta={'openai/fileParams': ['image']}, annotations=ToolAnnotations(destructive_hint=False))
    async def submit_image_job(
        image: Attachment, operations: Operations, output: OutputOptions | None = None,
        idempotency_key: Annotated[str, Field(min_length=1, max_length=128)] | None = None,
        name: str | None = None,
    ) -> CallToolResult:
        """Queue an attached image. Supply a design name to save the completed file on the server. Poll the job ID."""
        if upload_slots.locked():
            return _error(JobError('uploads_busy', 'Image uploads are busy. Retry with the same key.'))
        async with upload_slots:
            job = JobOptions(operations=operations, output=output or OutputOptions())
            return await asyncio.to_thread(submit, image, job, idempotency_key, name)

    @server.tool(annotations=_READ_ONLY)
    def get_image_job_status(job_id: str) -> CallToolResult:
        """Check the status of an image job using the ID returned by submit_image_job."""
        try:
            job = store.get(settings.owner, job_id)
            details = _job_details(job, *persistence.saved(job))
            return _out(details, f"Image job is {details['status']}.")
        except JobError as error:
            return _error(error)

    @server.tool(annotations=_READ_ONLY)
    def get_image_job_result(job_id: str) -> CallToolResult:
        """Get image metadata and the server-local path if the result was saved."""
        try:
            job = store.get(settings.owner, job_id)
            saved, had_saved = persistence.saved(job)
        except JobError as error:
            return _error(error)
        data = _job_details(job, saved, had_saved)
        data['preview_available'] = available_preview(store, job) is not None
        if job.status in ('queued', 'running'):
            return _out(data, f'Image job is {job.status}.')
        artifact = saved.artifact if saved is not None else persistence.temporary_artifact(job)
        if artifact is None:
            if had_saved or job.expires is not None or job.status in ('expired', 'succeeded'):
                data.update(error_code='artifact_unavailable', error_message='The saved or temporary image is unavailable.')
                return _out(data, 'The saved or temporary image is unavailable.', error=True)
            return _out(data, f"Image job is {data['status']}.")
        data['artifact'] = _artifact_data(artifact, job.requested_name, saved)
        data['expires_at'] = (datetime.fromtimestamp(job.expires, tz=UTC).isoformat()
                              if saved is None and job.expires is not None else None)
        message = f'Saved {saved.path.name}.' if saved is not None else 'Processed image metadata.'
        if data['preview_available']:
            message += ' Use get_image_job_preview for visual evaluation.'
        return _out(data, message)

    @server.tool(annotations=_READ_ONLY)
    def get_image_job_preview(job_id: str) -> CallToolResult:
        """Return one native PNG image for visual evaluation."""
        try:
            job = store.get(settings.owner, job_id)
            path = available_preview(store, job)
            if path is not None:
                with path.open('rb') as stream:
                    data = stream.read(MAX_PREVIEW_BYTES + 1)
                if 0 < len(data) <= MAX_PREVIEW_BYTES:
                    _LOG.info('Returned native preview for image job %s (%d bytes)', job_id, len(data))
                    return CallToolResult(content=[ImageContent(type='image', mime_type='image/png',
                                                                data=base64.b64encode(data).decode('ascii'))])
        except JobError as error:
            return _error(error)
        except OSError as error:
            _LOG.warning('Preview unreadable for image job %s: %s', job_id, error)
        return _error(JobError('preview_unavailable', 'No preview is available for this job.'))

    def save(job_id: str, name: str) -> CallToolResult:
        try:
            job = store.get(settings.owner, job_id)
            if job.status in ('queued', 'running'):
                raise JobError('job_not_ready', 'The image job is still running or queued. Poll its status before saving.')
            options = JobOptions.model_validate_json(job.options)
            saved = persistence.save(job, name, options.output.format)
            if job.status == 'failed':
                store.finish_save(job)
                job = store.get(settings.owner, job_id)
            return _out({**_job_details(job, saved, True), 'artifact': _artifact_data(saved.artifact, None, saved),
                         'expires_at': None}, f'Saved {saved.path.name}.')
        except JobError as error:
            return _error(error)

    @server.tool(annotations=ToolAnnotations(destructive_hint=False, idempotent_hint=True, open_world_hint=False))
    async def save_image_job(job_id: str, name: str) -> CallToolResult:
        """Save an existing processed image under a design name without rerunning image processing."""
        return await asyncio.to_thread(save, job_id, name)

    server.run(transport='stdio')
