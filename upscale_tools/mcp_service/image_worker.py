"""Process image jobs independently of the MCP client session."""

import hashlib
import logging
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from uuid import uuid4

from ..bg_remove import BackgroundRemover
from ..device_selection import ComputeMode
from ..image_io import load_image, save_image
from ..image_operations import enhance_image, remove_background_pixels
from ..model_registry import MODELS
from ..upscale_session import UpscaleRequest, UpscaleSession
from .artifact_persistence import ArtifactPersistence
from .jobs import Artifact, Job, JobError, JobStore
from .preview import write_preview
from .settings import BackgroundOptions, JobOptions, ServiceSettings

_LOG = logging.getLogger(__name__)


class ImageWorker:
    def __init__(
        self, store: JobStore, settings: ServiceSettings, mode: ComputeMode, gpu_id: int | None, vulkan_gpu_id: int | None,
    ) -> None:
        self.store = store
        self.settings = settings
        self.persistence = ArtifactPersistence(store, settings.output_directory)
        self.mode: ComputeMode = mode
        self.gpu_id = gpu_id
        self.vulkan_gpu_id = vulkan_gpu_id
        self.models = frozenset(
            model for model in settings.models if MODELS[model].engine != 'waifu2x' or vulkan_gpu_id is not None
        )
        self.id = uuid4().hex
        self._session: UpscaleSession | None = None
        self._background: tuple[BackgroundOptions, BackgroundRemover] | None = None

    def run(self, *, once: bool = False) -> None:
        try:
            self.store.clean_orphans()
            self.persistence.recover()
            while True:
                self.store.heartbeat(self.id, None, self.models)
                self.store.expire()
                job = self.store.claim(self.models)
                if job is not None:
                    self._run_job(job)
                elif not once:
                    time.sleep(1)
                if once:
                    return
        finally:
            self.store.stop_worker(self.id)

    def _run_job(self, job: Job) -> None:
        with NamedTemporaryFile(dir=self.store.files, prefix='render-', delete=False) as target:
            staging = Path(target.name)
        stop = Event()
        self.store.heartbeat(self.id, job, self.models)
        heartbeat = Thread(target=self._keep_claim, args=(job, stop), daemon=True)
        heartbeat.start()
        try:
            options = JobOptions.model_validate_json(job.options)
            _LOG.info('Processing image job %s with model %s', job.job_id,
                      options.operations.upscale.model if options.operations.upscale else None)
            if job.result is None:
                artifact = self._process(job, staging)
                job = self.store.complete(job, staging, artifact, self.settings.result_ttl_seconds)
            if job.requested_name is not None:
                self.persistence.save(job, job.requested_name, options.output.format)
                self.store.finish_save(job)
        except JobError as error:
            _LOG.warning('Image job %s: %s', job.job_id, error)
            self.store.fail(job, error.code, str(error))
        except Exception as error:
            _LOG.exception('Image job %s failed', job.job_id)
            if 'out of memory' in str(error).lower():
                self._session = None
                self._background = None
                self.store.fail(job, 'out_of_memory', 'The worker ran out of memory. Try a smaller image or scale.')
            else:
                self.store.fail(job, 'processing_failed', 'Image processing failed. Check the worker log for this job ID.')
        finally:
            stop.set()
            heartbeat.join()
            staging.unlink(missing_ok=True)
            self.store.heartbeat(self.id, None, self.models)

    def _keep_claim(self, job: Job, stop: Event) -> None:
        while not stop.wait(5):
            try:
                self.store.heartbeat(self.id, job, self.models)
            except Exception:
                _LOG.exception('Heartbeat failed for job %s', job.job_id)

    def _process(self, job: Job, target: Path) -> Artifact:
        options = JobOptions.model_validate_json(job.options)
        effective = options.model_dump(mode='json', exclude_none=True)
        operations = options.operations
        source, alpha, _ = load_image(self.store.input_path(job.job_id))
        image = source
        if (upscale := operations.upscale) is not None:
            spec = MODELS[upscale.model]
            gpu_id = self.vulkan_gpu_id if spec.engine == 'waifu2x' else self.gpu_id
            request = UpscaleRequest(
                scale=upscale.scale, engine=spec.engine, model_id=spec.model_id, gpu_id=gpu_id,
                noise=upscale.noise or 0, tta=upscale.tta or False,
                mode='gpu' if spec.engine == 'waifu2x' else self.mode,
            )
            if self._session is None or self._session.request != request:
                self._session = None
                self._session = UpscaleSession(request)
            self.store.stage(job, 'upscaling')
            upscaled = self._session.upscale(image, alpha)
            image, alpha = upscaled.image, upscaled.alpha
            effective['upscaling_device'] = upscaled.device
            if upscaled.device.startswith('GPU:') and 'CUDA_VISIBLE_DEVICES' in os.environ:
                effective['cuda_visible_devices'] = os.environ['CUDA_VISIBLE_DEVICES']
            if spec.engine == 'waifu2x':
                effective['waifu2x_noise'] = request.noise
                effective['waifu2x_tta'] = request.tta
            if (enhance := operations.enhance) is not None:
                self.store.stage(job, 'enhancing')
                image = enhance_image(image, source, upscale.scale, enhance.strength, enhance.back_projection)

        if (background := operations.remove_background) is not None:
            self.store.stage(job, 'removing_background')
            if self._background is None or self._background[0] != background:
                remover = BackgroundRemover(model_name=background.model, alpha_matting=background.alpha_matting)
                remover.load_model()
                self._background = (background, remover)
            image, alpha = remove_background_pixels(self._background[1], image, alpha)

        self.store.stage(job, 'encoding')
        output = options.output
        save_image(image, target, alpha=alpha, format=output.format, quality=output.quality)
        with target.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if output.format == 'jpeg':
            effective['jpeg_quality'] = output.quality
        if output.preview:
            assert job.token is not None
            try:
                write_preview(self.store.preview_path(job.job_id, job.token), image, alpha, source.size)
            except Exception:
                _LOG.exception('Preview unavailable for image job %s', job.job_id)
        return Artifact(
            file_name=f'result.{output.format}', mime_type=f'image/{output.format}',
            width=image.width, height=image.height, byte_length=target.stat().st_size,
            sha256=digest, effective_settings=effective,
        )
