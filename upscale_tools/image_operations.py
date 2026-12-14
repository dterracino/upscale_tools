"""Shared pixel operations for the CLI and queued jobs."""

from typing import Protocol

from PIL import Image


class _BackgroundRemover(Protocol):
    def remove_background(self, img: Image.Image) -> tuple[Image.Image, Image.Image]: ...


def enhance_image(
    image: Image.Image, source: Image.Image, scale: int, strength: int, back_projection: bool,
) -> Image.Image:
    from .quality_enhance import QualityEnhancer, bgr_to_pil, pil_to_bgr

    refined = QualityEnhancer().refine_bgr(
        pil_to_bgr(image), pil_to_bgr(source), scale,
        quality_strength=strength, enable_backprojection=back_projection,
    )
    return bgr_to_pil(refined)


def remove_background_pixels(
    remover: _BackgroundRemover, image: Image.Image, alpha: Image.Image | None,
) -> tuple[Image.Image, Image.Image]:
    if alpha is not None:
        image = image.copy()
        image.putalpha(alpha)
    rgba, mask = remover.remove_background(image)
    return rgba.convert('RGB'), mask
