"""
Quality enhancement stage to bolt onto Real-ESRGAN pipelines.
Provides: preclean (optional), unsharp mask, local contrast (CLAHE), and back-projection.
Uses OpenCV. Works on BGR numpy arrays.
"""
from typing import Literal, Tuple
import numpy as np
from numpy.typing import NDArray
import cv2
from PIL import Image

Scale = Literal[2, 4, 8]
ModelChoice = Literal["RealESRGAN_x2plus", "RealESRGAN_x4plus", "RealESRNet_x4plus"]
type PixelArray = NDArray[np.uint8]

def pil_to_bgr(img_pil: Image.Image) -> PixelArray:
    """
    Convert PIL Image to BGR numpy array (3 channels only).
    
    Note: This function converts to RGB first, which strips any alpha channel.
    This is intentional - quality enhancement operations work on color channels only.
    """
    arr = np.asarray(img_pil.convert("RGB"), dtype=np.uint8)
    return np.asarray(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), dtype=np.uint8)

def bgr_to_pil(img_bgr: PixelArray) -> Image.Image:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

class QualityEnhancer:
    """
    Inject your existing upscaler callable:
      upscaler(img_bgr: np.ndarray, step_scale: int, model_name: str, **kwargs) -> np.ndarray (BGR)
    For this repo we won't call the upscaler here; we run enhancement on the upscaled output.
    """
    def __init__(self, blockiness_thresh: float = 6.0, lap_var_thresh: float = 100.0) -> None:
        self.blockiness_thresh = blockiness_thresh
        self.lap_var_thresh = lap_var_thresh

    def refine_bgr(
        self,
        hr_bgr: PixelArray,
        lr_bgr: PixelArray | None,
        scale: int,
        enable_quality: bool = True,
        quality_strength: int = 60,
        enable_backprojection: bool = True,
        auto_preclean: Literal["auto","on","off"] = "auto"
    ) -> PixelArray:
        """
        Apply quality enhancement to an upscaled image.
        
        This function works on 3-channel BGR images only (no alpha channel).
        If your image has transparency, process the RGB channels separately
        and preserve the alpha channel independently.
        
        Args:
            hr_bgr: upscaled image (BGR, uint8, 3 channels)
            lr_bgr: original input at low-res (BGR, uint8, 3 channels) used for back-projection
            scale: overall scale factor used to produce hr_bgr from lr_bgr
            enable_quality: whether to apply quality enhancement
            quality_strength: enhancement strength 0-100
            enable_backprojection: whether to apply back-projection refinement
            auto_preclean: pre-cleaning mode (currently unused)
            
        Returns:
            Enhanced image (BGR, uint8, 3 channels)
        """
        out = hr_bgr.copy()

        if not enable_quality:
            return out

        # optional pre-clean (HR)
        if self._should_preclean(out, auto_preclean):
            # keep it gentle; bump h to 4–5 only for nasty inputs
            out = np.asarray(
                cv2.fastNlMeansDenoisingColored(out, None, h=3, hColor=3, templateWindowSize=7, searchWindowSize=21),
                dtype=np.uint8,
            )

        s = min(max(quality_strength, 0), 100) / 100.0

        # 1) Unsharp mask (small radius, thresholded to avoid halos)
        out = self._unsharp(out, radius=0.6 + 0.8*s, amount=0.12 + 0.28*s, threshold=int(2*s))

        # 2) Local contrast (CLAHE on L channel)
        out = self._clahe_l(out, clip=1.6 + 1.4*s, tiles=(8,8))

        # 3) Optional back-projection (1–2 iters depending on strength)
        if enable_backprojection and lr_bgr is not None:
            iters = 1 if s < 0.5 else 2
            alpha = 0.2 + 0.2 * s
            out = self._backproj(out, lr_bgr, scale, alpha=alpha, iters=iters)

        return out

    # -------- Internal ops --------
    def _unsharp(self, img_bgr: PixelArray, radius: float, amount: float, threshold: int) -> PixelArray:
        blurred = cv2.GaussianBlur(img_bgr, (0, 0), radius)
        diff = img_bgr.astype(np.int16) - blurred.astype(np.int16)
        pixel_mask = np.max(np.abs(diff), axis=2) > threshold
        sharp = cv2.addWeighted(img_bgr, 1 + amount, blurred, -amount, 0)
        out = img_bgr.copy()
        out[pixel_mask] = sharp[pixel_mask]
        return out

    def _clahe_l(self, img_bgr: PixelArray, clip: float, tiles: Tuple[int,int]) -> PixelArray:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles)
        l2 = clahe.apply(l)
        lab2 = cv2.merge([l2, a, b])
        return np.asarray(cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR), dtype=np.uint8)

    def _backproj(self, hr_bgr: PixelArray, lr_bgr: PixelArray, scale: int, alpha: float, iters: int) -> PixelArray:
        out = hr_bgr.astype(np.float32)
        h, w = lr_bgr.shape[:2]
        for _ in range(iters):
            down = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
            resid_lr = lr_bgr.astype(np.float32) - down
            resid_up = cv2.resize(resid_lr, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)
            out = np.clip(out + alpha * resid_up, 0, 255)
        return out.astype(np.uint8)
    
    def _looks_blocky_or_noisy(self, img_bgr: PixelArray) -> bool:
        """
        Returns True if the (HR) image likely needs pre-clean.
        Guards tiny images; uses a downscaled preview for huge ones.
        """
        g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h, w = g.shape

        # ---- size guards ----
        # Tiny HR: skip pre-clean entirely (too easy to over-smooth).
        MIN_DIM = 256            # tweakable
        if min(h, w) < MIN_DIM:
            return False

        # Build a preview for fast/stable metrics on very large images.
        # Keeping max side to 1024 is a good balance.
        MAX_PREVIEW_SIDE = 1024  # tweakable
        if max(h, w) > MAX_PREVIEW_SIDE:
            scale = MAX_PREVIEW_SIDE / max(h, w)
            pw, ph = int(w * scale), int(h * scale)
            g_small = cv2.resize(g, (pw, ph), interpolation=cv2.INTER_AREA)
        else:
            g_small = g

        # ---- line-art / anime safeguard (edge density) ----
        edges = cv2.Canny(g_small, 80, 160)
        edge_density = edges.mean() / 255.0  # 0..1
        if edge_density > 0.20:              # 0.15–0.25 typical
            return False

        # ---- blockiness + sharpness heuristic ----
        # Use preview for blockiness (fast, robust), full-res LapVar for sharpness.
        bx = np.abs(np.diff(g_small, axis=1)[:, ::8]).mean()
        by = np.abs(np.diff(g_small, axis=0)[::8, :]).mean()
        blockiness = bx + by

        lap_var = cv2.Laplacian(g, cv2.CV_32F).var()  # full-res for fidelity

        # Thresholds are conservative defaults; expose as init params if you like.
        BLOCKY_T = self.blockiness_thresh
        LVAR_T   = self.lap_var_thresh

        return bool((blockiness > BLOCKY_T) and (lap_var < LVAR_T))


    def _should_preclean(self, img_bgr: PixelArray, auto_mode: Literal["auto","on","off"]) -> bool:
        if auto_mode == "on":
            # log.debug("[quality] pre-clean: forced ON")
            return True
        if auto_mode == "off":
            # log.debug("[quality] pre-clean: forced OFF")
            return False

        # auto
        trigger = self._looks_blocky_or_noisy(img_bgr)
        # log.debug("[quality] pre-clean (auto): %s", "ON (noisy/blocky detected)" if trigger else "OFF")
        return trigger
