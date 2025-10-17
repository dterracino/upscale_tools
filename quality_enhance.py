"""
Quality enhancement stage to bolt onto Real-ESRGAN pipelines.
Provides: preclean (optional), unsharp mask, local contrast (CLAHE), and back-projection.
Uses OpenCV. Works on BGR numpy arrays.
"""
from typing import Callable, Optional, Literal, Tuple
import numpy as np
import cv2

Scale = Literal[2, 4, 8]
ModelChoice = Literal["RealESRGAN_x2plus", "RealESRGAN_x4plus", "RealESRNet_x4plus"]

def pil_to_bgr(img_pil):
    """
    Convert PIL Image to BGR numpy array (3 channels only).
    
    Note: This function converts to RGB first, which strips any alpha channel.
    This is intentional - quality enhancement operations work on color channels only.
    """
    import numpy as np
    from PIL import Image
    arr = np.array(img_pil.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def bgr_to_pil(img_bgr):
    from PIL import Image
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

class QualityEnhancer:
    """
    Inject your existing upscaler callable:
      upscaler(img_bgr: np.ndarray, step_scale: int, model_name: str, **kwargs) -> np.ndarray (BGR)
    For this repo we won't call the upscaler here; we run enhancement on the upscaled output.
    """
    def __init__(self):
        pass

    def refine_bgr(
        self,
        hr_bgr: np.ndarray,
        lr_bgr: np.ndarray,
        scale: int,
        enable_quality: bool = True,
        quality_strength: int = 60,
        enable_backprojection: bool = True,
        auto_preclean: Literal["auto","on","off"] = "auto"
    ) -> np.ndarray:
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

        s = np.clip(quality_strength, 0, 100) / 100.0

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
    def _unsharp(self, img_bgr: np.ndarray, radius: float, amount: float, threshold: int) -> np.ndarray:
        blurred = cv2.GaussianBlur(img_bgr, (0, 0), radius)
        diff = img_bgr.astype(np.int16) - blurred.astype(np.int16)
        mask = (np.max(np.abs(diff), axis=2) > threshold)[..., None]
        sharp = cv2.addWeighted(img_bgr, 1 + amount, blurred, -amount, 0)
        out = img_bgr.copy()
        out[mask] = sharp[mask]
        return out

    def _clahe_l(self, img_bgr: np.ndarray, clip: float, tiles: Tuple[int,int]) -> np.ndarray:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles)
        l2 = clahe.apply(l)
        lab2 = cv2.merge([l2, a, b])
        return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

    def _backproj(self, hr_bgr: np.ndarray, lr_bgr: np.ndarray, scale: int, alpha: float, iters: int) -> np.ndarray:
        out = hr_bgr.astype(np.float32)
        h, w = lr_bgr.shape[:2]
        for _ in range(iters):
            down = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
            resid_lr = lr_bgr.astype(np.float32) - down
            resid_up = cv2.resize(resid_lr, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)
            out = np.clip(out + alpha * resid_up, 0, 255)
        return out.astype(np.uint8)
    
    def _looks_blocky_or_noisy(self, img_bgr):
        g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        lap_var = cv2.Laplacian(g, cv2.CV_32F).var()
        bx = np.abs(np.diff(g, axis=1)[:, ::8]).mean()
        by = np.abs(np.diff(g, axis=0)[::8, :]).mean()
        return (bx + by > 6.0 and lap_var < 100.0)

    def _should_preclean(self, img_bgr, auto_mode: Literal["auto","on","off"]):
        if auto_mode == "on":
            return True
        elif auto_mode == "off":
            return False
        else:  # auto
            return self._looks_blocky_or_noisy(img_bgr)