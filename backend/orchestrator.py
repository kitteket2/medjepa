"""Strict sequential 8 GB VRAM orchestrator, image preprocessing, and metrics."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import math
import subprocess
import time
import uuid
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.config import ANALYZE_DISCLAIMER, Settings
from backend.llama_client import LlamaServerClient, LlamaServerError
from backend.schemas import (
    ActiveStage,
    AnalyzeImages,
    AnalyzeMetrics,
    AnalyzeResponse,
    AnalyzeTimings,
    ErrorStage,
    Modality,
    VRAMTelemetry,
)

logger = logging.getLogger(__name__)


class PipelineError(Exception):
    """Domain error mapped cleanly to MedJEPA's frozen ErrorResponse schema."""

    def __init__(
        self,
        detail: str,
        *,
        code: str,
        stage: ErrorStage,
        status_code: int,
    ) -> None:
        super().__init__(detail)
        self.detail = detail
        self.code = code
        self.stage = stage
        self.status_code = status_code


def query_vram_info() -> dict[str, Any]:
    """Query GPU availability and system-wide VRAM usage via nvidia-smi without initializing CUDA."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 4:
                return {
                    "gpu_available": True,
                    "gpu_name": parts[0],
                    "vram_total_mb": round(float(parts[1]), 1),
                    "vram_free_mb": round(float(parts[2]), 1),
                    "vram_used_mb": round(float(parts[3]), 1),
                }
    except Exception:
        pass

    return {
        "gpu_available": False,
        "gpu_name": None,
        "vram_total_mb": None,
        "vram_free_mb": None,
        "vram_used_mb": None,
    }


def _check_post_unload_cuda_allocated_mb(warn_threshold_mb: float) -> float | None:
    """Check PyTorch CUDA allocated memory after Stage 1 unload without initializing CUDA if unused."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        if hasattr(torch.cuda, "is_initialized") and not torch.cuda.is_initialized():
            return 0.0
        allocated_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
        if allocated_mb > warn_threshold_mb:
            logger.warning(
                "Post-Stage-1 CUDA memory_allocated() is %.2f MiB (exceeds %.1f MiB threshold).",
                allocated_mb,
                warn_threshold_mb,
            )
        return round(allocated_mb, 2)
    except Exception:
        return None


def preprocess_image_to_224_rgb(raw_bytes: bytes) -> Image.Image:
    """Decode arbitrary image bytes into canonical 224x224 8-bit RGB PIL Image."""
    if not raw_bytes:
        raise PipelineError(
            "Uploaded image payload is empty.",
            code="INVALID_INPUT",
            stage="validation",
            status_code=400,
        )
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            img = ImageOps.exif_transpose(img)

            if img.mode in {"I;16", "I;16L", "I;16B", "I", "F"}:
                arr = np.nan_to_num(np.asarray(img, dtype=np.float32), nan=0.0, posinf=255.0, neginf=0.0)
                arr_min = float(np.min(arr))
                arr_max = float(np.max(arr))
                if arr_max > arr_min:
                    if img.mode == "F" and arr_min >= 0.0 and arr_max <= 1.0:
                        scaled = arr * 255.0
                    elif arr_min >= 0.0 and arr_max <= 255.0:
                        scaled = arr
                    else:
                        scaled = (arr - arr_min) / (arr_max - arr_min) * 255.0
                else:
                    if img.mode == "F" and 0.0 < arr_max <= 1.0:
                        scaled = arr * 255.0
                    elif 0.0 <= arr_max <= 255.0:
                        scaled = arr
                    elif arr_max > 255.0:
                        scaled = np.full_like(arr, 255.0, dtype=np.float32)
                    else:
                        scaled = np.zeros_like(arr, dtype=np.float32)
                img = Image.fromarray(np.clip(scaled, 0.0, 255.0).astype(np.uint8), mode="L")

            if img.mode != "RGB":
                img = img.convert("RGB")

            canonical = ImageOps.fit(img, (224, 224), method=Image.Resampling.BICUBIC)
            return canonical.convert("RGB")
    except PipelineError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise PipelineError(
            f"Unable to decode image file: {exc}",
            code="INVALID_INPUT",
            stage="validation",
            status_code=400,
        ) from exc


def pil_to_png_data_url(image: Image.Image) -> str:
    rgb = image.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def pil_to_float01(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def float01_to_pil(arr: np.ndarray) -> Image.Image:
    clipped = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    u8 = np.rint(clipped * 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def _to_float01_pair(clean: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(clean, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if c.max(initial=0.0) > 1.0 or t.max(initial=0.0) > 1.0:
        c = c / 255.0
        t = t / 255.0
    return np.clip(c, 0.0, 1.0), np.clip(t, 0.0, 1.0)


def compute_psnr(clean: np.ndarray, target: np.ndarray) -> float:
    """Compute PSNR in dB, clamping MSE < 1e-10 to finite 100.0 dB."""
    c, t = _to_float01_pair(clean, target)
    mse = float(np.mean((c - t) ** 2))
    if not math.isfinite(mse) or mse < 1e-10:
        return 100.0
    psnr = 10.0 * math.log10(1.0 / mse)
    if not math.isfinite(psnr):
        return 100.0
    return round(min(100.0, max(0.0, psnr)), 4)


def compute_ssim(clean: np.ndarray, target: np.ndarray) -> float:
    """Compute SSIM over RGB images in [0, 1] using skimage with a deterministic NumPy fallback."""
    c, t = _to_float01_pair(clean, target)
    try:
        from skimage.metrics import structural_similarity as skimage_ssim

        val = float(skimage_ssim(c, t, channel_axis=-1, data_range=1.0, win_size=11))
        if math.isfinite(val):
            return round(max(-1.0, min(1.0, val)), 4)
    except Exception:
        pass

    # Deterministic luminance fallback if scikit-image is unavailable
    c_gray = 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]
    t_gray = 0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2]
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = float(np.mean(c_gray))
    mu_y = float(np.mean(t_gray))
    var_x = float(np.var(c_gray))
    var_y = float(np.var(t_gray))
    cov_xy = float(np.mean((c_gray - mu_x) * (t_gray - mu_y)))
    denom = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    if denom <= 0.0:
        return 1.0
    val = ((2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)) / denom
    return round(max(-1.0, min(1.0, float(val))), 4)


def compute_laplacian_var(image: Image.Image | np.ndarray) -> float:
    """Compute variance of the 3x3 discrete Laplacian on grayscale luminance."""
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.float64)
    else:
        arr = np.asarray(image, dtype=np.float64)
        if arr.max(initial=0.0) <= 1.0:
            arr = arr * 255.0
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    padded = np.pad(gray, pad_width=1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )
    var = float(np.var(lap))
    if not math.isfinite(var):
        return 0.0
    return round(var, 4)


def _default_enhancer_factory(checkpoint_path: str) -> Any:
    try:
        from ml.enhancer import IJepaEnhancer
    except ImportError as exc:
        raise PipelineError(
            f"ML enhancer module is not available: {exc}",
            code="MODEL_NOT_READY",
            stage="stage1_ijepa",
            status_code=503,
        ) from exc
    return IJepaEnhancer(checkpoint_path=checkpoint_path)


def _default_noise_fn(clean: np.ndarray, modality: Modality, noise_level: float) -> tuple[np.ndarray, str]:
    try:
        from ml.noise import apply_medical_noise
    except ImportError as exc:
        raise PipelineError(
            f"ML noise module is not available: {exc}",
            code="MODEL_NOT_READY",
            stage="validation",
            status_code=503,
        ) from exc
    return apply_medical_noise(clean, modality=modality, noise_level=noise_level)


class VRAMOrchestrator:
    """Serializes GPU workloads and enforces Stage 1 -> unload -> Stage 2 -> stop."""

    def __init__(
        self,
        settings: Settings,
        *,
        enhancer_factory: Callable[[str], Any] | None = None,
        llama_client: LlamaServerClient | None = None,
        noise_fn: Callable[[np.ndarray, Modality, float], tuple[np.ndarray, str]] | None = None,
        vram_query_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.settings = settings
        self._lock = asyncio.Lock()
        self.active_stage: ActiveStage = "idle"
        self._enhancer_factory = enhancer_factory or _default_enhancer_factory
        self.llama_client = llama_client or LlamaServerClient(settings)
        self._noise_fn = noise_fn or _default_noise_fn
        self._vram_query_fn = vram_query_fn or query_vram_info

    def get_vram_info(self) -> dict[str, Any]:
        return self._vram_query_fn()

    def _sample_vram_used_mb(self) -> float | None:
        info = self._vram_query_fn()
        val = info.get("vram_used_mb")
        return float(val) if val is not None else None

    async def shutdown(self) -> None:
        await self.llama_client.stop()
        self.active_stage = "idle"

    async def run_pipeline(
        self,
        *,
        raw_image_bytes: bytes,
        modality: Modality,
        apply_synthetic_noise: bool,
        noise_level: float,
        compare_noisy: bool,
        clinical_context: str,
    ) -> AnalyzeResponse:
        if not self.settings.ijepa_ready():
            raise PipelineError(
                f"I-JEPA checkpoint not found at {self.settings.ijepa_checkpoint_path}.",
                code="MODEL_NOT_READY",
                stage="validation",
                status_code=503,
            )
        if not self.settings.medgemma_ready():
            model_path, mmproj_path, _ = self.settings.resolved_medgemma()
            raise PipelineError(
                f"MedGemma GGUF or mmproj weights not found ({model_path}, {mmproj_path}).",
                code="MODEL_NOT_READY",
                stage="validation",
                status_code=503,
            )

        clean_pil = preprocess_image_to_224_rgb(raw_image_bytes)
        clean_arr = pil_to_float01(clean_pil)

        noise_applied = bool(apply_synthetic_noise and noise_level > 0.0)
        if noise_applied:
            noisy_arr, noise_type = self._noise_fn(clean_arr, modality, noise_level)
            noisy_arr = np.clip(np.asarray(noisy_arr, dtype=np.float32), 0.0, 1.0)
            noisy_pil = float01_to_pil(noisy_arr)
        else:
            noise_type = "none"
            noisy_pil = clean_pil
            noisy_arr = clean_arr

        request_id = str(uuid.uuid4())
        _, _, medgemma_model_name = self.settings.resolved_medgemma()

        async with self._lock:
            t_total_start = time.perf_counter()
            baseline_mb = await asyncio.to_thread(self._sample_vram_used_mb)
            peak_stage1_mb: float | None = None
            after_stage1_unload_mb: float | None = None
            peak_stage2_mb: float | None = None
            after_stage2_unload_mb: float | None = None

            stage1_load_ms = 0.0
            stage1_infer_ms = 0.0
            stage1_unload_ms = 0.0

            try:
                # ---------------- Stage 1: I-JEPA Restoration ----------------
                self.active_stage = "stage1_ijepa"
                enhancer = self._enhancer_factory(str(self.settings.ijepa_checkpoint_path))
                enhanced_pil: Image.Image

                try:
                    t0 = time.perf_counter()
                    await asyncio.to_thread(enhancer.load, "cuda")
                    stage1_load_ms = (time.perf_counter() - t0) * 1000.0

                    t1 = time.perf_counter()
                    enhanced_out = await asyncio.to_thread(enhancer.enhance, noisy_pil, modality)
                    stage1_infer_ms = (time.perf_counter() - t1) * 1000.0

                    if isinstance(enhanced_out, np.ndarray):
                        enhanced_pil = float01_to_pil(
                            enhanced_out / 255.0 if enhanced_out.max(initial=0.0) > 1.0 else enhanced_out
                        )
                    else:
                        enhanced_pil = enhanced_out.convert("RGB")
                    if enhanced_pil.size != (224, 224):
                        enhanced_pil = ImageOps.fit(
                            enhanced_pil, (224, 224), method=Image.Resampling.BICUBIC
                        )

                    peak_stage1_mb = await asyncio.to_thread(self._sample_vram_used_mb)
                except PipelineError:
                    raise
                except FileNotFoundError as exc:
                    raise PipelineError(
                        str(exc),
                        code="MODEL_NOT_READY",
                        stage="stage1_ijepa",
                        status_code=503,
                    ) from exc
                except Exception as exc:
                    raise PipelineError(
                        f"Stage 1 I-JEPA enhancement failed: {exc}",
                        code="STAGE1_FAILED",
                        stage="stage1_ijepa",
                        status_code=500,
                    ) from exc
                finally:
                    t2 = time.perf_counter()
                    try:
                        await asyncio.to_thread(enhancer.unload)
                    finally:
                        stage1_unload_ms = (time.perf_counter() - t2) * 1000.0
                        _check_post_unload_cuda_allocated_mb(self.settings.vram_leak_warn_mb)
                        after_stage1_unload_mb = await asyncio.to_thread(self._sample_vram_used_mb)

                # ---------------- Quantitative Metrics ----------------
                noisy_eval_arr = pil_to_float01(noisy_pil)
                enhanced_eval_arr = pil_to_float01(enhanced_pil)

                if noise_applied:
                    psnr_noisy_db = compute_psnr(clean_arr, noisy_eval_arr)
                    psnr_enhanced_db = compute_psnr(clean_arr, enhanced_eval_arr)
                    psnr_gain_db = round(psnr_enhanced_db - psnr_noisy_db, 4)
                    ssim_noisy = compute_ssim(clean_arr, noisy_eval_arr)
                    ssim_enhanced = compute_ssim(clean_arr, enhanced_eval_arr)
                    ssim_gain = round(ssim_enhanced - ssim_noisy, 4)
                else:
                    psnr_noisy_db = None
                    psnr_enhanced_db = None
                    psnr_gain_db = None
                    ssim_noisy = None
                    ssim_enhanced = None
                    ssim_gain = None

                laplacian_var_noisy = compute_laplacian_var(noisy_pil)
                laplacian_var_enhanced = compute_laplacian_var(enhanced_pil)

                reference_clean_b64 = pil_to_png_data_url(clean_pil) if noise_applied else None
                noisy_input_b64 = pil_to_png_data_url(noisy_pil)
                enhanced_b64 = pil_to_png_data_url(enhanced_pil)

                # ---------------- Stage 2: MedGemma Analysis ----------------
                self.active_stage = "stage2_medgemma"
                try:
                    stage2_result = await self.llama_client.run_stage2(
                        enhanced_data_url=enhanced_b64,
                        noisy_data_url=noisy_input_b64,
                        modality=modality,
                        compare_noisy=compare_noisy,
                        clinical_context=clinical_context,
                        noise_level=noise_level if noise_applied else 0.0,
                        noise_type=noise_type,
                        vram_sample_cb=self._sample_vram_used_mb,
                    )
                    peak_stage2_mb = stage2_result.get("peak_stage2_mb")
                except LlamaServerError as exc:
                    raise PipelineError(
                        str(exc),
                        code=exc.code,
                        stage="stage2_medgemma",
                        status_code=exc.status_code,
                    ) from exc
                except PipelineError:
                    raise
                except Exception as exc:
                    raise PipelineError(
                        f"Stage 2 MedGemma analysis failed: {exc}",
                        code="STAGE2_FAILED",
                        stage="stage2_medgemma",
                        status_code=500,
                    ) from exc
                finally:
                    if self.llama_client.is_running:
                        await self.llama_client.stop()
                    after_stage2_unload_mb = await asyncio.to_thread(self._sample_vram_used_mb)

                total_ms = (time.perf_counter() - t_total_start) * 1000.0

                return AnalyzeResponse(
                    request_id=request_id,
                    modality=modality,
                    noise_applied=noise_applied,
                    noise_level=round(float(noise_level), 4),
                    noise_type=noise_type,
                    images=AnalyzeImages(
                        reference_clean_base64=reference_clean_b64,
                        noisy_input_base64=noisy_input_b64,
                        enhanced_base64=enhanced_b64,
                    ),
                    metrics=AnalyzeMetrics(
                        psnr_noisy_db=psnr_noisy_db,
                        psnr_enhanced_db=psnr_enhanced_db,
                        psnr_gain_db=psnr_gain_db,
                        ssim_noisy=ssim_noisy,
                        ssim_enhanced=ssim_enhanced,
                        ssim_gain=ssim_gain,
                        laplacian_var_noisy=laplacian_var_noisy,
                        laplacian_var_enhanced=laplacian_var_enhanced,
                    ),
                    timings_ms=AnalyzeTimings(
                        stage1_load_ms=round(stage1_load_ms, 2),
                        stage1_infer_ms=round(stage1_infer_ms, 2),
                        stage1_unload_ms=round(stage1_unload_ms, 2),
                        stage2_start_ms=round(float(stage2_result["stage2_start_ms"]), 2),
                        stage2_infer_ms=round(float(stage2_result["stage2_infer_ms"]), 2),
                        stage2_stop_ms=round(float(stage2_result["stage2_stop_ms"]), 2),
                        total_ms=round(total_ms, 2),
                    ),
                    vram_telemetry=VRAMTelemetry(
                        baseline_mb=baseline_mb,
                        peak_stage1_mb=peak_stage1_mb,
                        after_stage1_unload_mb=after_stage1_unload_mb,
                        peak_stage2_mb=peak_stage2_mb,
                        after_stage2_unload_mb=after_stage2_unload_mb,
                    ),
                    medgemma_model=medgemma_model_name,
                    report_enhanced=stage2_result["report_enhanced"],
                    report_noisy=stage2_result.get("report_noisy"),
                    comparison_summary=stage2_result.get("comparison_summary"),
                    disclaimer=ANALYZE_DISCLAIMER,
                )
            finally:
                self.active_stage = "idle"
