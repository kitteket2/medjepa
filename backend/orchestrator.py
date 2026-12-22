"""Strict sequential 8 GB VRAM orchestrator, image preprocessing, and metrics."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import math
import os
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

# Reject extreme pixel dimensions before img.load() to defend against decompression bombs
# while still permitting large high-resolution medical uploads (e.g. 4000x3000 = 12 MP).
_MAX_IMAGE_PIXELS = 40_000_000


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


def _try_parse_mb(raw: str) -> float | None:
    try:
        val = float(raw)
        return round(val, 1) if math.isfinite(val) else None
    except ValueError:
        return None


def query_vram_info() -> dict[str, Any]:
    """Query GPU availability and system-wide VRAM usage via nvidia-smi without initializing CUDA.

    Honors `CUDA_VISIBLE_DEVICES` when set (explicit empty/`-1`/`none` reports no GPU;
    device index or UUID targets that specific GPU via `-i`).
    """
    unavailable = {
        "gpu_available": False,
        "gpu_name": None,
        "vram_total_mb": None,
        "vram_free_mb": None,
        "vram_used_mb": None,
    }

    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,memory.used",
        "--format=csv,noheader,nounits",
    ]
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        visible = os.environ["CUDA_VISIBLE_DEVICES"].strip()
        if not visible or visible.lower() in {"-1", "none", "nodevfiles"}:
            return unavailable
        first_dev = visible.split(",", 1)[0].strip()
        if first_dev:
            cmd.extend(["-i", first_dev])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 4 and parts[0]:
                return {
                    "gpu_available": True,
                    "gpu_name": parts[0],
                    "vram_total_mb": _try_parse_mb(parts[1]),
                    "vram_free_mb": _try_parse_mb(parts[2]),
                    "vram_used_mb": _try_parse_mb(parts[3]),
                }
    except Exception:
        pass

    return unavailable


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
            if img.width * img.height > _MAX_IMAGE_PIXELS:
                raise PipelineError(
                    f"Image dimensions ({img.width}x{img.height}) exceed maximum allowed pixel count.",
                    code="INVALID_INPUT",
                    stage="validation",
                    status_code=400,
                )
            img.load()
            img = ImageOps.exif_transpose(img)

            # High bit-depth medical TIFF/PNG formats (`I;16*`, 32-bit int `I`, float32 `F`)
            # need dynamic-range rescaling before converting to 8-bit luminance; Pillow's
            # default .convert("RGB") truncates values > 255 or collapses [0, 1] floats to 0.
            if img.mode in {"I;16", "I;16L", "I;16B", "I", "F"}:
                raw_arr = np.asarray(img, dtype=np.float32)
                finite_mask = np.isfinite(raw_arr)
                if not np.any(finite_mask):
                    arr = np.zeros_like(raw_arr, dtype=np.float32)
                    arr_min = 0.0
                    arr_max = 0.0
                else:
                    arr_min = float(np.min(raw_arr[finite_mask]))
                    arr_max = float(np.max(raw_arr[finite_mask]))
                    # Replace +inf/-inf with finite bounds (never 255.0) so [0, 1] float
                    # images containing a bad +inf pixel are not mis-classified as [0, 255].
                    arr = np.nan_to_num(raw_arr, nan=0.0, posinf=arr_max, neginf=arr_min)

                if arr_max > arr_min:
                    if img.mode == "F" and arr_min >= 0.0 and arr_max <= 1.0:
                        # Normalized float32 medical image in [0, 1]
                        scaled = arr * 255.0
                    elif arr_min >= 0.0 and arr_max <= 255.0:
                        # Already within 8-bit range
                        scaled = arr
                    else:
                        # Full-range 12/16-bit or Hounsfield-like float range -> min-max stretch
                        scaled = (arr - arr_min) / (arr_max - arr_min) * 255.0
                else:
                    # Constant-intensity image edge cases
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
            return canonical if canonical.mode == "RGB" else canonical.convert("RGB")
    except PipelineError:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise PipelineError(
            f"Unable to decode image file: {exc}",
            code="INVALID_INPUT",
            stage="validation",
            status_code=400,
        ) from exc


def pil_to_png_data_url(image: Image.Image) -> str:
    """Encode a PIL image as an inline `data:image/png;base64,...` URI."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def pil_to_float01(image: Image.Image) -> np.ndarray:
    """Convert a PIL image to an RGB float32 array in `[0.0, 1.0]`."""
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def float01_to_pil(arr: np.ndarray) -> Image.Image:
    """Convert an RGB float array in `[0.0, 1.0]` to an 8-bit RGB PIL image."""
    clipped = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    u8 = np.rint(clipped * 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def _to_float01_pair(clean: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert a pair of image arrays to float64 in `[0.0, 1.0]` using dtype-aware scaling."""
    raw_c = np.asarray(clean)
    raw_t = np.asarray(target)
    c_is_int = np.issubdtype(raw_c.dtype, np.integer)
    t_is_int = np.issubdtype(raw_t.dtype, np.integer)

    c = raw_c.astype(np.float64, copy=False)
    t = raw_t.astype(np.float64, copy=False)

    if c_is_int:
        c = c / 255.0
    if t_is_int:
        t = t / 255.0
    if not c_is_int and not t_is_int and (c.max(initial=0.0) > 1.0 or t.max(initial=0.0) > 1.0):
        c = c / 255.0
        t = t / 255.0
    else:
        if not c_is_int and c.max(initial=0.0) > 1.0:
            c = c / 255.0
        if not t_is_int and t.max(initial=0.0) > 1.0:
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
    """Compute Wang et al. (2004) SSIM in `[0, 1]` matching `ml/eval.py` and `ml/losses.py`.

    Uses `skimage.metrics.structural_similarity` with `gaussian_weights=True`, `sigma=1.5`,
    `use_sample_covariance=False` (11x11 Gaussian window) for images >= 11x11, with a
    deterministic luminance fallback for tiny images or missing scikit-image.
    """
    c, t = _to_float01_pair(clean, target)
    min_side = min(c.shape[0], c.shape[1]) if c.ndim >= 2 else 0
    if min_side >= 11:
        try:
            from skimage.metrics import structural_similarity as skimage_ssim

            channel_axis = -1 if c.ndim == 3 else None
            val = float(
                skimage_ssim(
                    c,
                    t,
                    channel_axis=channel_axis,
                    data_range=1.0,
                    gaussian_weights=True,
                    sigma=1.5,
                    use_sample_covariance=False,
                )
            )
            if math.isfinite(val):
                return round(max(-1.0, min(1.0, val)), 4)
        except Exception as exc:
            logger.debug("skimage SSIM unavailable/failed (%s); using luminance fallback.", exc)

    # Deterministic global luminance fallback for tiny (<11x11) images or missing skimage.
    if c.ndim == 3 and c.shape[-1] >= 3:
        c_gray = 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]
        t_gray = 0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2]
    else:
        c_gray = c
        t_gray = t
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
    """Compute variance of the 3x3 discrete Laplacian on 0..255 grayscale luminance."""
    if isinstance(image, Image.Image):
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float64)
    else:
        raw = np.asarray(image)
        is_int = np.issubdtype(raw.dtype, np.integer)
        arr = raw.astype(np.float64, copy=False)
        if not is_int and arr.max(initial=0.0) <= 1.0:
            arr = arr * 255.0

    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[2] == 1:
        gray = arr[..., 0]
    else:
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


async def _run_shielded_thread(fn: Callable[..., Any], *args: Any) -> Any:
    """Run a blocking GPU/lifecycle call in a worker thread, awaiting completion on cancellation.

    Python threads cannot be forcefully interrupted; shielding guarantees that an active
    CUDA forward pass or unload finishes before `finally` unloads the model or releases
    the sequential VRAM lock.
    """
    task = asyncio.create_task(asyncio.to_thread(fn, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        raise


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


def _format_vram_mb(val: float | None) -> str:
    return f"{val:.1f} MiB" if val is not None else "N/A"


def _format_pipeline_telemetry(response: AnalyzeResponse) -> str:
    """Format quantitative restoration, runtime, and 5-stage VRAM telemetry for terminal output."""
    m = response.metrics
    t = response.timings_ms
    v = response.vram_telemetry

    if response.noise_applied:
        noise_str = f"{response.noise_type} (level={response.noise_level:.2f})"
        metrics_str = (
            f"PSNR {m.psnr_noisy_db:.2f} -> {m.psnr_enhanced_db:.2f} dB ({m.psnr_gain_db:+.2f} dB) | "
            f"SSIM {m.ssim_noisy:.4f} -> {m.ssim_enhanced:.4f} ({m.ssim_gain:+.4f}) | "
            f"LapVar {m.laplacian_var_noisy:.1f} -> {m.laplacian_var_enhanced:.1f}"
        )
    else:
        noise_str = "none (raw input)"
        metrics_str = (
            f"PSNR N/A | SSIM N/A | "
            f"LapVar {m.laplacian_var_noisy:.1f} -> {m.laplacian_var_enhanced:.1f}"
        )

    vram_str = (
        f"base {_format_vram_mb(v.baseline_mb)} -> "
        f"S1 peak {_format_vram_mb(v.peak_stage1_mb)} -> "
        f"after S1 {_format_vram_mb(v.after_stage1_unload_mb)} -> "
        f"S2 peak {_format_vram_mb(v.peak_stage2_mb)} -> "
        f"after S2 {_format_vram_mb(v.after_stage2_unload_mb)}"
    )

    lines = [
        "================ MedJEPA Pipeline Telemetry ================",
        f"Request : {response.request_id} | Modality: {response.modality.upper()} | Model: {response.medgemma_model}",
        f"Noise   : {noise_str}",
        f"Metrics : {metrics_str}",
        (
            f"Timings : S1(load={t.stage1_load_ms:.1f}ms, infer={t.stage1_infer_ms:.1f}ms, "
            f"unload={t.stage1_unload_ms:.1f}ms) | "
            f"S2(start={t.stage2_start_ms:.1f}ms, infer={t.stage2_infer_ms:.1f}ms, "
            f"stop={t.stage2_stop_ms:.1f}ms) | "
            f"Total={t.total_ms:.1f}ms ({t.total_ms / 1000.0:.2f}s)"
        ),
        f"VRAM    : {vram_str}",
        "============================================================",
    ]
    return "\n".join(lines)


def _log_pipeline_telemetry(response: AnalyzeResponse) -> None:
    """Emit structured pipeline telemetry to `logger.info` and stdout when uvicorn has no root handler."""
    block = _format_pipeline_telemetry(response)
    logger.info("\n%s", block)
    if not logger.hasHandlers():
        print(block, flush=True)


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
        """Return system-wide GPU/VRAM telemetry dictionary (blocking; offload via to_thread)."""
        return self._vram_query_fn()

    def _sample_vram_used_mb(self) -> float | None:
        """Sample current system-wide VRAM usage in MiB."""
        info = self._vram_query_fn()
        val = info.get("vram_used_mb")
        return float(val) if val is not None else None

    async def shutdown(self, timeout_s: float = 10.0) -> None:
        """Coordinate shutdown with `_lock`, stopping `llama-server` and resetting stage."""
        acquired = False
        try:
            await asyncio.wait_for(self._lock.acquire(), timeout=timeout_s)
            acquired = True
        except asyncio.TimeoutError:
            logger.warning(
                "Timed out after %.1fs waiting for in-flight pipeline lock during shutdown; forcing Stage 2 stop.",
                timeout_s,
            )
        try:
            await self.llama_client.stop()
            self.active_stage = "idle"
        finally:
            if acquired:
                self._lock.release()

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
        """Execute the strict sequential 8 GB VRAM MedJEPA restoration + analysis pipeline.

        Invariants:
        - CPU preprocessing, synthetic noise generation, metrics, and PNG/base64 encoding are
          offloaded via `asyncio.to_thread` so `/api/health` never stalls.
        - `self._lock` serializes all GPU access so Stage 1 (I-JEPA) and Stage 2 (MedGemma
          via `llama-server`) never overlap in VRAM.
        - Stage 1 worker threads (`load`, `enhance`, `unload`) are shielded against task
          cancellation so an active CUDA pass always finishes and unloads before `_lock` releases.
        - When `apply_synthetic_noise` is False (or `noise_level == 0`), PSNR/SSIM reference
          metrics are `None`, `noise_level` is reported as `0.0`, and `compare_noisy` compares
          the raw input scan against the I-JEPA enhanced output.
        """
        if not self.settings.ijepa_ready():
            raise PipelineError(
                f"I-JEPA checkpoint not found at {self.settings.ijepa_checkpoint_path}.",
                code="MODEL_NOT_READY",
                stage="validation",
                status_code=503,
            )
        model_path, mmproj_path, medgemma_model_name = self.settings.resolved_medgemma()
        if not model_path.is_file() or not mmproj_path.is_file():
            raise PipelineError(
                f"MedGemma GGUF or mmproj weights not found ({model_path}, {mmproj_path}).",
                code="MODEL_NOT_READY",
                stage="validation",
                status_code=503,
            )

        noise_applied = bool(apply_synthetic_noise and noise_level > 0.0)

        def _prepare_inputs() -> tuple[Image.Image, np.ndarray, Image.Image, str]:
            clean_img = preprocess_image_to_224_rgb(raw_image_bytes)
            clean_f01 = pil_to_float01(clean_img)
            if noise_applied:
                noisy_f01, ntype = self._noise_fn(clean_f01, modality, noise_level)
                noisy_f01 = np.clip(np.asarray(noisy_f01, dtype=np.float32), 0.0, 1.0)
                noisy_img = float01_to_pil(noisy_f01)
                return clean_img, clean_f01, noisy_img, ntype
            return clean_img, clean_f01, clean_img, "none"

        clean_pil, clean_arr, noisy_pil, noise_type = await asyncio.to_thread(_prepare_inputs)
        request_id = str(uuid.uuid4())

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
                enhancer: Any = None
                enhanced_pil: Image.Image
                stage1_succeeded = False

                try:
                    enhancer = self._enhancer_factory(str(self.settings.ijepa_checkpoint_path))

                    t0 = time.perf_counter()
                    await _run_shielded_thread(enhancer.load, "cuda")
                    stage1_load_ms = (time.perf_counter() - t0) * 1000.0

                    t1 = time.perf_counter()
                    enhanced_out = await _run_shielded_thread(enhancer.enhance, noisy_pil, modality)
                    stage1_infer_ms = (time.perf_counter() - t1) * 1000.0

                    if isinstance(enhanced_out, np.ndarray):
                        raw_out = np.asarray(enhanced_out)
                        is_int = np.issubdtype(raw_out.dtype, np.integer)
                        out_f = raw_out.astype(np.float32, copy=False)
                        if is_int or out_f.max(initial=0.0) > 1.0:
                            out_f = out_f / 255.0
                        enhanced_pil = float01_to_pil(out_f)
                    else:
                        enhanced_pil = enhanced_out if enhanced_out.mode == "RGB" else enhanced_out.convert("RGB")
                    if enhanced_pil.size != (224, 224):
                        enhanced_pil = ImageOps.fit(
                            enhanced_pil, (224, 224), method=Image.Resampling.BICUBIC
                        )

                    peak_stage1_mb = await asyncio.to_thread(self._sample_vram_used_mb)
                    stage1_succeeded = True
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
                    if enhancer is not None:
                        t2 = time.perf_counter()
                        try:
                            await _run_shielded_thread(enhancer.unload)
                        finally:
                            stage1_unload_ms = (time.perf_counter() - t2) * 1000.0
                            _check_post_unload_cuda_allocated_mb(self.settings.vram_leak_warn_mb)
                    if stage1_succeeded:
                        after_stage1_unload_mb = await asyncio.to_thread(self._sample_vram_used_mb)

                # ---------------- Quantitative Metrics & Encoding ----------------
                def _compute_metrics_and_encode() -> dict[str, Any]:
                    if noise_applied:
                        # Evaluate against quantized 8-bit noisy_pil (exact Stage 1 input).
                        noisy_eval_arr = pil_to_float01(noisy_pil)
                        enhanced_eval_arr = pil_to_float01(enhanced_pil)
                        psnr_noisy = compute_psnr(clean_arr, noisy_eval_arr)
                        psnr_enh = compute_psnr(clean_arr, enhanced_eval_arr)
                        psnr_gain = round(psnr_enh - psnr_noisy, 4)
                        ssim_noisy_v = compute_ssim(clean_arr, noisy_eval_arr)
                        ssim_enh_v = compute_ssim(clean_arr, enhanced_eval_arr)
                        ssim_gain_v = round(ssim_enh_v - ssim_noisy_v, 4)
                        ref_b64 = pil_to_png_data_url(clean_pil)
                    else:
                        psnr_noisy = None
                        psnr_enh = None
                        psnr_gain = None
                        ssim_noisy_v = None
                        ssim_enh_v = None
                        ssim_gain_v = None
                        ref_b64 = None

                    return {
                        "psnr_noisy_db": psnr_noisy,
                        "psnr_enhanced_db": psnr_enh,
                        "psnr_gain_db": psnr_gain,
                        "ssim_noisy": ssim_noisy_v,
                        "ssim_enhanced": ssim_enh_v,
                        "ssim_gain": ssim_gain_v,
                        "laplacian_var_noisy": compute_laplacian_var(noisy_pil),
                        "laplacian_var_enhanced": compute_laplacian_var(enhanced_pil),
                        "reference_clean_b64": ref_b64,
                        "noisy_input_b64": pil_to_png_data_url(noisy_pil),
                        "enhanced_b64": pil_to_png_data_url(enhanced_pil),
                    }

                metric_bundle = await asyncio.to_thread(_compute_metrics_and_encode)

                # ---------------- Stage 2: MedGemma Analysis ----------------
                self.active_stage = "stage2_medgemma"
                stage2_succeeded = False
                effective_noise_level = round(float(noise_level), 4) if noise_applied else 0.0
                try:
                    stage2_result = await self.llama_client.run_stage2(
                        enhanced_data_url=metric_bundle["enhanced_b64"],
                        noisy_data_url=metric_bundle["noisy_input_b64"],
                        modality=modality,
                        compare_noisy=compare_noisy,
                        clinical_context=clinical_context,
                        noise_level=effective_noise_level,
                        noise_type=noise_type,
                        vram_sample_cb=self._sample_vram_used_mb,
                    )
                    peak_stage2_mb = stage2_result.get("peak_stage2_mb")
                    stage2_succeeded = True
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
                    has_resources = (
                        hasattr(self.llama_client, "has_active_resources")
                        and self.llama_client.has_active_resources()
                    )
                    if self.llama_client.is_running or has_resources:
                        await self.llama_client.stop()
                    if stage2_succeeded:
                        after_stage2_unload_mb = await asyncio.to_thread(self._sample_vram_used_mb)

                total_ms = (time.perf_counter() - t_total_start) * 1000.0

                response = AnalyzeResponse(
                    request_id=request_id,
                    modality=modality,
                    noise_applied=noise_applied,
                    noise_level=effective_noise_level,
                    noise_type=noise_type,
                    images=AnalyzeImages(
                        reference_clean_base64=metric_bundle["reference_clean_b64"],
                        noisy_input_base64=metric_bundle["noisy_input_b64"],
                        enhanced_base64=metric_bundle["enhanced_b64"],
                    ),
                    metrics=AnalyzeMetrics(
                        psnr_noisy_db=metric_bundle["psnr_noisy_db"],
                        psnr_enhanced_db=metric_bundle["psnr_enhanced_db"],
                        psnr_gain_db=metric_bundle["psnr_gain_db"],
                        ssim_noisy=metric_bundle["ssim_noisy"],
                        ssim_enhanced=metric_bundle["ssim_enhanced"],
                        ssim_gain=metric_bundle["ssim_gain"],
                        laplacian_var_noisy=metric_bundle["laplacian_var_noisy"],
                        laplacian_var_enhanced=metric_bundle["laplacian_var_enhanced"],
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
                _log_pipeline_telemetry(response)
                return response
            finally:
                self.active_stage = "idle"
