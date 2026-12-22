"""Physically plausible medical image noise generators for MRI, X-Ray, and CT."""

from __future__ import annotations

import math
import sys
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

VALID_MODALITIES: frozenset[str] = frozenset({"mri", "xray", "ct"})


def _get_loaded_torch() -> Any:
    """Return ``torch`` only if already imported by the caller (avoids ~1.8s cold import for NumPy callers)."""
    return sys.modules.get("torch")


def _resolve_rng(rng: Any) -> np.random.Generator:
    """Normalize supported RNG inputs (None, int, NumPy, or CPU/CUDA PyTorch Generator)."""
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool):
        return np.random.default_rng(int(rng))
    if isinstance(rng, np.random.RandomState):
        seed = int(rng.randint(0, 2**31 - 1))
        return np.random.default_rng(seed)
    torch_mod = _get_loaded_torch()
    if torch_mod is not None and isinstance(rng, torch_mod.Generator):
        # Match generator device (CPU or CUDA) to avoid device-mismatch RuntimeError.
        seed = int(torch_mod.randint(0, 2**31 - 1, (1,), generator=rng, device=rng.device).item())
        return np.random.default_rng(seed)
    raise TypeError(f"Unsupported rng type: {type(rng)!r}")


def _convolve2d_reflect(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve an (H, W, C) float32 image with an odd-sized 2D (K, K) kernel using reflect padding."""
    k_h, k_w = kernel.shape
    if k_h % 2 == 0 or k_w % 2 == 0:
        raise ValueError(f"Expected odd kernel dimensions, got {kernel.shape}")
    flipped = kernel[::-1, ::-1]
    pad_h, pad_w = k_h // 2, k_w // 2
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (k_h, k_w), axis=(0, 1))
    # windows shape: (H, W, C, k_h, k_w)
    out = np.einsum("hwcij,ij->hwc", windows, flipped, optimize=True)
    return out.astype(np.float32, copy=False)


def _gaussian_kernel(size: int = 3, sigma: float = 0.6) -> np.ndarray:
    """Build a normalized odd-sized 2D isotropic Gaussian PSF kernel."""
    if size % 2 == 0 or size < 1:
        raise ValueError(f"Gaussian kernel size must be a positive odd integer, got {size}")
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * max(sigma, 1e-6) ** 2))
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def _motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Rasterize a normalized 2D linear motion-blur PSF kernel of odd length and angle."""
    if length % 2 == 0 or length < 1:
        raise ValueError(f"Motion blur kernel length must be a positive odd integer, got {length}")
    kernel = np.zeros((length, length), dtype=np.float32)
    center = (length - 1) / 2.0
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    steps = max(length * 4, 16)
    for t in np.linspace(-center, center, steps):
        x = int(round(center + t * cos_t))
        y = int(round(center + t * sin_t))
        if 0 <= x < length and 0 <= y < length:
            kernel[y, x] += 1.0
    s = float(np.sum(kernel))
    if s <= 0.0:
        kernel[length // 2, length // 2] = 1.0
    else:
        kernel /= s
    return kernel


def apply_medical_noise(
    clean: torch.Tensor | np.ndarray,
    modality: str,
    noise_level: float,
    rng: Any = None,
) -> tuple[torch.Tensor | np.ndarray, str]:
    """Apply modality-specific medical noise to a clean image in [0, 1].

    Args:
        clean: ``torch.Tensor`` of shape ``(3, H, W)`` or ``np.ndarray`` of shape ``(H, W, 3)``
            with float32 values in ``[0.0, 1.0]``.
        modality: One of ``"mri"``, ``"xray"``, ``"ct"`` (case-insensitive).
        noise_level: Severity in ``[0.0, 1.0]`` (clamped; ``<= 0`` returns a clean clone).
        rng: Optional ``None``, ``int``, ``np.random.Generator``, ``np.random.RandomState``,
            or CPU/CUDA ``torch.Generator``.

    Returns:
        ``(noisy_image, noise_type)`` with the exact same container type, shape, and float32
        dtype clamped to ``[0.0, 1.0]``.
    """
    mod = modality.strip().lower() if isinstance(modality, str) else ""
    if mod not in VALID_MODALITIES:
        raise ValueError(f"Unsupported modality {modality!r}; expected one of {sorted(VALID_MODALITIES)}")

    torch_mod = _get_loaded_torch()
    is_tensor = torch_mod is not None and isinstance(clean, torch_mod.Tensor)
    if not is_tensor and not isinstance(clean, np.ndarray):
        raise TypeError(f"Expected torch.Tensor or np.ndarray, got {type(clean)!r}")

    raw_level = float(noise_level)
    if not math.isfinite(raw_level):
        raise ValueError(f"noise_level must be finite, got {noise_level!r}")
    level = max(0.0, min(1.0, raw_level))

    if is_tensor:
        if clean.ndim != 3 or clean.shape[0] != 3:
            raise ValueError(f"Expected torch.Tensor of shape (3, H, W), got {tuple(clean.shape)}")
        device = clean.device
        if level == 0.0:
            out_t = clean.detach().to(dtype=torch_mod.float32, copy=True).clamp_(0.0, 1.0)
            return out_t, "none"
        arr = clean.detach().cpu().to(dtype=torch_mod.float32).clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    else:
        if clean.ndim != 3 or clean.shape[2] != 3:
            raise ValueError(f"Expected np.ndarray of shape (H, W, 3), got {clean.shape}")
        if level == 0.0:
            out_a = np.clip(clean.astype(np.float32, copy=True), 0.0, 1.0)
            return out_a, "none"
        arr = np.clip(clean.astype(np.float32, copy=False), 0.0, 1.0)

    gen = _resolve_rng(rng)
    h, w, c = arr.shape
    # Detect replicated-grayscale scans so convolutions and RNG run on 1 channel instead of 3.
    is_grayscale = bool(
        np.allclose(arr[..., 0], arr[..., 1], atol=1e-5)
        and np.allclose(arr[..., 1], arr[..., 2], atol=1e-5)
    )
    work = arr[..., :1] if is_grayscale else arr
    work_shape = work.shape

    if mod == "mri":
        noise_type = "rician"
        base = work
        # Smooth high-severity partial-volume/coil blur ramp above level=0.5 (5x5 kernel avoids 3x3 truncation).
        if level > 0.5:
            blur_sigma = 0.05 + 1.3 * (level - 0.5)  # 0.05 at 0.5+ -> 0.70 at 1.0
            k_size = 5 if blur_sigma >= 0.45 else 3
            base = _convolve2d_reflect(base, _gaussian_kernel(size=k_size, sigma=blur_sigma))
        # Magnitude MRI Rician noise: sqrt((A + n1)^2 + n2^2), vanishing smoothly as level -> 0.
        sigma = 0.18 * level
        n1 = gen.normal(0.0, sigma, size=work_shape).astype(np.float32)
        n2 = gen.normal(0.0, sigma, size=work_shape).astype(np.float32)
        noisy_work = np.sqrt((base + n1) ** 2 + n2**2, dtype=np.float32)

    elif mod == "xray":
        noise_type = "poisson_gaussian"
        # Smoothly decreasing photon count (peak -> inf as level -> 0) + Gaussian detector readout noise.
        # Matches ~110 photons at level=0.25, ~70 at 0.40, ~35 at 0.60, ~18 at 1.0 while staying continuous at 0+.
        peak = 18.0 / max(level**1.35, 1e-4)
        sigma_g = 0.08 * level
        lam = np.clip(work, 0.0, 1.0) * peak
        shot = gen.poisson(lam).astype(np.float32) / np.float32(peak)
        readout = gen.normal(0.0, sigma_g, size=work_shape).astype(np.float32)
        noisy_work = shot + readout

    else:  # mod == "ct"
        base = work
        if level >= 0.25:
            noise_type = "poisson_gaussian_motion"
            # Scale motion-blur kernel length progressively with severity instead of jumping to 7px at 0.25.
            if level < 0.45:
                lengths = (3,)
            elif level < 0.70:
                lengths = (3, 5)
            else:
                lengths = (5, 7)
            k_len = lengths[int(gen.integers(0, len(lengths)))]
            angle = float(gen.uniform(0.0, 180.0))
            # Blend blur smoothly across [0.25, 0.35] so there is no step jump at 0.25.
            blur_alpha = min(1.0, (level - 0.25) / 0.10)
            blurred = _convolve2d_reflect(base, _motion_blur_kernel(k_len, angle))
            base = (1.0 - blur_alpha) * base + blur_alpha * blurred
        else:
            noise_type = "poisson_gaussian"

        # Smooth low-dose CT photon count + electronic readout noise (vanishes smoothly as level -> 0).
        peak = 24.0 / max(level**1.35, 1e-4)
        sigma_g = 0.07 * level
        lam = np.clip(base, 0.0, 1.0) * peak
        shot = gen.poisson(lam).astype(np.float32) / np.float32(peak)
        readout = gen.normal(0.0, sigma_g, size=work_shape).astype(np.float32)
        noisy_work = shot + readout

    noisy_work = np.clip(noisy_work, 0.0, 1.0).astype(np.float32, copy=False)
    noisy = np.repeat(noisy_work, c, axis=2) if is_grayscale else noisy_work

    if is_tensor:
        out_tensor = torch_mod.from_numpy(np.transpose(noisy, (2, 0, 1)).copy()).to(
            device=device,
            dtype=torch_mod.float32,
        )
        return out_tensor, noise_type
    return noisy, noise_type
