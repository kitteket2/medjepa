"""Physically plausible medical image noise generators for MRI, X-Ray, and CT."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

VALID_MODALITIES = {"mri", "xray", "ct"}


def _resolve_rng(rng: Any) -> np.random.Generator:
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    if isinstance(rng, np.random.RandomState):
        seed = int(rng.randint(0, 2**31 - 1))
        return np.random.default_rng(seed)
    if isinstance(rng, torch.Generator):
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=rng).item())
        return np.random.default_rng(seed)
    raise TypeError(f"Unsupported rng type: {type(rng)!r}")


def _convolve2d_reflect(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve (H, W, C) float32 image with 2D (K, K) kernel using reflect padding."""
    k_h, k_w = kernel.shape
    pad_h, pad_w = k_h // 2, k_w // 2
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (k_h, k_w), axis=(0, 1))
    # windows shape: (H, W, C, k_h, k_w)
    out = np.einsum("hwcij,ij->hwc", windows, kernel, optimize=True)
    return out.astype(np.float32, copy=False)


def _gaussian_kernel(size: int = 3, sigma: float = 0.6) -> np.ndarray:
    ax = np.arange(-(size // 2), size // 2 + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def _motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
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
        noise_level: Severity in ``[0.0, 1.0]`` (clamped).
        rng: Optional ``None``, ``int``, ``np.random.Generator``, ``np.random.RandomState``,
            or ``torch.Generator``.

    Returns:
        ``(noisy_image, noise_type)`` with the exact same container type, shape, and float32
        dtype clamped to ``[0.0, 1.0]``.
    """
    mod = modality.strip().lower() if isinstance(modality, str) else ""
    if mod not in VALID_MODALITIES:
        raise ValueError(f"Unsupported modality {modality!r}; expected one of {sorted(VALID_MODALITIES)}")

    is_tensor = isinstance(clean, torch.Tensor)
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
            out_t = clean.detach().clone().to(dtype=torch.float32).clamp_(0.0, 1.0)
            return out_t, "none"
        arr = clean.detach().cpu().to(dtype=torch.float32).clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    else:
        if clean.ndim != 3 or clean.shape[2] != 3:
            raise ValueError(f"Expected np.ndarray of shape (H, W, 3), got {clean.shape}")
        if level == 0.0:
            out_a = np.clip(clean.astype(np.float32, copy=True), 0.0, 1.0)
            return out_a, "none"
        arr = np.clip(clean.astype(np.float32, copy=False), 0.0, 1.0)

    gen = _resolve_rng(rng)
    h, w, c = arr.shape
    is_grayscale = bool(np.allclose(arr[..., 0], arr[..., 1], atol=1e-5) and np.allclose(arr[..., 1], arr[..., 2], atol=1e-5))
    noise_shape = (h, w, 1) if is_grayscale else (h, w, c)

    if mod == "mri":
        noise_type = "rician"
        base = arr
        if level > 0.5:
            blur_sigma = 0.4 + 0.6 * (level - 0.5)
            base = _convolve2d_reflect(base, _gaussian_kernel(size=3, sigma=blur_sigma))
        sigma = 0.02 + 0.16 * level
        n1 = gen.normal(0.0, sigma, size=noise_shape).astype(np.float32)
        n2 = gen.normal(0.0, sigma, size=noise_shape).astype(np.float32)
        if is_grayscale:
            n1 = np.repeat(n1, c, axis=2)
            n2 = np.repeat(n2, c, axis=2)
        noisy = np.sqrt((base + n1) ** 2 + n2**2, dtype=np.float32)

    elif mod == "xray":
        noise_type = "poisson_gaussian"
        peak = 120.0 * (1.0 - 0.85 * level) + 10.0
        sigma_g = 0.01 + 0.07 * level
        base_for_shot = arr[..., :1] if is_grayscale else arr
        lam = np.clip(base_for_shot, 0.0, 1.0) * peak
        shot = (gen.poisson(lam).astype(np.float32) / peak)
        readout = gen.normal(0.0, sigma_g, size=noise_shape).astype(np.float32)
        if is_grayscale:
            shot = np.repeat(shot, c, axis=2)
            readout = np.repeat(readout, c, axis=2)
        noisy = shot + readout

    else:  # mod == "ct"
        noise_type = "poisson_gaussian_motion"
        base = arr
        if level >= 0.25:
            lengths = (3, 5, 7)
            k_len = lengths[int(gen.integers(0, len(lengths)))]
            angle = float(gen.uniform(0.0, 180.0))
            base = _convolve2d_reflect(base, _motion_blur_kernel(k_len, angle))
        peak = 140.0 * (1.0 - 0.80 * level) + 15.0
        sigma_g = 0.01 + 0.06 * level
        base_for_shot = base[..., :1] if is_grayscale else base
        lam = np.clip(base_for_shot, 0.0, 1.0) * peak
        shot = (gen.poisson(lam).astype(np.float32) / peak)
        readout = gen.normal(0.0, sigma_g, size=noise_shape).astype(np.float32)
        if is_grayscale:
            shot = np.repeat(shot, c, axis=2)
            readout = np.repeat(readout, c, axis=2)
        noisy = shot + readout

    noisy = np.clip(noisy, 0.0, 1.0).astype(np.float32, copy=False)

    if is_tensor:
        out_tensor = torch.from_numpy(np.transpose(noisy, (2, 0, 1)).copy()).to(device=device, dtype=torch.float32)
        return out_tensor, noise_type
    return noisy, noise_type
