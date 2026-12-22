"""Pure-PyTorch FP32-safe differentiable SSIM and combined I-JEPA restoration loss."""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F


@lru_cache(maxsize=32)
def _cached_gaussian_window(
    window_size: int,
    sigma: float,
    channels: int,
    device_str: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create and cache a normalized 2D separable Gaussian kernel for depthwise conv2d."""
    if window_size % 2 == 0 or window_size < 1:
        raise ValueError(f"SSIM window_size must be a positive odd integer, got {window_size}")
    device = torch.device(device_str)
    center = (window_size - 1) / 2.0
    coords = torch.arange(window_size, device=device, dtype=torch.float32) - center
    gauss_1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
    gauss_1d = gauss_1d / gauss_1d.sum()
    window_2d = gauss_1d[:, None] * gauss_1d[None, :]
    window = window_2d.expand(channels, 1, window_size, window_size).contiguous()
    return window.to(dtype=dtype)


def _create_gaussian_window(
    window_size: int,
    sigma: float,
    channels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a cached 2D Gaussian window matching ``(window_size, sigma, channels, device, dtype)``."""
    return _cached_gaussian_window(window_size, float(sigma), int(channels), str(device), dtype)


def differentiable_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Compute mean FP32 differentiable 2D SSIM (Wang et al. 2004) over (B, C, H, W) images.

    Explicitly disables ``torch.amp.autocast`` so ``F.conv2d`` never downcasts to ``bf16``/``fp16``
    (preventing catastrophic cancellation in ``E[XY] - E[X]E[Y]``) and uses reflect padding to
    avoid artificial zero-border bias.
    """
    device_type = pred.device.type if pred.device.type in {"cuda", "cpu", "xpu", "mps"} else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        pred_f = pred.float()
        target_f = target.float()
        channels = pred_f.shape[1]
        window = _create_gaussian_window(window_size, sigma, channels, pred_f.device, torch.float32)
        pad = window_size // 2

        # Use reflect padding when spatial dimensions allow; fall back to replicate for tiny inputs.
        pad_mode = "reflect" if pred_f.shape[-2] > pad and pred_f.shape[-1] > pad else "replicate"

        def _blur(x: torch.Tensor) -> torch.Tensor:
            return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode=pad_mode), window, padding=0, groups=channels)

        mu1 = _blur(pred_f)
        mu2 = _blur(target_f)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = torch.clamp(_blur(pred_f * pred_f) - mu1_sq, min=0.0)
        sigma2_sq = torch.clamp(_blur(target_f * target_f) - mu2_sq, min=0.0)
        sigma12 = _blur(pred_f * target_f) - mu1_mu2

        # Standard Wang et al. (2004) stability constants for dynamic range L = data_range.
        c1 = (0.01 * data_range) ** 2
        c2 = (0.03 * data_range) ** 2

        numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        ssim_map = numerator / (denominator + 1e-12)
        return ssim_map.mean()


class RestorationLoss(nn.Module):
    """Combined L1 + (1 - SSIM) + JEPA latent consistency loss computed strictly in FP32."""

    def __init__(
        self,
        l1_weight: float = 1.0,
        ssim_weight: float = 0.5,
        latent_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.latent_weight = latent_weight
        self.l1 = nn.L1Loss()
        self.smooth_l1 = nn.SmoothL1Loss()

    def forward(
        self,
        restored: torch.Tensor,
        clean: torch.Tensor,
        latent_restored: torch.Tensor | None = None,
        latent_clean: torch.Tensor | None = None,
        sync_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float] | dict[str, torch.Tensor]]:
        """Compute total restoration loss and diagnostics.

        Set ``sync_stats=False`` during CUDA training loops to return detached device scalars
        without triggering per-microbatch ``.item()`` host-device synchronizations.
        """
        device_type = restored.device.type if restored.device.type in {"cuda", "cpu", "xpu", "mps"} else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            restored_f = restored.float()
            clean_f = clean.float()

            loss_l1 = self.l1(restored_f, clean_f)
            ssim_val = differentiable_ssim(restored_f, clean_f, window_size=11, sigma=1.5, data_range=1.0)
            loss_ssim = 1.0 - ssim_val

            if latent_restored is not None and latent_clean is not None and self.latent_weight > 0.0:
                loss_latent = self.smooth_l1(latent_restored.float(), latent_clean.detach().float())
            else:
                loss_latent = torch.zeros((), device=restored.device, dtype=torch.float32)

            total = (
                self.l1_weight * loss_l1
                + self.ssim_weight * loss_ssim
                + self.latent_weight * loss_latent
            )

        if sync_stats:
            stats: dict[str, float] | dict[str, torch.Tensor] = {
                "loss_total": float(total.detach().item()),
                "loss_l1": float(loss_l1.detach().item()),
                "loss_ssim": float(loss_ssim.detach().item()),
                "loss_latent": float(loss_latent.detach().item()),
                "ssim": float(ssim_val.detach().item()),
            }
        else:
            stats = {
                "loss_total": total.detach(),
                "loss_l1": loss_l1.detach(),
                "loss_ssim": loss_ssim.detach(),
                "loss_latent": loss_latent.detach(),
                "ssim": ssim_val.detach(),
            }
        return total, stats
