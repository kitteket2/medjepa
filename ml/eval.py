"""Evaluate MedJEPA restorer on test splits across MRI, X-Ray, and CT using batched GPU inference."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from ml.dataset import UnifiedNpySplit, load_medmnist_split, load_unified_manifest
from ml.enhancer import IJepaEnhancer
from ml.noise import apply_medical_noise

NOISE_LEVELS: tuple[float, ...] = (0.25, 0.40, 0.60)
MODALITIES: tuple[str, ...] = ("mri", "xray", "ct")


def _load_clean_hwc_float01(ds, ds_idx: int) -> np.ndarray:
    """Load a canonical ``(224, 224, 3)`` float32 clean test image directly without PIL/Tensor round-trips."""
    if isinstance(ds, UnifiedNpySplit):
        frame = ds.get_numpy_u8(ds_idx)
        if frame.ndim == 2:
            frame = np.repeat(frame[..., None], 3, axis=2)
        return frame.astype(np.float32) / np.float32(255.0)

    pil_img, _ = ds[ds_idx]
    if not isinstance(pil_img, Image.Image):
        pil_img = Image.fromarray(np.asarray(pil_img))
    rgb = pil_img.convert("RGB")
    if rgb.size != (224, 224):
        rgb = ImageOps.fit(rgb, (224, 224), method=Image.Resampling.BICUBIC)
    return np.asarray(rgb, dtype=np.float32) / np.float32(255.0)


def _wang_ssim(clean_np: np.ndarray, test_np: np.ndarray) -> float:
    """Compute Wang et al. (2004) 11x11 Gaussian SSIM matching ``ml/losses.py`` and ``backend/orchestrator.py``."""
    return float(
        structural_similarity(
            clean_np,
            test_np,
            channel_axis=2,
            data_range=1.0,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )


def evaluate(args: argparse.Namespace) -> dict:
    """Evaluate a MedJEPA checkpoint across MRI, X-Ray, and CT test splits and write JSON metrics."""
    if args.samples_per_modality <= 0:
        raise ValueError(f"--samples-per-modality must be > 0, got {args.samples_per_modality}")
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be > 0, got {args.batch_size}")

    ckpt_path = Path(args.checkpoint)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    enhancer = IJepaEnhancer(checkpoint_path=ckpt_path, precision=args.precision)
    enhancer.load(device=device)

    results_by_modality: dict[str, dict] = {}
    manifest = load_unified_manifest(args.data_root)

    try:
        for mod_idx, mod in enumerate(MODALITIES):
            ds = load_medmnist_split(mod, split="test", root=args.data_root, download=not args.no_download)
            n_total = len(ds)
            n_eval = min(args.samples_per_modality, n_total)
            if n_eval <= 0:
                raise RuntimeError(f"Empty test split for modality={mod!r}")
            indices = np.linspace(0, n_total - 1, num=n_eval, dtype=int)

            # Preload clean test images once per modality instead of reloading for every noise level.
            clean_images = [_load_clean_hwc_float01(ds, int(ds_idx)) for ds_idx in indices]

            per_noise: dict[str, dict[str, float]] = {}
            mod_noisy_psnr: list[float] = []
            mod_enh_psnr: list[float] = []
            mod_noisy_ssim: list[float] = []
            mod_enh_ssim: list[float] = []

            for lvl_idx, level in enumerate(NOISE_LEVELS):
                # Re-quantize noisy inputs to uint8 so baseline PSNR/SSIM match real 8-bit inference inputs.
                noisy_eval_list: list[np.ndarray] = []
                for sample_idx, clean_np in enumerate(clean_images):
                    # Deterministic per-(modality, noise_level, sample) seed for reproducible benchmarks.
                    rng = np.random.default_rng(args.seed + mod_idx * 10000 + lvl_idx * 1000 + sample_idx)
                    noisy_np, _ = apply_medical_noise(clean_np, mod, level, rng=rng)
                    noisy_u8 = np.clip(np.round(noisy_np * 255.0), 0.0, 255.0).astype(np.uint8)
                    noisy_eval_list.append(noisy_u8.astype(np.float32) / np.float32(255.0))

                # Run batched GPU restoration (channels_last + merged LoRA) instead of 1,350 B=1 calls.
                enh_batches: list[np.ndarray] = []
                for start in range(0, len(noisy_eval_list), args.batch_size):
                    batch = noisy_eval_list[start : start + args.batch_size]
                    enh_np = enhancer.enhance_batch(batch, modality=mod, return_numpy=True)
                    enh_u8 = np.clip(np.round(enh_np * 255.0), 0.0, 255.0).astype(np.uint8)
                    enh_batches.append(enh_u8.astype(np.float32) / np.float32(255.0))
                enh_eval_all = np.concatenate(enh_batches, axis=0)

                lvl_noisy_psnr: list[float] = []
                lvl_enh_psnr: list[float] = []
                lvl_noisy_ssim: list[float] = []
                lvl_enh_ssim: list[float] = []

                for clean_np, noisy_eval_np, enh_eval_np in zip(clean_images, noisy_eval_list, enh_eval_all):
                    lvl_noisy_psnr.append(float(peak_signal_noise_ratio(clean_np, noisy_eval_np, data_range=1.0)))
                    lvl_enh_psnr.append(float(peak_signal_noise_ratio(clean_np, enh_eval_np, data_range=1.0)))
                    lvl_noisy_ssim.append(_wang_ssim(clean_np, noisy_eval_np))
                    lvl_enh_ssim.append(_wang_ssim(clean_np, enh_eval_np))

                per_noise[f"{level:.2f}"] = {
                    "n_samples": len(indices),
                    "psnr_noisy_mean": float(np.mean(lvl_noisy_psnr)),
                    "psnr_noisy_std": float(np.std(lvl_noisy_psnr)),
                    "psnr_enhanced_mean": float(np.mean(lvl_enh_psnr)),
                    "psnr_enhanced_std": float(np.std(lvl_enh_psnr)),
                    "psnr_gain_mean": float(np.mean(np.array(lvl_enh_psnr) - np.array(lvl_noisy_psnr))),
                    "ssim_noisy_mean": float(np.mean(lvl_noisy_ssim)),
                    "ssim_noisy_std": float(np.std(lvl_noisy_ssim)),
                    "ssim_enhanced_mean": float(np.mean(lvl_enh_ssim)),
                    "ssim_enhanced_std": float(np.std(lvl_enh_ssim)),
                    "ssim_gain_mean": float(np.mean(np.array(lvl_enh_ssim) - np.array(lvl_noisy_ssim))),
                }
                mod_noisy_psnr.extend(lvl_noisy_psnr)
                mod_enh_psnr.extend(lvl_enh_psnr)
                mod_noisy_ssim.extend(lvl_noisy_ssim)
                mod_enh_ssim.extend(lvl_enh_ssim)

            mod_sources = (
                manifest["modalities"][mod]["sources"]
                if manifest and mod in manifest.get("modalities", {})
                else [type(ds).__name__]
            )
            results_by_modality[mod] = {
                "n_images": len(indices),
                "sources": mod_sources,
                "overall": {
                    "psnr_noisy_mean": float(np.mean(mod_noisy_psnr)),
                    "psnr_noisy_std": float(np.std(mod_noisy_psnr)),
                    "psnr_enhanced_mean": float(np.mean(mod_enh_psnr)),
                    "psnr_enhanced_std": float(np.std(mod_enh_psnr)),
                    "psnr_gain_mean": float(np.mean(np.array(mod_enh_psnr) - np.array(mod_noisy_psnr))),
                    "ssim_noisy_mean": float(np.mean(mod_noisy_ssim)),
                    "ssim_noisy_std": float(np.std(mod_noisy_ssim)),
                    "ssim_enhanced_mean": float(np.mean(mod_enh_ssim)),
                    "ssim_enhanced_std": float(np.std(mod_enh_ssim)),
                    "ssim_gain_mean": float(np.mean(np.array(mod_enh_ssim) - np.array(mod_noisy_ssim))),
                },
                "by_noise_level": per_noise,
            }
    finally:
        enhancer.unload()

    # Macro-average across modalities so overall scores stay balanced even if test split sizes differ.
    mod_overalls = [results_by_modality[m]["overall"] for m in MODALITIES]
    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_size_mb": round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 3),
        "device": device,
        "precision": args.precision,
        "ssim_standard": "wang2004_gaussian11_sigma1.5",
        "noise_levels": list(NOISE_LEVELS),
        "overall": {
            "psnr_noisy_mean": float(np.mean([m["psnr_noisy_mean"] for m in mod_overalls])),
            "psnr_enhanced_mean": float(np.mean([m["psnr_enhanced_mean"] for m in mod_overalls])),
            "psnr_gain_mean": float(np.mean([m["psnr_gain_mean"] for m in mod_overalls])),
            "ssim_noisy_mean": float(np.mean([m["ssim_noisy_mean"] for m in mod_overalls])),
            "ssim_enhanced_mean": float(np.mean([m["ssim_enhanced_mean"] for m in mod_overalls])),
            "ssim_gain_mean": float(np.mean([m["ssim_gain_mean"] for m in mod_overalls])),
        },
        "by_modality": results_by_modality,
    }

    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[eval] Saved evaluation metrics to {output_path}")
    for mod, info in results_by_modality.items():
        ov = info["overall"]
        print(
            f"  {mod.upper():4s} | PSNR: {ov['psnr_noisy_mean']:.2f} -> {ov['psnr_enhanced_mean']:.2f} dB "
            f"(+{ov['psnr_gain_mean']:.2f}) | SSIM: {ov['ssim_noisy_mean']:.4f} -> {ov['ssim_enhanced_mean']:.4f} "
            f"(+{ov['ssim_gain_mean']:.4f})"
        )
    return report


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for MedJEPA test evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate MedJEPA restorer on medical test splits.")
    parser.add_argument("--checkpoint", type=str, default="ml/checkpoints/ijepa_med_restorer.pt")
    parser.add_argument("--output", type=str, default="ml/checkpoints/eval_metrics.json")
    parser.add_argument("--data-root", type=str, default="ml/data")
    parser.add_argument("--samples-per-modality", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--precision", type=str, choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
