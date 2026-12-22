"""Evaluate MedJEPA restorer on MedMNIST test splits across MRI, X-Ray, and CT."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from ml.dataset import _pil_to_tensor_rgb, load_medmnist_split
from ml.enhancer import IJepaEnhancer
from ml.noise import apply_medical_noise

NOISE_LEVELS = (0.25, 0.40, 0.60)
MODALITIES = ("mri", "xray", "ct")


def _tensor_to_uint8_hwc(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8)


def evaluate(args: argparse.Namespace) -> dict:
    ckpt_path = Path(args.checkpoint)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    enhancer = IJepaEnhancer(checkpoint_path=ckpt_path)
    enhancer.load(device=device)

    results_by_modality: dict[str, dict] = {}
    all_noisy_psnr: list[float] = []
    all_enh_psnr: list[float] = []
    all_noisy_ssim: list[float] = []
    all_enh_ssim: list[float] = []

    try:
        for mod_idx, mod in enumerate(MODALITIES):
            ds = load_medmnist_split(mod, split="test", root=args.data_root, download=True)
            n_total = len(ds)
            n_eval = min(args.samples_per_modality, n_total)
            indices = np.linspace(0, n_total - 1, num=n_eval, dtype=int)

            per_noise: dict[str, dict[str, float]] = {}
            mod_noisy_psnr: list[float] = []
            mod_enh_psnr: list[float] = []
            mod_noisy_ssim: list[float] = []
            mod_enh_ssim: list[float] = []

            for lvl_idx, level in enumerate(NOISE_LEVELS):
                lvl_noisy_psnr: list[float] = []
                lvl_enh_psnr: list[float] = []
                lvl_noisy_ssim: list[float] = []
                lvl_enh_ssim: list[float] = []

                for sample_idx, ds_idx in enumerate(indices):
                    pil_img, _ = ds[int(ds_idx)]
                    if not isinstance(pil_img, Image.Image):
                        pil_img = Image.fromarray(np.asarray(pil_img))
                    clean_t = _pil_to_tensor_rgb(pil_img)
                    clean_np = np.transpose(clean_t.numpy(), (1, 2, 0)).astype(np.float32)

                    rng = np.random.default_rng(args.seed + mod_idx * 10000 + lvl_idx * 1000 + sample_idx)
                    noisy_np, _ = apply_medical_noise(clean_np, mod, level, rng=rng)
                    noisy_u8 = np.clip(np.round(noisy_np * 255.0), 0.0, 255.0).astype(np.uint8)
                    noisy_pil = Image.fromarray(noisy_u8, mode="RGB")

                    enh_pil = enhancer.enhance(noisy_pil, modality=mod)
                    enh_np = np.asarray(enh_pil, dtype=np.float32) / 255.0
                    noisy_eval_np = noisy_u8.astype(np.float32) / 255.0

                    p_noisy = float(peak_signal_noise_ratio(clean_np, noisy_eval_np, data_range=1.0))
                    p_enh = float(peak_signal_noise_ratio(clean_np, enh_np, data_range=1.0))
                    s_noisy = float(structural_similarity(clean_np, noisy_eval_np, channel_axis=2, data_range=1.0))
                    s_enh = float(structural_similarity(clean_np, enh_np, channel_axis=2, data_range=1.0))

                    lvl_noisy_psnr.append(p_noisy)
                    lvl_enh_psnr.append(p_enh)
                    lvl_noisy_ssim.append(s_noisy)
                    lvl_enh_ssim.append(s_enh)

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

            results_by_modality[mod] = {
                "n_images": len(indices),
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
            all_noisy_psnr.extend(mod_noisy_psnr)
            all_enh_psnr.extend(mod_enh_psnr)
            all_noisy_ssim.extend(mod_noisy_ssim)
            all_enh_ssim.extend(mod_enh_ssim)
    finally:
        enhancer.unload()

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_size_mb": round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 3),
        "device": device,
        "noise_levels": list(NOISE_LEVELS),
        "overall": {
            "psnr_noisy_mean": float(np.mean(all_noisy_psnr)),
            "psnr_enhanced_mean": float(np.mean(all_enh_psnr)),
            "psnr_gain_mean": float(np.mean(np.array(all_enh_psnr) - np.array(all_noisy_psnr))),
            "ssim_noisy_mean": float(np.mean(all_noisy_ssim)),
            "ssim_enhanced_mean": float(np.mean(all_enh_ssim)),
            "ssim_gain_mean": float(np.mean(np.array(all_enh_ssim) - np.array(all_noisy_ssim))),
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
    parser = argparse.ArgumentParser(description="Evaluate MedJEPA restorer on MedMNIST test splits.")
    parser.add_argument("--checkpoint", type=str, default="ml/checkpoints/ijepa_med_restorer.pt")
    parser.add_argument("--output", type=str, default="ml/checkpoints/eval_metrics.json")
    parser.add_argument("--data-root", type=str, default="ml/data")
    parser.add_argument("--samples-per-modality", type=int, default=150)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
