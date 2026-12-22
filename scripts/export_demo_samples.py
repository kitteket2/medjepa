"""Export 6 clean 224x224 RGB demo samples (2 MRI, 2 X-Ray, 2 CT) from MedMNIST test splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image

from ml.dataset import load_medmnist_split

DEMO_DIR = Path("demo_samples")


def _select_high_contrast_indices(dataset, count: int = 2, min_gap: int = 10) -> list[int]:
    """Pick visually clear, high-contrast test images deterministically."""
    scored: list[tuple[float, int]] = []
    limit = min(len(dataset), 250)
    for idx in range(limit):
        img, _ = dataset[idx]
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        mean_val = float(arr.mean())
        std_val = float(arr.std())
        if 0.12 <= mean_val <= 0.85:
            scored.append((std_val, idx))
    scored.sort(reverse=True)
    chosen: list[int] = []
    for _, idx in scored:
        if all(abs(idx - prev) >= min_gap for prev in chosen):
            chosen.append(idx)
            if len(chosen) == count:
                break
    while len(chosen) < count:
        candidate = len(chosen) * min_gap
        if candidate not in chosen:
            chosen.append(candidate)
    return chosen


def main() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "mri",
            "BreastMNIST (test)",
            [
                {
                    "id": "mri_sample_1",
                    "label": "Soft-Tissue MRI / Rician Demo",
                    "description": "224x224 soft-tissue MRI scan for Rician denoising and MedGemma evaluation.",
                    "default_noise_level": 0.40,
                },
                {
                    "id": "mri_sample_2",
                    "label": "Soft-Tissue MRI / Lesion Contrast",
                    "description": "224x224 MRI scan with subtle tissue contrast for high-noise restoration.",
                    "default_noise_level": 0.45,
                },
            ],
        ),
        (
            "xray",
            "PneumoniaMNIST (test)",
            [
                {
                    "id": "xray_sample_1",
                    "label": "Chest X-Ray / Pneumonia Demo",
                    "description": "224x224 pediatric chest radiograph for Poisson-Gaussian shot denoising.",
                    "default_noise_level": 0.35,
                },
                {
                    "id": "xray_sample_2",
                    "label": "Chest X-Ray / Thoracic Screening",
                    "description": "224x224 thoracic X-ray scan for low-dose radiograph enhancement.",
                    "default_noise_level": 0.40,
                },
            ],
        ),
        (
            "ct",
            "OrganAMNIST (test)",
            [
                {
                    "id": "ct_sample_1",
                    "label": "Abdominal CT / Organ Slice Demo",
                    "description": "224x224 abdominal CT axial slice for low-dose Poisson-Gaussian + motion deblurring.",
                    "default_noise_level": 0.40,
                },
                {
                    "id": "ct_sample_2",
                    "label": "Abdominal CT / Cross-Section",
                    "description": "224x224 CT organ window for motion-blur and streak artifact restoration.",
                    "default_noise_level": 0.45,
                },
            ],
        ),
    ]

    manifest_presets: list[dict] = []
    for modality, source_dataset, items in specs:
        ds = load_medmnist_split(modality, split="test", root="ml/data", download=True)
        indices = _select_high_contrast_indices(ds, count=len(items), min_gap=12)
        for item, idx in zip(items, indices):
            img, _ = ds[idx]
            rgb = img.convert("RGB")
            if rgb.size != (224, 224):
                rgb = rgb.resize((224, 224), Image.Resampling.BICUBIC)
            filename = f"{item['id']}.png"
            out_path = DEMO_DIR / filename
            rgb.save(out_path, format="PNG")
            manifest_presets.append(
                {
                    "id": item["id"],
                    "filename": filename,
                    "label": item["label"],
                    "modality": modality,
                    "description": item["description"],
                    "default_noise_level": item["default_noise_level"],
                    "source_dataset": source_dataset,
                    "source_index": int(idx),
                }
            )

    manifest_path = DEMO_DIR / "manifest.json"
    manifest_path.write_text(json.dumps({"presets": manifest_presets}, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(manifest_presets)} demo samples to {DEMO_DIR} and wrote {manifest_path}")


if __name__ == "__main__":
    main()
