"""Export 6 clean 224x224 RGB demo samples (2 real Brain MRI, 2 Chest X-Ray, 2 Abdominal CT)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image, ImageOps

from ml.dataset import UnifiedNpySplit, load_medmnist_split

DEMO_DIR = REPO_ROOT / "demo_samples"
DATA_ROOT = REPO_ROOT / "ml" / "data"


def _select_high_contrast_indices(dataset, count: int = 2, min_gap: int = 10) -> list[int]:
    """Pick visually clear, high-contrast test images deterministically within dataset bounds."""
    n_total = len(dataset)
    if n_total == 0 or count <= 0:
        return []

    scored: list[tuple[float, int]] = []
    # Cap scan window at 400 samples for fast deterministic selection while avoiding near-blank slices.
    limit = min(n_total, 400)
    for idx in range(limit):
        if isinstance(dataset, UnifiedNpySplit):
            arr = dataset.get_numpy_u8(idx).astype(np.float32) / np.float32(255.0)
        else:
            img, _ = dataset[idx]
            arr = np.asarray(img.convert("L"), dtype=np.float32) / np.float32(255.0)
        mean_val = float(arr.mean())
        std_val = float(arr.std())
        # Filter out over-dark/empty slices (<0.12) and washed-out frames (>0.85).
        if 0.12 <= mean_val <= 0.85:
            scored.append((std_val, idx))

    scored.sort(reverse=True)
    chosen: list[int] = []
    for _, idx in scored:
        if all(abs(idx - prev) >= min_gap for prev in chosen):
            chosen.append(idx)
            if len(chosen) == count:
                break

    # Bounded fallback: never loops infinitely and stays strictly within [0, n_total).
    if len(chosen) < count:
        for candidate in range(0, n_total, max(min_gap, 1)):
            if candidate not in chosen:
                chosen.append(candidate)
                if len(chosen) == count:
                    break
    if len(chosen) < count:
        for candidate in range(n_total):
            if candidate not in chosen:
                chosen.append(candidate)
                if len(chosen) == count:
                    break
    return chosen


def main() -> None:
    """Export 2 high-contrast test images per modality into ``demo_samples/`` and write ``manifest.json``."""
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "mri",
            [
                {
                    "id": "mri_sample_1",
                    "label": "Brain MRI / Rician Denoising Demo",
                    "description": "224x224 real brain MRI scan for Rician denoising and MedGemma evaluation.",
                    "default_noise_level": 0.40,
                },
                {
                    "id": "mri_sample_2",
                    "label": "Brain MRI / Lesion Contrast",
                    "description": "224x224 brain MRI scan with tissue contrast for high-noise Rician restoration.",
                    "default_noise_level": 0.45,
                },
            ],
        ),
        (
            "xray",
            [
                {
                    "id": "xray_sample_1",
                    "label": "Chest X-Ray / Pneumonia Demo",
                    "description": "224x224 chest radiograph for Poisson-Gaussian shot denoising.",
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
            [
                {
                    "id": "ct_sample_1",
                    "label": "Abdominal CT / Organ Slice Demo",
                    "description": "224x224 abdominal CT slice for low-dose Poisson-Gaussian and motion-blur restoration.",
                    "default_noise_level": 0.40,
                },
                {
                    "id": "ct_sample_2",
                    "label": "Abdominal CT / Cross-Section",
                    "description": "224x224 multi-plane CT window for low-dose noise and motion-blur restoration.",
                    "default_noise_level": 0.45,
                },
            ],
        ),
    ]

    manifest_presets: list[dict] = []
    for modality, items in specs:
        ds = load_medmnist_split(modality, split="test", root=DATA_ROOT, download=True)
        indices = _select_high_contrast_indices(ds, count=len(items), min_gap=12)
        for item, idx in zip(items, indices):
            img, _ = ds[idx]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(np.asarray(img))
            rgb = img.convert("RGB")
            if rgb.size != (224, 224):
                rgb = ImageOps.fit(rgb, (224, 224), method=Image.Resampling.BICUBIC)
            filename = f"{item['id']}.png"
            out_path = DEMO_DIR / filename
            rgb.save(out_path, format="PNG")
            source_dataset = (
                f"{ds.get_source_name(idx)} (test)"
                if isinstance(ds, UnifiedNpySplit)
                else f"{type(ds).__name__} (test)"
            )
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
