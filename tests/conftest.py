"""Shared pytest fixtures and helpers for MedJEPA black-box and integration tests."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from backend.config import Settings
from backend.schemas import ClinicalReport


def make_gradient_rgb_image(width: int = 224, height: int = 224, seed: int = 7) -> Image.Image:
    """Create a deterministic synthetic medical-like grayscale/RGB PIL image."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0.15, 0.85, height, dtype=np.float32)[:, None]
    x = np.linspace(0.10, 0.90, width, dtype=np.float32)[None, :]
    cy, cx = height / 2.0, width / 2.0
    yy, xx = np.ogrid[:height, :width]
    ring = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * (min(width, height) * 0.22) ** 2)))
    base = np.clip(0.35 * x + 0.35 * y + 0.30 * ring + rng.normal(0.0, 0.01, (height, width)), 0.0, 1.0)
    u8 = np.clip(np.round(base * 255.0), 0.0, 255.0).astype(np.uint8)
    rgb = np.stack([u8, u8, u8], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def image_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    """Serialize a PIL image into in-memory bytes using the requested format."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


def decode_data_url_to_pil(data_url: str) -> Image.Image:
    """Decode a PNG base64 data URL into a loaded PIL Image and assert PNG format."""
    assert data_url.startswith("data:image/png;base64,"), f"Unexpected data URL prefix: {data_url[:40]}"
    raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
    img = Image.open(io.BytesIO(raw))
    img.load()
    assert img.format == "PNG", f"Expected PNG payload, got {img.format!r}"
    return img


def make_dummy_report(tag: str = "enhanced") -> ClinicalReport:
    """Build a deterministic ClinicalReport stub for mocked Stage 2 tests."""
    return ClinicalReport(
        summary=f"Synthetic {tag} scan assessment showing preserved anatomical margins.",
        findings=[
            f"{tag.capitalize()} scan observation: clear structural boundaries.",
            f"{tag.capitalize()} scan observation: no gross focal artifact obscuring ROI.",
        ],
        image_quality_assessment=f"{tag.capitalize()} quality assessment: adequate contrast at 224x224.",
        anatomical_observations=f"{tag.capitalize()} anatomical regions appear symmetric.",
        recommended_follow_up="Research prototype only; correlate with full-resolution clinical imaging.",
        confidence_note="Simulated test output at 224x224 resolution.",
        raw_text=json.dumps({"summary": f"Synthetic {tag} report"}),
    )


@pytest.fixture
def sample_rgb_pil() -> Image.Image:
    """Provide a deterministic 224x224 RGB synthetic scan PIL image."""
    return make_gradient_rgb_image(224, 224, seed=42)


@pytest.fixture(scope="session")
def sample_png_bytes() -> bytes:
    """Provide immutable session-cached PNG bytes of the synthetic 224x224 scan."""
    return image_to_bytes(make_gradient_rgb_image(224, 224, seed=42), fmt="PNG")


@pytest.fixture
def temp_backend_env(tmp_path: Path) -> dict[str, Any]:
    """Create isolated temporary workspace with dummy weights and 3 modality demo presets."""
    ckpt_path = tmp_path / "ml" / "checkpoints" / "ijepa_med_restorer.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_bytes(b"stub-checkpoint")

    model_path = tmp_path / "models" / "medgemma" / "medgemma-2-E4B-it-Q4_K_M.gguf"
    mmproj_path = tmp_path / "models" / "medgemma" / "mmproj-medgemma-2-E4B-it-Q8_0.gguf"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(b"GGUF" + b"\x00" * 64)
    mmproj_path.write_bytes(b"GGUF" + b"\x00" * 64)

    demo_dir = tmp_path / "demo_samples"
    demo_dir.mkdir(parents=True, exist_ok=True)
    manifest_presets = []
    for idx, mod in enumerate(("mri", "xray", "ct")):
        preset_id = f"{mod}_sample_1"
        filename = f"{preset_id}.png"
        img = make_gradient_rgb_image(224, 224, seed=100 + idx)
        img.save(demo_dir / filename, format="PNG")
        manifest_presets.append(
            {
                "id": preset_id,
                "filename": filename,
                "label": f"{mod.upper()} Demo Sample",
                "modality": mod,
                "description": f"224x224 {mod.upper()} sample",
                "default_noise_level": 0.4,
            }
        )
    (demo_dir / "manifest.json").write_text(json.dumps({"presets": manifest_presets}), encoding="utf-8")

    settings = Settings(
        root_dir=tmp_path,
        ijepa_checkpoint=str(ckpt_path),
        llama_server_bin=sys.executable,
        medgemma_model_path=str(model_path),
        medgemma_mmproj_path=str(mmproj_path),
        demo_samples_dir=str(demo_dir),
    )
    return {
        "settings": settings,
        "ckpt_path": ckpt_path,
        "model_path": model_path,
        "mmproj_path": mmproj_path,
    }
