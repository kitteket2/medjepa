"""Dynamic preset loader reading demo_samples/manifest.json with graceful fallback."""

from __future__ import annotations

import base64
import io
import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from backend.schemas import Modality, PresetItem

logger = logging.getLogger(__name__)

_VALID_MODALITIES: set[str] = {"mri", "xray", "ct"}


def _encode_png_bytes(img_path: Path) -> bytes:
    with Image.open(img_path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return buf.getvalue()


def _infer_modality(preset_id: str, raw_modality: Any) -> Modality:
    if isinstance(raw_modality, str):
        norm = raw_modality.strip().lower()
        if norm in _VALID_MODALITIES:
            return norm  # type: ignore[return-value]
    lower_id = preset_id.lower()
    if "mri" in lower_id:
        return "mri"
    if "ct" in lower_id:
        return "ct"
    return "xray"


class PresetStore:
    """Loads demo presets dynamically from demo_samples/manifest.json."""

    def __init__(self, demo_samples_dir: Path) -> None:
        self.demo_samples_dir = demo_samples_dir

    def _safe_resolve_file(self, rel_path: str) -> Path | None:
        base = self.demo_samples_dir.resolve()
        candidate = (base / rel_path).resolve()
        try:
            candidate.relative_to(base)
        except ValueError:
            return None
        if candidate.is_file():
            return candidate
        return None

    def _load_manifest_entries(self) -> list[dict[str, Any]]:
        manifest_path = self.demo_samples_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return [item for item in data if isinstance(item, dict)]
                if isinstance(data, dict):
                    for key in ("presets", "samples", "items"):
                        val = data.get(key)
                        if isinstance(val, list):
                            return [item for item in val if isinstance(item, dict)]
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to parse %s: %s", manifest_path, exc)
                return []

        if not self.demo_samples_dir.is_dir():
            return []

        fallback_entries: list[dict[str, Any]] = []
        for png_path in sorted(self.demo_samples_dir.glob("*.png")):
            preset_id = png_path.stem
            modality = _infer_modality(preset_id, None)
            fallback_entries.append(
                {
                    "id": preset_id,
                    "label": preset_id.replace("_", " ").title(),
                    "modality": modality,
                    "description": f"224x224 {modality.upper()} demo sample for restoration and analysis",
                    "default_noise_level": 0.35,
                    "filename": png_path.name,
                }
            )
        return fallback_entries

    def _resolve_entry_image(self, entry: dict[str, Any], preset_id: str) -> Path | None:
        for key in ("filename", "file", "image", "path", "image_path"):
            raw = entry.get(key)
            if isinstance(raw, str) and raw.strip():
                rel = raw.strip()
                if rel.startswith("demo_samples/"):
                    rel = rel[len("demo_samples/") :]
                resolved = self._safe_resolve_file(rel)
                if resolved is not None:
                    return resolved
        return self._safe_resolve_file(f"{preset_id}.png")

    def list_presets(self) -> list[PresetItem]:
        entries = self._load_manifest_entries()
        presets: list[PresetItem] = []

        for entry in entries:
            raw_id = entry.get("id") or entry.get("preset_id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                continue
            preset_id = raw_id.strip()
            img_path = self._resolve_entry_image(entry, preset_id)
            if img_path is None:
                continue

            try:
                png_bytes = img_path.read_bytes()
                if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
                    png_bytes = _encode_png_bytes(img_path)
            except OSError as exc:
                logger.warning("Failed to read preset image %s: %s", img_path, exc)
                continue

            b64 = base64.b64encode(png_bytes).decode("ascii")
            modality = _infer_modality(preset_id, entry.get("modality"))
            label = str(entry.get("label") or entry.get("title") or preset_id.replace("_", " ").title())
            description = str(
                entry.get("description")
                or f"224x224 {modality.upper()} scan for I-JEPA restoration + MedGemma evaluation"
            )
            try:
                noise_level = float(entry.get("default_noise_level", 0.35))
            except (TypeError, ValueError):
                noise_level = 0.35
            noise_level = max(0.0, min(1.0, noise_level))

            presets.append(
                PresetItem(
                    id=preset_id,
                    label=label,
                    modality=modality,
                    description=description,
                    default_noise_level=noise_level,
                    image_url=f"/api/presets/{preset_id}/image",
                    preview_data_url=f"data:image/png;base64,{b64}",
                )
            )

        return presets

    def get_preset_image_bytes(self, preset_id: str) -> bytes | None:
        clean_id = preset_id.strip()
        if not clean_id:
            return None
        for entry in self._load_manifest_entries():
            raw_id = entry.get("id") or entry.get("preset_id")
            if isinstance(raw_id, str) and raw_id.strip() == clean_id:
                img_path = self._resolve_entry_image(entry, clean_id)
                if img_path is None:
                    return None
                try:
                    raw = img_path.read_bytes()
                    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
                        return raw
                    return _encode_png_bytes(img_path)
                except OSError:
                    return None
        return None
