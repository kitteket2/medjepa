"""Dynamic preset loader reading demo_samples/manifest.json with graceful fallback."""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

from PIL import Image, ImageOps

from backend.schemas import Modality, PresetItem

logger = logging.getLogger(__name__)

_VALID_MODALITIES: set[str] = {"mri", "xray", "ct"}
_CT_WORD_RE = re.compile(r"(?:^|[^a-z])ct(?:$|[^a-z])")


def _encode_png_bytes(img_path: Path) -> bytes:
    """Decode any PIL-supported image, apply EXIF orientation, and re-encode as RGB PNG."""
    with Image.open(img_path) as img:
        transposed = ImageOps.exif_transpose(img)
        rgb = transposed if transposed.mode == "RGB" else transposed.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return buf.getvalue()


def infer_modality_from_text(text: str, raw_modality: Any = None) -> Modality:
    """Infer modality from an explicit value or filename/preset ID using word-boundary CT matching."""
    if isinstance(raw_modality, str):
        norm = raw_modality.strip().lower()
        if norm in _VALID_MODALITIES:
            return norm  # type: ignore[return-value]
    hint = text.strip().lower()
    if "mri" in hint:
        return "mri"
    if "xray" in hint or "x-ray" in hint or "x_ray" in hint:
        return "xray"
    if _CT_WORD_RE.search(hint):
        return "ct"
    return "xray"


class PresetStore:
    """Loads demo presets dynamically from `demo_samples/manifest.json` with mtime caching."""

    def __init__(self, demo_samples_dir: Path) -> None:
        self.demo_samples_dir = demo_samples_dir
        self._manifest_cache_key: tuple[bool, int | None, int | None] | None = None
        self._manifest_cache_entries: list[dict[str, Any]] = []
        # Maps resolved image path -> ((mtime_ns, size_bytes), png_bytes, b64_str)
        self._image_cache: dict[Path, tuple[tuple[int, int], bytes, str]] = {}

    def _safe_resolve_file(self, rel_path: str) -> Path | None:
        """Resolve `rel_path` strictly inside `demo_samples_dir` to block path traversal."""
        try:
            base = self.demo_samples_dir.resolve()
            candidate = (base / rel_path).resolve()
            candidate.relative_to(base)
            if candidate.is_file():
                return candidate
        except (OSError, ValueError):
            return None
        return None

    def _manifest_stat_key(self) -> tuple[bool, int | None, int | None]:
        manifest_path = self.demo_samples_dir / "manifest.json"
        try:
            dir_mtime = self.demo_samples_dir.stat().st_mtime_ns
        except OSError:
            dir_mtime = None
        try:
            st = manifest_path.stat()
            return (True, st.st_mtime_ns, dir_mtime)
        except OSError:
            return (False, None, dir_mtime)

    def _load_manifest_entries(self) -> list[dict[str, Any]]:
        """Load preset metadata from `manifest.json` (aliases: presets/samples/items) or scan `*.png`."""
        stat_key = self._manifest_stat_key()
        if self._manifest_cache_key == stat_key:
            return self._manifest_cache_entries

        entries: list[dict[str, Any]] | None = None
        manifest_path = self.demo_samples_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    entries = [item for item in data if isinstance(item, dict)]
                elif isinstance(data, dict):
                    for key in ("presets", "samples", "items"):
                        val = data.get(key)
                        if isinstance(val, list):
                            entries = [item for item in val if isinstance(item, dict)]
                            break
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to parse %s (%s); falling back to *.png scan.", manifest_path, exc)

        if entries is None:
            entries = []
            if self.demo_samples_dir.is_dir():
                for png_path in sorted(self.demo_samples_dir.glob("*.png")):
                    preset_id = png_path.stem
                    modality = infer_modality_from_text(preset_id, None)
                    entries.append(
                        {
                            "id": preset_id,
                            "label": preset_id.replace("_", " ").title(),
                            "modality": modality,
                            "description": f"224x224 {modality.upper()} demo sample for restoration and analysis",
                            "default_noise_level": 0.35,
                            "filename": png_path.name,
                        }
                    )

        self._manifest_cache_key = stat_key
        self._manifest_cache_entries = entries
        return entries

    def _resolve_entry_image(self, entry: dict[str, Any], preset_id: str) -> Path | None:
        """Resolve an entry's image path across supported filename/path manifest keys."""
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

    def _read_png_and_b64(self, img_path: Path) -> tuple[bytes, str] | None:
        """Read PNG bytes and base64 payload with mtime/size caching and PIL decode fallback."""
        try:
            st = img_path.stat()
            file_sig = (st.st_mtime_ns, st.st_size)
        except OSError as exc:
            logger.warning("Failed to stat preset image %s: %s", img_path, exc)
            return None

        cached = self._image_cache.get(img_path)
        if cached is not None and cached[0] == file_sig:
            return cached[1], cached[2]

        try:
            raw = img_path.read_bytes()
            png_bytes = raw if raw.startswith(b"\x89PNG\r\n\x1a\n") else _encode_png_bytes(img_path)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            logger.warning("Failed to read/encode preset image %s: %s", img_path, exc)
            return None

        b64 = base64.b64encode(png_bytes).decode("ascii")
        self._image_cache[img_path] = (file_sig, png_bytes, b64)
        return png_bytes, b64

    def get_preset_modality(self, preset_id: str) -> Modality | None:
        """Look up a preset's modality from cached manifest metadata without reading image files."""
        clean_id = preset_id.strip()
        if not clean_id:
            return None
        for entry in self._load_manifest_entries():
            raw_id = entry.get("id") or entry.get("preset_id")
            if isinstance(raw_id, str) and raw_id.strip() == clean_id:
                return infer_modality_from_text(clean_id, entry.get("modality"))
        return None

    def list_presets(self) -> list[PresetItem]:
        """Return all valid demo presets with cached base64 preview URLs."""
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

            loaded = self._read_png_and_b64(img_path)
            if loaded is None:
                continue
            _, b64 = loaded

            modality = infer_modality_from_text(preset_id, entry.get("modality"))
            label = str(entry.get("label") or entry.get("title") or preset_id.replace("_", " ").title())
            description = str(
                entry.get("description")
                or f"224x224 {modality.upper()} scan for I-JEPA restoration + MedGemma evaluation"
            )
            try:
                noise_level = float(entry.get("default_noise_level", 0.35))
            except (TypeError, ValueError):
                noise_level = 0.35
            if not math.isfinite(noise_level):
                noise_level = 0.35
            noise_level = max(0.0, min(1.0, noise_level))

            encoded_id = quote(preset_id, safe="")
            presets.append(
                PresetItem(
                    id=preset_id,
                    label=label,
                    modality=modality,
                    description=description,
                    default_noise_level=noise_level,
                    image_url=f"/api/presets/{encoded_id}/image",
                    preview_data_url=f"data:image/png;base64,{b64}",
                )
            )

        return presets

    def get_preset_image_bytes(self, preset_id: str) -> bytes | None:
        """Return PNG bytes for a single preset ID, or None if not found."""
        clean_id = preset_id.strip()
        if not clean_id:
            return None
        for entry in self._load_manifest_entries():
            raw_id = entry.get("id") or entry.get("preset_id")
            if isinstance(raw_id, str) and raw_id.strip() == clean_id:
                img_path = self._resolve_entry_image(entry, clean_id)
                if img_path is None:
                    return None
                loaded = self._read_png_and_b64(img_path)
                return loaded[0] if loaded is not None else None
        return None
