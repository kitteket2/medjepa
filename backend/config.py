"""Configuration and environment resolution for MedJEPA backend."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

logger = logging.getLogger(__name__)

HEALTH_DISCLAIMER = (
    "Research and educational prototype only. Not a certified medical device; "
    "do not use for clinical diagnosis."
)

ANALYZE_DISCLAIMER = (
    "MedJEPA is an open-source research and educational prototype. "
    "It is NOT a certified medical device and must not be used for clinical diagnosis "
    "or patient management."
)

E4B_MODEL_REL = "models/medgemma/medgemma-2-E4B-it-Q4_K_M.gguf"
E4B_MMPROJ_REL = "models/medgemma/mmproj-medgemma-2-E4B-it-Q8_0.gguf"
E4B_MODEL_NAME = "medgemma-2-E4B-it-Q4_K_M"

V15_MODEL_REL = "models/medgemma/medgemma-1.5-4b-it-Q4_K_M.gguf"
V15_MMPROJ_REL = "models/medgemma/mmproj-F16.gguf"
V15_MODEL_NAME = "medgemma-1.5-4b-it-Q4_K_M"


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_str(env: Mapping[str, str], key: str, default: str) -> str:
    raw = env.get(key)
    if raw is None:
        return default
    cleaned = raw.strip()
    return cleaned if cleaned else default


def _parse_int(
    env: Mapping[str, str],
    key: str,
    default: int,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    raw = env.get(key)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        logger.warning("Invalid integer for %s=%r; using default %d.", key, raw, default)
        return default
    if (min_value is not None and parsed < min_value) or (max_value is not None and parsed > max_value):
        logger.warning("Out-of-range integer for %s=%d; using default %d.", key, parsed, default)
        return default
    return parsed


def _parse_float(
    env: Mapping[str, str],
    key: str,
    default: float,
    *,
    min_value: float | None = None,
) -> float:
    raw = env.get(key)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        logger.warning("Invalid float for %s=%r; using default %.1f.", key, raw, default)
        return default
    if not math.isfinite(parsed) or (min_value is not None and parsed < min_value):
        logger.warning("Out-of-range float for %s=%r; using default %.1f.", key, raw, default)
        return default
    return parsed


def _parse_dotenv_value(raw_val: str) -> str:
    """Parse a dotenv RHS value, stripping inline `#` comments on unquoted values."""
    val = raw_val.strip()
    if not val:
        return ""
    if val[0] in {'"', "'"}:
        quote = val[0]
        chars: list[str] = []
        escaped = False
        for ch in val[1:]:
            if quote == '"' and escaped:
                chars.append(ch)
                escaped = False
                continue
            if quote == '"' and ch == "\\":
                escaped = True
                continue
            if ch == quote:
                return "".join(chars)
            chars.append(ch)
        # Unclosed quote fallback: drop leading quote and strip trailing whitespace.
        return "".join(chars).strip()
    # Unquoted value: strip trailing inline comment starting at '#'.
    return val.split("#", 1)[0].strip()


def _parse_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    """Read key=value pairs from `.env` into a dict without mutating `os.environ`."""
    parsed: dict[str, str] = {}
    if not dotenv_path.is_file():
        return parsed
    try:
        content = dotenv_path.read_text(encoding="utf-8")
    except OSError:
        return parsed
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        parsed[key] = _parse_dotenv_value(raw_val)
    return parsed


@dataclass
class Settings:
    """Runtime settings for MedJEPA backend and sequential GPU orchestration."""

    root_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    host: str = "127.0.0.1"
    port: int = 8000
    ijepa_checkpoint: str = "ml/checkpoints/ijepa_med_restorer.pt"
    llama_server_bin: str = "/usr/bin/llama-server"
    llama_server_port: int = 8081
    medgemma_variant: str = "auto"
    medgemma_model_path: str = E4B_MODEL_REL
    medgemma_mmproj_path: str = E4B_MMPROJ_REL
    medgemma_model_name: str = E4B_MODEL_NAME
    medgemma_ngl: str = "auto"
    medgemma_ctx_size: int = 2048
    medgemma_fit_target_mb: int = 512
    medgemma_mmproj_offload: bool = True
    llama_startup_timeout_s: float = 90.0
    llama_request_timeout_s: float = 120.0
    demo_samples_dir: str = "demo_samples"
    max_upload_bytes: int = 15 * 1024 * 1024
    vram_leak_warn_mb: float = 64.0
    _custom_model_path_set: bool = False
    _custom_mmproj_path_set: bool = False
    _custom_model_name_set: bool = False

    def __post_init__(self) -> None:
        """Normalize variant, infer custom path overrides, and apply 1.5 defaults."""
        norm_variant = str(self.medgemma_variant).strip().lower()
        if norm_variant not in {"auto", "2", "1.5"}:
            logger.warning("Unsupported medgemma_variant=%r; defaulting to 'auto'.", self.medgemma_variant)
            norm_variant = "auto"
        self.medgemma_variant = norm_variant

        # Detect explicit non-default paths even when Settings(...) is constructed directly
        # without from_env(), so auto-fallback never silently overrides an explicit custom path.
        if not self._custom_model_path_set and self.medgemma_model_path not in {E4B_MODEL_REL, V15_MODEL_REL}:
            self._custom_model_path_set = True
        if not self._custom_mmproj_path_set and self.medgemma_mmproj_path not in {E4B_MMPROJ_REL, V15_MMPROJ_REL}:
            self._custom_mmproj_path_set = True
        if not self._custom_model_name_set and self.medgemma_model_name not in {E4B_MODEL_NAME, V15_MODEL_NAME}:
            self._custom_model_name_set = True

        # Apply MedGemma 1.5 default filenames for direct Settings(medgemma_variant="1.5") calls.
        if self.medgemma_variant == "1.5":
            if not self._custom_model_path_set and self.medgemma_model_path == E4B_MODEL_REL:
                self.medgemma_model_path = V15_MODEL_REL
            if not self._custom_mmproj_path_set and self.medgemma_mmproj_path == E4B_MMPROJ_REL:
                self.medgemma_mmproj_path = V15_MMPROJ_REL
            if not self._custom_model_name_set and self.medgemma_model_name == E4B_MODEL_NAME:
                self.medgemma_model_name = V15_MODEL_NAME

    @classmethod
    def from_env(cls, root_dir: Path | None = None) -> "Settings":
        """Build Settings from process env overlaid on `<root_dir>/.env` without mutating `os.environ`.

        Compares `MEDGEMMA_MODEL_PATH`/`MMPROJ_PATH`/`MODEL_NAME` against the E4B default
        sentinels from `.env.example` so copying `.env.example` verbatim still allows
        `MEDGEMMA_VARIANT=auto` fallback and `MEDGEMMA_VARIANT=1.5` switching, while genuine
        custom paths disable silent fallback.
        """
        resolved_root = (root_dir or Path(__file__).resolve().parent.parent).resolve()
        dotenv_values = _parse_dotenv_file(resolved_root / ".env")
        env: dict[str, str] = {**dotenv_values, **os.environ}

        raw_variant = env.get("MEDGEMMA_VARIANT", "auto").strip().lower()
        if raw_variant not in {"auto", "2", "1.5"}:
            logger.warning("Unsupported MEDGEMMA_VARIANT=%r; defaulting to 'auto'.", raw_variant)
            variant = "auto"
        else:
            variant = raw_variant

        env_model_path = env.get("MEDGEMMA_MODEL_PATH")
        env_mmproj_path = env.get("MEDGEMMA_MMPROJ_PATH")
        env_model_name = env.get("MEDGEMMA_MODEL_NAME")

        custom_model_path_set = bool(
            env_model_path and env_model_path.strip() and env_model_path.strip() != E4B_MODEL_REL
        )
        custom_mmproj_path_set = bool(
            env_mmproj_path and env_mmproj_path.strip() and env_mmproj_path.strip() != E4B_MMPROJ_REL
        )
        custom_model_name_set = bool(
            env_model_name and env_model_name.strip() and env_model_name.strip() != E4B_MODEL_NAME
        )

        model_path = env_model_path.strip() if custom_model_path_set and env_model_path else E4B_MODEL_REL
        mmproj_path = env_mmproj_path.strip() if custom_mmproj_path_set and env_mmproj_path else E4B_MMPROJ_REL
        model_name = env_model_name.strip() if custom_model_name_set and env_model_name else E4B_MODEL_NAME

        return cls(
            root_dir=resolved_root,
            host=_parse_str(env, "MEDJEPA_HOST", "127.0.0.1"),
            port=_parse_int(env, "MEDJEPA_PORT", 8000, min_value=1, max_value=65535),
            ijepa_checkpoint=_parse_str(env, "IJEPA_CHECKPOINT", "ml/checkpoints/ijepa_med_restorer.pt"),
            llama_server_bin=_parse_str(env, "LLAMA_SERVER_BIN", "/usr/bin/llama-server"),
            llama_server_port=_parse_int(env, "LLAMA_SERVER_PORT", 8081, min_value=1, max_value=65535),
            medgemma_variant=variant,
            medgemma_model_path=model_path,
            medgemma_mmproj_path=mmproj_path,
            medgemma_model_name=model_name,
            medgemma_ngl=_parse_str(env, "MEDGEMMA_NGL", "auto"),
            medgemma_ctx_size=_parse_int(env, "MEDGEMMA_CTX_SIZE", 2048, min_value=256),
            medgemma_fit_target_mb=_parse_int(env, "MEDGEMMA_FIT_TARGET_MB", 512, min_value=0),
            medgemma_mmproj_offload=_parse_bool(env.get("MEDGEMMA_MMPROJ_OFFLOAD"), True),
            llama_startup_timeout_s=_parse_float(env, "LLAMA_STARTUP_TIMEOUT_S", 90.0, min_value=1.0),
            llama_request_timeout_s=_parse_float(env, "LLAMA_REQUEST_TIMEOUT_S", 120.0, min_value=1.0),
            demo_samples_dir=_parse_str(env, "DEMO_SAMPLES_DIR", "demo_samples"),
            max_upload_bytes=_parse_int(env, "MAX_UPLOAD_BYTES", 15 * 1024 * 1024, min_value=1024),
            vram_leak_warn_mb=_parse_float(env, "VRAM_LEAK_WARN_MB", 64.0, min_value=0.0),
            _custom_model_path_set=custom_model_path_set,
            _custom_mmproj_path_set=custom_mmproj_path_set,
            _custom_model_name_set=custom_model_name_set,
        )

    def resolve_path(self, path_like: str | Path) -> Path:
        p = Path(path_like)
        if p.is_absolute():
            return p
        return (self.root_dir / p).resolve()

    @property
    def ijepa_checkpoint_path(self) -> Path:
        return self.resolve_path(self.ijepa_checkpoint)

    @property
    def demo_samples_path(self) -> Path:
        return self.resolve_path(self.demo_samples_dir)

    def resolved_medgemma(self) -> tuple[Path, Path, str]:
        """Resolve MedGemma GGUF model path, mmproj path, and display name.

        When ``medgemma_variant == 'auto'`` with default (non-custom) E4B paths and
        primary E4B GGUF files are missing while MedGemma 1.5 4B files exist,
        automatically falls back to 1.5. Explicit custom paths never fall back silently.
        """
        model_rel = self.medgemma_model_path
        mmproj_rel = self.medgemma_mmproj_path
        display_name = self.medgemma_model_name

        if self.medgemma_variant == "1.5":
            if not self._custom_model_path_set and model_rel == E4B_MODEL_REL:
                model_rel = V15_MODEL_REL
            if not self._custom_mmproj_path_set and mmproj_rel == E4B_MMPROJ_REL:
                mmproj_rel = V15_MMPROJ_REL
            if not self._custom_model_name_set and display_name == E4B_MODEL_NAME:
                display_name = V15_MODEL_NAME

        primary_model = self.resolve_path(model_rel)
        primary_mmproj = self.resolve_path(mmproj_rel)

        if (
            self.medgemma_variant == "auto"
            and not self._custom_model_path_set
            and not self._custom_mmproj_path_set
        ):
            primary_exists = primary_model.is_file() and primary_mmproj.is_file()
            if not primary_exists:
                v15_model = self.resolve_path(V15_MODEL_REL)
                v15_mmproj = self.resolve_path(V15_MMPROJ_REL)
                if v15_model.is_file() and v15_mmproj.is_file():
                    return (
                        v15_model,
                        v15_mmproj,
                        V15_MODEL_NAME if not self._custom_model_name_set else display_name,
                    )

        return primary_model, primary_mmproj, display_name

    def ijepa_ready(self) -> bool:
        return self.ijepa_checkpoint_path.is_file()

    def llama_server_ready(self) -> bool:
        return self.resolve_path(self.llama_server_bin).is_file()

    def medgemma_ready(self) -> bool:
        model_path, mmproj_path, _ = self.resolved_medgemma()
        return model_path.is_file() and mmproj_path.is_file()


def get_settings() -> Settings:
    return Settings.from_env()
