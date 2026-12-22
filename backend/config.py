"""Configuration and environment resolution for MedJEPA backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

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


def _load_dotenv_file(dotenv_path: Path) -> None:
    """Load key=value pairs from .env without overriding existing environment variables."""
    if not dotenv_path.is_file():
        return
    try:
        content = dotenv_path.read_text(encoding="utf-8")
    except OSError:
        return
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key and key not in os.environ:
            os.environ[key] = val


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

    @classmethod
    def from_env(cls, root_dir: Path | None = None) -> "Settings":
        resolved_root = (root_dir or Path(__file__).resolve().parent.parent).resolve()
        _load_dotenv_file(resolved_root / ".env")

        variant = os.environ.get("MEDGEMMA_VARIANT", "auto").strip().lower()
        if variant not in {"auto", "2", "1.5"}:
            variant = "auto"

        env_model_path = os.environ.get("MEDGEMMA_MODEL_PATH")
        env_mmproj_path = os.environ.get("MEDGEMMA_MMPROJ_PATH")
        env_model_name = os.environ.get("MEDGEMMA_MODEL_NAME")

        custom_model_path_set = bool(
            env_model_path and env_model_path.strip() and env_model_path.strip() != E4B_MODEL_REL
        )
        custom_mmproj_path_set = bool(
            env_mmproj_path and env_mmproj_path.strip() and env_mmproj_path.strip() != E4B_MMPROJ_REL
        )
        custom_model_name_set = bool(
            env_model_name and env_model_name.strip() and env_model_name.strip() != E4B_MODEL_NAME
        )

        model_path = env_model_path.strip() if custom_model_path_set else E4B_MODEL_REL
        mmproj_path = env_mmproj_path.strip() if custom_mmproj_path_set else E4B_MMPROJ_REL
        model_name = env_model_name.strip() if custom_model_name_set else E4B_MODEL_NAME

        if variant == "1.5":
            if not custom_model_path_set:
                model_path = V15_MODEL_REL
            if not custom_mmproj_path_set:
                mmproj_path = V15_MMPROJ_REL
            if not custom_model_name_set:
                model_name = V15_MODEL_NAME

        settings = cls(
            root_dir=resolved_root,
            host=os.environ.get("MEDJEPA_HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=int(os.environ.get("MEDJEPA_PORT", "8000")),
            ijepa_checkpoint=os.environ.get("IJEPA_CHECKPOINT", "ml/checkpoints/ijepa_med_restorer.pt").strip(),
            llama_server_bin=os.environ.get("LLAMA_SERVER_BIN", "/usr/bin/llama-server").strip(),
            llama_server_port=int(os.environ.get("LLAMA_SERVER_PORT", "8081")),
            medgemma_variant=variant,
            medgemma_model_path=model_path,
            medgemma_mmproj_path=mmproj_path,
            medgemma_model_name=model_name,
            medgemma_ngl=os.environ.get("MEDGEMMA_NGL", "auto").strip() or "auto",
            medgemma_ctx_size=int(os.environ.get("MEDGEMMA_CTX_SIZE", "2048")),
            medgemma_fit_target_mb=int(os.environ.get("MEDGEMMA_FIT_TARGET_MB", "512")),
            medgemma_mmproj_offload=_parse_bool(os.environ.get("MEDGEMMA_MMPROJ_OFFLOAD"), True),
            llama_startup_timeout_s=float(os.environ.get("LLAMA_STARTUP_TIMEOUT_S", "90.0")),
            llama_request_timeout_s=float(os.environ.get("LLAMA_REQUEST_TIMEOUT_S", "120.0")),
            demo_samples_dir=os.environ.get("DEMO_SAMPLES_DIR", "demo_samples").strip() or "demo_samples",
            _custom_model_path_set=custom_model_path_set,
            _custom_mmproj_path_set=custom_mmproj_path_set,
            _custom_model_name_set=custom_model_name_set,
        )
        return settings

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

        When ``medgemma_variant == 'auto'`` and primary E4B GGUF files are missing
        while MedGemma 1.5 4B files exist, automatically falls back to 1.5.
        """
        primary_model = self.resolve_path(self.medgemma_model_path)
        primary_mmproj = self.resolve_path(self.medgemma_mmproj_path)
        primary_name = self.medgemma_model_name

        if self.medgemma_variant == "auto":
            primary_exists = primary_model.is_file() and primary_mmproj.is_file()
            if not primary_exists:
                v15_model = self.resolve_path(V15_MODEL_REL)
                v15_mmproj = self.resolve_path(V15_MMPROJ_REL)
                if v15_model.is_file() and v15_mmproj.is_file():
                    return (
                        v15_model,
                        v15_mmproj,
                        V15_MODEL_NAME if not self._custom_model_name_set else primary_name,
                    )

        return primary_model, primary_mmproj, primary_name

    def ijepa_ready(self) -> bool:
        return self.ijepa_checkpoint_path.is_file()

    def medgemma_ready(self) -> bool:
        model_path, mmproj_path, _ = self.resolved_medgemma()
        return model_path.is_file() and mmproj_path.is_file()


def get_settings() -> Settings:
    return Settings.from_env()
