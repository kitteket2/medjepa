"""Inference wrapper for Stage 1 I-JEPA medical image restoration with deterministic VRAM cleanup."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from ml.model import MedJepaRestorer


class IJepaEnhancer:
    """Lifecycle-managed I-JEPA restorer adhering to strict 8 GB VRAM sequential orchestration."""

    def __init__(self, checkpoint_path: str | Path = "ml/checkpoints/ijepa_med_restorer.pt") -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self._model: MedJepaRestorer | None = None
        self._device: torch.device | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._device is not None

    def load(self, device: str = "cuda") -> None:
        if self.is_loaded:
            if str(self._device) == str(torch.device(device)):
                return
            self.unload()

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"I-JEPA checkpoint not found at {self.checkpoint_path}")

        target_device = torch.device(device)
        if target_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for IJepaEnhancer.load(), but torch.cuda.is_available() is False")

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        cfg = ckpt.get("config", {})
        model_id = cfg.get("model_id", MedJepaRestorer.DEFAULT_MODEL_ID)
        encoder_dtype = torch.bfloat16 if target_device.type == "cuda" else torch.float32

        model = MedJepaRestorer(
            model_id=model_id,
            lora_r=int(cfg.get("lora_r", 8)),
            lora_alpha=int(cfg.get("lora_alpha", 16)),
            lora_dropout=float(cfg.get("lora_dropout", 0.05)),
            encoder_dtype=encoder_dtype,
        )
        model.load_trainable_state(ckpt)
        model.set_gradient_checkpointing(False)
        model.eval()
        model.to(target_device)

        self._model = model
        self._device = target_device

    @staticmethod
    def _to_canonical_pil(image: Image.Image | np.ndarray) -> Image.Image:
        if isinstance(image, np.ndarray):
            arr = image
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"Expected np.ndarray of shape (H, W, 3), got {arr.shape}")
            if np.issubdtype(arr.dtype, np.floating):
                arr_u8 = np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8)
            else:
                arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
            pil = Image.fromarray(arr_u8, mode="RGB")
        elif isinstance(image, Image.Image):
            pil = image.convert("RGB")
        else:
            raise TypeError(f"Expected PIL.Image.Image or np.ndarray, got {type(image)!r}")

        if pil.size != (224, 224):
            pil = ImageOps.fit(pil, (224, 224), method=Image.Resampling.BICUBIC)
        return pil

    @torch.inference_mode()
    def enhance(self, image: Image.Image | np.ndarray, modality: str = "xray") -> Image.Image:
        if not self.is_loaded or self._model is None or self._device is None:
            raise RuntimeError("IJepaEnhancer is not loaded. Call load() before enhance().")

        _ = modality  # Reserved for modality-aware logging/telemetry; model is unified multi-modality.
        pil = self._to_canonical_pil(image)
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)).copy()).unsqueeze(0).to(
            device=self._device,
            dtype=torch.float32,
        )

        use_amp = self._device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            restored, _ = self._model(tensor)

        restored_np = (
            restored.squeeze(0)
            .detach()
            .float()
            .clamp(0.0, 1.0)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        restored_u8 = np.clip(np.round(restored_np * 255.0), 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(restored_u8, mode="RGB")

    def unload(self) -> None:
        if self._model is not None:
            try:
                self._model.to("cpu")
            except Exception:
                pass
            del self._model
            self._model = None

        self._device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
