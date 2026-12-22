"""Inference wrapper for Stage 1 I-JEPA medical image restoration with deterministic VRAM cleanup."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps

from ml.model import MedJepaRestorer
from ml.noise import VALID_MODALITIES


def _canonical_device(device: str | torch.device) -> torch.device:
    """Canonicalize device strings so ``'cuda'`` matches ``'cuda:0'`` (or current device)."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
        return torch.device("cuda", idx)
    return dev


class IJepaEnhancer:
    """Lifecycle-managed I-JEPA restorer adhering to strict 8 GB VRAM sequential orchestration."""

    def __init__(
        self,
        checkpoint_path: str | Path = "ml/checkpoints/ijepa_med_restorer.pt",
        precision: str = "bf16",
        compile_model: bool = False,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.precision = precision.strip().lower()
        if self.precision not in {"bf16", "fp16"}:
            raise ValueError(f"Unsupported precision {precision!r}; expected 'bf16' or 'fp16'")
        self.compile_model = bool(compile_model)
        self._model: MedJepaRestorer | None = None
        self._device: torch.device | None = None
        self._amp_dtype: torch.dtype = torch.bfloat16 if self.precision == "bf16" else torch.float16
        self._decoder_channels_last: bool = False

    @property
    def is_loaded(self) -> bool:
        """Return True when the restoration model is currently resident on a device."""
        return self._model is not None and self._device is not None

    def load(self, device: str = "cuda") -> None:
        """Load base I-JEPA + fine-tuned LoRA/decoder checkpoint, merging LoRA for zero-overhead inference."""
        target_device = _canonical_device(device)
        if self.is_loaded:
            if self._device == target_device:
                return
            self.unload()

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"I-JEPA checkpoint not found at {self.checkpoint_path}")

        if target_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for IJepaEnhancer.load(), but torch.cuda.is_available() is False")

        if target_device.type == "cuda":
            # Unlock Ampere TF32 matmul/cuDNN Tensor Cores and optimal kernel selection.
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

        model: MedJepaRestorer | None = None
        try:
            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
            cfg = ckpt.get("config", {})
            model_id = cfg.get("model_id", MedJepaRestorer.DEFAULT_MODEL_ID)
            encoder_dtype = self._amp_dtype if target_device.type == "cuda" else torch.float32
            # Legacy checkpoints before the ImageNet-norm migration omit "normalization".
            normalization = cfg.get("normalization", "symmetric")

            model = MedJepaRestorer(
                model_id=model_id,
                lora_r=int(cfg.get("lora_r", 8)),
                lora_alpha=int(cfg.get("lora_alpha", 16)),
                lora_dropout=float(cfg.get("lora_dropout", 0.05)),
                encoder_dtype=encoder_dtype,
                target_modules=cfg.get("target_modules"),
                normalization=normalization,
            )
            model.load_trainable_state(ckpt)
            model.set_gradient_checkpointing(False)

            # Merge LoRA adapters directly into the ViT Q/K/V weights for zero-overhead inference.
            if hasattr(model.encoder, "merge_and_unload"):
                model.encoder = model.encoder.merge_and_unload()

            model.eval()
            model.to(target_device)

            if self.compile_model and target_device.type == "cuda" and hasattr(torch, "compile"):
                model.decoder = torch.compile(model.decoder, mode="reduce-overhead")

            self._model = model
            self._device = target_device
            self._decoder_channels_last = False
        except Exception:
            if model is not None:
                del model
            self._model = None
            self._device = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            raise

    @staticmethod
    def _to_canonical_pil(image: Image.Image | np.ndarray) -> Image.Image:
        """Convert PIL image or ndarray ((H, W), (H, W, 3), or (H, W, 4); float in [0, 1] or uint8) to 224x224 RGB PIL."""
        if isinstance(image, np.ndarray):
            arr = image
            if arr.ndim == 2:
                arr = np.repeat(arr[..., None], 3, axis=2)
            elif arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[..., :3]
            elif arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"Expected np.ndarray of shape (H, W), (H, W, 3), or (H, W, 4), got {arr.shape}")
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

    @classmethod
    def _to_float_hwc_224(cls, image: Image.Image | np.ndarray) -> np.ndarray:
        """Convert input directly to a (224, 224, 3) float32 array in [0, 1], avoiding PIL round-trips when possible."""
        if isinstance(image, np.ndarray) and image.shape == (224, 224, 3) and np.issubdtype(image.dtype, np.floating):
            return np.clip(image.astype(np.float32, copy=False), 0.0, 1.0)
        pil = cls._to_canonical_pil(image)
        return np.asarray(pil, dtype=np.float32) / 255.0

    @staticmethod
    def _validate_modality(modality: str) -> str:
        mod = modality.strip().lower() if isinstance(modality, str) else ""
        if mod not in VALID_MODALITIES:
            raise ValueError(f"Unsupported modality {modality!r}; expected one of {sorted(VALID_MODALITIES)}")
        return mod

    @torch.inference_mode()
    def enhance(self, image: Image.Image | np.ndarray, modality: str = "xray") -> Image.Image:
        """Restore a single medical scan to a clean 224x224 RGB PIL image."""
        if not self.is_loaded or self._model is None or self._device is None:
            raise RuntimeError("IJepaEnhancer is not loaded. Call load() before enhance().")

        self._validate_modality(modality)
        if self._decoder_channels_last:
            # Keep contiguous NCHW for B=1 (benchmarked faster than channels_last at B=1 on GA104).
            self._model.decoder.to(memory_format=torch.contiguous_format)
            self._decoder_channels_last = False

        arr = self._to_float_hwc_224(image)
        tensor = torch.from_numpy(np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))).unsqueeze(0).to(
            device=self._device,
            dtype=torch.float32,
        )

        use_amp = self._device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=use_amp):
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

    @torch.inference_mode()
    def enhance_batch(
        self,
        images: Sequence[Image.Image | np.ndarray],
        modality: str = "xray",
        return_numpy: bool = False,
    ) -> list[Image.Image] | np.ndarray:
        """Restore a batch of medical scans on GPU using ``channels_last`` Tensor Core throughput."""
        if not self.is_loaded or self._model is None or self._device is None:
            raise RuntimeError("IJepaEnhancer is not loaded. Call load() before enhance_batch().")
        self._validate_modality(modality)
        if not images:
            return np.empty((0, 224, 224, 3), dtype=np.float32) if return_numpy else []

        use_amp = self._device.type == "cuda"
        use_cl = use_amp and len(images) >= 4
        if use_cl and not self._decoder_channels_last:
            self._model.decoder.to(memory_format=torch.channels_last)
            self._decoder_channels_last = True
        elif not use_cl and self._decoder_channels_last:
            self._model.decoder.to(memory_format=torch.contiguous_format)
            self._decoder_channels_last = False

        batch_hwc = np.stack([self._to_float_hwc_224(img) for img in images], axis=0)
        batch_nchw = np.ascontiguousarray(np.transpose(batch_hwc, (0, 3, 1, 2)))
        tensor = torch.from_numpy(batch_nchw).to(device=self._device, dtype=torch.float32)
        if use_cl:
            tensor = tensor.to(memory_format=torch.channels_last)

        with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=use_amp):
            restored, _ = self._model(tensor)

        restored_np = (
            restored.detach()
            .float()
            .clamp(0.0, 1.0)
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
        if return_numpy:
            return restored_np
        restored_u8 = np.clip(np.round(restored_np * 255.0), 0.0, 255.0).astype(np.uint8)
        return [Image.fromarray(frame, mode="RGB") for frame in restored_u8]

    def unload(self) -> None:
        """Deterministically free Stage 1 GPU weights and release CUDA allocator blocks for Stage 2."""
        if self._model is not None:
            del self._model
            self._model = None

        self._device = None
        self._decoder_channels_last = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
