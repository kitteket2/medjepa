"""CPU-friendly unit tests for ResidualUNetDecoder, MedJepaRestorer, RestorationLoss, and IJepaEnhancer."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from ml.enhancer import IJepaEnhancer
from ml.losses import RestorationLoss, differentiable_ssim
from ml.model import MedJepaRestorer, ResidualUNetDecoder, resolve_last4_lora_targets


class _FakeAttention(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)


class _FakeLayer(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.attention = _FakeAttention(dim=dim)


class _FakeIJepaBackbone(nn.Module):
    """Lightweight stand-in for facebook/ijepa_vith14_1k for fast CPU unit tests."""

    def __init__(self, hidden_dim: int = 16) -> None:
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([_FakeLayer(hidden_dim) for _ in range(32)])
        self.pool = nn.AdaptiveAvgPool2d((16, 16))
        self.in_proj = nn.Linear(3, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, 1280)

    def forward(self, pixel_values: torch.Tensor, **kwargs) -> SimpleNamespace:
        _ = kwargs
        b = pixel_values.shape[0]
        # (B, 3, 224, 224) -> (B, 3, 16, 16) -> (B, 256, 3)
        pooled = self.pool(pixel_values.float()).permute(0, 2, 3, 1).reshape(b, 256, 3)
        h = self.in_proj(pooled)
        for idx in (28, 29, 30, 31):
            attn = self.encoder.layers[idx].attention
            h = h + 0.1 * (attn.q_proj(h) + 0.1 * attn.k_proj(h) + 0.1 * attn.v_proj(h))
        tokens = self.out_proj(h).to(dtype=pixel_values.dtype)
        return SimpleNamespace(last_hidden_state=tokens)


def test_residual_unet_decoder_shapes_and_zero_init_identity() -> None:
    decoder = ResidualUNetDecoder(in_channels=3, latent_dim=1280)
    decoder.eval()

    noisy = torch.rand(2, 3, 224, 224, dtype=torch.float32)
    latent_map = torch.randn(2, 1280, 16, 16, dtype=torch.float32)

    with torch.no_grad():
        restored = decoder(noisy, latent_map)

    assert restored.shape == (2, 3, 224, 224)
    assert restored.dtype == torch.float32
    assert float(restored.min()) >= 0.0
    assert float(restored.max()) <= 1.0
    # Zero-initialized final_conv means delta == 0 at initialization
    assert torch.allclose(restored, noisy, atol=1e-6)


@pytest.mark.parametrize(
    "pattern",
    [
        "encoder.layers.{idx}.attention.{qkv}_proj",
        "layers.{idx}.attention.{qkv}_proj",
        "encoder.layer.{idx}.attention.attention.{qkv_long}",
    ],
)
def test_resolve_last4_lora_targets_supports_v5_and_legacy_naming(pattern: str) -> None:
    root = nn.Module()
    qkv_map = {
        "q": "q_proj" if "q_proj" in pattern else "query",
        "k": "k_proj" if "k_proj" in pattern else "key",
        "v": "v_proj" if "v_proj" in pattern else "value",
    }
    for idx in range(32):
        for short, leaf in qkv_map.items():
            full_name = pattern.format(idx=idx, qkv=short, qkv_long=leaf)
            parts = full_name.split(".")
            cur = root
            for p in parts[:-1]:
                if not hasattr(cur, p):
                    setattr(cur, p, nn.Module())
                cur = getattr(cur, p)
            setattr(cur, parts[-1], nn.Linear(8, 8))

    targets = resolve_last4_lora_targets(root, (28, 29, 30, 31))
    assert len(targets) == 12
    assert all(any(f".{idx}." in t or t.startswith(f"layers.{idx}.") for idx in (28, 29, 30, 31)) for t in targets)
    assert not any(".27." in t or t.startswith("layers.27.") for t in targets)


def test_restorer_and_loss_with_mocked_ijepa(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify forward, encode_latents(restored), backward grad flow, and fresh checkpoint reload."""
    monkeypatch.setattr(
        "ml.model.IJepaModel.from_pretrained",
        classmethod(lambda cls, *args, **kwargs: _FakeIJepaBackbone()),
    )

    model = MedJepaRestorer(encoder_dtype=torch.float32, local_files_only=True)
    noisy = torch.rand(1, 3, 224, 224, dtype=torch.float32)
    clean = torch.rand(1, 3, 224, 224, dtype=torch.float32)

    restored, noisy_tokens = model(noisy)
    latent_restored, _ = model.encode_latents(restored)
    latent_clean = model.encode_teacher_latents(clean)

    assert restored.shape == (1, 3, 224, 224)
    assert noisy_tokens.shape == (1, 256, 1280)
    assert latent_restored.shape == (1, 256, 1280)
    assert latent_clean.shape == (1, 256, 1280)
    assert latent_clean.requires_grad is False

    loss_fn = RestorationLoss()
    total_loss, stats = loss_fn(restored, clean, latent_restored, latent_clean)
    assert torch.isfinite(total_loss)
    assert total_loss.item() > 0.0
    assert set(stats) == {"loss_total", "loss_l1", "loss_ssim", "loss_latent", "ssim"}

    # Verify gradients reach LoRA adapters and decoder while base encoder stays frozen
    total_loss.backward()
    lora_grads = [p.grad for n, p in model.encoder.named_parameters() if p.requires_grad]
    frozen_grads = [p.grad for _, p in model.encoder.named_parameters() if not p.requires_grad]
    decoder_grads = [p.grad for p in model.decoder.parameters() if p.requires_grad]
    assert lora_grads and any(g is not None and g.abs().sum().item() > 0.0 for g in lora_grads)
    assert decoder_grads and all(g is not None for g in decoder_grads)
    assert all(g is None for g in frozen_grads)

    ssim_identical = differentiable_ssim(clean, clean)
    assert torch.isclose(ssim_identical, torch.tensor(1.0), atol=1e-4)

    # Regression B1: differentiable_ssim must stay FP32 (~1.0) even inside bf16 autocast
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        ssim_in_bf16 = differentiable_ssim(clean, clean)
    assert torch.isclose(ssim_in_bf16, torch.tensor(1.0), atol=1e-4)

    # Mutate decoder head, export, and verify a fresh MedJepaRestorer reproduces the exact weights
    with torch.no_grad():
        model.decoder.final_conv.bias.fill_(0.05)
    state = model.export_trainable_state()
    assert "lora_state_dict" in state and "decoder_state_dict" in state and "config" in state
    reloaded = MedJepaRestorer(encoder_dtype=torch.float32, local_files_only=True)
    reloaded.load_trainable_state(state)
    assert torch.allclose(reloaded.decoder.final_conv.bias, torch.full_like(reloaded.decoder.final_conv.bias, 0.05))


def test_ijepa_enhancer_lifecycle_and_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sample_rgb_pil: Image.Image
) -> None:
    monkeypatch.setattr(
        "ml.model.IJepaModel.from_pretrained",
        classmethod(lambda cls, *args, **kwargs: _FakeIJepaBackbone()),
    )

    missing_enhancer = IJepaEnhancer(checkpoint_path=tmp_path / "does_not_exist.pt")
    assert not missing_enhancer.is_loaded
    with pytest.raises(RuntimeError, match="not loaded"):
        missing_enhancer.enhance(sample_rgb_pil, modality="xray")
    with pytest.raises(FileNotFoundError):
        missing_enhancer.load(device="cpu")

    # Export a valid lightweight checkpoint compatible with weights_only=True
    restorer = MedJepaRestorer(encoder_dtype=torch.float32, local_files_only=True)
    ckpt_path = tmp_path / "ijepa_med_restorer.pt"
    torch.save(restorer.export_trainable_state(), ckpt_path)

    enhancer = IJepaEnhancer(checkpoint_path=ckpt_path)
    enhancer.load(device="cpu")
    assert enhancer.is_loaded

    # Test PIL input (non-224 grayscale) and ndarray input (float32 [0,1])
    non_224_gray = Image.fromarray(np.full((180, 320), 120, dtype=np.uint8), mode="L")
    out_pil = enhancer.enhance(non_224_gray, modality="mri")
    assert isinstance(out_pil, Image.Image)
    assert out_pil.size == (224, 224)
    assert out_pil.mode == "RGB"

    arr_f32 = np.asarray(sample_rgb_pil, dtype=np.float32) / 255.0
    out_from_np = enhancer.enhance(arr_f32, modality="ct")
    assert isinstance(out_from_np, Image.Image)
    assert out_from_np.size == (224, 224)
    assert out_from_np.mode == "RGB"

    enhancer.unload()
    assert not enhancer.is_loaded
    with pytest.raises(RuntimeError, match="not loaded"):
        enhancer.enhance(sample_rgb_pil, modality="xray")
