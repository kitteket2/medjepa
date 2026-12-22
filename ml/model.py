"""MedJEPA restoration model: bf16 I-JEPA ViT-H/14 + LoRA + ResidualUNetDecoder."""

from __future__ import annotations

import os
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import IJepaModel


def _num_groups(channels: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    """Residual block with GroupNorm + SiLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_num_groups(out_ch), out_ch)
        self.act1 = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_num_groups(out_ch), out_ch)
        self.act2 = nn.SiLU(inplace=True)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = self.act1(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act2(out + residual)


class ResidualUNetDecoder(nn.Module):
    """Spatial skip stem + multi-scale residual UNet decoder fused with 16x16 I-JEPA latents."""

    def __init__(self, in_channels: int = 3, latent_dim: int = 1280) -> None:
        super().__init__()
        # Shallow spatial encoder stem producing skips at 224, 112, 56, 28
        self.stem_224 = nn.Sequential(
            ResBlock(in_channels, 32),
            ResBlock(32, 32),
        )
        self.stem_112 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_num_groups(64), 64),
            nn.SiLU(inplace=True),
            ResBlock(64, 64),
        )
        self.stem_56 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_num_groups(128), 128),
            nn.SiLU(inplace=True),
            ResBlock(128, 128),
        )
        self.stem_28 = nn.Sequential(
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_num_groups(192), 192),
            nn.SiLU(inplace=True),
            ResBlock(192, 192),
        )

        # Compress 16x16 I-JEPA ViT-H/14 latent map (1280 -> 256)
        self.latent_proj = nn.Sequential(
            nn.Conv2d(latent_dim, 256, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(256), 256),
            nn.SiLU(inplace=True),
            ResBlock(256, 256),
        )

        # Explicit bilinear upsampling stages: (28,28) -> (56,56) -> (112,112) -> (224,224)
        self.up_28 = nn.Sequential(ResBlock(256 + 192, 192), ResBlock(192, 192))
        self.up_56 = nn.Sequential(ResBlock(192 + 128, 128), ResBlock(128, 128))
        self.up_112 = nn.Sequential(ResBlock(128 + 64, 64), ResBlock(64, 64))
        self.up_224 = nn.Sequential(ResBlock(64 + 32, 32), ResBlock(32, 32))

        # Zero-initialized residual head so initial delta == 0
        self.final_conv = nn.Conv2d(32, in_channels, kernel_size=3, padding=1, bias=True)
        nn.init.zeros_(self.final_conv.weight)
        if self.final_conv.bias is not None:
            nn.init.zeros_(self.final_conv.bias)

    def forward(self, noisy: torch.Tensor, latent_map: torch.Tensor) -> torch.Tensor:
        s224 = self.stem_224(noisy)
        s112 = self.stem_112(s224)
        s56 = self.stem_56(s112)
        s28 = self.stem_28(s56)

        z = self.latent_proj(latent_map.to(dtype=s28.dtype))

        x = F.interpolate(z, size=(28, 28), mode="bilinear", align_corners=False)
        x = self.up_28(torch.cat([x, s28], dim=1))

        x = F.interpolate(x, size=(56, 56), mode="bilinear", align_corners=False)
        x = self.up_56(torch.cat([x, s56], dim=1))

        x = F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False)
        x = self.up_112(torch.cat([x, s112], dim=1))

        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = self.up_224(torch.cat([x, s224], dim=1))

        delta = self.final_conv(x)
        return torch.clamp(noisy + delta, 0.0, 1.0)


def resolve_last4_lora_targets(
    base_ijepa: nn.Module,
    layer_indices: Sequence[int] = (28, 29, 30, 31),
) -> list[str]:
    """Inspect ``base_ijepa`` module names to target Q/K/V projections in the last 4 ViT blocks."""
    module_names = {name for name, mod in base_ijepa.named_modules() if isinstance(mod, nn.Linear)}

    # Transformers v5 IJepaModel naming: encoder.layer.{i}.attention... or layers.{i}.attention.{q,k,v}_proj
    candidates: list[str] = []
    for idx in layer_indices:
        v5_names = [
            f"encoder.layers.{idx}.attention.q_proj",
            f"encoder.layers.{idx}.attention.k_proj",
            f"encoder.layers.{idx}.attention.v_proj",
        ]
        v5_short = [
            f"layers.{idx}.attention.q_proj",
            f"layers.{idx}.attention.k_proj",
            f"layers.{idx}.attention.v_proj",
        ]
        legacy_names = [
            f"encoder.layer.{idx}.attention.attention.query",
            f"encoder.layer.{idx}.attention.attention.key",
            f"encoder.layer.{idx}.attention.attention.value",
        ]
        for group in (v5_names, v5_short, legacy_names):
            matched = [n for n in group if n in module_names]
            if matched:
                candidates.extend(matched)
                break

    if candidates:
        return candidates

    # Generic fallback: match any linear layer under .{idx}.* with q/k/v or query/key/value
    for name in sorted(module_names):
        parts = name.split(".")
        if any(str(idx) in parts for idx in layer_indices):
            leaf = parts[-1].lower()
            if leaf in {"q_proj", "k_proj", "v_proj", "query", "key", "value"}:
                candidates.append(name)

    if not candidates:
        raise RuntimeError(
            "Could not locate last-4 attention Q/K/V Linear layers on IJepaModel. "
            f"Sample linear modules: {sorted(module_names)[:15]}"
        )
    return candidates


class MedJepaRestorer(nn.Module):
    """I-JEPA ViT-H/14 (bf16 + LoRA on last 4 blocks) + ResidualUNetDecoder."""

    DEFAULT_MODEL_ID = "facebook/ijepa_vith14_1k"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        encoder_dtype: torch.dtype = torch.bfloat16,
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.encoder_dtype = encoder_dtype

        offline = local_files_only or os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}
        try:
            base_ijepa = IJepaModel.from_pretrained(
                model_id,
                dtype=encoder_dtype,
                local_files_only=offline,
            )
        except TypeError:
            base_ijepa = IJepaModel.from_pretrained(
                model_id,
                torch_dtype=encoder_dtype,
                local_files_only=offline,
            )
        for param in base_ijepa.parameters():
            param.requires_grad_(False)

        target_modules = resolve_last4_lora_targets(base_ijepa, (28, 29, 30, 31))
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=target_modules,
        )
        self.encoder: PeftModel = get_peft_model(base_ijepa, lora_cfg)
        self.target_modules = target_modules
        self.decoder = ResidualUNetDecoder(in_channels=3, latent_dim=1280)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        base = self.encoder.get_base_model() if hasattr(self.encoder, "get_base_model") else self.encoder.base_model.model
        if enabled:
            if hasattr(base, "gradient_checkpointing_enable"):
                try:
                    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    base.gradient_checkpointing_enable()
        else:
            if hasattr(base, "gradient_checkpointing_disable"):
                base.gradient_checkpointing_disable()

    def encode_latents(self, images_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode [0, 1] RGB tensor (B, 3, 224, 224) into (B, 256, 1280) tokens and (B, 1280, 16, 16) map."""
        pixel_values = ((images_01 - 0.5) / 0.5).to(dtype=self.encoder_dtype)
        outputs = self.encoder(pixel_values=pixel_values)
        tokens = outputs.last_hidden_state  # (B, 256, 1280)
        b, n_tokens, dim = tokens.shape
        side = int(round(n_tokens**0.5))
        if side * side != n_tokens:
            raise RuntimeError(f"Expected square patch grid from I-JEPA, got {n_tokens} tokens")
        latent_map = tokens.permute(0, 2, 1).contiguous().reshape(b, dim, side, side)
        return tokens, latent_map

    def forward(self, noisy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Restore noisy (B, 3, 224, 224) image in [0, 1]. Returns (restored, noisy_tokens)."""
        tokens, latent_map = self.encode_latents(noisy)
        restored = self.decoder(noisy.float(), latent_map.float())
        return restored, tokens

    @torch.no_grad()
    def encode_teacher_latents(self, clean: torch.Tensor) -> torch.Tensor:
        """Compute frozen base I-JEPA latents using disable_adapter() (zero extra VRAM)."""
        with self.encoder.disable_adapter():
            tokens, _ = self.encode_latents(clean)
        return tokens

    def export_trainable_state(self) -> dict:
        lora_state = {
            k: v.detach().cpu()
            for k, v in get_peft_model_state_dict(self.encoder).items()
        }
        decoder_state = {
            k: v.detach().cpu()
            for k, v in self.decoder.state_dict().items()
        }
        return {
            "lora_state_dict": lora_state,
            "decoder_state_dict": decoder_state,
            "config": {
                "model_id": self.model_id,
                "lora_r": 8,
                "lora_alpha": 16,
                "lora_dropout": 0.05,
                "target_modules": list(self.target_modules),
                "image_size": 224,
            },
        }

    def load_trainable_state(self, state: dict) -> None:
        if "lora_state_dict" in state:
            set_peft_model_state_dict(self.encoder, state["lora_state_dict"])
        if "decoder_state_dict" in state:
            self.decoder.load_state_dict(state["decoder_state_dict"], strict=True)
