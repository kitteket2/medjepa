"""Train I-JEPA (bf16 + LoRA on last 4 blocks) + ResidualUNetDecoder for medical image restoration."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ml.dataset import BalancedMedJepaDataset
from ml.losses import RestorationLoss, differentiable_ssim
from ml.model import MedJepaRestorer


def _compute_batch_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred.float() - target.float()) ** 2, dim=(1, 2, 3))
    mse = torch.clamp(mse, min=1e-10)
    psnr = 10.0 * torch.log10(1.0 / mse)
    return float(psnr.mean().item())


@torch.no_grad()
def evaluate_validation(
    model: MedJepaRestorer,
    val_loader: DataLoader,
    criterion: RestorationLoss,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    model.set_gradient_checkpointing(False)

    total_loss = 0.0
    total_ssim = 0.0
    total_psnr = 0.0
    total_noisy_ssim = 0.0
    total_noisy_psnr = 0.0
    n_batches = 0

    for noisy, clean, _ in val_loader:
        noisy = noisy.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            restored, _ = model(noisy)
        loss, stats = criterion(restored, clean)
        total_loss += stats["loss_total"]
        total_ssim += stats["ssim"]
        total_psnr += _compute_batch_psnr(restored, clean)
        total_noisy_ssim += float(differentiable_ssim(noisy, clean).item())
        total_noisy_psnr += _compute_batch_psnr(noisy, clean)
        n_batches += 1

    denom = max(n_batches, 1)
    return {
        "val_loss": total_loss / denom,
        "val_ssim": total_ssim / denom,
        "val_psnr": total_psnr / denom,
        "noisy_ssim": total_noisy_ssim / denom,
        "noisy_psnr": total_noisy_psnr / denom,
    }


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[train] Device: {device} | epochs={args.epochs} | samples/modality={args.samples_per_modality}")

    train_ds = BalancedMedJepaDataset(
        split="train",
        samples_per_modality=args.samples_per_modality,
        root=args.data_root,
        download=True,
        seed=args.seed,
    )
    val_ds = BalancedMedJepaDataset(
        split="val",
        samples_per_modality=150,
        root=args.data_root,
        download=True,
        fixed_noise_level=0.40,
        seed=args.seed + 999,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,  # dataset rebuilds balanced shuffled schedule per epoch
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(args.batch_size, 8),
        shuffle=False,
        num_workers=min(args.num_workers, 2),
        pin_memory=(device.type == "cuda"),
    )

    encoder_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = MedJepaRestorer(encoder_dtype=encoder_dtype).to(device)
    criterion = RestorationLoss(l1_weight=1.0, ssim_weight=0.5, latent_weight=0.1)

    lora_params = [p for p in model.encoder.parameters() if p.requires_grad]
    decoder_params = [p for p in model.decoder.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in lora_params) + sum(p.numel() for p in decoder_params)
    print(
        f"[train] Trainable params: {trainable_count:,} "
        f"(LoRA={sum(p.numel() for p in lora_params):,}, Decoder={sum(p.numel() for p in decoder_params):,})"
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": decoder_params, "lr": args.lr_decoder},
            {"params": lora_params, "lr": args.lr_lora},
        ],
        weight_decay=args.weight_decay,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    best_val_ssim = -1.0
    train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_ds.set_epoch(epoch - 1)
        model.train()
        model.set_gradient_checkpointing(True)
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        running_ssim = 0.0
        step_batches = 0

        for batch_idx, (noisy, clean, _) in enumerate(train_loader, start=1):
            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                restored, _ = model(noisy)
                latent_restored, _ = model.encode_latents(restored)
                latent_clean = model.encode_teacher_latents(clean)
                loss, stats = criterion(restored, clean, latent_restored, latent_clean)
                scaled_loss = loss / args.grad_accum

            scaled_loss.backward()
            running_loss += stats["loss_total"]
            running_ssim += stats["ssim"]
            step_batches += 1

            if batch_idx % args.grad_accum == 0 or batch_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(lora_params + decoder_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if batch_idx % 100 == 0 or batch_idx == len(train_loader):
                elapsed = time.perf_counter() - epoch_start
                print(
                    f"  [epoch {epoch}/{args.epochs}] batch {batch_idx}/{len(train_loader)} "
                    f"loss={running_loss / step_batches:.4f} ssim={running_ssim / step_batches:.4f} "
                    f"({elapsed:.1f}s)"
                )

        val_metrics = evaluate_validation(model, val_loader, criterion, device)
        epoch_sec = time.perf_counter() - epoch_start
        total_min = (time.perf_counter() - train_start) / 60.0
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if device.type == "cuda" else 0.0

        print(
            f"[epoch {epoch}/{args.epochs}] done in {epoch_sec:.1f}s (total {total_min:.2f}m) | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"PSNR {val_metrics['noisy_psnr']:.2f} -> {val_metrics['val_psnr']:.2f} dB | "
            f"SSIM {val_metrics['noisy_ssim']:.4f} -> {val_metrics['val_ssim']:.4f} | "
            f"peak_vram={peak_vram_mb:.1f} MiB"
        )

        if val_metrics["val_ssim"] > best_val_ssim or epoch == 1:
            best_val_ssim = max(best_val_ssim, val_metrics["val_ssim"])
            state = model.export_trainable_state()
            state["best_val_ssim"] = float(best_val_ssim)
            state["best_val_psnr"] = float(val_metrics["val_psnr"])
            state["epoch"] = int(epoch)
            torch.save(state, ckpt_path)
            size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
            print(f"  -> Saved best checkpoint to {ckpt_path} ({size_mb:.2f} MB, val_ssim={best_val_ssim:.4f})")

        if args.max_minutes > 0 and total_min >= args.max_minutes and epoch < args.epochs:
            print(f"[train] Reached max_minutes={args.max_minutes:.1f}m after epoch {epoch}; stopping cleanly.")
            break

    total_wall = time.perf_counter() - train_start
    print(f"[train] Completed in {total_wall / 60.0:.2f} minutes. Best val SSIM: {best_val_ssim:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MedJEPA medical image restorer.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--samples-per-modality", type=int, default=650)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr-decoder", type=float, default=2e-4)
    parser.add_argument("--lr-lora", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-minutes", type=float, default=26.0)
    parser.add_argument("--data-root", type=str, default="ml/data")
    parser.add_argument("--checkpoint", type=str, default="ml/checkpoints/ijepa_med_restorer.pt")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
