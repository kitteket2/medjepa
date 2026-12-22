"""Train I-JEPA (bf16/fp16 + LoRA on last 4 blocks) + ResidualUNetDecoder for medical image restoration."""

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


def _compute_batch_psnr_sum(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return the sum of per-image PSNR values across a batch as a device scalar (no CPU sync)."""
    mse = torch.mean((pred.float() - target.float()) ** 2, dim=(1, 2, 3))
    mse = torch.clamp(mse, min=1e-10)
    psnr = 10.0 * torch.log10(1.0 / mse)
    return psnr.sum()


@torch.no_grad()
def evaluate_validation(
    model: MedJepaRestorer,
    val_loader: DataLoader,
    criterion: RestorationLoss,
    device: torch.device,
    amp_dtype: torch.dtype = torch.bfloat16,
    channels_last: bool = False,
) -> dict[str, float]:
    """Evaluate sample-weighted validation loss (including JEPA latent term), PSNR, and SSIM."""
    model.eval()
    model.set_gradient_checkpointing(False)

    use_cuda = device.type == "cuda"
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    total_ssim = torch.zeros((), device=device, dtype=torch.float64)
    total_psnr = torch.zeros((), device=device, dtype=torch.float64)
    total_noisy_ssim = torch.zeros((), device=device, dtype=torch.float64)
    total_noisy_psnr = torch.zeros((), device=device, dtype=torch.float64)
    total_samples = 0

    for noisy, clean, _ in val_loader:
        bsz = int(noisy.shape[0])
        noisy = noisy.to(device, non_blocking=True)
        clean = clean.to(device, non_blocking=True)
        if channels_last and use_cuda:
            noisy = noisy.to(memory_format=torch.channels_last)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            restored, _ = model(noisy)
            latent_restored, _ = model.encode_latents(restored)
            latent_clean = model.encode_teacher_latents(clean)

        # Compute loss & SSIM strictly outside autocast in FP32 to prevent bf16/fp16 cancellation.
        _, stats = criterion(restored, clean, latent_restored, latent_clean, sync_stats=False)
        total_loss += stats["loss_total"].double() * bsz
        total_ssim += stats["ssim"].double() * bsz
        total_psnr += _compute_batch_psnr_sum(restored, clean).double()
        total_noisy_ssim += differentiable_ssim(noisy, clean).double() * bsz
        total_noisy_psnr += _compute_batch_psnr_sum(noisy, clean).double()
        total_samples += bsz

    denom = max(total_samples, 1)
    return {
        "val_loss": float((total_loss / denom).item()),
        "val_ssim": float((total_ssim / denom).item()),
        "val_psnr": float((total_psnr / denom).item()),
        "noisy_ssim": float((total_noisy_ssim / denom).item()),
        "noisy_psnr": float((total_noisy_psnr / denom).item()),
    }


def _configure_cuda_tensor_cores() -> None:
    """Enable Ampere/GA104 TF32 matmul/cuDNN Tensor Core paths and cuDNN autotuning."""
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def train(args: argparse.Namespace) -> None:
    """Run mixed-precision I-JEPA LoRA + ResidualUNetDecoder restoration training."""
    if args.epochs <= 0:
        raise ValueError(f"--epochs must be > 0, got {args.epochs}")
    if args.grad_accum <= 0:
        raise ValueError(f"--grad-accum must be > 0, got {args.grad_accum}")
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be > 0, got {args.batch_size}")

    torch.manual_seed(args.seed)
    use_cuda = torch.cuda.is_available() and not args.cpu
    if use_cuda:
        torch.cuda.manual_seed_all(args.seed)
        _configure_cuda_tensor_cores()

    device = torch.device("cuda" if use_cuda else "cpu")
    amp_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    use_grad_scaler = use_cuda and args.precision == "fp16"
    use_channels_last = bool(use_cuda and args.channels_last)
    ckpt_path = Path(args.checkpoint)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[train] Device: {device} | precision={args.precision} | channels_last={use_channels_last} | "
        f"compile={args.compile} | epochs={args.epochs} | samples/modality={args.samples_per_modality}"
    )

    train_ds = BalancedMedJepaDataset(
        split="train",
        samples_per_modality=args.samples_per_modality,
        root=args.data_root,
        download=not args.no_download,
        seed=args.seed,
    )
    val_ds = BalancedMedJepaDataset(
        split="val",
        samples_per_modality=args.val_samples_per_modality,
        root=args.data_root,
        download=not args.no_download,
        fixed_noise_level=0.40,
        seed=args.seed + 999,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,  # BalancedMedJepaDataset builds a shuffled schedule per live shared epoch.
        num_workers=args.num_workers,
        pin_memory=use_cuda,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(args.batch_size, 8),
        shuffle=False,
        num_workers=min(args.num_workers, 2),
        pin_memory=use_cuda,
        persistent_workers=(min(args.num_workers, 2) > 0),
    )

    encoder_dtype = amp_dtype if use_cuda else torch.float32
    model = MedJepaRestorer(
        encoder_dtype=encoder_dtype,
        normalization="imagenet",
    ).to(device)
    if use_channels_last:
        model.decoder.to(memory_format=torch.channels_last)
    if args.compile and use_cuda and hasattr(torch, "compile"):
        model.decoder = torch.compile(model.decoder)

    criterion = RestorationLoss(l1_weight=1.0, ssim_weight=0.5, latent_weight=0.1)

    lora_params = [p for p in model.encoder.parameters() if p.requires_grad]
    decoder_params = [p for p in model.decoder.parameters() if p.requires_grad]
    trainable_params = lora_params + decoder_params
    trainable_count = sum(p.numel() for p in trainable_params)
    print(
        f"[train] Trainable params: {trainable_count:,} "
        f"(LoRA={sum(p.numel() for p in lora_params):,}, Decoder={sum(p.numel() for p in decoder_params):,})"
    )

    adamw_kwargs: dict = {"weight_decay": args.weight_decay}
    if use_cuda and args.fused_optim:
        adamw_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(
        [
            {"params": decoder_params, "lr": args.lr_decoder},
            {"params": lora_params, "lr": args.lr_lora},
        ],
        **adamw_kwargs,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    effective_batches = min(len(train_loader), args.max_batches) if args.max_batches > 0 else len(train_loader)
    steps_per_epoch = max(1, math.ceil(effective_batches / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    best_val_ssim = -float("inf")
    overall_peak_vram_mb = 0.0
    train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        train_ds.set_epoch(epoch - 1)
        model.train()
        model.set_gradient_checkpointing(True)
        optimizer.zero_grad(set_to_none=True)

        # Accumulate scalar metrics on-device to eliminate per-microbatch CUDA sync stalls.
        running_loss = torch.zeros((), device=device, dtype=torch.float64)
        running_ssim = torch.zeros((), device=device, dtype=torch.float64)
        step_batches = 0

        for batch_idx, (noisy, clean, _) in enumerate(train_loader, start=1):
            if args.max_batches > 0 and batch_idx > args.max_batches:
                break

            noisy = noisy.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            if use_channels_last:
                noisy = noisy.to(memory_format=torch.channels_last)

            # Scale partial final accumulation window by actual microbatch count (not args.grad_accum).
            window_start = ((batch_idx - 1) // args.grad_accum) * args.grad_accum
            accum_window = min(args.grad_accum, effective_batches - window_start)

            # 3-pass ViT-H/14 JEPA restoration flow:
            # (1) noisy -> encoder+decoder -> restored,
            # (2) restored -> encoder -> latent_restored (backprops semantic consistency to decoder/LoRA),
            # (3) clean -> frozen adapter-disabled encoder -> teacher target latent_clean.
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                restored, _ = model(noisy)
                latent_restored, _ = model.encode_latents(restored)
                latent_clean = model.encode_teacher_latents(clean)

            # Compute pixel L1 + FP32 SSIM + latent SmoothL1 strictly outside autocast.
            loss, stats = criterion(restored, clean, latent_restored, latent_clean, sync_stats=False)
            scaled_loss = loss / float(accum_window)

            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            running_loss += stats["loss_total"].double()
            running_ssim += stats["ssim"].double()
            step_batches += 1

            is_step_boundary = (batch_idx % args.grad_accum == 0) or (batch_idx == effective_batches)
            if is_step_boundary:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if batch_idx % 100 == 0 or batch_idx == effective_batches:
                elapsed = time.perf_counter() - epoch_start
                avg_loss = float((running_loss / max(step_batches, 1)).item())
                avg_ssim = float((running_ssim / max(step_batches, 1)).item())
                print(
                    f"  [epoch {epoch}/{args.epochs}] batch {batch_idx}/{effective_batches} "
                    f"loss={avg_loss:.4f} ssim={avg_ssim:.4f} ({elapsed:.1f}s)"
                )

        val_metrics = evaluate_validation(
            model,
            val_loader,
            criterion,
            device,
            amp_dtype=amp_dtype,
            channels_last=use_channels_last,
        )
        epoch_sec = time.perf_counter() - epoch_start
        total_min = (time.perf_counter() - train_start) / 60.0
        epoch_peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if use_cuda else 0.0
        overall_peak_vram_mb = max(overall_peak_vram_mb, epoch_peak_vram_mb)

        print(
            f"[epoch {epoch}/{args.epochs}] done in {epoch_sec:.1f}s (total {total_min:.2f}m) | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"PSNR {val_metrics['noisy_psnr']:.2f} -> {val_metrics['val_psnr']:.2f} dB | "
            f"SSIM {val_metrics['noisy_ssim']:.4f} -> {val_metrics['val_ssim']:.4f} | "
            f"epoch_peak_vram={epoch_peak_vram_mb:.1f} MiB (max {overall_peak_vram_mb:.1f} MiB)"
        )

        val_ssim = val_metrics["val_ssim"]
        if math.isfinite(val_ssim) and val_ssim > best_val_ssim and not args.no_save:
            best_val_ssim = val_ssim
            state = model.export_trainable_state()
            state["best_val_ssim"] = float(best_val_ssim)
            state["best_val_psnr"] = float(val_metrics["val_psnr"])
            state["epoch"] = int(epoch)
            torch.save(state, ckpt_path)
            size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
            print(f"  -> Saved best checkpoint to {ckpt_path} ({size_mb:.2f} MB, val_ssim={best_val_ssim:.4f})")
        elif not math.isfinite(val_ssim):
            print(f"  [warn] Skipping checkpoint save at epoch {epoch}: non-finite val_ssim={val_ssim!r}")

        if args.max_minutes > 0 and total_min >= args.max_minutes and epoch < args.epochs:
            print(f"[train] Reached max_minutes={args.max_minutes:.1f}m after epoch {epoch}; stopping cleanly.")
            break

    total_wall = time.perf_counter() - train_start
    print(f"[train] Completed in {total_wall / 60.0:.2f} minutes. Best val SSIM: {best_val_ssim:.4f}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for MedJEPA restoration training."""
    parser = argparse.ArgumentParser(description="Train MedJEPA medical image restorer.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--samples-per-modality", type=int, default=1000)
    parser.add_argument("--val-samples-per-modality", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr-decoder", type=float, default=2e-4)
    parser.add_argument("--lr-lora", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--precision", type=str, choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fused-optim", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action="store_true", help="Compile ResidualUNetDecoder with torch.compile.")
    parser.add_argument("--max-minutes", type=float, default=26.0)
    parser.add_argument("--max-batches", type=int, default=0, help="Optional cap on batches per epoch (for benchmarks).")
    parser.add_argument("--no-save", action="store_true", help="Skip writing checkpoint file (for smoke/benchmark runs).")
    parser.add_argument("--no-download", action="store_true", help="Do not download missing MedMNIST splits.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution even if CUDA is available.")
    parser.add_argument("--data-root", type=str, default="ml/data")
    parser.add_argument("--checkpoint", type=str, default="ml/checkpoints/ijepa_med_restorer.pt")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
