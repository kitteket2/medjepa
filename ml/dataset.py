"""MedMNIST 224x224 balanced medical imaging dataset for MedJEPA."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import medmnist
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ml.noise import apply_medical_noise

Modality = Literal["xray", "ct", "mri"]

MODALITY_TO_CLASS = {
    "xray": medmnist.PneumoniaMNIST,
    "ct": medmnist.OrganAMNIST,
    "mri": medmnist.BreastMNIST,
}


def _pil_to_tensor_rgb(img: Image.Image) -> torch.Tensor:
    rgb = img.convert("RGB")
    if rgb.size != (224, 224):
        rgb = rgb.resize((224, 224), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1)).copy())
    return tensor.clamp_(0.0, 1.0)


def load_medmnist_split(
    modality: str,
    split: str = "train",
    root: str | Path = "ml/data",
    download: bool = True,
):
    mod = modality.strip().lower()
    if mod not in MODALITY_TO_CLASS:
        raise ValueError(f"Unknown modality {modality!r}")
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    cls = MODALITY_TO_CLASS[mod]
    npz_path = root_path / f"{cls.flag}_224.npz"
    should_download = bool(download and not npz_path.exists())
    return cls(split=split, download=should_download, root=str(root_path), size=224, as_rgb=True)


class BalancedMedJepaDataset(Dataset):
    """Balanced multi-modality medical restoration dataset (X-Ray, CT, MRI).

    Returns ``(noisy, clean, modality)`` where ``noisy`` and ``clean`` are
    ``torch.float32`` tensors of shape ``(3, 224, 224)`` in ``[0.0, 1.0]``.
    """

    def __init__(
        self,
        split: str = "train",
        samples_per_modality: int = 1500,
        root: str | Path = "ml/data",
        download: bool = True,
        noise_range: tuple[float, float] = (0.10, 0.75),
        fixed_noise_level: float | None = None,
        clean_identity_prob: float = 0.05,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.split = split
        self.is_train = split == "train"
        self.samples_per_modality = int(samples_per_modality)
        self.noise_range = noise_range
        self.fixed_noise_level = fixed_noise_level
        self.clean_identity_prob = clean_identity_prob if self.is_train else 0.0
        self.seed = seed
        self.epoch = 0

        self.modalities: tuple[str, ...] = ("xray", "ct", "mri")
        self.datasets = {
            mod: load_medmnist_split(mod, split=split, root=root, download=download)
            for mod in self.modalities
        }
        self._schedule: list[tuple[str, int]] = []
        self._rebuild_schedule()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._rebuild_schedule()

    def _rebuild_schedule(self) -> None:
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        entries: list[tuple[str, int]] = []
        for mod in self.modalities:
            ds = self.datasets[mod]
            n = len(ds)
            if self.is_train:
                if n >= self.samples_per_modality:
                    chosen = rng.choice(n, size=self.samples_per_modality, replace=False)
                else:
                    # Oversample smaller datasets (e.g., BreastMNIST) evenly with replacement
                    reps = self.samples_per_modality // n
                    rem = self.samples_per_modality % n
                    parts = [rng.permutation(n) for _ in range(reps)]
                    if rem > 0:
                        parts.append(rng.choice(n, size=rem, replace=False))
                    chosen = np.concatenate(parts)
                    rng.shuffle(chosen)
            else:
                count = min(self.samples_per_modality, n) if self.samples_per_modality > 0 else n
                chosen = np.linspace(0, n - 1, num=count, dtype=int) if count < n else np.arange(n, dtype=int)
            for idx in chosen:
                entries.append((mod, int(idx)))

        if self.is_train:
            perm = rng.permutation(len(entries))
            self._schedule = [entries[i] for i in perm]
        else:
            self._schedule = entries

    def __len__(self) -> int:
        return len(self._schedule)

    def _augment_mri(self, img: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        k = int(rng.integers(0, 4))
        if k:
            img = torch.rot90(img, k=k, dims=(1, 2))
        if bool(rng.integers(0, 2)):
            img = torch.flip(img, dims=(2,))
        if bool(rng.integers(0, 2)):
            img = torch.flip(img, dims=(1,))
        return img.contiguous()

    def _augment_mild(self, img: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        if bool(rng.integers(0, 2)):
            img = torch.flip(img, dims=(2,))
        return img.contiguous()

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        mod, raw_idx = self._schedule[index]
        pil_img, _ = self.datasets[mod][raw_idx]
        if not isinstance(pil_img, Image.Image):
            pil_img = Image.fromarray(np.asarray(pil_img))
        clean = _pil_to_tensor_rgb(pil_img)

        if self.is_train:
            rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + index * 97)
            if mod == "mri":
                clean = self._augment_mri(clean, rng)
            else:
                clean = self._augment_mild(clean, rng)

            if self.fixed_noise_level is not None:
                level = float(self.fixed_noise_level)
            elif float(rng.random()) < self.clean_identity_prob:
                level = 0.0
            else:
                level = float(rng.uniform(self.noise_range[0], self.noise_range[1]))
        else:
            rng = np.random.default_rng(self.seed + index * 97)
            level = float(self.fixed_noise_level if self.fixed_noise_level is not None else 0.40)

        noisy, _ = apply_medical_noise(clean, mod, level, rng=rng)
        return noisy, clean, mod
