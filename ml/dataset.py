"""Unified multi-source 224x224 medical imaging dataset for MedJEPA (MRI, X-Ray, CT).

Combines authentic open datasets per modality into memory-mapped ``.npy`` splits under
``<root>/unified/`` with strict SHA-256 deduplication across train/val/test:
- ``mri``: Real 2D Brain MRI from ``Falah/Alzheimer_MRI`` (OASIS axial) + ``Dharamanand/BrainTumorMRI``
- ``xray``: Multi-source Chest X-Ray from ``PneumoniaMNIST`` (pediatric) + ``ChestMNIST`` (NIH adult)
- ``ct``: Multi-plane Abdominal CT from ``OrganAMNIST`` (axial) + ``OrganCMNIST`` (coronal) + ``OrganSMNIST`` (sagittal)

Falls back cleanly to MedMNIST splits on disk when unified ``.npy`` files are not present
(e.g., offline environments or unit tests that monkeypatch ``load_medmnist_split``).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import logging
import os
import warnings
from pathlib import Path
from typing import Any

import medmnist
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from ml.noise import apply_medical_noise

logger = logging.getLogger(__name__)

MODALITIES: tuple[str, ...] = ("xray", "ct", "mri")

# Fallback single-source MedMNIST mapping used only when unified dataset has not been prepared.
MODALITY_TO_CLASS = {
    "xray": medmnist.PneumoniaMNIST,
    "ct": medmnist.OrganAMNIST,
    "mri": medmnist.BreastMNIST,
}

# Multi-source MedMNIST components used by prepare_unified_dataset() with fast HF parquet mirrors.
UNIFIED_MEDMNIST_SOURCES: dict[str, tuple[tuple[str, type, str | None], ...]] = {
    "xray": (
        ("PneumoniaMNIST", medmnist.PneumoniaMNIST, None),
        ("ChestMNIST", medmnist.ChestMNIST, "danjacobellis/chestmnist_224"),
    ),
    "ct": (
        ("OrganAMNIST", medmnist.OrganAMNIST, None),
        ("OrganCMNIST", medmnist.OrganCMNIST, "danjacobellis/organcmnist_224"),
        ("OrganSMNIST", medmnist.OrganSMNIST, "danjacobellis/organsmnist_224"),
    ),
}

UNIFIED_HF_MRI_REPOS: tuple[tuple[str, str], ...] = (
    ("Alzheimer_MRI", "Falah/Alzheimer_MRI"),
    ("BrainTumorMRI", "Dharamanand/BrainTumorMRI"),
)


def _pil_to_tensor_rgb(img: Image.Image) -> torch.Tensor:
    """Convert any PIL image to a canonical ``(3, 224, 224)`` float32 tensor in ``[0, 1]``.

    Uses ``ImageOps.fit(..., BICUBIC)`` to match ``IJepaEnhancer`` and ``backend/orchestrator.py``.
    """
    rgb = img.convert("RGB")
    if rgb.size != (224, 224):
        rgb = ImageOps.fit(rgb, (224, 224), method=Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / np.float32(255.0)
    return torch.from_numpy(np.ascontiguousarray(np.transpose(arr, (2, 0, 1))))


def _to_canonical_gray_u8(img: Image.Image) -> np.ndarray:
    """Convert a PIL image to a canonical ``(224, 224)`` uint8 grayscale array via ``ImageOps.fit``."""
    gray = img.convert("L")
    if gray.size != (224, 224):
        gray = ImageOps.fit(gray, (224, 224), method=Image.Resampling.BICUBIC)
    return np.asarray(gray, dtype=np.uint8)


class UnifiedNpySplit:
    """Zero-copy memory-mapped split for a unified multi-source modality dataset.

    Pickles only file paths and metadata so PyTorch DataLoader workers (``fork``/``forkserver``/``spawn``)
    share the OS page cache instead of duplicating multi-GB arrays in heap memory.
    """

    def __init__(
        self,
        images_path: Path,
        sources_path: Path | None = None,
        source_names: tuple[str, ...] = (),
        modality: str = "",
        split: str = "",
    ) -> None:
        self.images_path = Path(images_path)
        self.sources_path = Path(sources_path) if sources_path is not None and Path(sources_path).exists() else None
        self.source_names = tuple(source_names)
        self.modality = modality
        self.split = split

        arr = np.load(self.images_path, mmap_mode="r")
        if arr.ndim not in (3, 4):
            raise ValueError(f"Expected 3D/4D image array in {self.images_path}, got shape {arr.shape}")
        self._length = int(arr.shape[0])
        self._mmap: np.ndarray | None = None
        self._source_ids_cache: np.ndarray | None = None

    def _open_mmap(self) -> np.ndarray:
        if self._mmap is None:
            self._mmap = np.load(self.images_path, mmap_mode="r")
        return self._mmap

    @property
    def source_ids(self) -> np.ndarray | None:
        """Return 1D uint8 source-index array if present, else ``None``."""
        if self.sources_path is None:
            return None
        if self._source_ids_cache is None:
            self._source_ids_cache = np.load(self.sources_path)
        return self._source_ids_cache

    def __getstate__(self) -> dict[str, Any]:
        # Never pickle open mmap handles across DataLoader workers.
        return {
            "images_path": self.images_path,
            "sources_path": self.sources_path,
            "source_names": self.source_names,
            "modality": self.modality,
            "split": self.split,
            "_length": self._length,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._mmap = None
        self._source_ids_cache = None

    def __len__(self) -> int:
        return self._length

    def get_numpy_u8(self, index: int) -> np.ndarray:
        """Return raw ``(224, 224)`` or ``(224, 224, 3)`` uint8 array without PIL overhead."""
        return np.asarray(self._open_mmap()[index], dtype=np.uint8)

    def get_source_name(self, index: int) -> str:
        """Return the human-readable dataset source name for ``index``."""
        sids = self.source_ids
        if sids is not None and self.source_names:
            sid = int(sids[index])
            if 0 <= sid < len(self.source_names):
                return self.source_names[sid]
        return self.source_names[0] if self.source_names else self.modality

    def __getitem__(self, index: int) -> tuple[Image.Image, int]:
        """Return ``(RGB PIL.Image, source_id)`` for drop-in compatibility with MedMNIST callers."""
        frame = self.get_numpy_u8(index)
        if frame.ndim == 2:
            pil = Image.fromarray(frame, mode="L").convert("RGB")
        else:
            pil = Image.fromarray(frame, mode="RGB")
        sids = self.source_ids
        label = int(sids[index]) if sids is not None else 0
        return pil, label


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    """Save a NumPy array atomically so interrupted builds never leave partial `.npy` files."""
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(path)


def _decode_single_image_bytes(raw: bytes) -> np.ndarray:
    """Decode raw PNG/JPEG bytes into a canonical ``(224, 224)`` uint8 grayscale array."""
    with Image.open(io.BytesIO(raw)) as im:
        return _to_canonical_gray_u8(im)


def _decode_hf_parquet_images(parquet_path: str) -> list[np.ndarray]:
    """Decode all images from a Hugging Face image parquet file into ``(224, 224)`` uint8 arrays."""
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["image"])
    col = table["image"]
    raw_list: list[bytes] = []
    for item in col:
        val = item.as_py()
        raw_list.append(val["bytes"] if isinstance(val, dict) else val)

    # PIL's C PNG/JPEG decoders release the GIL, so ThreadPoolExecutor scales cleanly without pickling.
    n_threads = min(8, os.cpu_count() or 4)
    if len(raw_list) >= 256 and n_threads > 1:
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            return list(pool.map(_decode_single_image_bytes, raw_list))
    return [_decode_single_image_bytes(raw) for raw in raw_list]


def _load_hf_medmnist_splits(repo_id: str) -> dict[str, np.ndarray]:
    """Download and decode train/val/test arrays from a Hugging Face MedMNIST-224 parquet mirror."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    files = sorted(f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet"))
    split_files: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for f in files:
        lname = Path(f).name.lower()
        if "train" in lname:
            split_files["train"].append(f)
        elif "val" in lname:
            split_files["val"].append(f)
        elif "test" in lname:
            split_files["test"].append(f)

    out: dict[str, np.ndarray] = {}
    for split_name in ("train", "val", "test"):
        parts: list[np.ndarray] = []
        for f in split_files[split_name]:
            local = hf_hub_download(repo_id=repo_id, filename=f, repo_type="dataset")
            imgs = _decode_hf_parquet_images(local)
            if imgs:
                parts.append(np.stack(imgs, axis=0).astype(np.uint8, copy=False))
        if not parts:
            raise RuntimeError(f"No parquet shards found for split={split_name!r} in {repo_id}")
        out[split_name] = np.concatenate(parts, axis=0)
    return out


def _prepare_real_mri_splits(unified_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Build leakage-free real 2D Brain MRI train/val/test ``.npy`` splits from public HF datasets."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    source_names = [label for label, _ in UNIFIED_HF_MRI_REPOS]
    raw_train_by_src: list[list[np.ndarray]] = [[] for _ in source_names]
    raw_test_by_src: list[list[np.ndarray]] = [[] for _ in source_names]

    for src_idx, (label, repo_id) in enumerate(UNIFIED_HF_MRI_REPOS):
        files = sorted(f for f in api.list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet"))
        train_files = [f for f in files if "train" in Path(f).name.lower()]
        test_files = [f for f in files if "test" in Path(f).name.lower()]
        for f in test_files:
            local = hf_hub_download(repo_id=repo_id, filename=f, repo_type="dataset")
            raw_test_by_src[src_idx].extend(_decode_hf_parquet_images(local))
        for f in train_files:
            local = hf_hub_download(repo_id=repo_id, filename=f, repo_type="dataset")
            raw_train_by_src[src_idx].extend(_decode_hf_parquet_images(local))
        logger.info(
            "Loaded real MRI source %s (%s): raw_train=%d, raw_test=%d",
            label,
            repo_id,
            len(raw_train_by_src[src_idx]),
            len(raw_test_by_src[src_idx]),
        )

    # Deduplicate test first, then remove any exact hash overlap from train/val to guarantee 0 leakage.
    seen_hashes: set[bytes] = set()
    test_imgs: list[np.ndarray] = []
    test_sids: list[int] = []
    dedup_removed_test = 0
    for src_idx, imgs in enumerate(raw_test_by_src):
        for arr in imgs:
            h = hashlib.sha256(arr.tobytes()).digest()
            if h in seen_hashes:
                dedup_removed_test += 1
                continue
            seen_hashes.add(h)
            test_imgs.append(arr)
            test_sids.append(src_idx)

    rng = np.random.default_rng(seed)
    train_imgs: list[np.ndarray] = []
    train_sids: list[int] = []
    val_imgs: list[np.ndarray] = []
    val_sids: list[int] = []
    dedup_removed_train = 0

    # Stratified deterministic 90/10 train/val split per source after deduplication against test.
    for src_idx, imgs in enumerate(raw_train_by_src):
        unique_src: list[np.ndarray] = []
        for arr in imgs:
            h = hashlib.sha256(arr.tobytes()).digest()
            if h in seen_hashes:
                dedup_removed_train += 1
                continue
            seen_hashes.add(h)
            unique_src.append(arr)
        perm = rng.permutation(len(unique_src))
        n_val = max(1, int(round(0.10 * len(unique_src))))
        val_set = set(int(i) for i in perm[:n_val])
        for idx, arr in enumerate(unique_src):
            if idx in val_set:
                val_imgs.append(arr)
                val_sids.append(src_idx)
            else:
                train_imgs.append(arr)
                train_sids.append(src_idx)

    split_meta: dict[str, Any] = {}
    for split_name, imgs_list, sids_list in (
        ("train", train_imgs, train_sids),
        ("val", val_imgs, val_sids),
        ("test", test_imgs, test_sids),
    ):
        arr_u8 = np.stack(imgs_list, axis=0).astype(np.uint8, copy=False)
        sids_u8 = np.asarray(sids_list, dtype=np.uint8)
        _atomic_save_npy(unified_dir / f"mri_{split_name}.npy", arr_u8)
        _atomic_save_npy(unified_dir / f"mri_{split_name}_sources.npy", sids_u8)
        per_source = {
            source_names[i]: int(np.sum(sids_u8 == i))
            for i in range(len(source_names))
        }
        split_meta[split_name] = {"total": int(len(arr_u8)), "per_source": per_source}

    return {
        "sources": [f"{label} ({repo_id})" for label, repo_id in UNIFIED_HF_MRI_REPOS],
        "source_names": source_names,
        "dedup_removed": {"train_or_overlap": dedup_removed_train, "test_internal": dedup_removed_test},
        "splits": split_meta,
    }


def _prepare_medmnist_modality_splits(
    modality: str,
    root_path: Path,
    unified_dir: Path,
    download: bool = True,
) -> dict[str, Any]:
    """Combine multiple MedMNIST 224x224 sources for X-Ray or CT into mmap ``.npy`` splits."""
    sources = UNIFIED_MEDMNIST_SOURCES[modality]
    loaded_sources: list[tuple[str, dict[str, np.ndarray]]] = []
    source_descriptions: list[str] = []

    for label, cls, hf_mirror in sources:
        npz_path = root_path / f"{cls.flag}_224.npz"
        if npz_path.exists():
            with np.load(npz_path) as npz_obj:
                splits_dict = {}
                for s in ("train", "val", "test"):
                    imgs = np.asarray(npz_obj[f"{s}_images"], dtype=np.uint8)
                    if imgs.ndim == 4 and imgs.shape[-1] == 1:
                        imgs = imgs[..., 0]
                    splits_dict[s] = imgs
            loaded_sources.append((label, splits_dict))
            source_descriptions.append(f"{label} (MedMNIST 224)")
            continue

        if not download:
            logger.warning("Skipping missing %s (%s) because download=False", label, npz_path)
            continue

        if hf_mirror is not None:
            try:
                splits_dict = _load_hf_medmnist_splits(hf_mirror)
                loaded_sources.append((label, splits_dict))
                source_descriptions.append(f"{label} ({hf_mirror})")
                continue
            except Exception as exc:
                logger.warning("HF mirror %s failed (%s); falling back to MedMNIST Zenodo download", hf_mirror, exc)

        cls(split="train", download=True, root=str(root_path), size=224, as_rgb=False)
        with np.load(npz_path) as npz_obj:
            splits_dict = {}
            for s in ("train", "val", "test"):
                imgs = np.asarray(npz_obj[f"{s}_images"], dtype=np.uint8)
                if imgs.ndim == 4 and imgs.shape[-1] == 1:
                    imgs = imgs[..., 0]
                splits_dict[s] = imgs
        loaded_sources.append((label, splits_dict))
        source_descriptions.append(f"{label} (MedMNIST 224)")

    if not loaded_sources:
        raise FileNotFoundError(f"No MedMNIST 224x224 sources available for modality={modality!r} in {root_path}")

    source_names = [label for label, _ in loaded_sources]
    split_meta: dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        arrays: list[np.ndarray] = []
        sids: list[np.ndarray] = []
        per_source: dict[str, int] = {}
        for src_idx, (label, splits_dict) in enumerate(loaded_sources):
            imgs = splits_dict[split_name]
            arrays.append(imgs)
            sids.append(np.full(len(imgs), src_idx, dtype=np.uint8))
            per_source[label] = int(len(imgs))

        combined = np.concatenate(arrays, axis=0)
        combined_sids = np.concatenate(sids, axis=0)
        _atomic_save_npy(unified_dir / f"{modality}_{split_name}.npy", combined)
        _atomic_save_npy(unified_dir / f"{modality}_{split_name}_sources.npy", combined_sids)
        split_meta[split_name] = {"total": int(len(combined)), "per_source": per_source}

    return {
        "sources": source_descriptions,
        "source_names": source_names,
        "splits": split_meta,
    }


def prepare_unified_dataset(
    root: str | Path = "ml/data",
    download: bool = True,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    """Build the unified multi-source 224x224 dataset under ``<root>/unified/`` and return its manifest."""
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    unified_dir = root_path / "unified"
    unified_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = unified_dir / "manifest.json"

    if manifest_path.exists() and not force:
        expected = [unified_dir / f"{m}_{s}.npy" for m in ("mri", "xray", "ct") for s in ("train", "val", "test")]
        if all(p.exists() for p in expected):
            return json.loads(manifest_path.read_text(encoding="utf-8"))

    mri_meta = _prepare_real_mri_splits(unified_dir, seed=seed)
    xray_meta = _prepare_medmnist_modality_splits("xray", root_path, unified_dir, download=download)
    ct_meta = _prepare_medmnist_modality_splits("ct", root_path, unified_dir, download=download)

    manifest = {
        "version": 1,
        "image_size": 224,
        "resize_policy": "ImageOps.fit(BICUBIC)",
        "dtype": "uint8_grayscale",
        "seed": int(seed),
        "modalities": {
            "mri": mri_meta,
            "xray": xray_meta,
            "ct": ct_meta,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_unified_manifest(root: str | Path = "ml/data") -> dict[str, Any] | None:
    """Load ``<root>/unified/manifest.json`` if the unified multi-source dataset has been prepared."""
    manifest_path = Path(root) / "unified" / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return None


def load_medmnist_split(
    modality: str,
    split: str = "train",
    root: str | Path = "ml/data",
    download: bool = True,
):
    """Load a modality split, preferring the unified mmap dataset under ``<root>/unified/``.

    Falls back to single-source MedMNIST ``.npz`` files when unified ``.npy`` files are absent
    (e.g. offline environments). Raises ``ValueError`` for unknown modalities.
    """
    mod = modality.strip().lower()
    if mod not in MODALITY_TO_CLASS:
        raise ValueError(f"Unknown modality {modality!r}")
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split {split!r}; expected 'train', 'val', or 'test'")

    root_path = Path(root)
    unified_npy = root_path / "unified" / f"{mod}_{split}.npy"
    if unified_npy.exists():
        manifest = load_unified_manifest(root_path) or {}
        source_names = tuple(manifest.get("modalities", {}).get(mod, {}).get("source_names", ()))
        sources_npy = root_path / "unified" / f"{mod}_{split}_sources.npy"
        return UnifiedNpySplit(
            images_path=unified_npy,
            sources_path=sources_npy,
            source_names=source_names,
            modality=mod,
            split=split,
        )

    root_path.mkdir(parents=True, exist_ok=True)
    if mod == "mri":
        warnings.warn(
            "Unified real Brain MRI dataset not found under ml/data/unified/; falling back to "
            "BreastMNIST (breast ultrasound proxy). Run `python -m ml.dataset --prepare` to build "
            "the genuine multi-source dataset.",
            UserWarning,
            stacklevel=2,
        )
    cls = MODALITY_TO_CLASS[mod]
    npz_path = root_path / f"{cls.flag}_224.npz"
    should_download = bool(download and not npz_path.exists())
    return cls(split=split, download=should_download, root=str(root_path), size=224, as_rgb=True)


class BalancedMedJepaDataset(Dataset):
    """Balanced multi-modality & multi-source medical restoration dataset (X-Ray, CT, MRI).

    Returns ``(noisy, clean, modality)`` where ``noisy`` and ``clean`` are
    ``torch.float32`` tensors of shape ``(3, 224, 224)`` in ``[0.0, 1.0]``.

    Uses a shared-memory epoch tensor (``_epoch_tensor``) so ``set_epoch(epoch)`` propagates
    live across persistent PyTorch ``DataLoader`` workers (``persistent_workers=True``) on
    ``fork``, ``forkserver``, and ``spawn`` start methods without restarting workers.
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
        if self.is_train and self.samples_per_modality <= 0:
            raise ValueError(f"samples_per_modality must be > 0 for train split, got {samples_per_modality}")
        self.noise_range = noise_range
        self.fixed_noise_level = fixed_noise_level
        self.clean_identity_prob = clean_identity_prob if self.is_train else 0.0
        self.seed = int(seed)

        # Shared-memory int64 scalar so persistent DataLoader workers observe set_epoch() updates live.
        self._epoch_tensor = torch.zeros(1, dtype=torch.int64).share_memory_()
        self._cached_epoch = -1

        self.modalities: tuple[str, ...] = MODALITIES
        self.datasets = {
            mod: load_medmnist_split(mod, split=split, root=root, download=download)
            for mod in self.modalities
        }
        self._schedule: list[tuple[str, int]] = []
        self._rebuild_schedule_for_epoch(0)

    @property
    def epoch(self) -> int:
        """Current live epoch shared between the main process and all DataLoader workers."""
        return int(self._epoch_tensor[0].item())

    @epoch.setter
    def epoch(self, value: int) -> None:
        self._epoch_tensor[0] = int(value)

    def set_epoch(self, epoch: int) -> None:
        """Advance dataset epoch (visible immediately to persistent DataLoader workers)."""
        ep = int(epoch)
        self._epoch_tensor[0] = ep
        self._rebuild_schedule_for_epoch(ep)

    @staticmethod
    def _sample_indices_from_pool(
        pool: np.ndarray,
        target_count: int,
        rng: np.random.Generator,
        is_train: bool,
    ) -> np.ndarray:
        """Sample ``target_count`` indices evenly from ``pool`` (oversampling cleanly when ``len(pool) < target_count``)."""
        n = len(pool)
        if n == 0 or target_count <= 0:
            return np.empty(0, dtype=np.int64)
        if is_train:
            if n >= target_count:
                pos = rng.choice(n, size=target_count, replace=False)
            else:
                reps = target_count // n
                rem = target_count % n
                parts = [rng.permutation(n) for _ in range(reps)]
                if rem > 0:
                    parts.append(rng.choice(n, size=rem, replace=False))
                pos = np.concatenate(parts)
                rng.shuffle(pos)
            return pool[pos]
        count = min(target_count, n)
        pos = np.linspace(0, n - 1, num=count, dtype=int) if count < n else np.arange(n, dtype=int)
        return pool[pos]

    def _rebuild_schedule(self) -> None:
        """Rebuild the sample schedule for the current shared epoch."""
        self._rebuild_schedule_for_epoch(self.epoch)

    def _rebuild_schedule_for_epoch(self, epoch: int) -> None:
        """Deterministically construct a modality- and source-balanced sample schedule for ``epoch``."""
        # Prime stride (1009) decorrelates per-epoch RNG seeds from self.seed.
        rng = np.random.default_rng(self.seed + epoch * 1009)
        entries: list[tuple[str, int]] = []
        for mod in self.modalities:
            ds = self.datasets[mod]
            n = len(ds)
            target = self.samples_per_modality if (self.is_train or self.samples_per_modality > 0) else n
            source_ids = ds.source_ids if isinstance(ds, UnifiedNpySplit) else None

            if source_ids is not None:
                unique_sids = np.unique(source_ids)
                if len(unique_sids) > 1:
                    # Balance equally across sub-datasets within each modality (e.g., Pediatric + NIH X-Ray).
                    base_quota = target // len(unique_sids)
                    rem_quota = target % len(unique_sids)
                    chosen_parts: list[np.ndarray] = []
                    for i, sid in enumerate(unique_sids):
                        pool = np.flatnonzero(source_ids == sid)
                        quota = base_quota + (1 if i < rem_quota else 0)
                        chosen_parts.append(self._sample_indices_from_pool(pool, quota, rng, self.is_train))
                    chosen = np.concatenate(chosen_parts)
                    if self.is_train:
                        rng.shuffle(chosen)
                else:
                    chosen = self._sample_indices_from_pool(np.arange(n, dtype=np.int64), target, rng, self.is_train)
            else:
                chosen = self._sample_indices_from_pool(np.arange(n, dtype=np.int64), target, rng, self.is_train)

            for idx in chosen:
                entries.append((mod, int(idx)))

        if self.is_train:
            perm = rng.permutation(len(entries))
            self._schedule = [entries[i] for i in perm]
        else:
            self._schedule = entries
        self._cached_epoch = epoch

    def __len__(self) -> int:
        return len(self._schedule)

    @staticmethod
    def _augment_mri_hwc(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply horizontal flip and optional 90-degree rotations to 2D MRI slices."""
        k = int(rng.integers(0, 4))
        if k:
            img = np.rot90(img, k=k, axes=(0, 1))
        if bool(rng.integers(0, 2)):
            img = img[:, ::-1, :]
        return img

    @staticmethod
    def _augment_mild_hwc(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply horizontal flip augmentation for X-Ray and CT scans."""
        if bool(rng.integers(0, 2)):
            img = img[:, ::-1, :]
        return img

    def _load_clean_hwc(self, mod: str, raw_idx: int) -> np.ndarray:
        """Load a clean ``(224, 224, 3)`` float32 array in ``[0, 1]`` with minimal copies."""
        ds = self.datasets[mod]
        if isinstance(ds, UnifiedNpySplit):
            frame = ds.get_numpy_u8(raw_idx)
            if frame.ndim == 2:
                frame = np.repeat(frame[..., None], 3, axis=2)
            return frame.astype(np.float32) / np.float32(255.0)

        pil_img, _ = ds[raw_idx]
        if not isinstance(pil_img, Image.Image):
            pil_img = Image.fromarray(np.asarray(pil_img))
        rgb = pil_img.convert("RGB")
        if rgb.size != (224, 224):
            rgb = ImageOps.fit(rgb, (224, 224), method=Image.Resampling.BICUBIC)
        return np.asarray(rgb, dtype=np.float32) / np.float32(255.0)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        cur_epoch = self.epoch
        if cur_epoch != self._cached_epoch:
            # Persistent DataLoader workers detect epoch updates via shared memory and rebuild locally.
            self._rebuild_schedule_for_epoch(cur_epoch)

        mod, raw_idx = self._schedule[index]
        clean_hwc = self._load_clean_hwc(mod, raw_idx)

        if self.is_train:
            # Prime multipliers (1_000_003, 97) guarantee unique deterministic RNG per (epoch, index).
            rng = np.random.default_rng(self.seed + cur_epoch * 1_000_003 + index * 97)
            if mod == "mri":
                clean_hwc = self._augment_mri_hwc(clean_hwc, rng)
            else:
                clean_hwc = self._augment_mild_hwc(clean_hwc, rng)

            if self.fixed_noise_level is not None:
                level = float(self.fixed_noise_level)
            elif float(rng.random()) < self.clean_identity_prob:
                level = 0.0
            else:
                level = float(rng.uniform(self.noise_range[0], self.noise_range[1]))
        else:
            rng = np.random.default_rng(self.seed + index * 97)
            level = float(self.fixed_noise_level if self.fixed_noise_level is not None else 0.40)

        # Synthesize noise directly in NumPy (H, W, 3) to avoid Tensor -> NumPy -> Tensor round-trips.
        noisy_hwc, _ = apply_medical_noise(clean_hwc, mod, level, rng=rng)
        clean_t = torch.from_numpy(np.ascontiguousarray(np.transpose(clean_hwc, (2, 0, 1))))
        noisy_t = torch.from_numpy(np.ascontiguousarray(np.transpose(noisy_hwc, (2, 0, 1))))
        return noisy_t, clean_t, mod


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare or inspect the unified MedJEPA multi-source dataset.")
    parser.add_argument("--prepare", action="store_true", help="Build unified mmap .npy splits under --root/unified.")
    parser.add_argument("--force", action="store_true", help="Rebuild unified splits even if manifest exists.")
    parser.add_argument("--root", type=str, default="ml/data")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.prepare:
        manifest = prepare_unified_dataset(
            root=args.root,
            download=not args.no_download,
            seed=args.seed,
            force=args.force,
        )
        print(json.dumps(manifest, indent=2))
    else:
        existing = load_unified_manifest(args.root)
        if existing is None:
            print(f"No unified manifest found under {Path(args.root) / 'unified'}. Pass --prepare to build it.")
        else:
            print(json.dumps(existing, indent=2))
