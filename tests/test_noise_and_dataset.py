"""Tests for physical medical noise injection and balanced MedMNIST dataset."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from ml.dataset import BalancedMedJepaDataset, _pil_to_tensor_rgb, load_medmnist_split
from ml.noise import apply_medical_noise


@pytest.mark.parametrize(
    ("modality", "expected_noise_type"),
    [
        ("mri", "rician"),
        ("xray", "poisson_gaussian"),
        ("ct", "poisson_gaussian_motion"),
        (" MRI ", "rician"),
        ("XRay", "poisson_gaussian"),
        ("CT", "poisson_gaussian_motion"),
    ],
)
def test_apply_medical_noise_tensor_and_ndarray_contracts(
    modality: str, expected_noise_type: str
) -> None:
    base = np.linspace(0.1, 0.9, 224 * 224, dtype=np.float32).reshape(224, 224)
    clean_np = np.stack([base, base, base], axis=-1).astype(np.float32)
    clean_t = torch.from_numpy(np.transpose(clean_np, (2, 0, 1)).copy())

    noisy_t, ntype_t = apply_medical_noise(clean_t, modality, noise_level=0.4, rng=123)
    assert isinstance(noisy_t, torch.Tensor)
    assert noisy_t.shape == (3, 224, 224)
    assert noisy_t.dtype == torch.float32
    assert ntype_t == expected_noise_type
    assert float(noisy_t.min()) >= 0.0
    assert float(noisy_t.max()) <= 1.0
    assert torch.mean(torch.abs(noisy_t - clean_t)).item() > 0.0

    noisy_np, ntype_np = apply_medical_noise(clean_np, modality, noise_level=0.4, rng=123)
    assert isinstance(noisy_np, np.ndarray)
    assert noisy_np.shape == (224, 224, 3)
    assert noisy_np.dtype == np.float32
    assert ntype_np == expected_noise_type
    assert float(noisy_np.min()) >= 0.0
    assert float(noisy_np.max()) <= 1.0
    assert float(np.mean(np.abs(noisy_np - clean_np))) > 0.0


@pytest.mark.parametrize("bad_modality", ["ultrasound", "", "pet", "unknown"])
def test_apply_medical_noise_invalid_modality_raises(bad_modality: str) -> None:
    clean_np = np.full((32, 32, 3), 0.5, dtype=np.float32)
    with pytest.raises(ValueError, match="Unsupported modality"):
        apply_medical_noise(clean_np, bad_modality, noise_level=0.3)


@pytest.mark.parametrize("noise_level", [0.0, -0.25])
def test_apply_medical_noise_zero_or_negative_returns_none_and_clone(noise_level: float) -> None:
    clean_np = np.full((64, 64, 3), 0.4, dtype=np.float32)
    noisy_np, ntype_np = apply_medical_noise(clean_np, "xray", noise_level=noise_level)
    assert ntype_np == "none"
    assert isinstance(noisy_np, np.ndarray)
    assert noisy_np is not clean_np
    assert np.allclose(noisy_np, clean_np)

    clean_t = torch.full((3, 64, 64), 0.4, dtype=torch.float32)
    noisy_t, ntype_t = apply_medical_noise(clean_t, "mri", noise_level=noise_level)
    assert ntype_t == "none"
    assert isinstance(noisy_t, torch.Tensor)
    assert noisy_t is not clean_t
    assert torch.allclose(noisy_t, clean_t)


def test_apply_medical_noise_clamps_high_noise_and_out_of_range_inputs() -> None:
    clean_np = np.full((64, 64, 3), 1.5, dtype=np.float32)
    clean_np[:32] = -0.5
    noisy_high, ntype_high = apply_medical_noise(clean_np, "ct", noise_level=2.5, rng=99)
    noisy_max, ntype_max = apply_medical_noise(clean_np, "ct", noise_level=1.0, rng=99)
    assert ntype_high == "poisson_gaussian_motion"
    assert ntype_max == "poisson_gaussian_motion"
    assert float(noisy_high.min()) >= 0.0
    assert float(noisy_high.max()) <= 1.0
    assert np.array_equal(noisy_high, noisy_max)

    # Regression I4: CT noise_type omits motion blur label when 0 < noise_level < 0.25
    mid = np.full((64, 64, 3), 0.5, dtype=np.float32)
    _, ntype_low_ct = apply_medical_noise(mid, "ct", noise_level=0.15, rng=11)
    _, ntype_mid_ct = apply_medical_noise(mid, "ct", noise_level=0.25, rng=11)
    assert ntype_low_ct == "poisson_gaussian"
    assert ntype_mid_ct == "poisson_gaussian_motion"


def test_apply_medical_noise_deterministic_seeding() -> None:
    clean_np = np.full((128, 128, 3), 0.5, dtype=np.float32)
    clean_t = torch.full((3, 128, 128), 0.5, dtype=torch.float32)

    for modality in ("mri", "xray", "ct"):
        a1, t1 = apply_medical_noise(clean_np, modality, 0.45, rng=np.random.default_rng(777))
        a2, t2 = apply_medical_noise(clean_np, modality, 0.45, rng=np.random.default_rng(777))
        a3, _ = apply_medical_noise(clean_np, modality, 0.45, rng=np.random.default_rng(778))
        assert t1 == t2
        assert np.array_equal(a1, a2)
        assert not np.allclose(a1, a3)

        g1 = torch.Generator().manual_seed(555)
        g2 = torch.Generator().manual_seed(555)
        x1, _ = apply_medical_noise(clean_t, modality, 0.45, rng=g1)
        x2, _ = apply_medical_noise(clean_t, modality, 0.45, rng=g2)
        assert torch.equal(x1, x2)


def test_apply_medical_noise_severity_increases_distortion() -> None:
    rng_img = np.random.default_rng(1)
    clean = np.clip(rng_img.uniform(0.2, 0.8, (128, 128, 3)).astype(np.float32), 0.0, 1.0)
    for modality in ("mri", "xray", "ct"):
        low_noisy, _ = apply_medical_noise(clean, modality, 0.1, rng=42)
        high_noisy, _ = apply_medical_noise(clean, modality, 0.8, rng=42)
        low_mse = float(np.mean((low_noisy - clean) ** 2))
        high_mse = float(np.mean((high_noisy - clean) ** 2))
        assert high_mse > low_mse, f"Expected higher MSE for {modality} at noise_level=0.8"


def test_pil_to_tensor_rgb_and_invalid_dataset_modality() -> None:
    gray = Image.fromarray(np.full((64, 96), 128, dtype=np.uint8), mode="L")
    tensor = _pil_to_tensor_rgb(gray)
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0

    with pytest.raises(ValueError, match="Unknown modality"):
        load_medmnist_split("ultrasound", download=False)


def test_balanced_medjepa_dataset_with_mocked_medmnist(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeMedMNIST:
        def __init__(self, count: int, fill: int) -> None:
            self._count = count
            self._fill = fill

        def __len__(self) -> int:
            return self._count

        def __getitem__(self, idx: int) -> tuple[Image.Image, int]:
            arr = np.full((224, 224, 3), (self._fill + idx * 5) % 255, dtype=np.uint8)
            return Image.fromarray(arr, mode="RGB"), 0

    fake_splits = {
        "xray": _FakeMedMNIST(8, 50),
        "ct": _FakeMedMNIST(10, 100),
        "mri": _FakeMedMNIST(3, 150),  # smaller than samples_per_modality -> exercises oversampling
    }

    monkeypatch.setattr(
        "ml.dataset.load_medmnist_split",
        lambda modality, split="train", root="ml/data", download=True: fake_splits[modality],
    )

    ds = BalancedMedJepaDataset(
        split="train",
        samples_per_modality=6,
        download=False,
        clean_identity_prob=0.0,
        seed=11,
    )
    assert len(ds) == 18

    counts = {"xray": 0, "ct": 0, "mri": 0}
    ep0_noisy = []
    for i in range(len(ds)):
        noisy, clean, mod = ds[i]
        counts[mod] += 1
        ep0_noisy.append(noisy)
        assert noisy.shape == (3, 224, 224)
        assert clean.shape == (3, 224, 224)
        assert noisy.dtype == torch.float32
        assert clean.dtype == torch.float32
        assert 0.0 <= float(noisy.min()) <= float(noisy.max()) <= 1.0
        assert 0.0 <= float(clean.min()) <= float(clean.max()) <= 1.0
        assert torch.mean(torch.abs(noisy - clean)).item() > 0.0

    assert counts == {"xray": 6, "ct": 6, "mri": 6}

    # Regression B2: set_epoch() updates shared epoch tensor and produces distinct epoch samples
    ds.set_epoch(1)
    assert int(ds._epoch_tensor.item()) == 1
    ep1_noisy = [ds[i][0] for i in range(len(ds))]
    assert any(not torch.allclose(a, b) for a, b in zip(ep0_noisy, ep1_noisy))
