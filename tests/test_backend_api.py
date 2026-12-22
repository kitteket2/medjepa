"""Black-box FastAPI TestClient acceptance tests for MedJEPA HTTP endpoints."""

from __future__ import annotations

import base64
import json
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import create_app
from backend.orchestrator import VRAMOrchestrator
from backend.presets import PresetStore
from tests.conftest import decode_data_url_to_pil, image_to_bytes, make_dummy_report


def _reject_non_json_constant(val: str) -> Any:
    """Reject NaN/Infinity/-Infinity during strict JSON decoding."""
    raise ValueError(f"Non-standard JSON constant found: {val}")


class _StubEnhancer:
    """Lightweight Stage 1 enhancer double for black-box HTTP API tests."""

    def __init__(self, checkpoint_path: str) -> None:
        self.checkpoint_path = checkpoint_path
        self.loaded = False

    def load(self, device: str = "cuda") -> None:
        _ = device
        self.loaded = True

    def enhance(self, image: Image.Image, modality: str = "xray") -> Image.Image:
        _ = modality
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
        # Mild smoothing / slight contrast adjustment to simulate restoration
        smoothed = np.clip(arr * 0.98 + 2.0, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(smoothed, mode="RGB")

    def unload(self) -> None:
        self.loaded = False


class _StubLlamaClient:
    """Lightweight Stage 2 MedGemma double recording calls without launching llama-server."""

    def __init__(self) -> None:
        self.is_running = False
        self.calls: list[dict[str, Any]] = []

    async def stop(self) -> float:
        self.is_running = False
        return 1.0

    async def run_stage2(
        self,
        *,
        enhanced_data_url: str,
        noisy_data_url: str,
        modality: str,
        compare_noisy: bool,
        clinical_context: str,
        noise_level: float,
        noise_type: str,
        vram_sample_cb=None,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "enhanced_data_url": enhanced_data_url,
                "noisy_data_url": noisy_data_url,
                "modality": modality,
                "compare_noisy": compare_noisy,
                "clinical_context": clinical_context,
                "noise_level": noise_level,
                "noise_type": noise_type,
            }
        )
        peak_mb = vram_sample_cb() if vram_sample_cb is not None else 6200.0
        return {
            "report_enhanced": make_dummy_report("enhanced"),
            "report_noisy": make_dummy_report("noisy") if compare_noisy else None,
            "comparison_summary": (
                f"Enhanced {modality} scan improved clarity over {noise_type} baseline."
                if compare_noisy
                else None
            ),
            "stage2_start_ms": 12.5,
            "stage2_infer_ms": 45.0,
            "stage2_stop_ms": 3.5,
            "peak_stage2_mb": peak_mb,
        }


def _build_mocked_client(
    temp_backend_env: dict[str, Any],
    *,
    gpu_available: bool = True,
) -> tuple[TestClient, _StubLlamaClient]:
    """Build a FastAPI TestClient wired to mocked Stage 1/Stage 2 doubles."""
    settings = temp_backend_env["settings"]
    llama = _StubLlamaClient()
    orch = VRAMOrchestrator(
        settings,
        enhancer_factory=lambda ckpt: _StubEnhancer(ckpt),
        llama_client=llama,  # type: ignore[arg-type]
        vram_query_fn=lambda: {
            "gpu_available": gpu_available,
            "gpu_name": "NVIDIA GeForce RTX 3070 Laptop GPU" if gpu_available else None,
            "vram_total_mb": 8192.0 if gpu_available else None,
            "vram_free_mb": 7372.0 if gpu_available else None,
            "vram_used_mb": 820.0 if gpu_available else None,
        },
    )
    app = create_app(
        settings=settings,
        orchestrator=orch,
        preset_store=PresetStore(settings.demo_samples_path),
    )
    return TestClient(app), llama


def test_health_ok_and_degraded(temp_backend_env: dict[str, Any]) -> None:
    client, _ = _build_mocked_client(temp_backend_env)
    with client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["active_stage"] == "idle"
        assert body["gpu_available"] is True
        assert body["ijepa_checkpoint_ready"] is True
        assert body["medgemma_weights_ready"] is True
        assert "not a certified medical device" in body["disclaimer"].lower()

        # Remove checkpoint -> degraded, never crashes
        temp_backend_env["ckpt_path"].unlink()
        degraded_resp = client.get("/api/health")
        assert degraded_resp.status_code == 200
        degraded = degraded_resp.json()
        assert degraded["status"] == "degraded"
        assert degraded["ijepa_checkpoint_ready"] is False
        assert degraded["medgemma_weights_ready"] is True

        # Restore checkpoint, remove MedGemma model -> degraded
        temp_backend_env["ckpt_path"].write_bytes(b"stub-checkpoint")
        temp_backend_env["model_path"].unlink()
        degraded_mg = client.get("/api/health").json()
        assert degraded_mg["status"] == "degraded"
        assert degraded_mg["medgemma_weights_ready"] is False

        # Restore MedGemma model, point llama_server_bin to missing binary -> degraded (I5)
        temp_backend_env["model_path"].write_bytes(b"GGUF" + b"\x00" * 64)
        temp_backend_env["settings"].llama_server_bin = "/nonexistent/llama-server"
        degraded_bin = client.get("/api/health").json()
        assert degraded_bin["status"] == "degraded"

    # GPU unavailable -> degraded (I5)
    temp_backend_env["settings"].llama_server_bin = str(temp_backend_env["ckpt_path"])
    no_gpu_client, _ = _build_mocked_client(temp_backend_env, gpu_available=False)
    with no_gpu_client:
        no_gpu_health = no_gpu_client.get("/api/health").json()
        assert no_gpu_health["status"] == "degraded"
        assert no_gpu_health["gpu_available"] is False


def test_presets_list_and_image_endpoints(temp_backend_env: dict[str, Any]) -> None:
    client, _ = _build_mocked_client(temp_backend_env)
    with client:
        resp = client.get("/api/presets")
        assert resp.status_code == 200
        presets = resp.json()["presets"]
        assert len(presets) >= 3
        assert {p["modality"] for p in presets} >= {"mri", "xray", "ct"}

        first = presets[0]
        assert first["preview_data_url"].startswith("data:image/png;base64,")
        img_resp = client.get(first["image_url"])
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"].startswith("image/png")

        missing_resp = client.get("/api/presets/nonexistent_scan/image")
        assert missing_resp.status_code == 404
        assert missing_resp.json()["code"] == "PRESET_NOT_FOUND"


def test_analyze_validation_errors(temp_backend_env: dict[str, Any], sample_png_bytes: bytes) -> None:
    client, _ = _build_mocked_client(temp_backend_env)
    with client:
        # 0 sources
        r0 = client.post("/api/analyze", data={"modality": "xray"})
        assert r0.status_code == 400
        assert r0.json()["code"] == "INVALID_INPUT"

        # Empty string normalization for preset_id / image_base64 / empty filename
        r_empty = client.post(
            "/api/analyze",
            data={"preset_id": "   ", "image_base64": "", "modality": "xray"},
            files={"file": ("", b"", "application/octet-stream")},
        )
        assert r_empty.status_code == 400
        assert r_empty.json()["code"] == "INVALID_INPUT"

        # >1 sources (preset_id + file)
        r_multi = client.post(
            "/api/analyze",
            data={"preset_id": "xray_sample_1", "modality": "xray"},
            files={"file": ("scan.png", sample_png_bytes, "image/png")},
        )
        assert r_multi.status_code == 400
        assert r_multi.json()["code"] == "INVALID_INPUT"

        # >1 sources (preset_id + image_base64)
        b64 = base64.b64encode(sample_png_bytes).decode("ascii")
        r_multi2 = client.post(
            "/api/analyze",
            data={"preset_id": "xray_sample_1", "image_base64": b64},
        )
        assert r_multi2.status_code == 400
        assert r_multi2.json()["code"] == "INVALID_INPUT"

        # noise_level < 0 or > 1 -> 422
        for bad_level in ("-0.1", "1.05"):
            r_lvl = client.post(
                "/api/analyze",
                data={"preset_id": "xray_sample_1", "noise_level": bad_level},
            )
            assert r_lvl.status_code == 422
            assert r_lvl.json()["code"] == "VALIDATION_ERROR"

        # Unknown preset_id -> 404
        r_404 = client.post(
            "/api/analyze",
            data={"preset_id": "unknown_preset", "modality": "ct"},
        )
        assert r_404.status_code == 404
        assert r_404.json()["code"] == "PRESET_NOT_FOUND"

        # Corrupt image upload -> 400
        r_corrupt = client.post(
            "/api/analyze",
            data={"modality": "mri"},
            files={"file": ("broken.png", b"not-an-image", "image/png")},
        )
        assert r_corrupt.status_code == 400
        assert r_corrupt.json()["code"] == "INVALID_INPUT"

        # Missing model weights -> 503 MODEL_NOT_READY
        temp_backend_env["ckpt_path"].unlink()
        r_503 = client.post("/api/analyze", data={"preset_id": "xray_sample_1"})
        assert r_503.status_code == 503
        assert r_503.json()["code"] == "MODEL_NOT_READY"


@pytest.mark.parametrize(
    ("data_override", "expected_compare"),
    [
        ({"apply_synthetic_noise": "true", "noise_level": "0.0", "compare_noisy": "true"}, True),
        ({"apply_synthetic_noise": "false", "noise_level": "0.45", "compare_noisy": "false"}, False),
    ],
)
def test_analyze_no_noise_and_compare_noisy_toggle(
    temp_backend_env: dict[str, Any],
    data_override: dict[str, str],
    expected_compare: bool,
) -> None:
    client, llama = _build_mocked_client(temp_backend_env)
    with client:
        payload = {"preset_id": "mri_sample_1", "modality": "mri", **data_override}
        resp = client.post("/api/analyze", data=payload)
        assert resp.status_code == 200

        # Ensure strict JSON serialization (no NaN/Inf)
        body = json.loads(resp.text, parse_constant=_reject_non_json_constant)
        assert body["noise_applied"] is False
        assert body["noise_level"] == 0.0
        assert body["noise_type"] == "none"
        assert body["images"]["reference_clean_base64"] is None
        for k in (
            "psnr_noisy_db",
            "psnr_enhanced_db",
            "psnr_gain_db",
            "ssim_noisy",
            "ssim_enhanced",
            "ssim_gain",
        ):
            assert body["metrics"][k] is None
        assert isinstance(body["metrics"]["laplacian_var_noisy"], float)
        assert isinstance(body["metrics"]["laplacian_var_enhanced"], float)

        assert body["report_enhanced"]["summary"]
        if expected_compare:
            assert body["report_noisy"] is not None
            assert body["comparison_summary"]
        else:
            assert body["report_noisy"] is None
            assert body["comparison_summary"] is None
        assert llama.calls[-1]["compare_noisy"] is expected_compare


@pytest.mark.parametrize("mode", ["L", "RGBA", "I;16"])
def test_analyze_converts_arbitrary_non224_uploads_to_224_rgb(
    temp_backend_env: dict[str, Any],
    mode: str,
) -> None:
    client, _ = _build_mocked_client(temp_backend_env)

    if mode == "I;16":
        arr16 = np.linspace(100, 4000, 120 * 180, dtype=np.uint16).reshape(120, 180)
        img = Image.frombytes("I;16", (arr16.shape[1], arr16.shape[0]), arr16.astype("<u2").tobytes())
    elif mode == "RGBA":
        arr_rgba = np.full((150, 260, 4), 140, dtype=np.uint8)
        arr_rgba[..., 3] = 255
        img = Image.fromarray(arr_rgba, mode="RGBA")
    else:
        arr_l = np.linspace(20, 220, 160 * 300, dtype=np.uint8).reshape(160, 300)
        img = Image.fromarray(arr_l, mode="L")

    raw_bytes = image_to_bytes(img, fmt="PNG")

    with client:
        resp = client.post(
            "/api/analyze",
            data={
                "modality": "ct",
                "apply_synthetic_noise": "true",
                "noise_level": "0.35",
                "compare_noisy": "true",
            },
            files={"file": (f"scan_{mode}.png", raw_bytes, "image/png")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["noise_applied"] is True
        assert body["noise_type"] == "poisson_gaussian_motion"
        for img_key in ("reference_clean_base64", "noisy_input_base64", "enhanced_base64"):
            decoded = decode_data_url_to_pil(body["images"][img_key])
            assert decoded.size == (224, 224)
            assert decoded.mode == "RGB"


def test_analyze_accepts_data_uri_image_base64(
    temp_backend_env: dict[str, Any], sample_png_bytes: bytes
) -> None:
    client, _ = _build_mocked_client(temp_backend_env)
    data_uri = "data:image/png;base64," + base64.b64encode(sample_png_bytes).decode("ascii")
    with client:
        resp = client.post(
            "/api/analyze",
            data={"image_base64": data_uri, "modality": "xray", "compare_noisy": "false"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["modality"] == "xray"
        assert body["noise_type"] == "poisson_gaussian"
        assert body["report_noisy"] is None


def test_analyze_add_synthetic_noise_override_and_validation(
    temp_backend_env: dict[str, Any],
) -> None:
    client, _ = _build_mocked_client(temp_backend_env)
    with client:
        # add_synthetic_noise=0.45 overrides apply_synthetic_noise=false and noise_level=0.1
        resp_pos = client.post(
            "/api/analyze",
            data={
                "preset_id": "mri_sample_1",
                "modality": "mri",
                "apply_synthetic_noise": "false",
                "noise_level": "0.1",
                "add_synthetic_noise": "0.45",
            },
        )
        assert resp_pos.status_code == 200
        body_pos = resp_pos.json()
        assert body_pos["noise_applied"] is True
        assert body_pos["noise_level"] == pytest.approx(0.45)
        assert body_pos["noise_type"] == "rician"

        # add_synthetic_noise=0.0 overrides apply_synthetic_noise=true and noise_level=0.6
        resp_zero = client.post(
            "/api/analyze",
            data={
                "preset_id": "xray_sample_1",
                "modality": "xray",
                "apply_synthetic_noise": "true",
                "noise_level": "0.6",
                "add_synthetic_noise": "0.0",
            },
        )
        assert resp_zero.status_code == 200
        body_zero = resp_zero.json()
        assert body_zero["noise_applied"] is False
        assert body_zero["noise_level"] == 0.0
        assert body_zero["noise_type"] == "none"
        assert body_zero["images"]["reference_clean_base64"] is None
        assert body_zero["metrics"]["psnr_noisy_db"] is None
        assert body_zero["metrics"]["ssim_noisy"] is None

        # Out-of-range add_synthetic_noise -> 422 VALIDATION_ERROR
        for bad_val in ("1.5", "-0.2"):
            resp_bad = client.post(
                "/api/analyze",
                data={"preset_id": "xray_sample_1", "add_synthetic_noise": bad_val},
            )
            assert resp_bad.status_code == 422
            assert resp_bad.json()["code"] == "VALIDATION_ERROR"


@pytest.mark.parametrize(
    ("source_kind", "source_val", "expected_modality", "expected_noise_type"),
    [
        ("preset", "mri_sample_1", "mri", "rician"),
        ("preset", "ct_sample_1", "ct", "poisson_gaussian_motion"),
        ("file", "brain_mri_slice.png", "mri", "rician"),
        ("file", "abdominal_ct_01.png", "ct", "poisson_gaussian_motion"),
        ("file", "unknown_scan.png", "xray", "poisson_gaussian"),
    ],
)
def test_analyze_modality_auto_resolution(
    temp_backend_env: dict[str, Any],
    sample_png_bytes: bytes,
    source_kind: str,
    source_val: str,
    expected_modality: str,
    expected_noise_type: str,
) -> None:
    client, _ = _build_mocked_client(temp_backend_env)
    with client:
        data: dict[str, str] = {"modality": "auto", "add_synthetic_noise": "0.35"}
        files = None
        if source_kind == "preset":
            data["preset_id"] = source_val
        else:
            files = {"file": (source_val, sample_png_bytes, "image/png")}

        resp = client.post("/api/analyze", data=data, files=files)
        assert resp.status_code == 200
        body = resp.json()
        assert body["modality"] == expected_modality
        assert body["noise_type"] == expected_noise_type


def test_analyze_rejects_oversized_upload_and_decompression_bomb(
    temp_backend_env: dict[str, Any],
    sample_png_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression probe for B16: oversized uploads and DecompressionBombError return HTTP 400."""
    # 1. Oversized file upload & image_base64 (> max_upload_bytes) -> 400 INVALID_INPUT
    temp_backend_env["settings"].max_upload_bytes = 256
    client, _ = _build_mocked_client(temp_backend_env)
    with client:
        r_big_file = client.post(
            "/api/analyze",
            data={"modality": "xray"},
            files={"file": ("big.png", sample_png_bytes, "image/png")},
        )
        assert r_big_file.status_code == 400
        assert r_big_file.json()["code"] == "INVALID_INPUT"

        big_b64 = base64.b64encode(sample_png_bytes).decode("ascii")
        r_big_b64 = client.post(
            "/api/analyze",
            data={"modality": "xray", "image_base64": big_b64},
        )
        assert r_big_b64.status_code == 400
        assert r_big_b64.json()["code"] == "INVALID_INPUT"

    # 2. DecompressionBombError -> 400 INVALID_INPUT (not 500)
    temp_backend_env["settings"].max_upload_bytes = 15 * 1024 * 1024
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    client2, _ = _build_mocked_client(temp_backend_env)
    with client2:
        r_bomb = client2.post(
            "/api/analyze",
            data={"modality": "xray"},
            files={"file": ("bomb.png", sample_png_bytes, "image/png")},
        )
        assert r_bomb.status_code == 400
        assert r_bomb.json()["code"] == "INVALID_INPUT"
