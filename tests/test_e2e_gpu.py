"""Real-GPU end-to-end tests across MRI, X-Ray, and CT on the 8 GB RTX 3070."""

from __future__ import annotations

import pytest
import torch
from fastapi.testclient import TestClient

from tests.conftest import decode_data_url_to_pil

VRAM_LIMIT_MIB = 8192.0
VRAM_RELEASE_TOLERANCE_MIB = 250.0
_EMPTY_REPORT_MARKER = "Model returned an empty response."
_FALLBACK_CONFIDENCE_MARKER = "Fallback parser extracted prose"


@pytest.mark.gpu_e2e
def test_real_gpu_e2e_all_modalities() -> None:
    """Verify full sequential Stage 1 -> unload -> Stage 2 -> stop across MRI, X-Ray, and CT on GPU."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is required for gpu_e2e tests.")

    # Lazy import avoids instantiating the global app / loading .env at pytest collection time.
    from backend.app import create_app

    with TestClient(create_app()) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "ok", f"Backend health degraded: {health}"
        assert health["active_stage"] == "idle"
        assert health["gpu_available"] is True
        assert health["ijepa_checkpoint_ready"] is True
        assert health["medgemma_weights_ready"] is True

        presets_resp = client.get("/api/presets")
        assert presets_resp.status_code == 200
        presets = presets_resp.json()["presets"]
        by_modality: dict[str, dict] = {}
        for item in presets:
            mod = item["modality"]
            if mod not in by_modality:
                by_modality[mod] = item

        assert {"mri", "xray", "ct"}.issubset(by_modality.keys()), (
            f"Expected mri, xray, ct presets; got {list(by_modality.keys())}"
        )

        for modality in ("mri", "xray", "ct"):
            preset = by_modality[modality]
            resp = client.post(
                "/api/analyze",
                data={
                    "preset_id": preset["id"],
                    "modality": modality,
                    "apply_synthetic_noise": "true",
                    "noise_level": "0.4",
                    "compare_noisy": "true",
                    "clinical_context": f"E2E verification run for {modality}",
                },
            )
            assert resp.status_code == 200, f"{modality} failed ({resp.status_code}): {resp.text}"
            body = resp.json()

            assert body["modality"] == modality
            assert body["noise_applied"] is True
            assert body["disclaimer"]

            for img_key in ("reference_clean_base64", "noisy_input_base64", "enhanced_base64"):
                pil = decode_data_url_to_pil(body["images"][img_key])
                assert pil.size == (224, 224)
                assert pil.mode == "RGB"

            metrics = body["metrics"]
            assert metrics["psnr_gain_db"] is not None and metrics["psnr_gain_db"] > 0.0, (
                f"{modality}: expected positive PSNR gain, got {metrics}"
            )
            assert metrics["ssim_gain"] is not None and metrics["ssim_gain"] > 0.0, (
                f"{modality}: expected positive SSIM gain, got {metrics}"
            )

            report_enh = body["report_enhanced"]
            report_noisy = body["report_noisy"]
            for label, rep in (("report_enhanced", report_enh), ("report_noisy", report_noisy)):
                assert rep is not None, f"{modality}: {label} is None"
                assert rep["raw_text"].strip(), f"{modality}: empty {label}.raw_text"
                assert rep["summary"].strip() and rep["summary"].strip() != _EMPTY_REPORT_MARKER, (
                    f"{modality}: empty/fallback {label}.summary"
                )
                assert len(rep["findings"]) >= 1
                assert _FALLBACK_CONFIDENCE_MARKER not in rep["confidence_note"], (
                    f"{modality}: {label} fell back to prose parser: {rep['confidence_note']}"
                )
            assert body["comparison_summary"] and body["comparison_summary"].strip()

            vram = body["vram_telemetry"]
            baseline = vram["baseline_mb"]
            peak1 = vram["peak_stage1_mb"]
            after1 = vram["after_stage1_unload_mb"]
            peak2 = vram["peak_stage2_mb"]
            after2 = vram["after_stage2_unload_mb"]

            assert baseline is not None
            assert peak1 is not None and peak1 < VRAM_LIMIT_MIB
            assert peak2 is not None and peak2 < VRAM_LIMIT_MIB
            assert after1 is not None and after1 <= baseline + VRAM_RELEASE_TOLERANCE_MIB
            assert after2 is not None and after2 <= baseline + VRAM_RELEASE_TOLERANCE_MIB

        post_health = client.get("/api/health").json()
        assert post_health["active_stage"] == "idle"
