"""Tests for strict 8 GB VRAM sequential orchestration, OOM retry, and prompt parsing."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from backend.config import Settings, V15_MMPROJ_REL, V15_MODEL_NAME, V15_MODEL_REL
from backend.llama_client import LlamaServerClient, LlamaServerError
from backend.orchestrator import PipelineError, VRAMOrchestrator, compute_psnr
from backend.prompts import parse_clinical_report
from tests.conftest import make_dummy_report


class _RecordingEnhancer:
    def __init__(self, events: list[str], *, fail_on_enhance: bool = False, delay_s: float = 0.0) -> None:
        self.events = events
        self.fail_on_enhance = fail_on_enhance
        self.delay_s = delay_s
        self.loaded = False

    def load(self, device: str = "cuda") -> None:
        _ = device
        self.loaded = True
        self.events.append("stage1:load")

    def enhance(self, image: Image.Image, modality: str = "xray") -> Image.Image:
        _ = modality
        self.events.append("stage1:enhance")
        if self.delay_s > 0:
            import time

            time.sleep(self.delay_s)
        if self.fail_on_enhance:
            raise RuntimeError("Simulated CUDA failure inside enhance()")
        return image.convert("RGB")

    def unload(self) -> None:
        self.loaded = False
        self.events.append("stage1:unload")


class _RecordingLlamaClient(LlamaServerClient):
    def __init__(
        self,
        settings: Settings,
        events: list[str],
        *,
        fail_stage2: bool = False,
        oom_once: bool = False,
        delay_s: float = 0.0,
    ) -> None:
        super().__init__(settings)
        self.events = events
        self.fail_stage2 = fail_stage2
        self.oom_once = oom_once
        self.delay_s = delay_s
        self.start_offload_flags: list[bool] = []
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    async def start(self, mmproj_offload: bool | None = None) -> float:
        flag = self.settings.medgemma_mmproj_offload if mmproj_offload is None else mmproj_offload
        self.start_offload_flags.append(flag)
        self.events.append(f"stage2:start(offload={flag})")
        self._running = True
        if self.oom_once and flag is True:
            self.oom_once = False
            raise LlamaServerError(
                "CUDA error: out of memory while allocating mmproj",
                code="STAGE2_OOM",
                status_code=503,
                is_oom=True,
            )
        return 5.0

    async def stop(self) -> float:
        self.events.append("stage2:stop")
        self._running = False
        return 2.0

    async def analyze_single_image(
        self,
        image_data_url: str,
        *,
        modality: str,
        scan_variant: str,
        clinical_context: str = "",
    ):
        _ = (image_data_url, modality, clinical_context)
        self.events.append(f"stage2:analyze:{scan_variant}")
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.fail_stage2:
            raise LlamaServerError("Simulated Stage 2 timeout", code="STAGE2_TIMEOUT", status_code=504)
        return make_dummy_report(scan_variant)

    async def compare_reports(
        self,
        *,
        modality: str,
        report_noisy,
        report_enhanced,
        noise_level: float,
        noise_type: str,
    ) -> str:
        _ = (modality, report_noisy, report_enhanced, noise_level, noise_type)
        self.events.append("stage2:compare")
        return "Comparison completed."


@pytest.mark.asyncio
async def test_orchestrator_strict_sequential_order_and_active_stages(
    temp_backend_env: dict[str, Any], sample_png_bytes: bytes
) -> None:
    events: list[str] = []
    settings: Settings = temp_backend_env["settings"]
    llama = _RecordingLlamaClient(settings, events)

    def _factory(_ckpt: str) -> _RecordingEnhancer:
        assert orch.active_stage == "stage1_ijepa"
        return _RecordingEnhancer(events)

    orch = VRAMOrchestrator(
        settings,
        enhancer_factory=_factory,
        llama_client=llama,
        vram_query_fn=lambda: {"gpu_available": True, "vram_used_mb": 900.0},
    )

    resp = await orch.run_pipeline(
        raw_image_bytes=sample_png_bytes,
        modality="xray",
        apply_synthetic_noise=True,
        noise_level=0.35,
        compare_noisy=True,
        clinical_context="",
    )

    assert orch.active_stage == "idle"
    assert resp.vram_telemetry.baseline_mb == 900.0
    assert events == [
        "stage1:load",
        "stage1:enhance",
        "stage1:unload",
        "stage2:start(offload=True)",
        "stage2:analyze:noisy",
        "stage2:analyze:enhanced",
        "stage2:compare",
        "stage2:stop",
    ]


@pytest.mark.asyncio
async def test_orchestrator_serializes_concurrent_requests(
    temp_backend_env: dict[str, Any], sample_png_bytes: bytes
) -> None:
    events: list[str] = []
    settings: Settings = temp_backend_env["settings"]
    req_counter = 0

    class _TaggedLlama(_RecordingLlamaClient):
        async def start(self, mmproj_offload: bool | None = None) -> float:
            self.events.append("s2_begin")
            self._running = True
            return 1.0

        async def stop(self) -> float:
            self.events.append("s2_end")
            self._running = False
            return 1.0

        async def analyze_single_image(
            self,
            image_data_url: str,
            *,
            modality: str,
            scan_variant: str,
            clinical_context: str = "",
        ):
            _ = (image_data_url, modality, clinical_context)
            if self.delay_s > 0:
                await asyncio.sleep(self.delay_s)
            return make_dummy_report(scan_variant)

    class _TaggedEnhancer(_RecordingEnhancer):
        def __init__(self, ev: list[str], tag: int) -> None:
            super().__init__(ev, delay_s=0.03)
            self.tag = tag

        def load(self, device: str = "cuda") -> None:
            _ = device
            self.events.append(f"req{self.tag}:s1_begin")

        def enhance(self, image: Image.Image, modality: str = "xray") -> Image.Image:
            _ = modality
            import time

            time.sleep(self.delay_s)
            return image.convert("RGB")

        def unload(self) -> None:
            self.events.append(f"req{self.tag}:s1_end")

    def _factory(_ckpt: str) -> _TaggedEnhancer:
        nonlocal req_counter
        req_counter += 1
        return _TaggedEnhancer(events, req_counter)

    llama = _TaggedLlama(settings, events, delay_s=0.02)
    orch = VRAMOrchestrator(
        settings,
        enhancer_factory=_factory,
        llama_client=llama,
        vram_query_fn=lambda: {"gpu_available": True, "vram_used_mb": 850.0},
    )

    await asyncio.gather(
        orch.run_pipeline(
            raw_image_bytes=sample_png_bytes,
            modality="mri",
            apply_synthetic_noise=True,
            noise_level=0.3,
            compare_noisy=False,
            clinical_context="",
        ),
        orch.run_pipeline(
            raw_image_bytes=sample_png_bytes,
            modality="ct",
            apply_synthetic_noise=True,
            noise_level=0.3,
            compare_noisy=False,
            clinical_context="",
        ),
    )

    # Strict non-overlapping serialization of full request 1 followed by full request 2
    assert events == [
        "req1:s1_begin",
        "req1:s1_end",
        "s2_begin",
        "s2_end",
        "req2:s1_begin",
        "req2:s1_end",
        "s2_begin",
        "s2_end",
    ]
    assert orch.active_stage == "idle"


@pytest.mark.asyncio
async def test_orchestrator_finally_unloads_stage1_on_error(
    temp_backend_env: dict[str, Any], sample_png_bytes: bytes
) -> None:
    events: list[str] = []
    settings: Settings = temp_backend_env["settings"]
    llama = _RecordingLlamaClient(settings, events)
    orch = VRAMOrchestrator(
        settings,
        enhancer_factory=lambda _ckpt: _RecordingEnhancer(events, fail_on_enhance=True),
        llama_client=llama,
        vram_query_fn=lambda: {"gpu_available": True, "vram_used_mb": 800.0},
    )

    with pytest.raises(PipelineError) as exc_info:
        await orch.run_pipeline(
            raw_image_bytes=sample_png_bytes,
            modality="xray",
            apply_synthetic_noise=True,
            noise_level=0.3,
            compare_noisy=True,
            clinical_context="",
        )

    assert exc_info.value.code == "STAGE1_FAILED"
    assert exc_info.value.stage == "stage1_ijepa"
    assert events == ["stage1:load", "stage1:enhance", "stage1:unload"]
    assert orch.active_stage == "idle"


@pytest.mark.asyncio
async def test_orchestrator_finally_stops_stage2_on_timeout(
    temp_backend_env: dict[str, Any], sample_png_bytes: bytes
) -> None:
    events: list[str] = []
    settings: Settings = temp_backend_env["settings"]
    llama = _RecordingLlamaClient(settings, events, fail_stage2=True)
    orch = VRAMOrchestrator(
        settings,
        enhancer_factory=lambda _ckpt: _RecordingEnhancer(events),
        llama_client=llama,
        vram_query_fn=lambda: {"gpu_available": True, "vram_used_mb": 800.0},
    )

    with pytest.raises(PipelineError) as exc_info:
        await orch.run_pipeline(
            raw_image_bytes=sample_png_bytes,
            modality="ct",
            apply_synthetic_noise=True,
            noise_level=0.4,
            compare_noisy=False,
            clinical_context="",
        )

    assert exc_info.value.code == "STAGE2_TIMEOUT"
    assert exc_info.value.stage == "stage2_medgemma"
    assert "stage2:stop" in events
    assert not llama.is_running
    assert orch.active_stage == "idle"


@pytest.mark.asyncio
async def test_llama_client_one_shot_no_mmproj_offload_retry_on_oom(
    temp_backend_env: dict[str, Any],
) -> None:
    events: list[str] = []
    settings: Settings = temp_backend_env["settings"]
    settings.medgemma_mmproj_offload = True

    llama = _RecordingLlamaClient(settings, events, oom_once=True)
    assert "--no-mmproj-offload" not in llama.build_command(mmproj_offload=True)
    assert "--no-mmproj-offload" in llama.build_command(mmproj_offload=False)

    result = await llama.run_stage2(
        enhanced_data_url="data:image/png;base64,AAAA",
        noisy_data_url="data:image/png;base64,AAAA",
        modality="xray",
        compare_noisy=True,
        clinical_context="",
        noise_level=0.4,
        noise_type="poisson_gaussian",
    )

    assert llama.start_offload_flags == [True, False]
    assert result["report_enhanced"].summary
    assert result["report_noisy"] is not None
    assert result["comparison_summary"] == "Comparison completed."
    assert not llama.is_running


@pytest.mark.asyncio
async def test_llama_compare_reports_fallback_on_non_oom_error(
    temp_backend_env: dict[str, Any],
) -> None:
    settings: Settings = temp_backend_env["settings"]
    client = LlamaServerClient(settings)

    async def _raise_http(*args, **kwargs):
        _ = (args, kwargs)
        raise LlamaServerError("temporary 500", code="STAGE2_HTTP_ERROR", status_code=500, is_oom=False)

    client._chat_completion = _raise_http  # type: ignore[method-assign]
    summary = await client.compare_reports(
        modality="mri",
        report_noisy=make_dummy_report("noisy"),
        report_enhanced=make_dummy_report("enhanced"),
        noise_level=0.4,
        noise_type="rician",
    )
    assert "Baseline scan quality:" in summary
    assert "Enhanced scan quality:" in summary


def test_prompts_resilient_json_parsing_and_thought_stripping() -> None:
    raw_with_thought_and_fence = (
        "<|channel>thought\nLet me inspect the image carefully...\n<channel|>"
        "```json\n"
        "{\n"
        '  "summary": "Clear lung fields with reduced shot noise.",\n'
        '  "findings": ["Sharper costophrenic angles", "Reduced graininess",],\n'
        '  "image_quality_assessment": "Improved SNR",\n'
        '  "anatomical_observations": "Thoracic cage symmetric",\n'
        '  "recommended_follow_up": "Correlate clinically",\n'
        '  "confidence_note": "Prototype 224x224",\n'
        "}\n"
        "```"
    )
    report = parse_clinical_report(raw_with_thought_and_fence)
    assert report.summary == "Clear lung fields with reduced shot noise."
    assert report.findings == ["Sharper costophrenic angles", "Reduced graininess"]
    assert "<|channel>" not in report.summary
    assert report.raw_text == raw_with_thought_and_fence

    prose_only = "<|channel>thought\ninternal\n<channel|>The image shows mild blurring across soft tissue."
    prose_report = parse_clinical_report(prose_only)
    assert "mild blurring" in prose_report.summary
    assert len(prose_report.findings) == 1
    assert prose_report.raw_text == prose_only


def test_settings_auto_fallback_to_medgemma_15(tmp_path: Path) -> None:
    v15_model = tmp_path / V15_MODEL_REL
    v15_mmproj = tmp_path / V15_MMPROJ_REL
    v15_model.parent.mkdir(parents=True, exist_ok=True)
    v15_model.write_bytes(b"GGUF")
    v15_mmproj.write_bytes(b"GGUF")

    settings = Settings(root_dir=tmp_path, medgemma_variant="auto")
    resolved_model, resolved_mmproj, resolved_name = settings.resolved_medgemma()
    assert resolved_model == v15_model.resolve()
    assert resolved_mmproj == v15_mmproj.resolve()
    assert resolved_name == V15_MODEL_NAME
    assert settings.medgemma_ready() is True


def test_compute_psnr_clamps_zero_mse_to_finite_100() -> None:
    img = np.full((32, 32, 3), 0.5, dtype=np.float32)
    psnr = compute_psnr(img, img.copy())
    assert psnr == 100.0
