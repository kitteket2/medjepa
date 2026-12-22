"""Adversarial Gate 2 boundary, concurrency, subprocess, and contract regression probes."""

from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import torch
from PIL import Image

from backend.app import create_app
from backend.config import Settings
from backend.llama_client import LlamaServerClient, LlamaServerError
from backend.orchestrator import (
    VRAMOrchestrator,
    compute_laplacian_var,
    compute_psnr,
    compute_ssim,
    preprocess_image_to_224_rgb,
)
from backend.presets import PresetStore
from backend.prompts import parse_clinical_report
from backend.schemas import HealthResponse
from ml.noise import apply_medical_noise
from tests.conftest import image_to_bytes, make_dummy_report


# ---------------------------------------------------------------------------
# 1. Image Preprocessing & Metrics Boundary Probes
# ---------------------------------------------------------------------------


def test_preprocess_handles_16bit_cmyk_rgba_tiny_huge_and_constants() -> None:
    # 16-bit grayscale (valid 16-bit PNG via frombytes)
    arr16 = np.linspace(100, 65000, 120 * 180, dtype=np.uint16).reshape(120, 180)
    img_i16 = Image.frombytes("I;16", (180, 120), arr16.tobytes())
    out_i16 = preprocess_image_to_224_rgb(image_to_bytes(img_i16, "PNG"))
    assert out_i16.size == (224, 224)
    assert out_i16.mode == "RGB"
    assert np.asarray(out_i16).max() > 200

    # CMYK JPEG
    img_cmyk = Image.fromarray(np.full((100, 120, 4), 128, dtype=np.uint8), mode="CMYK")
    out_cmyk = preprocess_image_to_224_rgb(image_to_bytes(img_cmyk, "JPEG"))
    assert out_cmyk.size == (224, 224)
    assert out_cmyk.mode == "RGB"

    # RGBA with alpha
    arr_rgba = np.zeros((90, 110, 4), dtype=np.uint8)
    arr_rgba[..., 3] = 0
    arr_rgba[20:70, 20:90] = [50, 180, 220, 255]
    out_rgba = preprocess_image_to_224_rgb(image_to_bytes(Image.fromarray(arr_rgba, mode="RGBA"), "PNG"))
    assert out_rgba.size == (224, 224)
    assert out_rgba.mode == "RGB"

    # 1x1 tiny image
    img_1x1 = Image.fromarray(np.array([[[123, 123, 123]]], dtype=np.uint8), mode="RGB")
    out_1x1 = preprocess_image_to_224_rgb(image_to_bytes(img_1x1, "PNG"))
    assert out_1x1.size == (224, 224)
    assert out_1x1.mode == "RGB"
    assert np.all(np.asarray(out_1x1) == 123)

    # Huge 4000x3000 non-square image
    arr_huge = np.zeros((3000, 4000, 3), dtype=np.uint8)
    arr_huge[:, :2000] = 200
    out_huge = preprocess_image_to_224_rgb(image_to_bytes(Image.fromarray(arr_huge, mode="RGB"), "JPEG"))
    assert out_huge.size == (224, 224)
    assert out_huge.mode == "RGB"

    # All-black and all-white
    out_black = preprocess_image_to_224_rgb(
        image_to_bytes(Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8), mode="RGB"), "PNG")
    )
    out_white = preprocess_image_to_224_rgb(
        image_to_bytes(Image.fromarray(np.full((224, 224, 3), 255, dtype=np.uint8), mode="RGB"), "PNG")
    )
    assert np.all(np.asarray(out_black) == 0)
    assert np.all(np.asarray(out_white) == 255)


def test_preprocess_float_f_mode_01_tiff_preserves_dynamic_range() -> None:
    """Regression probe: 32-bit float TIFF in [0.0, 1.0] must not be truncated to near-black."""
    arr_f = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    img_f = Image.fromarray(arr_f, mode="F")
    out = preprocess_image_to_224_rgb(image_to_bytes(img_f, "TIFF"))
    out_arr = np.asarray(out)
    assert out_arr.max() >= 240, f"Expected normalized [0,1] float TIFF to span ~255, got max={out_arr.max()}"


def test_metrics_stability_on_constant_and_tiny_images() -> None:
    black = np.zeros((224, 224, 3), dtype=np.float32)
    white = np.ones((224, 224, 3), dtype=np.float32)
    tiny_a = np.full((1, 1, 3), 0.5, dtype=np.float32)
    tiny_b = np.full((1, 1, 3), 0.6, dtype=np.float32)

    for a, b in [(black, black), (white, white), (black, white), (tiny_a, tiny_b)]:
        psnr = compute_psnr(a, b)
        ssim = compute_ssim(a, b)
        lap = compute_laplacian_var(a)
        assert math.isfinite(psnr)
        assert math.isfinite(ssim)
        assert math.isfinite(lap)

    assert compute_psnr(black, black) == 100.0
    assert compute_ssim(black, black) == 1.0
    assert compute_psnr(white, white) == 100.0
    assert compute_ssim(white, white) == 1.0
    assert compute_laplacian_var(black) == 0.0
    assert compute_laplacian_var(white) == 0.0


# ---------------------------------------------------------------------------
# 2. Noise Generator Edge Cases
# ---------------------------------------------------------------------------


def test_noise_generator_boundary_values_and_non_contiguous_slices() -> None:
    big = np.linspace(0.0, 1.0, 128 * 128 * 3, dtype=np.float32).reshape(128, 128, 3)
    non_contig = big[::-2, ::2, :]
    assert not non_contig.flags["C_CONTIGUOUS"]

    for mod in ("mri", " MRI ", "xray", "ct"):
        out, ntype = apply_medical_noise(non_contig, mod, 0.5, rng=123)
        assert out.shape == non_contig.shape
        assert out.dtype == np.float32
        assert not np.isnan(out).any()
        assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0
        assert ntype != "none"

    # noise_level = -0.0 and 0.0 -> "none", 1.0 -> max valid clamped
    for zero_lvl in (0.0, -0.0):
        out_z, ntype_z = apply_medical_noise(non_contig, "mri", zero_lvl, rng=1)
        assert ntype_z == "none"
        assert np.allclose(out_z, non_contig)

    out_1, ntype_1 = apply_medical_noise(non_contig, "ct", 1.0, rng=1)
    assert ntype_1 == "poisson_gaussian_motion"
    assert 0.0 <= float(out_1.min()) <= float(out_1.max()) <= 1.0

    # float64 tensor & array convert cleanly to float32
    t64 = torch.full((3, 32, 32), 0.5, dtype=torch.float64)
    out_t64, _ = apply_medical_noise(t64, "xray", 0.3, rng=5)
    assert out_t64.dtype == torch.float32
    a64 = np.full((32, 32, 3), 0.5, dtype=np.float64)
    out_a64, _ = apply_medical_noise(a64, "xray", 0.3, rng=5)
    assert out_a64.dtype == np.float32

    # Tiny 1x1 image with CT motion blur must not crash on reflect padding
    tiny = np.full((1, 1, 3), 0.5, dtype=np.float32)
    out_tiny, ntype_tiny = apply_medical_noise(tiny, "ct", 0.8, rng=5)
    assert out_tiny.shape == (1, 1, 3)
    assert ntype_tiny == "poisson_gaussian_motion"


def test_noise_generator_rejects_nan_noise_level() -> None:
    """Regression probe: NaN noise_level must raise ValueError, not silently apply noise_level=1.0."""
    clean = np.full((32, 32, 3), 0.5, dtype=np.float32)
    with pytest.raises(ValueError):
        apply_medical_noise(clean, "mri", float("nan"), rng=1)


# ---------------------------------------------------------------------------
# 3. API & FormData Edge Cases + Concurrent Health Polling
# ---------------------------------------------------------------------------


class _GatedEnhancer:
    """Enhancer stub that optionally blocks on threading.Events for deterministic stage probes."""

    def __init__(
        self,
        ckpt: str,
        *,
        entered_stage1: threading.Event | None = None,
        release_stage1: threading.Event | None = None,
    ) -> None:
        self.ckpt = ckpt
        self._entered = entered_stage1
        self._release = release_stage1

    def load(self, device: str = "cuda") -> None:
        _ = device
        if self._entered is not None:
            self._entered.set()
        if self._release is not None:
            self._release.wait(timeout=5.0)

    def enhance(self, image: Image.Image, modality: str = "xray") -> Image.Image:
        _ = modality
        return image.convert("RGB")

    def unload(self) -> None:
        return None


class _GatedLlamaClient(LlamaServerClient):
    """LlamaServerClient stub supporting zero-delay runs or asyncio.Event stage gates."""

    def __init__(
        self,
        settings: Settings,
        *,
        entered_stage2: asyncio.Event | None = None,
        release_stage2: asyncio.Event | None = None,
    ) -> None:
        super().__init__(settings, stop_timeout_s=0.3)
        self._running = False
        self._entered = entered_stage2
        self._release = release_stage2

    @property
    def is_running(self) -> bool:
        return self._running

    async def start(self, mmproj_offload: bool | None = None) -> float:
        _ = mmproj_offload
        self._running = True
        if self._entered is not None:
            self._entered.set()
        if self._release is not None:
            await asyncio.wait_for(self._release.wait(), timeout=5.0)
        return 5.0

    async def stop(self) -> float:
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
        return make_dummy_report(scan_variant)

    async def compare_reports(self, **kwargs) -> str:
        _ = kwargs
        return "Comparison delta."


async def _wait_pid_gone(pid: int, timeout_s: float = 1.5) -> None:
    """Poll os.kill(pid, 0) until ProcessLookupError (avoids Linux zombie-reap race)."""
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.02)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.asyncio
async def test_concurrent_analyze_with_health_stage_visibility(temp_backend_env: dict[str, Any]) -> None:
    """Deterministically observe stage1_ijepa, stage2_medgemma, and idle via /api/health using events."""
    settings: Settings = temp_backend_env["settings"]
    entered_s1 = threading.Event()
    release_s1 = threading.Event()
    entered_s2 = asyncio.Event()
    release_s2 = asyncio.Event()

    llama = _GatedLlamaClient(settings, entered_stage2=entered_s2, release_stage2=release_s2)
    orch = VRAMOrchestrator(
        settings,
        enhancer_factory=lambda ckpt: _GatedEnhancer(
            ckpt, entered_stage1=entered_s1, release_stage1=release_s1
        ),
        llama_client=llama,
        vram_query_fn=lambda: {
            "gpu_available": False,
            "gpu_name": None,
            "vram_total_mb": None,
            "vram_free_mb": None,
            "vram_used_mb": None,
        },
    )
    app = create_app(
        settings=settings,
        orchestrator=orch,
        preset_store=PresetStore(settings.demo_samples_path),
    )

    observed_stages: list[str] = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        req1 = asyncio.create_task(
            client.post("/api/analyze", data={"preset_id": "xray_sample_1", "compare_noisy": "false"})
        )
        req2 = asyncio.create_task(
            client.post("/api/analyze", data={"preset_id": "mri_sample_1", "compare_noisy": "false"})
        )

        # Wait deterministically for Stage 1, sample /api/health, then release Stage 1
        assert await asyncio.to_thread(entered_s1.wait, 5.0)
        r_s1 = await client.get("/api/health")
        assert r_s1.status_code == 200
        observed_stages.append(r_s1.json()["active_stage"])
        release_s1.set()

        # Wait deterministically for Stage 2, sample /api/health, then release Stage 2
        await asyncio.wait_for(entered_s2.wait(), timeout=5.0)
        r_s2 = await client.get("/api/health")
        assert r_s2.status_code == 200
        observed_stages.append(r_s2.json()["active_stage"])
        release_s2.set()

        r1, r2 = await asyncio.gather(req1, req2)

        assert r1.status_code == 200
        assert r2.status_code == 200
        assert "stage1_ijepa" in observed_stages
        assert "stage2_medgemma" in observed_stages
        assert (await client.get("/api/health")).json()["active_stage"] == "idle"


@pytest.mark.asyncio
async def test_api_formdata_edge_cases(temp_backend_env: dict[str, Any], sample_png_bytes: bytes) -> None:
    """Validate FormData edge cases with zero-delay stubs."""
    settings: Settings = temp_backend_env["settings"]
    llama = _GatedLlamaClient(settings)
    orch = VRAMOrchestrator(
        settings,
        enhancer_factory=lambda ckpt: _GatedEnhancer(ckpt),
        llama_client=llama,
        vram_query_fn=lambda: {"gpu_available": True, "vram_used_mb": 900.0},
    )
    app = create_app(
        settings=settings,
        orchestrator=orch,
        preset_store=PresetStore(settings.demo_samples_path),
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # clinical_context > 500 chars -> 422
        r_ctx = await client.post(
            "/api/analyze",
            data={"preset_id": "xray_sample_1", "clinical_context": "x" * 501},
        )
        assert r_ctx.status_code == 422
        assert r_ctx.json()["code"] == "VALIDATION_ERROR"

        # noise_level / add_synthetic_noise = nan / inf -> 422
        for field in ("noise_level", "add_synthetic_noise"):
            for bad in ("nan", "inf", "-inf"):
                r_bad = await client.post(
                    "/api/analyze",
                    data={"preset_id": "xray_sample_1", field: bad},
                )
                assert r_bad.status_code == 422

        # empty file (filename="", 0 bytes) alone -> 400
        r_empty = await client.post(
            "/api/analyze",
            data={"modality": "xray"},
            files={"file": ("", b"", "application/octet-stream")},
        )
        assert r_empty.status_code == 400

        # non-empty filename with 0 bytes -> 400
        r_zero = await client.post(
            "/api/analyze",
            data={"modality": "xray"},
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert r_zero.status_code == 400

        # compare_noisy=true when apply_synthetic_noise=false -> report_noisy populated, psnr_* null
        r_cmp = await client.post(
            "/api/analyze",
            data={
                "preset_id": "xray_sample_1",
                "modality": "xray",
                "apply_synthetic_noise": "false",
                "compare_noisy": "true",
            },
        )
        assert r_cmp.status_code == 200
        body_cmp = r_cmp.json()
        assert body_cmp["noise_applied"] is False
        assert body_cmp["report_noisy"] is not None
        assert body_cmp["metrics"]["psnr_noisy_db"] is None

        # add_synthetic_noise + modality="auto"
        r_auto = await client.post(
            "/api/analyze",
            data={"modality": "auto", "add_synthetic_noise": "0.4", "compare_noisy": "false"},
            files={"file": ("pectoral_ct_01.png", sample_png_bytes, "image/png")},
        )
        assert r_auto.status_code == 200
        assert r_auto.json()["modality"] == "ct"
        assert r_auto.json()["noise_type"] == "poisson_gaussian_motion"


def test_prompts_parse_handles_truncated_thought_and_malformed_json() -> None:
    trunc = parse_clinical_report("<|channel>thought\ntruncated reasoning without close tag")
    assert trunc.summary == "Model returned an empty response."

    trunc_json = parse_clinical_report('{"summary": "Partial", "findings": ["one", "tw')
    assert "Partial" in trunc_json.summary


def test_prompts_parse_recovers_json_after_braces_in_prose() -> None:
    """Regression probe: prose containing `{...}` before the JSON object must not block parsing."""
    raw = 'Note: {research simulation}\n{"summary": "Real summary", "findings": ["Clear lungs"]}'
    rep = parse_clinical_report(raw)
    assert rep.summary == "Real summary"
    assert rep.findings == ["Clear lungs"]


# ---------------------------------------------------------------------------
# 4. Subprocess Termination, Reaping & OOM Retry Probes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llama_client_sigterm_to_sigkill_reaping_and_oom_retry(tmp_path: Path) -> None:
    """Verify SIGTERM->SIGKILL process-group reaping and OOM vs non-OOM retry behavior."""
    # 1. Subprocess ignoring SIGTERM + spawning child ignoring SIGTERM -> must escalate to SIGKILL & reap
    stub_hang = tmp_path / "hang_srv.py"
    child_pid_file = tmp_path / "child.pid"
    child_pid_tmp = tmp_path / "child.pid.tmp"
    stub_hang.write_text(
        f"""
import os, signal, subprocess, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
if "--child" not in sys.argv:
    c = subprocess.Popen([sys.executable, __file__, "--child"])
    with open({str(child_pid_tmp)!r}, "w", encoding="utf-8") as fh:
        fh.write(str(c.pid))
    os.replace({str(child_pid_tmp)!r}, {str(child_pid_file)!r})
while True:
    time.sleep(0.5)
""",
        encoding="utf-8",
    )

    settings = Settings(root_dir=tmp_path, llama_server_bin=sys.executable)
    client = LlamaServerClient(settings, stop_timeout_s=0.3)
    client._proc = await asyncio.create_subprocess_exec(
        sys.executable,
        str(stub_hang),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    client._log_task = asyncio.create_task(client._drain_logs(client._proc.stdout))
    parent_pid = client._proc.pid
    child_pid: int | None = None
    try:
        for _ in range(100):
            if child_pid_file.exists():
                break
            await asyncio.sleep(0.02)
        assert child_pid_file.exists(), "Timed out waiting for child_pid_file"
        child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())

        await client.stop()
        await _wait_pid_gone(parent_pid)
        await _wait_pid_gone(child_pid)
    finally:
        for pid in (parent_pid, child_pid):
            if pid is not None:
                try:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass

    # 2. Real subprocess OOM vs non-OOM retry behavior
    model_path = tmp_path / "m.gguf"
    mmproj_path = tmp_path / "mm.gguf"
    model_path.write_bytes(b"GGUF")
    mmproj_path.write_bytes(b"GGUF")

    mock_srv = tmp_path / "mock_llama_srv.py"
    mock_srv.write_text(
        """
import http.server, json, sys
mode = sys.argv[1]
args = sys.argv[2:]
has_no_offload = "--no-mmproj-offload" in args
port = int(args[args.index("--port") + 1])

if mode == "oom_start" and not has_no_offload:
    print("ggml_cuda_compute_forward: CUDA error: out of memory", flush=True)
    sys.exit(1)
if mode == "non_oom_start" and not has_no_offload:
    print("error: invalid model header", flush=True)
    sys.exit(1)

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        resp = {"choices": [{"message": {"content": json.dumps({"summary": "OK", "findings": ["f1"]})}}]}
        self.wfile.write(json.dumps(resp).encode())

http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
""",
        encoding="utf-8",
    )

    def free_port() -> int:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    # OOM on start -> retries once with --no-mmproj-offload and succeeds
    p1 = free_port()
    s1 = Settings(
        root_dir=tmp_path,
        llama_server_bin=sys.executable,
        llama_server_port=p1,
        medgemma_model_path=str(model_path),
        medgemma_mmproj_path=str(mmproj_path),
        medgemma_mmproj_offload=True,
        llama_startup_timeout_s=5.0,
    )
    c1 = LlamaServerClient(s1, stop_timeout_s=0.3)
    c1_calls: list[bool] = []
    c1.build_command = lambda mmproj_offload: (  # type: ignore[method-assign]
        c1_calls.append(mmproj_offload)
        or [sys.executable, str(mock_srv), "oom_start", "--port", str(p1)]
        + ([] if mmproj_offload else ["--no-mmproj-offload"])
    )
    out = await c1.run_stage2(
        enhanced_data_url="data:image/png;base64,AAAA",
        noisy_data_url="data:image/png;base64,AAAA",
        modality="xray",
        compare_noisy=False,
        clinical_context="",
        noise_level=0.3,
        noise_type="poisson_gaussian",
    )
    assert c1_calls == [True, False]
    assert out["report_enhanced"].summary == "OK"
    assert not c1.is_running

    # Non-OOM on start -> does NOT retry
    p2 = free_port()
    s2 = Settings(
        root_dir=tmp_path,
        llama_server_bin=sys.executable,
        llama_server_port=p2,
        medgemma_model_path=str(model_path),
        medgemma_mmproj_path=str(mmproj_path),
        medgemma_mmproj_offload=True,
        llama_startup_timeout_s=5.0,
    )
    c2 = LlamaServerClient(s2, stop_timeout_s=0.3)
    c2_calls: list[bool] = []
    c2.build_command = lambda mmproj_offload: (  # type: ignore[method-assign]
        c2_calls.append(mmproj_offload)
        or [sys.executable, str(mock_srv), "non_oom_start", "--port", str(p2)]
        + ([] if mmproj_offload else ["--no-mmproj-offload"])
    )
    with pytest.raises(LlamaServerError) as exc_info:
        await c2.run_stage2(
            enhanced_data_url="data:image/png;base64,AAAA",
            noisy_data_url="data:image/png;base64,AAAA",
            modality="xray",
            compare_noisy=False,
            clinical_context="",
            noise_level=0.3,
            noise_type="poisson_gaussian",
        )
    assert not exc_info.value.is_oom
    assert c2_calls == [True]
    assert not c2.is_running


@pytest.mark.asyncio
async def test_llama_client_start_cancellation_cleans_up_subprocess(tmp_path: Path) -> None:
    """Regression probe: cancelling LlamaServerClient.start() must terminate the subprocess."""
    stub_sleep = tmp_path / "sleep_srv.py"
    stub_sleep.write_text("import time\nwhile True:\n    time.sleep(0.5)\n", encoding="utf-8")

    model_path = tmp_path / "m.gguf"
    mmproj_path = tmp_path / "mm.gguf"
    model_path.write_bytes(b"GGUF")
    mmproj_path.write_bytes(b"GGUF")

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        unused_port = s.getsockname()[1]

    settings = Settings(
        root_dir=tmp_path,
        llama_server_bin=sys.executable,
        llama_server_port=unused_port,
        medgemma_model_path=str(model_path),
        medgemma_mmproj_path=str(mmproj_path),
        llama_startup_timeout_s=30.0,
    )
    client = LlamaServerClient(settings, stop_timeout_s=0.3)
    client.build_command = lambda mmproj_offload: [sys.executable, str(stub_sleep)]  # type: ignore[method-assign]

    task = asyncio.create_task(client.start())
    for _ in range(100):
        if client._proc is not None or task.done():
            break
        await asyncio.sleep(0.05)
    assert not task.done(), f"start() exited unexpectedly: {task.exception()}"
    pid = client._proc.pid if client._proc else None
    assert pid is not None

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    try:
        assert not client.is_running, "LlamaServerClient.start() leaked running subprocess on CancelledError"
        await _wait_pid_gone(pid)
    finally:
        if pid is not None:
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass


# ---------------------------------------------------------------------------
# 5. Frontend Contract & Null-Telemetry Runtime Probe
# ---------------------------------------------------------------------------


def test_frontend_contract_handles_nullable_vram_fields(tmp_path: Path) -> None:
    """Regression probe: backend/schemas.py allows null VRAM fields; MetricsPanel/HeaderBar must not crash."""
    root = Path(__file__).resolve().parent.parent
    node_bin = shutil.which("node")
    esbuild_mod = root / "frontend" / "node_modules" / "esbuild"
    if not node_bin or not esbuild_mod.exists():
        pytest.skip("Node or frontend/node_modules/esbuild not available")

    # Verify backend schemas explicitly allow null VRAM fields
    h = HealthResponse(
        status="ok",
        active_stage="idle",
        gpu_available=False,
        ijepa_checkpoint_ready=True,
        medgemma_weights_ready=True,
        medgemma_model_name="medgemma-2-E4B-it-Q4_K_M",
        disclaimer="Research only",
    )
    assert h.vram_total_mb is None and h.vram_used_mb is None

    entry = tmp_path / "probe_fe.tsx"
    out_cjs = tmp_path / "probe_fe.cjs"
    entry.write_text(
        f"""
import React from "react";
import {{ renderToStaticMarkup }} from "react-dom/server";
import {{ MetricsPanel }} from "{(root / 'frontend/src/components/MetricsPanel').as_posix()}";
import {{ HeaderBar }} from "{(root / 'frontend/src/components/HeaderBar').as_posix()}";

const errors: string[] = [];
const healthNull: any = {json.dumps(h.model_dump())};
try {{
  const headerHtml = renderToStaticMarkup(
    React.createElement(HeaderBar, {{
      health: healthNull,
      healthError: null,
      isCheckingHealth: false,
      localRunningStage: null,
      onRefreshHealth: () => {{}}
    }})
  );
  if (headerHtml.includes("0.00/0.0 GiB")) {{
    errors.push("HeaderBar rendered bogus (0.00/0.0 GiB) when vram_*_mb are null");
  }}
}} catch (err: any) {{
  errors.push("HeaderBar crashed: " + err.name + ": " + err.message);
}}

try {{
  const metricsHtml = renderToStaticMarkup(
    React.createElement(MetricsPanel, {{
      metrics: {{
        psnr_noisy_db: 20.1,
        psnr_enhanced_db: 26.2,
        psnr_gain_db: 6.1,
        ssim_noisy: 0.5,
        ssim_enhanced: 0.85,
        ssim_gain: 0.35,
        laplacian_var_noisy: 100.0,
        laplacian_var_enhanced: 80.0
      }},
      timings: {{
        stage1_load_ms: 10, stage1_infer_ms: 10, stage1_unload_ms: 10,
        stage2_start_ms: 10, stage2_infer_ms: 10, stage2_stop_ms: 10, total_ms: 60
      }},
      vramTelemetry: {{
        baseline_mb: null,
        peak_stage1_mb: null,
        after_stage1_unload_mb: null,
        peak_stage2_mb: null,
        after_stage2_unload_mb: null
      }} as any,
      noiseApplied: true,
      vramTotalMb: null
    }})
  );
  if (!metricsHtml.includes("N/A")) {{
    errors.push("MetricsPanel did not render N/A for null VRAM telemetry");
  }}
  if (metricsHtml.includes("NaN") || metricsHtml.includes("Infinity")) {{
    errors.push("MetricsPanel rendered NaN/Infinity for null VRAM telemetry");
  }}
}} catch (err: any) {{
  errors.push("MetricsPanel crashed: " + err.name + ": " + err.message);
}}

if (errors.length > 0) {{
  throw new Error(errors.join(" | "));
}}
""",
        encoding="utf-8",
    )

    bundle_cmd = [
        node_bin,
        "-e",
        (
            f"require({str(esbuild_mod)!r}).buildSync({{"
            f"entryPoints: [{str(entry)!r}], bundle: true, platform: 'node', format: 'cjs', "
            f"outfile: {str(out_cjs)!r}, nodePaths: [{str(root / 'frontend/node_modules')!r}]"
            f"}});"
        ),
    ]
    res_build = subprocess.run(bundle_cmd, capture_output=True, text=True, check=False)
    assert res_build.returncode == 0, res_build.stderr

    res_run = subprocess.run([node_bin, str(out_cjs)], capture_output=True, text=True, check=False)
    assert res_run.returncode == 0, f"Frontend null-VRAM probe failed:\n{res_run.stderr}"
