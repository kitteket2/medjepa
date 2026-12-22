"""Async lifecycle and inference client for local /usr/bin/llama-server (Stage 2)."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import signal
import time
from collections import deque
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx

from backend.config import Settings
from backend.prompts import (
    build_comparison_messages,
    build_single_image_messages,
    parse_clinical_report,
    strip_thought_and_fences,
    synthesize_comparison_fallback,
)
from backend.schemas import ClinicalReport, Modality

logger = logging.getLogger(__name__)

# Substrings checked against HTTP bodies and the llama-server stderr ring buffer to detect
# GPU OOM crashes (which often drop the TCP socket before returning an HTTP error payload).
_OOM_MARKERS = (
    "out of memory",
    "cudamalloc failed",
    "cuda error: out of memory",
    "failed to allocate",
    "ggml_cuda_compute_forward",
    "not enough vram",
    "unable to allocate",
    "vk::outofdevicememoryerror",
)


def is_oom_text(text: str) -> bool:
    """Return True if text contains a known CUDA/Vulkan/ggml out-of-memory diagnostic."""
    lower = text.lower()
    return any(marker in lower for marker in _OOM_MARKERS)


class LlamaServerError(RuntimeError):
    """Structured error raised by LlamaServerClient."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "STAGE2_ERROR",
        status_code: int = 500,
        is_oom: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.is_oom = is_oom


def _extract_message_content(payload: dict[str, Any]) -> str:
    """Extract assistant text content from an OpenAI-compatible chat completion JSON payload."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


async def _invoke_vram_callback(
    vram_sample_cb: Callable[[], float | None | Awaitable[float | None]] | None,
) -> float | None:
    """Invoke a sync or async VRAM callback without blocking the asyncio event loop."""
    if vram_sample_cb is None:
        return None
    if inspect.iscoroutinefunction(vram_sample_cb):
        return await vram_sample_cb()
    result = await asyncio.to_thread(vram_sample_cb)
    if inspect.isawaitable(result):
        return await result
    return result


class LlamaServerClient:
    """Manages /usr/bin/llama-server subprocess and OpenAI-compatible multimodal calls."""

    def __init__(self, settings: Settings, *, stop_timeout_s: float = 5.0) -> None:
        self.settings = settings
        self.stop_timeout_s: float = stop_timeout_s
        self._proc: asyncio.subprocess.Process | None = None
        self._log_task: asyncio.Task[None] | None = None
        self._stop_task: asyncio.Task[float] | None = None
        self._http_client: httpx.AsyncClient | None = None
        self._log_lines: deque[str] = deque(maxlen=250)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.settings.llama_server_port}"

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def has_active_resources(self) -> bool:
        """Return True if a subprocess handle or log-drain task still requires cleanup."""
        return self._proc is not None or self._log_task is not None

    def _recent_logs(self) -> str:
        return "\n".join(self._log_lines)

    async def _drain_recent_logs(self, wait_timeout_s: float = 0.5) -> str:
        """Briefly allow `_log_task` to flush buffered stderr lines before inspecting OOM markers."""
        log_task = self._log_task
        if log_task is not None and not log_task.done():
            proc = self._proc
            if proc is None or proc.returncode is not None:
                try:
                    await asyncio.wait_for(asyncio.shield(log_task), timeout=wait_timeout_s)
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    pass
            else:
                # If the server just crashed on CUDA OOM, stdout EOF may arrive milliseconds
                # after the TCP connection drops; wait briefly for either exit/EOF or flush.
                try:
                    await asyncio.wait_for(asyncio.shield(log_task), timeout=min(wait_timeout_s, 0.2))
                except (asyncio.TimeoutError, asyncio.CancelledError):
                    pass
        return self._recent_logs()

    async def _port_is_listening(self) -> bool:
        """Return True if another process is already actively accepting TCP connections on our port."""
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection("127.0.0.1", self.settings.llama_server_port),
                timeout=0.2,
            )
            _ = reader
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            return True
        except OSError:
            return False
        except asyncio.TimeoutError:
            return False

    def build_command(self, mmproj_offload: bool) -> list[str]:
        """Build the 8 GB VRAM-tuned `llama-server` CLI command.

        Flags:
        - `-ngl auto --fit on --fit-target <MB>`: auto-offload layers leaving host/driver headroom.
        - `-fa on -ctk q8_0 -ctv q8_0`: FlashAttention + 8-bit KV cache to fit inside 8 GB VRAM.
        - `--reasoning off`: suppress verbose Gemma 4 thought tokens for fast structured JSON.
        - `-np 1 --jinja --no-webui`: single sequential slot, Jinja chat template, minimal footprint.
        - `--no-mmproj-offload`: appended on OOM retry to keep vision projector weights in system RAM.
        """
        model_path, mmproj_path, _ = self.settings.resolved_medgemma()
        cmd = [
            str(self.settings.llama_server_bin),
            "-m",
            str(model_path),
            "--mmproj",
            str(mmproj_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.settings.llama_server_port),
            "-ngl",
            str(self.settings.medgemma_ngl),
            "--fit",
            "on",
            "--fit-target",
            str(self.settings.medgemma_fit_target_mb),
            "-c",
            str(self.settings.medgemma_ctx_size),
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--reasoning",
            "off",
            "-np",
            "1",
            "--jinja",
            "--no-webui",
        ]
        if not mmproj_offload:
            cmd.append("--no-mmproj-offload")
        return cmd

    async def _drain_logs(self, stream: asyncio.StreamReader | None) -> None:
        """Continuously drain combined stdout/stderr into the bounded ring buffer to avoid pipe stalls."""
        if stream is None:
            return
        try:
            while True:
                line_bytes = await stream.readline()
                if not line_bytes:
                    break
                line = line_bytes.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._log_lines.append(line)
                    logger.debug("[llama-server] %s", line)
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # pragma: no cover - defensive stream guard
            logger.debug("llama-server log drain ended: %s", exc)

    async def start(self, mmproj_offload: bool | None = None) -> float:
        """Start llama-server and poll GET /health until HTTP 200 (with foreign-port guard)."""
        await self.stop()

        server_bin = Path(self.settings.llama_server_bin)
        if not server_bin.is_file():
            raise LlamaServerError(
                f"llama-server binary not found at {server_bin}",
                code="MODEL_NOT_READY",
                status_code=503,
            )

        model_path, mmproj_path, _ = self.settings.resolved_medgemma()
        if not model_path.is_file() or not mmproj_path.is_file():
            raise LlamaServerError(
                f"MedGemma GGUF or mmproj weights missing ({model_path}, {mmproj_path})",
                code="MODEL_NOT_READY",
                status_code=503,
            )

        if await self._port_is_listening():
            raise LlamaServerError(
                f"Port {self.settings.llama_server_port} is already in use by another listener.",
                code="STAGE2_PORT_IN_USE",
                status_code=503,
            )

        use_offload = self.settings.medgemma_mmproj_offload if mmproj_offload is None else mmproj_offload
        cmd = self.build_command(mmproj_offload=use_offload)
        self._log_lines.clear()

        t0 = time.perf_counter()
        logger.info("Starting llama-server (mmproj_offload=%s): %s", use_offload, " ".join(cmd))

        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        self._log_task = asyncio.create_task(self._drain_logs(self._proc.stdout))

        deadline = time.monotonic() + self.settings.llama_startup_timeout_s
        health_url = f"{self.base_url}/health"

        try:
            async with httpx.AsyncClient() as client:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        break
                    if self._proc.returncode is not None:
                        logs = await self._drain_recent_logs(wait_timeout_s=0.5)
                        oom = is_oom_text(logs)
                        raise LlamaServerError(
                            f"llama-server exited prematurely with code {self._proc.returncode}: {logs[-600:]}",
                            code="STAGE2_OOM" if oom else "STAGE2_START_FAILED",
                            status_code=503,
                            is_oom=oom,
                        )
                    try:
                        resp = await client.get(health_url, timeout=min(5.0, remaining))
                        if resp.status_code == 200 and self._proc.returncode is None:
                            elapsed_ms = (time.perf_counter() - t0) * 1000.0
                            logger.info("llama-server healthy in %.1f ms", elapsed_ms)
                            return elapsed_ms
                    except httpx.HTTPError:
                        pass
                    sleep_s = min(0.25, max(0.0, deadline - time.monotonic()))
                    if sleep_s > 0.0:
                        await asyncio.sleep(sleep_s)

            logs = await self._drain_recent_logs(wait_timeout_s=0.5)
            oom = is_oom_text(logs)
            raise LlamaServerError(
                f"llama-server did not become healthy within {self.settings.llama_startup_timeout_s}s",
                code="STAGE2_OOM" if oom else "STAGE2_TIMEOUT",
                status_code=504 if not oom else 503,
                is_oom=oom,
            )
        except BaseException:
            await self.stop()
            raise

    async def _terminate_and_reap(self) -> float:
        """Send SIGTERM -> wait -> SIGKILL to the process group and cancel `_log_task` cleanly."""
        t0 = time.perf_counter()
        proc = self._proc
        log_task = self._log_task
        try:
            if proc is not None:
                if proc.returncode is None:
                    pid = proc.pid
                    try:
                        pgid = os.getpgid(pid)
                        os.killpg(pgid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    except Exception:
                        try:
                            proc.terminate()
                        except ProcessLookupError:
                            pass

                    try:
                        await asyncio.wait_for(proc.wait(), timeout=self.stop_timeout_s)
                    except asyncio.TimeoutError:
                        logger.warning(
                            "llama-server did not exit within %.1fs on SIGTERM; escalating to SIGKILL",
                            self.stop_timeout_s,
                        )
                        try:
                            pgid = os.getpgid(pid)
                            os.killpg(pgid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        except Exception:
                            try:
                                proc.kill()
                            except ProcessLookupError:
                                pass
                        try:
                            await asyncio.wait_for(proc.wait(), timeout=self.stop_timeout_s)
                        except Exception as exc:
                            logger.warning("Failed to reap llama-server pid=%s after SIGKILL: %s", pid, exc)
                else:
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=1.0)
                    except Exception:
                        pass
        finally:
            if log_task is not None:
                if not log_task.done():
                    log_task.cancel()
                try:
                    await log_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    pass
            # Retain references until termination & log cleanup finish so cancellation
            # can never orphan a live process holding ~5.5 GB VRAM.
            if self._proc is proc:
                self._proc = None
            if self._log_task is log_task:
                self._log_task = None

        return (time.perf_counter() - t0) * 1000.0

    async def stop(self) -> float:
        """Terminate and reap the llama-server process group safely even under cancellation."""
        if not self.has_active_resources() and (self._stop_task is None or self._stop_task.done()):
            return 0.0

        if self._stop_task is None or self._stop_task.done():
            self._stop_task = asyncio.create_task(self._terminate_and_reap())
        stop_task = self._stop_task

        try:
            return await asyncio.shield(stop_task)
        except asyncio.CancelledError:
            # Never abandon a live llama-server process on cancellation: wait uninterruptibly
            # for SIGTERM/SIGKILL reaping to finish before propagating CancelledError.
            while not stop_task.done():
                try:
                    await asyncio.shield(stop_task)
                except asyncio.CancelledError:
                    continue
            raise

    async def _chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 896,
        temperature: float = 0.1,
    ) -> str:
        """Send one chat completion call, draining stderr logs on failure to detect OOM crashes."""
        if not self.is_running:
            logs = await self._drain_recent_logs(wait_timeout_s=0.5)
            oom = is_oom_text(logs)
            raise LlamaServerError(
                "llama-server is not running",
                code="STAGE2_OOM" if oom else "STAGE2_NOT_RUNNING",
                status_code=503,
                is_oom=oom,
            )

        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            if self._http_client is not None:
                resp = await self._http_client.post(url, json=payload)
            else:
                async with httpx.AsyncClient(timeout=self.settings.llama_request_timeout_s) as client:
                    resp = await client.post(url, json=payload)
        except httpx.TimeoutException as exc:
            raise LlamaServerError(
                f"llama-server chat completion timed out after {self.settings.llama_request_timeout_s}s: {exc}",
                code="STAGE2_TIMEOUT",
                status_code=504,
            ) from exc
        except httpx.HTTPError as exc:
            logs = await self._drain_recent_logs(wait_timeout_s=0.5)
            oom = is_oom_text(logs) or is_oom_text(str(exc))
            raise LlamaServerError(
                f"llama-server HTTP error: {exc}",
                code="STAGE2_OOM" if oom else "STAGE2_HTTP_ERROR",
                status_code=503 if oom else 500,
                is_oom=oom,
            ) from exc

        if resp.status_code != 200:
            body = resp.text
            logs = await self._drain_recent_logs(wait_timeout_s=0.5)
            oom = is_oom_text(body) or is_oom_text(logs)
            raise LlamaServerError(
                f"llama-server returned HTTP {resp.status_code}: {body[:500]}",
                code="STAGE2_OOM" if oom else "STAGE2_HTTP_ERROR",
                status_code=503 if oom else 500,
                is_oom=oom,
            )

        try:
            data = resp.json()
        except Exception as exc:
            raise LlamaServerError(
                f"Invalid JSON from llama-server: {exc}",
                code="STAGE2_BAD_RESPONSE",
                status_code=500,
            ) from exc

        return _extract_message_content(data)

    async def analyze_single_image(
        self,
        image_data_url: str,
        *,
        modality: Modality,
        scan_variant: str,
        clinical_context: str = "",
    ) -> ClinicalReport:
        """Run multimodal MedGemma visual assessment on one 224x224 scan and parse JSON report."""
        messages = build_single_image_messages(
            image_data_url=image_data_url,
            modality=modality,
            scan_variant=scan_variant,
            clinical_context=clinical_context,
        )
        raw_text = await self._chat_completion(messages, max_tokens=896, temperature=0.1)
        return parse_clinical_report(raw_text)

    async def compare_reports(
        self,
        *,
        modality: Modality,
        report_noisy: ClinicalReport,
        report_enhanced: ClinicalReport,
        noise_level: float,
        noise_type: str,
    ) -> str:
        """Synthesize a plain-text noisy-vs-enhanced delta, falling back deterministically on non-OOM errors."""
        messages = build_comparison_messages(
            modality=modality,
            report_noisy=report_noisy,
            report_enhanced=report_enhanced,
            noise_level=noise_level,
            noise_type=noise_type,
        )
        try:
            raw_text = await self._chat_completion(messages, max_tokens=256, temperature=0.1)
            cleaned = strip_thought_and_fences(raw_text)
            if cleaned:
                return cleaned
        except LlamaServerError as exc:
            if exc.is_oom:
                raise
            logger.warning("Stage 2 comparison synthesis call failed (%s); using deterministic fallback.", exc)
        except Exception as exc:
            logger.warning("Stage 2 comparison synthesis error (%s); using deterministic fallback.", exc)

        return synthesize_comparison_fallback(report_noisy, report_enhanced)

    async def run_stage2(
        self,
        *,
        enhanced_data_url: str,
        noisy_data_url: str,
        modality: Modality,
        compare_noisy: bool,
        clinical_context: str,
        noise_level: float,
        noise_type: str,
        vram_sample_cb: Callable[[], float | None | Awaitable[float | None]] | None = None,
    ) -> dict[str, Any]:
        """Run full Stage 2 MedGemma inference with one-shot OOM `--no-mmproj-offload` retry.

        Reuses one `httpx.AsyncClient` per attempt, samples VRAM after each multimodal call to
        track peak Stage 2 usage, accumulates timings across retries, and guarantees subprocess
        reaping on error or task cancellation.
        """
        offload_attempts = [True, False] if self.settings.medgemma_mmproj_offload else [False]
        last_error: LlamaServerError | None = None

        total_stage2_start_ms = 0.0
        total_stage2_infer_ms = 0.0
        total_stage2_stop_ms = 0.0
        peak_vram_mb: float | None = None

        async def _sample_peak() -> None:
            nonlocal peak_vram_mb
            sample = await _invoke_vram_callback(vram_sample_cb)
            if sample is not None:
                peak_vram_mb = sample if peak_vram_mb is None else max(peak_vram_mb, sample)

        for attempt_idx, use_offload in enumerate(offload_attempts):
            stopped = False
            t_infer: float | None = None
            try:
                total_stage2_start_ms += await self.start(mmproj_offload=use_offload)
                t_infer = time.perf_counter()

                async with httpx.AsyncClient(timeout=self.settings.llama_request_timeout_s) as http_client:
                    self._http_client = http_client
                    try:
                        report_noisy: ClinicalReport | None = None
                        if compare_noisy:
                            report_noisy = await self.analyze_single_image(
                                noisy_data_url,
                                modality=modality,
                                scan_variant="noisy",
                                clinical_context=clinical_context,
                            )
                            await _sample_peak()

                        report_enhanced = await self.analyze_single_image(
                            enhanced_data_url,
                            modality=modality,
                            scan_variant="enhanced",
                            clinical_context=clinical_context,
                        )
                        await _sample_peak()

                        comparison_summary: str | None = None
                        if compare_noisy and report_noisy is not None:
                            comparison_summary = await self.compare_reports(
                                modality=modality,
                                report_noisy=report_noisy,
                                report_enhanced=report_enhanced,
                                noise_level=noise_level,
                                noise_type=noise_type,
                            )
                    finally:
                        self._http_client = None

                total_stage2_infer_ms += (time.perf_counter() - t_infer) * 1000.0
                total_stage2_stop_ms += await self.stop()
                stopped = True
                return {
                    "report_enhanced": report_enhanced,
                    "report_noisy": report_noisy,
                    "comparison_summary": comparison_summary,
                    "stage2_start_ms": total_stage2_start_ms,
                    "stage2_infer_ms": total_stage2_infer_ms,
                    "stage2_stop_ms": total_stage2_stop_ms,
                    "peak_stage2_mb": peak_vram_mb,
                }
            except LlamaServerError as exc:
                last_error = exc
                if t_infer is not None:
                    total_stage2_infer_ms += (time.perf_counter() - t_infer) * 1000.0
                total_stage2_stop_ms += await self.stop()
                stopped = True
                has_retry = attempt_idx == 0 and len(offload_attempts) > 1
                if exc.is_oom and has_retry:
                    logger.warning(
                        "Stage 2 CUDA OOM detected with mmproj offload enabled; "
                        "retrying once with --no-mmproj-offload."
                    )
                    continue
                raise
            finally:
                if not stopped or self.is_running or self.has_active_resources():
                    await self.stop()

        assert last_error is not None  # pragma: no cover
        raise last_error
