"""FastAPI application exposing MedJEPA's frozen HTTP endpoints."""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend import __version__
from backend.config import HEALTH_DISCLAIMER, Settings, get_settings
from backend.orchestrator import PipelineError, VRAMOrchestrator
from backend.presets import PresetStore, infer_modality_from_text
from backend.schemas import (
    AnalyzeResponse,
    ErrorResponse,
    ErrorStage,
    HealthResponse,
    Modality,
    PresetsResponse,
)

logger = logging.getLogger(__name__)


def _resolve_modality(
    modality: Literal["mri", "xray", "ct", "auto"],
    preset_id: str | None,
    filename: str | None,
    preset_store: PresetStore,
) -> Modality:
    """Resolve `modality='auto'` via metadata-only preset lookup or filename/ID heuristics."""
    if modality != "auto":
        return modality

    if preset_id:
        preset_mod = preset_store.get_preset_modality(preset_id)
        if preset_mod is not None:
            return preset_mod

    return infer_modality_from_text(preset_id or filename or "")


def _decode_base64_image(raw_b64: str, max_bytes: int) -> bytes:
    """Validate and decode a base64 or data-URI image payload, bounding size before decoding."""
    payload = raw_b64.strip()
    if payload.startswith("data:"):
        header, _, data_part = payload.partition(",")
        if ";base64" not in header.lower() or not data_part:
            raise PipelineError(
                "Invalid data URI for image_base64.",
                code="INVALID_INPUT",
                stage="validation",
                status_code=400,
            )
        payload = data_part.strip()

    # Enforce encoded length upper bound BEFORE allocating decoded bytes in memory.
    max_b64_len = ((max_bytes + 2) // 3) * 4
    if not payload or len(payload) > max_b64_len:
        raise PipelineError(
            f"Decoded image_base64 must be between 1 byte and {max_bytes} bytes.",
            code="INVALID_INPUT",
            stage="validation",
            status_code=400,
        )

    try:
        decoded = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise PipelineError(
            f"Corrupt base64 image payload: {exc}",
            code="INVALID_INPUT",
            stage="validation",
            status_code=400,
        ) from exc
    if not decoded or len(decoded) > max_bytes:
        raise PipelineError(
            f"Decoded image_base64 must be between 1 byte and {max_bytes} bytes.",
            code="INVALID_INPUT",
            stage="validation",
            status_code=400,
        )
    return decoded


def create_app(
    settings: Settings | None = None,
    orchestrator: VRAMOrchestrator | None = None,
    preset_store: PresetStore | None = None,
) -> FastAPI:
    """Construct the FastAPI application with injectable settings, orchestrator, and preset store."""
    cfg = settings or get_settings()
    orch = orchestrator or VRAMOrchestrator(cfg)
    presets = preset_store or PresetStore(cfg.demo_samples_path)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        try:
            yield
        finally:
            await app_instance.state.orchestrator.shutdown()

    app = FastAPI(
        title="MedJEPA API",
        description="Sequential I-JEPA medical image restoration and MedGemma 2 analysis API.",
        version=__version__,
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.orchestrator = orch
    app.state.preset_store = presets

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(PipelineError)
    async def handle_pipeline_error(_request: Request, exc: PipelineError) -> JSONResponse:
        err = ErrorResponse(detail=exc.detail, code=exc.code, stage=exc.stage)
        return JSONResponse(status_code=exc.status_code, content=err.model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        err = ErrorResponse(
            detail=f"Request validation failed: {exc.errors()}",
            code="VALIDATION_ERROR",
            stage="validation",
        )
        return JSONResponse(status_code=422, content=err.model_dump())

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception on %s %s", request.method, request.url.path, exc_info=exc)
        active = getattr(request.app.state.orchestrator, "active_stage", "idle")
        stage: ErrorStage = active if active in {"stage1_ijepa", "stage2_medgemma"} else "validation"
        err = ErrorResponse(
            detail="An unexpected internal server error occurred.",
            code="INTERNAL_ERROR",
            stage=stage,
        )
        return JSONResponse(status_code=500, content=err.model_dump())

    @app.get("/api/health", response_model=HealthResponse)
    async def get_health(request: Request) -> HealthResponse:
        cur_settings: Settings = request.app.state.settings
        cur_orch: VRAMOrchestrator = request.app.state.orchestrator

        vram = await asyncio.to_thread(cur_orch.get_vram_info)
        ijepa_ready = cur_settings.ijepa_ready()
        model_path, mmproj_path, medgemma_name = cur_settings.resolved_medgemma()
        medgemma_ready = model_path.is_file() and mmproj_path.is_file()
        llama_bin_ready = cur_settings.llama_server_ready()
        gpu_available = bool(vram.get("gpu_available", False))

        # Report "ok" only when Stage 1 + Stage 2 weights, GPU, and llama-server binary are all ready.
        status_val: Literal["ok", "degraded"] = (
            "ok" if (ijepa_ready and medgemma_ready and gpu_available and llama_bin_ready) else "degraded"
        )
        return HealthResponse(
            status=status_val,
            active_stage=cur_orch.active_stage,
            gpu_available=gpu_available,
            gpu_name=vram.get("gpu_name"),
            vram_total_mb=vram.get("vram_total_mb"),
            vram_free_mb=vram.get("vram_free_mb"),
            vram_used_mb=vram.get("vram_used_mb"),
            ijepa_checkpoint_ready=ijepa_ready,
            medgemma_weights_ready=medgemma_ready,
            medgemma_model_name=medgemma_name,
            disclaimer=HEALTH_DISCLAIMER,
        )

    @app.get("/api/presets", response_model=PresetsResponse)
    async def get_presets(request: Request) -> PresetsResponse:
        cur_presets: PresetStore = request.app.state.preset_store
        preset_items = await asyncio.to_thread(cur_presets.list_presets)
        return PresetsResponse(presets=preset_items)

    @app.get("/api/presets/{preset_id}/image")
    async def get_preset_image(preset_id: str, request: Request) -> Response:
        cur_presets: PresetStore = request.app.state.preset_store
        img_bytes = await asyncio.to_thread(cur_presets.get_preset_image_bytes, preset_id)
        if img_bytes is None:
            raise PipelineError(
                f"Preset '{preset_id}' not found.",
                code="PRESET_NOT_FOUND",
                stage="validation",
                status_code=404,
            )
        return Response(
            content=img_bytes,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.post("/api/analyze", response_model=AnalyzeResponse)
    async def post_analyze(
        request: Request,
        file: UploadFile | None = File(default=None),
        preset_id: str | None = Form(default=None),
        image_base64: str | None = Form(default=None),
        modality: Literal["mri", "xray", "ct", "auto"] = Form(default="xray"),
        apply_synthetic_noise: bool = Form(default=True),
        noise_level: float = Form(default=0.35, ge=0.0, le=1.0),
        add_synthetic_noise: float | None = Form(default=None, ge=0.0, le=1.0),
        compare_noisy: bool = Form(default=True),
        clinical_context: str = Form(default="", max_length=500),
    ) -> AnalyzeResponse:
        cur_settings: Settings = request.app.state.settings
        cur_orch: VRAMOrchestrator = request.app.state.orchestrator
        cur_presets: PresetStore = request.app.state.preset_store

        norm_preset = preset_id.strip() if preset_id and preset_id.strip() else None
        norm_b64 = image_base64.strip() if image_base64 and image_base64.strip() else None
        has_file = file is not None and bool(file.filename and file.filename.strip())

        # Convenience override: `add_synthetic_noise` (when supplied) takes precedence over
        # both `apply_synthetic_noise` and `noise_level` (`0.0` disables noise, `> 0` enables it).
        if add_synthetic_noise is not None:
            apply_synthetic_noise = add_synthetic_noise > 0.0
            noise_level = add_synthetic_noise

        source_count = int(has_file) + int(norm_preset is not None) + int(norm_b64 is not None)
        if source_count != 1:
            raise PipelineError(
                "Provide exactly one image source: 'file', 'preset_id', or 'image_base64'.",
                code="INVALID_INPUT",
                stage="validation",
                status_code=400,
            )

        resolved_modality = await asyncio.to_thread(
            _resolve_modality,
            modality,
            norm_preset,
            file.filename if has_file and file is not None else None,
            cur_presets,
        )

        raw_image_bytes: bytes
        if has_file and file is not None:
            # Read at most max_upload_bytes + 1 bytes to bound memory before rejecting oversized uploads.
            raw_image_bytes = await file.read(cur_settings.max_upload_bytes + 1)
            if not raw_image_bytes or len(raw_image_bytes) > cur_settings.max_upload_bytes:
                raise PipelineError(
                    f"Uploaded file must be between 1 byte and {cur_settings.max_upload_bytes} bytes.",
                    code="INVALID_INPUT",
                    stage="validation",
                    status_code=400,
                )
        elif norm_preset is not None:
            preset_bytes = await asyncio.to_thread(cur_presets.get_preset_image_bytes, norm_preset)
            if preset_bytes is None:
                raise PipelineError(
                    f"Unknown preset_id '{norm_preset}'.",
                    code="PRESET_NOT_FOUND",
                    stage="validation",
                    status_code=404,
                )
            raw_image_bytes = preset_bytes
        else:
            if norm_b64 is None:  # pragma: no cover - guarded by source_count == 1
                raise PipelineError(
                    "Provide exactly one image source: 'file', 'preset_id', or 'image_base64'.",
                    code="INVALID_INPUT",
                    stage="validation",
                    status_code=400,
                )
            raw_image_bytes = await asyncio.to_thread(
                _decode_base64_image, norm_b64, cur_settings.max_upload_bytes
            )

        return await cur_orch.run_pipeline(
            raw_image_bytes=raw_image_bytes,
            modality=resolved_modality,
            apply_synthetic_noise=apply_synthetic_noise,
            noise_level=noise_level,
            compare_noisy=compare_noisy,
            clinical_context=clinical_context,
        )

    return app


app = create_app()
