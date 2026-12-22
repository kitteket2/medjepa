"""FastAPI application exposing MedJEPA's frozen HTTP endpoints."""

from __future__ import annotations

import base64
import binascii
import re
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import HEALTH_DISCLAIMER, Settings, get_settings
from backend.orchestrator import PipelineError, VRAMOrchestrator
from backend.presets import PresetStore
from backend.schemas import (
    AnalyzeResponse,
    ErrorResponse,
    HealthResponse,
    Modality,
    PresetsResponse,
)


def _resolve_modality(
    modality: Literal["mri", "xray", "ct", "auto"],
    preset_id: str | None,
    filename: str | None,
    preset_store: PresetStore,
) -> Modality:
    if modality != "auto":
        return modality

    if preset_id:
        for item in preset_store.list_presets():
            if item.id == preset_id:
                return item.modality

    hint = (preset_id or filename or "").strip().lower()
    if "mri" in hint:
        return "mri"
    if "xray" in hint or "x-ray" in hint or "x_ray" in hint:
        return "xray"
    if re.search(r"(?:^|[^a-z])ct", hint):
        return "ct"
    return "xray"


def _decode_base64_image(raw_b64: str, max_bytes: int) -> bytes:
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
        version="1.0.0",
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
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        err = ErrorResponse(
            detail=f"Internal server error: {exc}",
            code="INTERNAL_ERROR",
            stage="validation",
        )
        return JSONResponse(status_code=500, content=err.model_dump())

    @app.get("/api/health", response_model=HealthResponse)
    async def get_health(request: Request) -> HealthResponse:
        cur_settings: Settings = request.app.state.settings
        cur_orch: VRAMOrchestrator = request.app.state.orchestrator

        vram = cur_orch.get_vram_info()
        ijepa_ready = cur_settings.ijepa_ready()
        medgemma_ready = cur_settings.medgemma_ready()
        _, _, medgemma_name = cur_settings.resolved_medgemma()

        status_val: Literal["ok", "degraded"] = "ok" if (ijepa_ready and medgemma_ready) else "degraded"
        return HealthResponse(
            status=status_val,
            active_stage=cur_orch.active_stage,
            gpu_available=bool(vram.get("gpu_available", False)),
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
        return PresetsResponse(presets=cur_presets.list_presets())

    @app.get("/api/presets/{preset_id}/image")
    async def get_preset_image(preset_id: str, request: Request) -> Response:
        cur_presets: PresetStore = request.app.state.preset_store
        img_bytes = cur_presets.get_preset_image_bytes(preset_id)
        if img_bytes is None:
            raise PipelineError(
                f"Preset '{preset_id}' not found.",
                code="PRESET_NOT_FOUND",
                stage="validation",
                status_code=404,
            )
        return Response(content=img_bytes, media_type="image/png")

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

        if add_synthetic_noise is not None:
            apply_synthetic_noise = add_synthetic_noise > 0.0
            noise_level = add_synthetic_noise

        resolved_modality = _resolve_modality(
            modality,
            norm_preset,
            file.filename if has_file and file is not None else None,
            cur_presets,
        )

        source_count = int(has_file) + int(norm_preset is not None) + int(norm_b64 is not None)
        if source_count != 1:
            raise PipelineError(
                "Provide exactly one image source: 'file', 'preset_id', or 'image_base64'.",
                code="INVALID_INPUT",
                stage="validation",
                status_code=400,
            )

        raw_image_bytes: bytes
        if has_file and file is not None:
            raw_image_bytes = await file.read()
            if not raw_image_bytes or len(raw_image_bytes) > cur_settings.max_upload_bytes:
                raise PipelineError(
                    f"Uploaded file must be between 1 byte and {cur_settings.max_upload_bytes} bytes.",
                    code="INVALID_INPUT",
                    stage="validation",
                    status_code=400,
                )
        elif norm_preset is not None:
            preset_bytes = cur_presets.get_preset_image_bytes(norm_preset)
            if preset_bytes is None:
                raise PipelineError(
                    f"Unknown preset_id '{norm_preset}'.",
                    code="PRESET_NOT_FOUND",
                    stage="validation",
                    status_code=404,
                )
            raw_image_bytes = preset_bytes
        else:
            assert norm_b64 is not None
            raw_image_bytes = _decode_base64_image(norm_b64, cur_settings.max_upload_bytes)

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
