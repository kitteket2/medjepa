"""Pydantic schemas matching the frozen MedJEPA HTTP API contract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Modality = Literal["mri", "xray", "ct"]
ActiveStage = Literal["idle", "stage1_ijepa", "stage2_medgemma"]
ErrorStage = Literal["stage1_ijepa", "stage2_medgemma", "validation"]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    active_stage: ActiveStage
    gpu_available: bool
    gpu_name: str | None = None
    vram_total_mb: float | None = None
    vram_free_mb: float | None = None
    vram_used_mb: float | None = None
    ijepa_checkpoint_ready: bool
    medgemma_weights_ready: bool
    medgemma_model_name: str
    disclaimer: str


class PresetItem(BaseModel):
    id: str
    label: str
    modality: Modality
    description: str
    default_noise_level: float = Field(ge=0.0, le=1.0)
    image_url: str
    preview_data_url: str


class PresetsResponse(BaseModel):
    presets: list[PresetItem]


class AnalyzeImages(BaseModel):
    reference_clean_base64: str | None = None
    noisy_input_base64: str
    enhanced_base64: str


class AnalyzeMetrics(BaseModel):
    psnr_noisy_db: float | None = None
    psnr_enhanced_db: float | None = None
    psnr_gain_db: float | None = None
    ssim_noisy: float | None = None
    ssim_enhanced: float | None = None
    ssim_gain: float | None = None
    laplacian_var_noisy: float
    laplacian_var_enhanced: float


class AnalyzeTimings(BaseModel):
    stage1_load_ms: float
    stage1_infer_ms: float
    stage1_unload_ms: float
    stage2_start_ms: float
    stage2_infer_ms: float
    stage2_stop_ms: float
    total_ms: float


class VRAMTelemetry(BaseModel):
    baseline_mb: float | None = None
    peak_stage1_mb: float | None = None
    after_stage1_unload_mb: float | None = None
    peak_stage2_mb: float | None = None
    after_stage2_unload_mb: float | None = None


class ClinicalReport(BaseModel):
    summary: str
    findings: list[str]
    image_quality_assessment: str
    anatomical_observations: str
    recommended_follow_up: str
    confidence_note: str
    raw_text: str


class AnalyzeResponse(BaseModel):
    request_id: str
    modality: Modality
    noise_applied: bool
    noise_level: float = Field(ge=0.0, le=1.0)
    noise_type: str
    images: AnalyzeImages
    metrics: AnalyzeMetrics
    timings_ms: AnalyzeTimings
    vram_telemetry: VRAMTelemetry
    medgemma_model: str
    report_enhanced: ClinicalReport
    report_noisy: ClinicalReport | None = None
    comparison_summary: str | None = None
    disclaimer: str


class ErrorResponse(BaseModel):
    detail: str
    code: str
    stage: ErrorStage
