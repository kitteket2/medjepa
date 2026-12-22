export type Modality = "mri" | "xray" | "ct";

export type ActiveStage = "idle" | "stage1_ijepa" | "stage2_medgemma";

export type ErrorStage = "stage1_ijepa" | "stage2_medgemma" | "validation";

export interface HealthResponse {
  status: "ok" | "degraded";
  active_stage: ActiveStage;
  gpu_available: boolean;
  gpu_name: string | null;
  vram_total_mb: number | null;
  vram_free_mb: number | null;
  vram_used_mb: number | null;
  ijepa_checkpoint_ready: boolean;
  medgemma_weights_ready: boolean;
  medgemma_model_name: string;
  disclaimer: string;
}

export interface PresetItem {
  id: string;
  label: string;
  modality: Modality;
  description: string;
  default_noise_level: number;
  image_url: string;
  preview_data_url: string;
}

export interface PresetsResponse {
  presets: PresetItem[];
}

export interface AnalyzeImages {
  reference_clean_base64: string | null;
  noisy_input_base64: string;
  enhanced_base64: string;
}

export interface AnalyzeMetrics {
  psnr_noisy_db: number | null;
  psnr_enhanced_db: number | null;
  psnr_gain_db: number | null;
  ssim_noisy: number | null;
  ssim_enhanced: number | null;
  ssim_gain: number | null;
  laplacian_var_noisy: number;
  laplacian_var_enhanced: number;
}

export interface AnalyzeTimings {
  stage1_load_ms: number;
  stage1_infer_ms: number;
  stage1_unload_ms: number;
  stage2_start_ms: number;
  stage2_infer_ms: number;
  stage2_stop_ms: number;
  total_ms: number;
}

export interface VramTelemetry {
  baseline_mb: number | null;
  peak_stage1_mb: number | null;
  after_stage1_unload_mb: number | null;
  peak_stage2_mb: number | null;
  after_stage2_unload_mb: number | null;
}

export interface ClinicalReport {
  summary: string;
  findings: string[];
  image_quality_assessment: string;
  anatomical_observations: string;
  recommended_follow_up: string;
  confidence_note: string;
  raw_text: string;
}

export interface AnalyzeResponse {
  request_id: string;
  modality: Modality;
  noise_applied: boolean;
  noise_level: number;
  noise_type: string;
  images: AnalyzeImages;
  metrics: AnalyzeMetrics;
  timings_ms: AnalyzeTimings;
  vram_telemetry: VramTelemetry;
  medgemma_model: string;
  report_enhanced: ClinicalReport;
  report_noisy: ClinicalReport | null;
  comparison_summary: string | null;
  disclaimer: string;
}

export interface ApiErrorBody {
  detail: string | Array<{ msg?: string; loc?: Array<string | number> }>;
  code?: string;
  stage?: ErrorStage;
}

export interface AnalyzeRequestParams {
  file?: File | null;
  presetId?: string | null;
  modality: Modality;
  applySyntheticNoise: boolean;
  noiseLevel: number;
  compareNoisy: boolean;
  clinicalContext: string;
}
