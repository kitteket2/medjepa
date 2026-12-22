import { memo, useEffect, useRef, useState, type DragEvent } from "react";
import {
  AlertCircle,
  CheckCircle2,
  FileImage,
  Loader2,
  Play,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  Square,
  Upload,
  X,
} from "lucide-react";
import type { ActiveStage, Modality, PresetItem } from "../types/api";

interface ControlPanelProps {
  modality: Modality;
  onModalityChange: (modality: Modality) => void;
  presets: PresetItem[];
  presetsLoading: boolean;
  presetsError: string | null;
  onRetryPresets: () => void;
  selectedPresetId: string | null;
  onSelectPreset: (preset: PresetItem) => void;
  uploadedFile: File | null;
  uploadedPreviewUrl: string | null;
  onFileSelected: (file: File) => void;
  onClearUpload: () => void;
  applySyntheticNoise: boolean;
  onApplySyntheticNoiseChange: (enabled: boolean) => void;
  noiseLevel: number;
  onNoiseLevelChange: (value: number) => void;
  compareNoisy: boolean;
  onCompareNoisyChange: (enabled: boolean) => void;
  clinicalContext: string;
  onClinicalContextChange: (text: string) => void;
  isRunning: boolean;
  activeStage: ActiveStage;
  canRun: boolean;
  errorMessage: string | null;
  onRunPipeline: () => void;
  onCancelPipeline: () => void;
}

const MODALITIES: Array<{
  id: Modality;
  label: string;
  noiseSummary: string;
}> = [
  { id: "mri", label: "MRI", noiseSummary: "Rician magnitude noise" },
  { id: "xray", label: "X-Ray", noiseSummary: "Poisson shot + Gaussian" },
  { id: "ct", label: "CT", noiseSummary: "Low-dose Poisson + motion" },
];

const ACCEPTED_EXTENSIONS = ".png,.jpg,.jpeg,.bmp,.webp,.tif,.tiff";
const ALLOWED_EXTENSIONS_RE = /\.(png|jpe?g|bmp|webp|tiff?)$/i;
const ALLOWED_MIME_TYPES = new Set([
  "image/png",
  "image/jpeg",
  "image/bmp",
  "image/x-ms-bmp",
  "image/webp",
  "image/tiff",
]);
const MAX_UPLOAD_BYTES = 15 * 1024 * 1024;

/**
 * Self-contained 1 Hz elapsed timer isolated from `App` and `ControlPanel`
 * so per-second ticks do not re-render heavy viewport/report trees.
 */
function ElapsedTimer({ isRunning }: { isRunning: boolean }) {
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  useEffect(() => {
    if (!isRunning) {
      setElapsedSeconds(0);
      return;
    }
    setElapsedSeconds(0);
    const timerId = window.setInterval(() => {
      setElapsedSeconds((s) => s + 1);
    }, 1000);
    return () => window.clearInterval(timerId);
  }, [isRunning]);

  return <span className="font-mono text-cyan-300">{elapsedSeconds}s</span>;
}

export const ControlPanel = memo(function ControlPanel({
  modality,
  onModalityChange,
  presets,
  presetsLoading,
  presetsError,
  onRetryPresets,
  selectedPresetId,
  onSelectPreset,
  uploadedFile,
  uploadedPreviewUrl,
  onFileSelected,
  onClearUpload,
  applySyntheticNoise,
  onApplySyntheticNoiseChange,
  noiseLevel,
  onNoiseLevelChange,
  compareNoisy,
  onCompareNoisyChange,
  clinicalContext,
  onClinicalContextChange,
  isRunning,
  activeStage,
  canRun,
  errorMessage,
  onRunPipeline,
  onCancelPipeline,
}: ControlPanelProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [fileValidationError, setFileValidationError] = useState<string | null>(null);

  const handleCandidateFile = (file: File | undefined | null) => {
    if (!file) return;
    if (file.size === 0) {
      setFileValidationError(
        "Selected file is empty (0 bytes). Please choose a valid scan image."
      );
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setFileValidationError("File exceeds 15 MiB limit. Please select a smaller scan image.");
      return;
    }

    const mime = file.type.trim().toLowerCase();
    const hasAllowedExtension = ALLOWED_EXTENSIONS_RE.test(file.name);
    // Reject unsupported image/* types (e.g. SVG/GIF/AVIF) and enforce extension validation
    // even when the browser leaves `file.type` empty or reports `application/octet-stream`.
    const isAllowedFormat =
      mime.length > 0
        ? ALLOWED_MIME_TYPES.has(mime) ||
          (mime === "application/octet-stream" && hasAllowedExtension)
        : hasAllowedExtension;

    if (!isAllowedFormat) {
      setFileValidationError(
        "Unsupported file format. Accepted: PNG, JPEG, BMP, WEBP, TIFF."
      );
      return;
    }

    setFileValidationError(null);
    onFileSelected(file);
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!isRunning) setIsDragging(true);
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
      setIsDragging(false);
    }
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (isRunning) return;
    const dropped = event.dataTransfer.files?.[0];
    handleCandidateFile(dropped);
  };

  const activeModalityInfo = MODALITIES.find((m) => m.id === modality) ?? MODALITIES[1];
  const effectiveNoiseActive = applySyntheticNoise && noiseLevel > 0;

  return (
    <aside className="flex flex-col gap-4 rounded-2xl border border-slate-800/90 bg-[#111827] p-4 shadow-xl shadow-black/30 sm:p-5">
      {/* Modality Selector */}
      <section>
        <div className="mb-2 flex items-center justify-between gap-2">
          <span
            id="modality-selector-label"
            className="text-xs font-semibold uppercase tracking-wider text-slate-400"
          >
            1. Imaging Modality
          </span>
          <span
            className={`font-mono text-[11px] ${
              applySyntheticNoise ? "text-cyan-400" : "text-slate-500"
            }`}
          >
            {applySyntheticNoise ? activeModalityInfo.noiseSummary : "Synthetic noise OFF"}
          </span>
        </div>
        <div
          role="group"
          aria-labelledby="modality-selector-label"
          className="grid grid-cols-3 gap-2"
        >
          {MODALITIES.map((item) => {
            const active = modality === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-pressed={active}
                disabled={isRunning}
                onClick={() => onModalityChange(item.id)}
                className={`rounded-xl border px-3 py-2 text-center text-sm font-medium transition ${
                  active
                    ? "border-cyan-400/70 bg-cyan-500/15 text-cyan-200 shadow-sm shadow-cyan-950/60"
                    : "border-slate-800 bg-[#0b1120] text-slate-400 hover:border-slate-700 hover:text-slate-200"
                } disabled:cursor-not-allowed disabled:opacity-60`}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </section>

      {/* Demo Presets */}
      <section>
        <div className="mb-2 flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            2. Demo Scan Presets
          </span>
          {presets.length > 0 && (
            <span className="text-[11px] text-slate-500">{presets.length} available</span>
          )}
        </div>

        {presetsLoading ? (
          <div className="flex items-center gap-2 rounded-xl border border-slate-800 bg-[#0b1120] px-3 py-4 text-xs text-slate-400">
            <Loader2 className="h-4 w-4 animate-spin text-cyan-400" />
            <span>Loading demo presets from /api/presets...</span>
          </div>
        ) : presetsError ? (
          <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-3 text-xs text-amber-200">
            <div className="flex items-start justify-between gap-2">
              <div className="space-y-1">
                <p className="font-medium text-amber-300">Presets Unavailable</p>
                <p className="text-amber-200/80">
                  {presetsError} You can still drop a local scan below and retry once the API is
                  ready.
                </p>
              </div>
              <button
                type="button"
                onClick={onRetryPresets}
                className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-1 text-[11px] font-medium text-amber-200 hover:bg-amber-500/20"
              >
                <RefreshCw className="h-3 w-3" />
                Retry
              </button>
            </div>
          </div>
        ) : presets.length === 0 ? (
          <div className="flex items-center justify-between gap-2 rounded-xl border border-slate-800 bg-[#0b1120] px-3 py-3 text-xs text-slate-400">
            <span>No demo presets found. Upload a local scan below.</span>
            <button
              type="button"
              onClick={onRetryPresets}
              className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-300 hover:border-cyan-500/40 hover:text-cyan-200"
            >
              <RefreshCw className="h-3 w-3" />
              Reload
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-1">
            {presets.map((preset) => {
              const isSelected = !uploadedFile && selectedPresetId === preset.id;
              const matchesModality = preset.modality === modality;
              return (
                <button
                  key={preset.id}
                  type="button"
                  disabled={isRunning}
                  onClick={() => {
                    setFileValidationError(null);
                    onSelectPreset(preset);
                  }}
                  className={`group flex items-center gap-3 rounded-xl border p-2.5 text-left transition ${
                    isSelected
                      ? "border-cyan-400/70 bg-cyan-500/10 shadow-sm shadow-cyan-950/50"
                      : matchesModality
                        ? "border-slate-700/80 bg-[#0b1120] hover:border-cyan-500/40"
                        : "border-slate-800/80 bg-[#0b1120]/70 opacity-80 hover:border-slate-700 hover:opacity-100"
                  } disabled:cursor-not-allowed disabled:opacity-60`}
                >
                  <img
                    src={preset.preview_data_url || preset.image_url}
                    alt={preset.label}
                    className="h-12 w-12 shrink-0 rounded-lg border border-slate-700/80 bg-black object-cover"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-xs font-semibold text-slate-100">
                        {preset.label}
                      </span>
                      <span
                        className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[10px] uppercase ${
                          preset.modality === "mri"
                            ? "bg-indigo-500/20 text-indigo-300"
                            : preset.modality === "xray"
                              ? "bg-cyan-500/20 text-cyan-300"
                              : "bg-emerald-500/20 text-emerald-300"
                        }`}
                      >
                        {preset.modality}
                      </span>
                    </div>
                    <p className="mt-0.5 line-clamp-1 text-[11px] text-slate-400">
                      {preset.description}
                    </p>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </section>

      {/* Drag & Drop Image Upload */}
      <section>
        <div className="mb-2 flex items-center justify-between">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Or Upload Custom Scan
          </span>
          {uploadedFile && (
            <button
              type="button"
              disabled={isRunning}
              onClick={() => {
                setFileValidationError(null);
                onClearUpload();
              }}
              className="inline-flex items-center gap-1 text-[11px] font-medium text-rose-300 hover:text-rose-200 disabled:opacity-50"
            >
              <X className="h-3 w-3" />
              Use Preset Instead
            </button>
          )}
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept={ACCEPTED_EXTENSIONS}
          className="hidden"
          onChange={(e) => {
            handleCandidateFile(e.target.files?.[0]);
            e.target.value = "";
          }}
        />

        {uploadedFile ? (
          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            className={`flex items-center gap-3 rounded-xl border p-2.5 transition ${
              isDragging
                ? "border-cyan-400 bg-cyan-500/10"
                : "border-emerald-500/40 bg-emerald-950/20"
            }`}
          >
            {uploadedPreviewUrl ? (
              <img
                src={uploadedPreviewUrl}
                alt="Uploaded medical scan preview"
                className="h-14 w-14 shrink-0 rounded-lg border border-emerald-500/30 bg-black object-cover"
              />
            ) : (
              <div className="flex h-14 w-14 shrink-0 items-center justify-center rounded-lg border border-emerald-500/30 bg-black">
                <FileImage className="h-5 w-5 text-emerald-400/70" />
              </div>
            )}
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-emerald-200">
                <FileImage className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                <span className="truncate">{uploadedFile.name}</span>
              </div>
              <p className="mt-0.5 font-mono text-[11px] text-slate-400">
                {(uploadedFile.size / 1024).toFixed(1)} KiB &bull; Normalized to 224&times;224 RGB
              </p>
            </div>
            <button
              type="button"
              disabled={isRunning}
              onClick={() => fileInputRef.current?.click()}
              className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-300 hover:border-cyan-500/50 hover:text-cyan-200 disabled:opacity-50"
            >
              Replace
            </button>
          </div>
        ) : (
          <div
            role="button"
            tabIndex={0}
            aria-label="Upload custom medical scan"
            onClick={() => !isRunning && fileInputRef.current?.click()}
            onKeyDown={(e) => {
              if ((e.key === "Enter" || e.key === " ") && !isRunning) {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed px-4 py-4 text-center transition ${
              isDragging
                ? "border-cyan-400 bg-cyan-500/10"
                : "border-slate-700 bg-[#0b1120] hover:border-cyan-500/50 hover:bg-[#0f172a]"
            } ${isRunning ? "pointer-events-none opacity-60" : ""}`}
          >
            <Upload className="mb-1.5 h-5 w-5 text-cyan-400" />
            <p className="text-xs font-medium text-slate-200">
              Drop scan image here or <span className="text-cyan-400">browse file</span>
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              PNG, JPEG, BMP, WEBP, TIFF &bull; Max 15 MiB
            </p>
          </div>
        )}

        {fileValidationError && (
          <p role="alert" className="mt-1.5 text-xs text-rose-400">
            {fileValidationError}
          </p>
        )}
      </section>

      {/* Synthetic Noise Controls */}
      <section className="rounded-xl border border-slate-800 bg-[#0b1120] p-3.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="h-4 w-4 text-cyan-400" />
            <span className="text-xs font-semibold text-slate-200">
              Synthetic Noise Injection
            </span>
          </div>
          <label className="relative inline-flex cursor-pointer items-center">
            <input
              type="checkbox"
              aria-label="Enable synthetic noise injection"
              className="peer sr-only"
              disabled={isRunning}
              checked={applySyntheticNoise}
              onChange={(e) => onApplySyntheticNoiseChange(e.target.checked)}
            />
            <div className="h-5 w-9 rounded-full bg-slate-700 transition peer-checked:bg-cyan-500 peer-focus-visible:ring-2 peer-focus-visible:ring-cyan-400/70 peer-disabled:opacity-50 after:absolute after:left-0.5 after:top-0.5 after:h-4 after:w-4 after:rounded-full after:bg-white after:transition-all peer-checked:after:translate-x-4" />
          </label>
        </div>

        <div className="mt-3">
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <span className="text-slate-400">Degradation Intensity</span>
            <span className="font-mono font-semibold text-cyan-300">
              {applySyntheticNoise ? noiseLevel.toFixed(2) : "OFF"}
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            disabled={isRunning || !applySyntheticNoise}
            value={noiseLevel}
            onChange={(e) => onNoiseLevelChange(Number(e.target.value))}
            aria-label="Synthetic noise level"
            className="med-slider w-full disabled:cursor-not-allowed disabled:opacity-40"
          />
          <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-500">
            <span>0.00 (Clean)</span>
            <span>0.50 (Moderate)</span>
            <span>1.00 (Severe)</span>
          </div>
          {!effectiveNoiseActive ? (
            <p className="mt-2 text-[11px] text-slate-400">
              Ground-truth PSNR/SSIM will be omitted because no synthetic degradation is
              added; I-JEPA still restores the raw scan.
            </p>
          ) : null}
        </div>
      </section>

      {/* Compare Mode & Clinical Context */}
      <section className="space-y-3 rounded-xl border border-slate-800 bg-[#0b1120] p-3.5">
        <div className="flex items-start justify-between gap-3">
          <div>
            <span className="block text-xs font-semibold text-slate-200">
              {effectiveNoiseActive
                ? "Compare Noisy vs Enhanced Report"
                : "Compare Raw vs Enhanced Report"}
            </span>
            <span className="text-[11px] text-slate-400">
              Runs MedGemma 2 on both inputs + generates delta summary
            </span>
          </div>
          <label className="relative mt-0.5 inline-flex shrink-0 cursor-pointer items-center">
            <input
              type="checkbox"
              aria-label="Compare baseline vs enhanced report"
              className="peer sr-only"
              disabled={isRunning}
              checked={compareNoisy}
              onChange={(e) => onCompareNoisyChange(e.target.checked)}
            />
            <div className="h-5 w-9 rounded-full bg-slate-700 transition peer-checked:bg-emerald-500 peer-focus-visible:ring-2 peer-focus-visible:ring-emerald-400/70 peer-disabled:opacity-50 after:absolute after:left-0.5 after:top-0.5 after:h-4 after:w-4 after:rounded-full after:bg-white after:transition-all peer-checked:after:translate-x-4" />
          </label>
        </div>

        <div>
          <div className="mb-1 flex items-center justify-between">
            <label
              htmlFor="clinical-context-input"
              className="text-xs font-medium text-slate-300"
            >
              Optional Clinical Context
            </label>
            <span className="font-mono text-[10px] text-slate-500">
              {clinicalContext.length}/500
            </span>
          </div>
          <textarea
            id="clinical-context-input"
            rows={2}
            maxLength={500}
            disabled={isRunning}
            value={clinicalContext}
            onChange={(e) => onClinicalContextChange(e.target.value)}
            placeholder="e.g., Persistent cough, rule out lower-lobe opacity..."
            className="w-full resize-none rounded-lg border border-slate-800 bg-[#090d16] px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-500/60 focus:outline-none disabled:opacity-60"
          />
        </div>
      </section>

      {/* Run Pipeline CTA + Live Stage Stepper */}
      <div className="space-y-3">
        <div className="flex gap-2">
          <button
            type="button"
            disabled={isRunning || !canRun}
            onClick={onRunPipeline}
            className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-cyan-500 to-emerald-500 px-4 py-3 text-sm font-semibold text-slate-950 shadow-lg shadow-cyan-950/50 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-45"
          >
            {isRunning ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>
                  {activeStage === "stage2_medgemma"
                    ? "Stage 2: MedGemma 2 Analyzing..."
                    : "Stage 1: I-JEPA Restoring..."}
                </span>
              </>
            ) : (
              <>
                <Play className="h-4 w-4 fill-current" />
                <span>Run Pipeline</span>
              </>
            )}
          </button>

          {isRunning && (
            <button
              type="button"
              onClick={onCancelPipeline}
              title="Cancel active request"
              className="inline-flex items-center justify-center gap-1 rounded-xl border border-rose-500/40 bg-rose-950/40 px-3 py-3 text-xs font-medium text-rose-200 transition hover:bg-rose-900/50"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              <span>Stop</span>
            </button>
          )}
        </div>

        {/* Live Stage Progress Card while Running */}
        {isRunning && (
          <div className="rounded-xl border border-cyan-500/30 bg-cyan-950/20 p-3 text-xs">
            <div className="mb-2 flex items-center justify-between">
              <span className="flex items-center gap-1.5 font-semibold text-cyan-200">
                <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
                Sequential Pipeline Execution
              </span>
              <ElapsedTimer isRunning={isRunning} />
            </div>
            <div className="space-y-1.5 text-[11px]">
              <div className="flex items-center gap-2">
                {activeStage === "stage2_medgemma" ? (
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                ) : (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-400" />
                )}
                <span
                  className={
                    activeStage === "stage2_medgemma"
                      ? "text-emerald-300"
                      : "font-medium text-cyan-100"
                  }
                >
                  {activeStage === "stage2_medgemma"
                    ? "Stage 1: I-JEPA Restored & GPU Unloaded"
                    : "Stage 1: I-JEPA Restoring & Unloading GPU..."}
                </span>
              </div>
              <div className="flex items-center gap-2">
                {activeStage === "stage2_medgemma" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-emerald-400" />
                ) : (
                  <span className="h-3.5 w-3.5 rounded-full border border-slate-600" />
                )}
                <span
                  className={
                    activeStage === "stage2_medgemma"
                      ? "font-medium text-emerald-200"
                      : "text-slate-400"
                  }
                >
                  Stage 2: MedGemma 2 Analyzing via llama-server...
                </span>
              </div>
            </div>
          </div>
        )}

        {/* Error Banner */}
        {errorMessage && (
          <div
            role="alert"
            className="flex items-start gap-2.5 rounded-xl border border-rose-500/40 bg-rose-950/35 p-3 text-xs text-rose-200"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
            <div className="leading-relaxed">{errorMessage}</div>
          </div>
        )}
      </div>
    </aside>
  );
});
