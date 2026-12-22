import { memo, useEffect, useRef, useState, type DragEvent } from "react";
import { FileImage, Loader2, RefreshCw, Upload, X } from "lucide-react";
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

const MODALITIES: Array<{ id: Modality; label: string }> = [
  { id: "mri", label: "MRI" },
  { id: "xray", label: "X-Ray" },
  { id: "ct", label: "CT" },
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

  return <span className="font-mono tabular-nums text-[#a3a3a3]">{elapsedSeconds}s</span>;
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

  return (
    <aside className="flex h-full flex-col bg-[#111111] text-[#f5f5f5]">
      {/* Modality Segmented Control */}
      <section className="border-b border-[#242424] p-3.5">
        <span
          id="modality-selector-label"
          className="mb-2 block text-[10px] font-medium uppercase tracking-[0.12em] text-[#6b6b6b]"
        >
          Modality
        </span>
        <div
          role="group"
          aria-labelledby="modality-selector-label"
          className="grid grid-cols-3 rounded border border-[#242424] bg-[#0d0d0d] p-0.5"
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
                className={`rounded-sm py-1.5 text-center text-xs transition-colors ${
                  active
                    ? "bg-[#ffffff] font-medium text-[#090909]"
                    : "text-[#a3a3a3] hover:text-[#f5f5f5]"
                } disabled:cursor-not-allowed disabled:opacity-50`}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </section>

      {/* Study Presets */}
      <section className="border-b border-[#242424] p-3.5">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-[10px] font-medium uppercase tracking-[0.12em] text-[#6b6b6b]">
            Studies
          </span>
          {presets.length > 0 && (
            <span className="font-mono text-[10px] tabular-nums text-[#6b6b6b]">
              {presets.length}
            </span>
          )}
        </div>

        {presetsLoading ? (
          <div className="flex items-center gap-2 rounded border border-[#242424] bg-[#0d0d0d] px-2.5 py-2.5 text-xs text-[#737373]">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-[#a3a3a3]" />
            <span>Loading studies…</span>
          </div>
        ) : presetsError ? (
          <div className="rounded border border-[#2e2e2e] bg-[#141414] p-2.5 text-xs text-[#a3a3a3]">
            <div className="flex items-start justify-between gap-2">
              <div className="space-y-1">
                <p className="font-medium text-[#f5f5f5]">Studies Unavailable</p>
                <p className="text-[11px] leading-snug text-[#737373]">{presetsError}</p>
              </div>
              <button
                type="button"
                onClick={onRetryPresets}
                className="inline-flex shrink-0 items-center gap-1 rounded border border-[#2e2e2e] bg-[#1a1a1a] px-2 py-1 text-[11px] text-[#e5e5e5] hover:border-[#525252]"
              >
                <RefreshCw className="h-3 w-3" />
                Retry
              </button>
            </div>
          </div>
        ) : presets.length === 0 ? (
          <div className="flex items-center justify-between gap-2 rounded border border-[#242424] bg-[#0d0d0d] px-2.5 py-2 text-xs text-[#737373]">
            <span>No studies found.</span>
            <button
              type="button"
              onClick={onRetryPresets}
              className="inline-flex shrink-0 items-center gap-1 rounded border border-[#2e2e2e] px-2 py-0.5 text-[11px] text-[#a3a3a3] hover:text-[#f5f5f5]"
            >
              <RefreshCw className="h-3 w-3" />
              Reload
            </button>
          </div>
        ) : (
          <div className="space-y-1">
            {presets.map((preset) => {
              const isSelected = !uploadedFile && selectedPresetId === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  disabled={isRunning}
                  onClick={() => {
                    setFileValidationError(null);
                    onSelectPreset(preset);
                  }}
                  className={`flex w-full items-center gap-2.5 rounded border px-2 py-1.5 text-left transition-colors ${
                    isSelected
                      ? "border-[#525252] bg-[#1c1c1c] text-[#f5f5f5]"
                      : "border-transparent bg-transparent text-[#a3a3a3] hover:border-[#242424] hover:bg-[#161616] hover:text-[#f5f5f5]"
                  } disabled:cursor-not-allowed disabled:opacity-50`}
                >
                  <img
                    src={preset.preview_data_url || preset.image_url}
                    alt={preset.label}
                    className="h-9 w-9 shrink-0 rounded-sm border border-[#242424] bg-black object-cover grayscale"
                  />
                  <span className="min-w-0 flex-1 truncate text-xs font-medium">
                    {preset.label}
                  </span>
                  <span className="shrink-0 font-mono text-[10px] uppercase text-[#6b6b6b]">
                    {preset.modality}
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </section>

      {/* Upload Image */}
      <section className="border-b border-[#242424] p-3.5">
        <div className="mb-2 flex items-center justify-between">
          <span className="text-[10px] font-medium uppercase tracking-[0.12em] text-[#6b6b6b]">
            Upload Image
          </span>
          {uploadedFile && (
            <button
              type="button"
              disabled={isRunning}
              onClick={() => {
                setFileValidationError(null);
                onClearUpload();
              }}
              className="inline-flex items-center gap-1 text-[11px] text-[#a3a3a3] hover:text-[#f5f5f5] disabled:opacity-40"
            >
              <X className="h-3 w-3" />
              Clear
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
            className={`flex items-center gap-2.5 rounded border p-2 transition-colors ${
              isDragging
                ? "border-[#ffffff] bg-[#1c1c1c]"
                : "border-[#2e2e2e] bg-[#141414]"
            }`}
          >
            {uploadedPreviewUrl ? (
              <img
                src={uploadedPreviewUrl}
                alt="Uploaded medical scan preview"
                className="h-9 w-9 shrink-0 rounded-sm border border-[#242424] bg-black object-cover grayscale"
              />
            ) : (
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-sm border border-[#242424] bg-black">
                <FileImage className="h-4 w-4 text-[#737373]" />
              </div>
            )}
            <div className="min-w-0 flex-1">
              <p className="truncate text-xs font-medium text-[#f5f5f5]">
                {uploadedFile.name}
              </p>
              <p className="font-mono text-[10px] tabular-nums text-[#6b6b6b]">
                {(uploadedFile.size / 1024).toFixed(1)} KiB
              </p>
            </div>
            <button
              type="button"
              disabled={isRunning}
              onClick={() => fileInputRef.current?.click()}
              className="rounded border border-[#2e2e2e] bg-[#1a1a1a] px-2 py-1 text-[11px] text-[#d4d4d4] hover:border-[#525252] hover:text-[#ffffff] disabled:opacity-40"
            >
              Replace
            </button>
          </div>
        ) : (
          <div
            role="button"
            tabIndex={0}
            aria-label="Upload image"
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
            className={`flex cursor-pointer flex-col items-center justify-center rounded border border-dashed px-3 py-3 text-center transition-colors ${
              isDragging
                ? "border-[#ffffff] bg-[#1c1c1c]"
                : "border-[#2e2e2e] bg-[#0d0d0d] hover:border-[#525252] hover:bg-[#141414]"
            } ${isRunning ? "pointer-events-none opacity-50" : ""}`}
          >
            <Upload className="mb-1 h-4 w-4 text-[#737373]" />
            <p className="text-xs text-[#d4d4d4]">Drop scan or browse</p>
            <p className="mt-0.5 font-mono text-[10px] text-[#6b6b6b]">
              PNG, JPEG, BMP, WEBP, TIFF &middot; &le; 15 MiB
            </p>
          </div>
        )}

        {fileValidationError && (
          <p role="alert" className="mt-1.5 text-[11px] text-[#d4d4d4]">
            {fileValidationError}
          </p>
        )}
      </section>

      {/* Parameters */}
      <section className="space-y-3.5 border-b border-[#242424] p-3.5">
        <span className="block text-[10px] font-medium uppercase tracking-[0.12em] text-[#6b6b6b]">
          Parameters
        </span>

        {/* Synthetic Noise Toggle + Slider */}
        <div>
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs text-[#d4d4d4]">Synthetic noise</span>
            <label className="relative inline-flex cursor-pointer items-center">
              <input
                type="checkbox"
                aria-label="Enable synthetic noise injection"
                className="peer sr-only"
                disabled={isRunning}
                checked={applySyntheticNoise}
                onChange={(e) => onApplySyntheticNoiseChange(e.target.checked)}
              />
              <div className="h-4 w-8 rounded-full bg-[#2e2e2e] transition-colors peer-checked:bg-[#ffffff] peer-focus-visible:ring-1 peer-focus-visible:ring-white peer-disabled:opacity-40 after:absolute after:left-0.5 after:top-0.5 after:h-3 after:w-3 after:rounded-full after:bg-[#a3a3a3] after:transition-transform peer-checked:after:translate-x-4 peer-checked:after:bg-[#090909]" />
            </label>
          </div>

          <div className="mt-2.5">
            <div className="mb-1 flex items-center justify-between text-[11px]">
              <span className="text-[#737373]">Level</span>
              <span className="font-mono tabular-nums text-[#f5f5f5]">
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
              className="med-slider w-full disabled:cursor-not-allowed disabled:opacity-35"
            />
            <div className="mt-0.5 flex justify-between font-mono text-[10px] tabular-nums text-[#6b6b6b]">
              <span>0.00</span>
              <span>0.50</span>
              <span>1.00</span>
            </div>
          </div>
        </div>

        {/* Compare Before / After */}
        <div className="flex items-center justify-between gap-2 pt-0.5">
          <span className="text-xs text-[#d4d4d4]">Compare before / after</span>
          <label className="relative inline-flex shrink-0 cursor-pointer items-center">
            <input
              type="checkbox"
              aria-label="Compare before and after report"
              className="peer sr-only"
              disabled={isRunning}
              checked={compareNoisy}
              onChange={(e) => onCompareNoisyChange(e.target.checked)}
            />
            <div className="h-4 w-8 rounded-full bg-[#2e2e2e] transition-colors peer-checked:bg-[#ffffff] peer-focus-visible:ring-1 peer-focus-visible:ring-white peer-disabled:opacity-40 after:absolute after:left-0.5 after:top-0.5 after:h-3 after:w-3 after:rounded-full after:bg-[#a3a3a3] after:transition-transform peer-checked:after:translate-x-4 peer-checked:after:bg-[#090909]" />
          </label>
        </div>

        {/* Clinical Indication */}
        <div>
          <div className="mb-1 flex items-center justify-between">
            <label
              htmlFor="clinical-context-input"
              className="text-xs text-[#d4d4d4]"
            >
              Clinical indication
            </label>
            <span className="font-mono text-[10px] tabular-nums text-[#6b6b6b]">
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
            placeholder="Optional indication or clinical question…"
            className="w-full resize-none rounded border border-[#242424] bg-[#0d0d0d] px-2.5 py-1.5 text-xs text-[#f5f5f5] placeholder:text-[#525252] focus:border-[#525252] focus:outline-none disabled:opacity-50"
          />
        </div>
      </section>

      {/* Primary CTA & Status */}
      <div className="space-y-2.5 p-3.5">
        <div className="flex gap-2">
          <button
            type="button"
            disabled={isRunning || !canRun}
            onClick={onRunPipeline}
            className="flex flex-1 items-center justify-center gap-2 rounded bg-[#ffffff] px-3 py-2 text-xs font-semibold text-[#090909] transition-colors hover:bg-[#e5e5e5] disabled:cursor-not-allowed disabled:opacity-35"
          >
            {isRunning ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span>Analyzing…</span>
              </>
            ) : (
              <span>Analyze Scan</span>
            )}
          </button>

          {isRunning && (
            <button
              type="button"
              onClick={onCancelPipeline}
              className="rounded border border-[#2e2e2e] bg-[#141414] px-3 py-2 text-xs font-medium text-[#d4d4d4] transition-colors hover:border-[#525252] hover:text-[#ffffff]"
            >
              Cancel
            </button>
          )}
        </div>

        {isRunning && (
          <div className="flex items-center justify-between text-[11px] text-[#a3a3a3]">
            <span className="truncate">
              {activeStage === "stage2_medgemma"
                ? "Stage 2: Generating report…"
                : "Stage 1: Restoring scan…"}
            </span>
            <ElapsedTimer isRunning={isRunning} />
          </div>
        )}

        {errorMessage && (
          <div
            role="alert"
            className="rounded border border-[#404040] bg-[#161616] px-2.5 py-2 text-[11px] leading-relaxed text-[#e5e5e5]"
          >
            <span className="mr-1.5 font-mono text-[10px] uppercase tracking-wider text-[#a3a3a3]">
              Error
            </span>
            {errorMessage}
          </div>
        )}
      </div>
    </aside>
  );
});
