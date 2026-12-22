import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ApiClientError, analyzeScan, fetchHealth, fetchPresets } from "./api/client";
import { BeforeAfterSlider } from "./components/BeforeAfterSlider";
import { ClinicalReportView } from "./components/ClinicalReportView";
import { ControlPanel } from "./components/ControlPanel";
import { DisclaimerBanner } from "./components/DisclaimerBanner";
import { HeaderBar } from "./components/HeaderBar";
import { MetricsPanel } from "./components/MetricsPanel";
import type {
  ActiveStage,
  AnalyzeResponse,
  HealthResponse,
  Modality,
  PresetItem,
} from "./types/api";

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [isCheckingHealth, setIsCheckingHealth] = useState(false);

  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [presetsLoading, setPresetsLoading] = useState(true);
  const [presetsError, setPresetsError] = useState<string | null>(null);

  const [modality, setModality] = useState<Modality>("xray");
  const [selectedPresetId, setSelectedPresetId] = useState<string | null>(null);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [uploadedPreviewUrl, setUploadedPreviewUrl] = useState<string | null>(null);

  const [applySyntheticNoise, setApplySyntheticNoise] = useState(true);
  const [noiseLevel, setNoiseLevel] = useState(0.35);
  const [compareNoisy, setCompareNoisy] = useState(true);
  const [clinicalContext, setClinicalContext] = useState("");

  const [isRunning, setIsRunning] = useState(false);
  const [polledStage, setPolledStage] = useState<ActiveStage>("idle");
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);

  const abortControllerRef = useRef<AbortController | null>(null);

  const refreshHealth = useCallback(async () => {
    setIsCheckingHealth(true);
    try {
      const data = await fetchHealth();
      setHealth(data);
      setHealthError(null);
      setPolledStage(data.active_stage);
    } catch (err) {
      setHealth(null);
      setHealthError(
        err instanceof Error ? err.message : "Backend health check failed."
      );
    } finally {
      setIsCheckingHealth(false);
    }
  }, []);

  const loadPresets = useCallback(async () => {
    setPresetsLoading(true);
    setPresetsError(null);
    try {
      const data = await fetchPresets();
      setPresets(data.presets);
      if (data.presets.length > 0) {
        setSelectedPresetId((prev) => prev ?? data.presets[0].id);
        setModality((prevMod) => {
          // Align initial modality & noise to first preset only on first load
          return data.presets[0] ? data.presets[0].modality : prevMod;
        });
        setNoiseLevel(data.presets[0].default_noise_level);
      }
    } catch (err) {
      setPresetsError(
        err instanceof Error
          ? err.message
          : "Unable to load presets from /api/presets."
      );
    } finally {
      setPresetsLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    void loadPresets();
  }, [refreshHealth, loadPresets]);

  // Create and revoke object URL for uploaded file previews
  useEffect(() => {
    if (!uploadedFile) {
      setUploadedPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(uploadedFile);
    setUploadedPreviewUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [uploadedFile]);

  // Live /api/health polling + elapsed timer while pipeline runs
  useEffect(() => {
    if (!isRunning) {
      setPolledStage("idle");
      return;
    }

    setElapsedSeconds(0);
    setPolledStage("stage1_ijepa");

    const timerInterval = window.setInterval(() => {
      setElapsedSeconds((s) => s + 1);
    }, 1000);

    const pollHealth = async () => {
      try {
        const data = await fetchHealth();
        setHealth(data);
        setHealthError(null);
        if (data.active_stage !== "idle") {
          setPolledStage(data.active_stage);
        }
      } catch {
        // Ignore transient poll errors while backend is busy
      }
    };

    const pollInterval = window.setInterval(() => {
      void pollHealth();
    }, 750);

    return () => {
      window.clearInterval(timerInterval);
      window.clearInterval(pollInterval);
    };
  }, [isRunning]);

  const handleSelectPreset = (preset: PresetItem) => {
    setUploadedFile(null);
    setSelectedPresetId(preset.id);
    setModality(preset.modality);
    setNoiseLevel(preset.default_noise_level);
    setAnalyzeError(null);
  };

  const handleModalityChange = (nextModality: Modality) => {
    setModality(nextModality);
    // If no custom upload is active, switch to first preset of the selected modality when available
    if (!uploadedFile) {
      const match = presets.find((p) => p.modality === nextModality);
      if (match) {
        setSelectedPresetId(match.id);
        setNoiseLevel(match.default_noise_level);
      }
    }
  };

  const handleFileSelected = (file: File) => {
    setUploadedFile(file);
    setAnalyzeError(null);
  };

  const handleClearUpload = () => {
    setUploadedFile(null);
    if (!selectedPresetId && presets.length > 0) {
      const match = presets.find((p) => p.modality === modality) ?? presets[0];
      setSelectedPresetId(match.id);
    }
  };

  const selectedPreset = useMemo(
    () => presets.find((p) => p.id === selectedPresetId) ?? null,
    [presets, selectedPresetId]
  );

  const activePreviewUrl = uploadedFile
    ? uploadedPreviewUrl
    : selectedPreset
      ? selectedPreset.preview_data_url || selectedPreset.image_url
      : null;

  const activePreviewLabel = uploadedFile
    ? uploadedFile.name
    : selectedPreset
      ? selectedPreset.label
      : null;

  const canRun = Boolean(uploadedFile || selectedPresetId);

  const handleRunPipeline = async () => {
    if (!canRun || isRunning) return;

    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setIsRunning(true);
    setAnalyzeError(null);

    try {
      const response = await analyzeScan(
        {
          file: uploadedFile,
          presetId: uploadedFile ? null : selectedPresetId,
          modality,
          applySyntheticNoise,
          noiseLevel,
          compareNoisy,
          clinicalContext,
        },
        controller.signal
      );
      setResult(response);
      void refreshHealth();
    } catch (err) {
      if (err instanceof ApiClientError) {
        const stageHint = err.stage ? ` [${err.stage}]` : "";
        setAnalyzeError(`${err.message}${stageHint}`);
      } else if (err instanceof Error) {
        setAnalyzeError(err.message);
      } else {
        setAnalyzeError("Unexpected error while running the MedJEPA pipeline.");
      }
      void refreshHealth();
    } finally {
      setIsRunning(false);
      abortControllerRef.current = null;
    }
  };

  const handleCancelPipeline = () => {
    abortControllerRef.current?.abort();
  };

  const effectiveDisclaimer = result?.disclaimer ?? health?.disclaimer ?? null;

  return (
    <div className="flex min-h-screen flex-col bg-[#090d16] text-slate-100">
      <DisclaimerBanner disclaimer={effectiveDisclaimer} compact />

      <HeaderBar
        health={health}
        healthError={healthError}
        isCheckingHealth={isCheckingHealth}
        localRunningStage={isRunning ? polledStage : null}
        onRefreshHealth={() => void refreshHealth()}
      />

      <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-5 sm:px-6">
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-[360px_minmax(0,1fr)] xl:grid-cols-[390px_minmax(0,1fr)]">
          {/* Left Column: Controls */}
          <div className="lg:sticky lg:top-5 lg:self-start">
            <ControlPanel
              modality={modality}
              onModalityChange={handleModalityChange}
              presets={presets}
              presetsLoading={presetsLoading}
              presetsError={presetsError}
              onRetryPresets={() => void loadPresets()}
              selectedPresetId={selectedPresetId}
              onSelectPreset={handleSelectPreset}
              uploadedFile={uploadedFile}
              uploadedPreviewUrl={uploadedPreviewUrl}
              onFileSelected={handleFileSelected}
              onClearUpload={handleClearUpload}
              applySyntheticNoise={applySyntheticNoise}
              onApplySyntheticNoiseChange={setApplySyntheticNoise}
              noiseLevel={noiseLevel}
              onNoiseLevelChange={setNoiseLevel}
              compareNoisy={compareNoisy}
              onCompareNoisyChange={setCompareNoisy}
              clinicalContext={clinicalContext}
              onClinicalContextChange={setClinicalContext}
              isRunning={isRunning}
              activeStage={polledStage}
              elapsedSeconds={elapsedSeconds}
              canRun={canRun}
              errorMessage={analyzeError}
              onRunPipeline={() => void handleRunPipeline()}
              onCancelPipeline={handleCancelPipeline}
            />
          </div>

          {/* Right Column: Visual Inspector, Metrics, Clinical Reports */}
          <div className="space-y-5">
            <BeforeAfterSlider
              images={result?.images ?? null}
              noiseApplied={result?.noise_applied ?? false}
              noiseType={result?.noise_type ?? "none"}
              noiseLevel={result?.noise_level ?? 0}
              modality={result?.modality ?? modality}
              previewImageUrl={activePreviewUrl}
              previewLabel={activePreviewLabel}
            />

            <MetricsPanel
              metrics={result?.metrics ?? null}
              timings={result?.timings_ms ?? null}
              vramTelemetry={result?.vram_telemetry ?? null}
              noiseApplied={result?.noise_applied ?? false}
              vramTotalMb={health?.vram_total_mb ?? 8192}
            />

            <ClinicalReportView
              reportEnhanced={result?.report_enhanced ?? null}
              reportNoisy={result?.report_noisy ?? null}
              comparisonSummary={result?.comparison_summary ?? null}
              medgemmaModel={result?.medgemma_model ?? health?.medgemma_model_name ?? null}
              requestId={result?.request_id ?? null}
            />
          </div>
        </div>
      </main>

      <footer className="mx-auto w-full max-w-[1440px] px-4 pb-6 pt-2 sm:px-6">
        <DisclaimerBanner disclaimer={effectiveDisclaimer} />
      </footer>
    </div>
  );
}

export default App;
