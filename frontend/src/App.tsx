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

function isHealthEqual(a: HealthResponse | null, b: HealthResponse): boolean {
  if (!a) return false;
  return (
    a.status === b.status &&
    a.active_stage === b.active_stage &&
    a.gpu_available === b.gpu_available &&
    a.gpu_name === b.gpu_name &&
    a.vram_total_mb === b.vram_total_mb &&
    a.vram_free_mb === b.vram_free_mb &&
    a.vram_used_mb === b.vram_used_mb &&
    a.ijepa_checkpoint_ready === b.ijepa_checkpoint_ready &&
    a.medgemma_weights_ready === b.medgemma_weights_ready &&
    a.medgemma_model_name === b.medgemma_model_name &&
    a.disclaimer === b.disclaimer
  );
}

function getInputSourceKey(file: File | null, presetId: string | null): string {
  if (file) {
    return `file:${file.name}:${file.size}:${file.lastModified}`;
  }
  return `preset:${presetId ?? ""}`;
}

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
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [lastRunMeta, setLastRunMeta] = useState<{
    sourceKey: string;
    modality: Modality;
  } | null>(null);

  const mountedRef = useRef(true);
  const abortControllerRef = useRef<AbortController | null>(null);
  const inFlightRef = useRef(false);
  const isRunningRef = useRef(false);
  const healthReqSeqRef = useRef(0);
  const presetsReqSeqRef = useRef(0);
  const hasInitializedFromPresetsRef = useRef(false);
  const userTouchedInputsRef = useRef(false);
  const modalityRef = useRef<Modality>(modality);
  modalityRef.current = modality;

  // Track mounted lifecycle and cancel any active pipeline request on unmount.
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
      inFlightRef.current = false;
      isRunningRef.current = false;
    };
  }, []);

  const refreshHealth = useCallback(async (signal?: AbortSignal) => {
    const reqSeq = ++healthReqSeqRef.current;
    setIsCheckingHealth(true);
    try {
      const data = await fetchHealth(signal);
      if (!mountedRef.current || reqSeq !== healthReqSeqRef.current) return;
      setHealth((prev) => (isHealthEqual(prev, data) ? prev : data));
      setHealthError(null);
      // Do not overwrite an optimistic running stage back to "idle" mid-run (e.g. during
      // Stage 1 -> Stage 2 handover or before the orchestrator acquires the GPU lock).
      if (!isRunningRef.current || data.active_stage !== "idle") {
        setPolledStage(data.active_stage);
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      if (!mountedRef.current || reqSeq !== healthReqSeqRef.current) return;
      if (!isRunningRef.current) {
        setHealth(null);
      }
      setHealthError(
        err instanceof Error ? err.message : "Backend health check failed."
      );
    } finally {
      if (mountedRef.current && reqSeq === healthReqSeqRef.current) {
        setIsCheckingHealth(false);
      }
    }
  }, []);

  const loadPresets = useCallback(async (signal?: AbortSignal) => {
    const reqSeq = ++presetsReqSeqRef.current;
    setPresetsLoading(true);
    setPresetsError(null);
    try {
      const data = await fetchPresets(signal);
      if (!mountedRef.current || reqSeq !== presetsReqSeqRef.current) return;
      setPresets(data.presets);

      // Align default preset, modality, and noise level strictly once on initial load;
      // if the user already modified inputs while presets were offline/loading, only
      // backfill a matching preset ID without clobbering their modality or noise level.
      if (!hasInitializedFromPresetsRef.current && data.presets.length > 0) {
        hasInitializedFromPresetsRef.current = true;
        if (!userTouchedInputsRef.current) {
          const first = data.presets[0];
          setSelectedPresetId(first.id);
          setModality(first.modality);
          setNoiseLevel(first.default_noise_level);
        } else {
          setSelectedPresetId((prev) => {
            if (prev) return prev;
            const match = data.presets.find((p) => p.modality === modalityRef.current);
            return (match ?? data.presets[0]).id;
          });
        }
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      if (!mountedRef.current || reqSeq !== presetsReqSeqRef.current) return;
      setPresetsError(
        err instanceof Error
          ? err.message
          : "Unable to load presets from /api/presets."
      );
    } finally {
      if (mountedRef.current && reqSeq === presetsReqSeqRef.current) {
        setPresetsLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void refreshHealth(controller.signal);
    void loadPresets(controller.signal);
    return () => {
      controller.abort();
    };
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

  // Sequential abortable /api/health polling while pipeline runs.
  // Optimistically starts at `stage1_ijepa` and ignores transient `idle` reports until the
  // POST request settles, avoiding premature idle flips before Stage 1 locks the GPU or
  // between Stage 1 unload and Stage 2 startup.
  useEffect(() => {
    if (!isRunning) {
      setPolledStage("idle");
      return;
    }

    let cancelled = false;
    let timerId: number | null = null;
    let pollController: AbortController | null = null;

    setPolledStage("stage1_ijepa");

    const scheduleNext = () => {
      if (cancelled) return;
      timerId = window.setTimeout(() => {
        void pollOnce();
      }, 750);
    };

    const pollOnce = async () => {
      if (cancelled) return;
      pollController = new AbortController();
      try {
        const data = await fetchHealth(pollController.signal);
        if (cancelled) return;
        setHealth((prev) => (isHealthEqual(prev, data) ? prev : data));
        setHealthError(null);
        if (data.active_stage !== "idle") {
          setPolledStage(data.active_stage);
        }
      } catch {
        // Ignore transient poll/abort errors while backend is busy
      } finally {
        pollController = null;
        scheduleNext();
      }
    };

    scheduleNext();

    return () => {
      cancelled = true;
      if (timerId !== null) {
        window.clearTimeout(timerId);
      }
      pollController?.abort();
    };
  }, [isRunning]);

  const handleSelectPreset = useCallback((preset: PresetItem) => {
    userTouchedInputsRef.current = true;
    setUploadedFile(null);
    setSelectedPresetId(preset.id);
    setModality(preset.modality);
    setNoiseLevel(preset.default_noise_level);
    setAnalyzeError(null);
  }, []);

  const handleModalityChange = useCallback(
    (nextModality: Modality) => {
      if (nextModality === modality) return;
      userTouchedInputsRef.current = true;
      setModality(nextModality);
      // If no custom upload is active, switch to first preset of the selected modality when available
      if (!uploadedFile) {
        const match = presets.find((p) => p.modality === nextModality);
        if (match) {
          setSelectedPresetId(match.id);
          setNoiseLevel(match.default_noise_level);
        }
      }
    },
    [modality, presets, uploadedFile]
  );

  const handleFileSelected = useCallback((file: File) => {
    userTouchedInputsRef.current = true;
    setUploadedFile(file);
    setAnalyzeError(null);
  }, []);

  const handleClearUpload = useCallback(() => {
    userTouchedInputsRef.current = true;
    setUploadedFile(null);
    if (presets.length === 0) return;

    const currentPreset = presets.find((p) => p.id === selectedPresetId) ?? null;
    if (!currentPreset || currentPreset.modality !== modality) {
      const match = presets.find((p) => p.modality === modality) ?? presets[0];
      setSelectedPresetId(match.id);
      setModality(match.modality);
      setNoiseLevel(match.default_noise_level);
    }
  }, [modality, presets, selectedPresetId]);

  const handleNoiseLevelChange = useCallback((value: number) => {
    userTouchedInputsRef.current = true;
    setNoiseLevel(value);
  }, []);

  const handleRefreshHealthClick = useCallback(() => {
    void refreshHealth();
  }, [refreshHealth]);

  const handleRetryPresetsClick = useCallback(() => {
    void loadPresets();
  }, [loadPresets]);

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

  const currentSourceKey = getInputSourceKey(uploadedFile, selectedPresetId);
  const isStaleResult =
    result !== null &&
    lastRunMeta !== null &&
    (lastRunMeta.sourceKey !== currentSourceKey || lastRunMeta.modality !== modality);

  const canRun = Boolean(uploadedFile || selectedPresetId);

  const handleRunPipeline = useCallback(async () => {
    if (!canRun || inFlightRef.current) return;

    const runSourceKey = getInputSourceKey(uploadedFile, selectedPresetId);
    const runModality = modality;

    const controller = new AbortController();
    abortControllerRef.current = controller;
    inFlightRef.current = true;
    isRunningRef.current = true;

    setIsRunning(true);
    setAnalyzeError(null);

    let shouldRefreshHealth = false;
    try {
      const response = await analyzeScan(
        {
          file: uploadedFile,
          presetId: uploadedFile ? null : selectedPresetId,
          modality: runModality,
          applySyntheticNoise,
          noiseLevel,
          compareNoisy,
          clinicalContext,
        },
        controller.signal
      );
      if (!mountedRef.current || abortControllerRef.current !== controller) return;
      setResult(response);
      setLastRunMeta({ sourceKey: runSourceKey, modality: runModality });
      shouldRefreshHealth = true;
    } catch (err) {
      if (!mountedRef.current || abortControllerRef.current !== controller) return;
      if (err instanceof ApiClientError) {
        const stageHint = err.stage ? ` [${err.stage}]` : "";
        setAnalyzeError(`${err.message}${stageHint}`);
      } else if (err instanceof Error) {
        setAnalyzeError(err.message);
      } else {
        setAnalyzeError("Unexpected error while running the MedJEPA pipeline.");
      }
      shouldRefreshHealth = true;
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
        inFlightRef.current = false;
        isRunningRef.current = false;
        if (mountedRef.current) {
          setIsRunning(false);
          if (shouldRefreshHealth) {
            void refreshHealth();
          }
        }
      }
    }
  }, [
    applySyntheticNoise,
    canRun,
    clinicalContext,
    compareNoisy,
    modality,
    noiseLevel,
    refreshHealth,
    selectedPresetId,
    uploadedFile,
  ]);

  // Cancels client-side waiting on the HTTP fetch; the backend safely finishes and
  // releases GPU memory for its active stage on disconnect.
  const handleCancelPipeline = useCallback(() => {
    abortControllerRef.current?.abort();
  }, []);

  const handleRunPipelineClick = useCallback(() => {
    void handleRunPipeline();
  }, [handleRunPipeline]);

  const effectiveDisclaimer = result?.disclaimer ?? health?.disclaimer ?? null;

  return (
    <div className="flex min-h-screen flex-col">
      <DisclaimerBanner disclaimer={effectiveDisclaimer} compact />

      <HeaderBar
        health={health}
        healthError={healthError}
        isCheckingHealth={isCheckingHealth}
        localRunningStage={isRunning ? polledStage : null}
        onRefreshHealth={handleRefreshHealthClick}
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
              onRetryPresets={handleRetryPresetsClick}
              selectedPresetId={selectedPresetId}
              onSelectPreset={handleSelectPreset}
              uploadedFile={uploadedFile}
              uploadedPreviewUrl={uploadedPreviewUrl}
              onFileSelected={handleFileSelected}
              onClearUpload={handleClearUpload}
              applySyntheticNoise={applySyntheticNoise}
              onApplySyntheticNoiseChange={setApplySyntheticNoise}
              noiseLevel={noiseLevel}
              onNoiseLevelChange={handleNoiseLevelChange}
              compareNoisy={compareNoisy}
              onCompareNoisyChange={setCompareNoisy}
              clinicalContext={clinicalContext}
              onClinicalContextChange={setClinicalContext}
              isRunning={isRunning}
              activeStage={polledStage}
              canRun={canRun}
              errorMessage={analyzeError}
              onRunPipeline={handleRunPipelineClick}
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
              selectedModality={modality}
              isStaleResult={isStaleResult}
              previewImageUrl={activePreviewUrl}
              previewLabel={activePreviewLabel}
            />

            <MetricsPanel
              metrics={result?.metrics ?? null}
              timings={result?.timings_ms ?? null}
              vramTelemetry={result?.vram_telemetry ?? null}
              noiseApplied={result?.noise_applied ?? false}
              vramTotalMb={health?.vram_total_mb ?? null}
            />

            <ClinicalReportView
              reportEnhanced={result?.report_enhanced ?? null}
              reportNoisy={result?.report_noisy ?? null}
              comparisonSummary={result?.comparison_summary ?? null}
              medgemmaModel={result?.medgemma_model ?? null}
              requestId={result?.request_id ?? null}
              noiseApplied={result?.noise_applied ?? false}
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
