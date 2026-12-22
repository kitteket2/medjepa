import type {
  AnalyzeRequestParams,
  AnalyzeResponse,
  ApiErrorBody,
  HealthResponse,
  PresetsResponse,
} from "../types/api";

export const ANALYZE_TIMEOUT_MS = 180_000;

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly stage?: string;

  constructor(message: string, status: number, code = "API_ERROR", stage?: string) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code;
    this.stage = stage;
  }
}

function combineSignals(timeoutMs: number, externalSignal?: AbortSignal): AbortSignal {
  const timeoutSignal = AbortSignal.timeout(timeoutMs);
  if (!externalSignal) {
    return timeoutSignal;
  }
  if (typeof AbortSignal.any === "function") {
    return AbortSignal.any([externalSignal, timeoutSignal]);
  }
  const controller = new AbortController();
  const abort = () => controller.abort();
  if (externalSignal.aborted || timeoutSignal.aborted) {
    controller.abort();
    return controller.signal;
  }
  externalSignal.addEventListener("abort", abort, { once: true });
  timeoutSignal.addEventListener("abort", abort, { once: true });
  return controller.signal;
}

async function parseErrorResponse(response: Response): Promise<ApiClientError> {
  const fallback = `Request failed with HTTP ${response.status} (${response.statusText || "Error"})`;
  try {
    const raw = (await response.json()) as Partial<ApiErrorBody>;
    let detail = fallback;
    if (typeof raw.detail === "string" && raw.detail.trim().length > 0) {
      detail = raw.detail;
    } else if (Array.isArray(raw.detail) && raw.detail.length > 0) {
      detail = raw.detail
        .map((item) => item.msg || "Validation error")
        .join("; ");
    }
    return new ApiClientError(
      detail,
      response.status,
      raw.code ?? `HTTP_${response.status}`,
      raw.stage
    );
  } catch {
    return new ApiClientError(fallback, response.status, `HTTP_${response.status}`);
  }
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch("/api/health", {
    method: "GET",
    headers: { Accept: "application/json" },
    signal: combineSignals(5000, signal),
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as HealthResponse;
}

export async function fetchPresets(signal?: AbortSignal): Promise<PresetsResponse> {
  const response = await fetch("/api/presets", {
    method: "GET",
    headers: { Accept: "application/json" },
    signal: combineSignals(10000, signal),
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as PresetsResponse;
}

export async function analyzeScan(
  params: AnalyzeRequestParams,
  signal?: AbortSignal
): Promise<AnalyzeResponse> {
  const formData = new FormData();

  if (params.file) {
    formData.append("file", params.file);
  } else if (params.presetId && params.presetId.trim().length > 0) {
    formData.append("preset_id", params.presetId.trim());
  } else if (params.imageBase64 && params.imageBase64.trim().length > 0) {
    formData.append("image_base64", params.imageBase64.trim());
  } else {
    throw new ApiClientError(
      "Please select a preset scan or upload an image before running the pipeline.",
      400,
      "MISSING_IMAGE_SOURCE",
      "validation"
    );
  }

  formData.append("modality", params.modality);
  formData.append("apply_synthetic_noise", String(params.applySyntheticNoise));
  formData.append("noise_level", params.noiseLevel.toFixed(2));
  formData.append("compare_noisy", String(params.compareNoisy));
  formData.append("clinical_context", params.clinicalContext.trim().slice(0, 500));

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      body: formData,
      signal: combineSignals(ANALYZE_TIMEOUT_MS, signal),
    });

    if (!response.ok) {
      throw await parseErrorResponse(response);
    }

    return (await response.json()) as AnalyzeResponse;
  } catch (err) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === "TimeoutError") {
      throw new ApiClientError(
        "Pipeline execution exceeded the 180s timeout while waiting for sequential I-JEPA + MedGemma 2 inference.",
        504,
        "CLIENT_TIMEOUT"
      );
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiClientError("Pipeline request was cancelled.", 499, "REQUEST_ABORTED");
    }
    throw new ApiClientError(
      "Unable to reach the MedJEPA backend on http://127.0.0.1:8000. Verify FastAPI is running.",
      0,
      "BACKEND_UNREACHABLE"
    );
  }
}
