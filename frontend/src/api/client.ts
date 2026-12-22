import type {
  AnalyzeRequestParams,
  AnalyzeResponse,
  ApiErrorBody,
  ErrorStage,
  HealthResponse,
  PresetsResponse,
} from "../types/api";

const ANALYZE_TIMEOUT_MS = 180_000;

export class ApiClientError extends Error {
  readonly status: number;
  readonly code: string;
  readonly stage?: ErrorStage | string;

  constructor(
    message: string,
    status: number,
    code = "API_ERROR",
    stage?: ErrorStage | string
  ) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code;
    this.stage = stage;
  }
}

interface CombinedSignal {
  signal: AbortSignal;
  cleanup: () => void;
}

/**
 * Combines a request timeout signal with an optional caller-provided AbortSignal.
 *
 * Uses native `AbortSignal.any` when supported; otherwise bridges both signals via
 * a fallback `AbortController` that forwards the originating abort `reason` (so
 * `TimeoutError` is preserved instead of turning into `AbortError`) and detaches
 * both event listeners via `cleanup()` once the request settles.
 */
function combineSignals(timeoutMs: number, externalSignal?: AbortSignal): CombinedSignal {
  const timeoutSignal = AbortSignal.timeout(timeoutMs);
  if (!externalSignal) {
    return { signal: timeoutSignal, cleanup: () => {} };
  }
  if (typeof AbortSignal.any === "function") {
    return { signal: AbortSignal.any([externalSignal, timeoutSignal]), cleanup: () => {} };
  }

  const controller = new AbortController();
  const cleanup = () => {
    externalSignal.removeEventListener("abort", onExternalAbort);
    timeoutSignal.removeEventListener("abort", onTimeoutAbort);
  };
  const onExternalAbort = () => {
    cleanup();
    controller.abort(externalSignal.reason);
  };
  const onTimeoutAbort = () => {
    cleanup();
    controller.abort(timeoutSignal.reason);
  };

  if (externalSignal.aborted) {
    controller.abort(externalSignal.reason);
    return { signal: controller.signal, cleanup: () => {} };
  }
  if (timeoutSignal.aborted) {
    controller.abort(timeoutSignal.reason);
    return { signal: controller.signal, cleanup: () => {} };
  }

  externalSignal.addEventListener("abort", onExternalAbort, { once: true });
  timeoutSignal.addEventListener("abort", onTimeoutAbort, { once: true });
  return { signal: controller.signal, cleanup };
}

/**
 * Normalizes FastAPI error payloads into an `ApiClientError`.
 *
 * Handles both custom backend `ErrorResponse` objects (`detail: string`) and default
 * FastAPI/Pydantic 422 validation arrays (`detail: Array<{ msg, loc }>`).
 */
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

/**
 * Parses a successful HTTP response body as JSON, isolating parse failures from
 * network-level `BACKEND_UNREACHABLE` errors.
 */
async function parseJsonBody<T>(response: Response): Promise<T> {
  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiClientError(
      "Received a malformed JSON response from the backend API.",
      response.status,
      "INVALID_RESPONSE"
    );
  }
}

/** Fetches `/api/health` with a 5s timeout for GPU/model readiness and active stage telemetry. */
export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const { signal: combinedSignal, cleanup } = combineSignals(5000, signal);
  try {
    let response: Response;
    try {
      response = await fetch("/api/health", {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: combinedSignal,
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === "TimeoutError") {
        throw new ApiClientError("Health check timed out after 5s.", 504, "CLIENT_TIMEOUT");
      }
      if (err instanceof DOMException && err.name === "AbortError") {
        throw err;
      }
      throw new ApiClientError(
        "Unable to reach the MedJEPA backend API (/api/health).",
        0,
        "BACKEND_UNREACHABLE"
      );
    }

    if (!response.ok) {
      throw await parseErrorResponse(response);
    }
    return await parseJsonBody<HealthResponse>(response);
  } finally {
    cleanup();
  }
}

/** Fetches demo scan presets from `/api/presets` with a 10s timeout. */
export async function fetchPresets(signal?: AbortSignal): Promise<PresetsResponse> {
  const { signal: combinedSignal, cleanup } = combineSignals(10000, signal);
  try {
    let response: Response;
    try {
      response = await fetch("/api/presets", {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: combinedSignal,
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === "TimeoutError") {
        throw new ApiClientError("Preset fetch timed out after 10s.", 504, "CLIENT_TIMEOUT");
      }
      if (err instanceof DOMException && err.name === "AbortError") {
        throw err;
      }
      throw new ApiClientError(
        "Unable to reach the MedJEPA backend API (/api/presets).",
        0,
        "BACKEND_UNREACHABLE"
      );
    }

    if (!response.ok) {
      throw await parseErrorResponse(response);
    }
    return await parseJsonBody<PresetsResponse>(response);
  } finally {
    cleanup();
  }
}

/**
 * Submits a scan to `POST /api/analyze` for sequential I-JEPA + MedGemma 2 execution.
 *
 * Image source precedence strictly enforces the backend's single-source invariant:
 * uploaded `file` takes priority over `presetId`. `clinicalContext` is trimmed and
 * clamped to 500 characters to match the backend form constraint.
 *
 * Throws `ApiClientError` with codes `MISSING_IMAGE_SOURCE`, `CLIENT_TIMEOUT`,
 * `REQUEST_ABORTED`, `BACKEND_UNREACHABLE`, `INVALID_RESPONSE`, or backend error codes.
 */
export async function analyzeScan(
  params: AnalyzeRequestParams,
  signal?: AbortSignal
): Promise<AnalyzeResponse> {
  const formData = new FormData();

  if (params.file) {
    formData.append("file", params.file);
  } else if (params.presetId && params.presetId.trim().length > 0) {
    formData.append("preset_id", params.presetId.trim());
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

  const { signal: combinedSignal, cleanup } = combineSignals(ANALYZE_TIMEOUT_MS, signal);
  try {
    let response: Response;
    try {
      response = await fetch("/api/analyze", {
        method: "POST",
        body: formData,
        signal: combinedSignal,
      });
    } catch (err) {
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
        "Unable to reach the MedJEPA backend API (/api/analyze). Verify FastAPI is running.",
        0,
        "BACKEND_UNREACHABLE"
      );
    }

    if (!response.ok) {
      throw await parseErrorResponse(response);
    }

    return await parseJsonBody<AnalyzeResponse>(response);
  } finally {
    cleanup();
  }
}
