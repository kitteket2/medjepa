import { Activity, Cpu, HardDrive, RefreshCw, Wifi, WifiOff } from "lucide-react";
import type { ActiveStage, HealthResponse } from "../types/api";

interface HeaderBarProps {
  health: HealthResponse | null;
  healthError: string | null;
  isCheckingHealth: boolean;
  localRunningStage: ActiveStage | null;
  onRefreshHealth: () => void;
}

function getStageBadge(stage: ActiveStage, isOffline: boolean) {
  if (isOffline) {
    return {
      label: "Backend Offline",
      dotClass: "bg-rose-400",
      pillClass: "border-rose-500/30 bg-rose-950/40 text-rose-200",
    };
  }
  switch (stage) {
    case "stage1_ijepa":
      return {
        label: "Stage 1: I-JEPA Restoring...",
        dotClass: "bg-cyan-400 animate-ping",
        pillClass: "border-cyan-500/40 bg-cyan-950/50 text-cyan-200",
      };
    case "stage2_medgemma":
      return {
        label: "Stage 2: MedGemma 2 Analyzing...",
        dotClass: "bg-emerald-400 animate-ping",
        pillClass: "border-emerald-500/40 bg-emerald-950/50 text-emerald-200",
      };
    default:
      return {
        label: "Pipeline Idle",
        dotClass: "bg-emerald-400",
        pillClass: "border-slate-700 bg-slate-900/80 text-slate-300",
      };
  }
}

export function HeaderBar({
  health,
  healthError,
  isCheckingHealth,
  localRunningStage,
  onRefreshHealth,
}: HeaderBarProps) {
  const isOffline = health === null;
  const effectiveStage: ActiveStage = localRunningStage ?? health?.active_stage ?? "idle";
  const stageBadge = getStageBadge(effectiveStage, isOffline && !localRunningStage);

  const hasVramStats =
    health !== null &&
    health.vram_used_mb !== null &&
    health.vram_total_mb !== null &&
    Number.isFinite(health.vram_used_mb) &&
    Number.isFinite(health.vram_total_mb);
  const vramUsedGb = hasVramStats
    ? ((health.vram_used_mb as number) / 1024).toFixed(2)
    : null;
  const vramTotalGb = hasVramStats
    ? ((health.vram_total_mb as number) / 1024).toFixed(1)
    : null;

  return (
    <header className="border-b border-slate-800/80 bg-[#0b1120]/95 backdrop-blur">
      <div className="mx-auto flex max-w-[1440px] flex-col gap-3 px-4 py-3.5 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex items-center gap-3.5">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-cyan-500/30 bg-gradient-to-br from-cyan-500/20 to-emerald-500/20 shadow-lg shadow-cyan-950/40">
            <Activity className="h-5 w-5 text-cyan-400" />
          </div>
          <div>
            <div className="flex items-center gap-2.5">
              <h1 className="text-lg font-semibold tracking-tight text-slate-50 sm:text-xl">
                MedJEPA
              </h1>
              <span className="rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-[11px] font-medium text-cyan-300">
                8 GB VRAM Sequential
              </span>
            </div>
            <p className="text-xs text-slate-400">
              I-JEPA ViT-H/14 Medical Restoration &rarr; MedGemma 2 Clinical Vision Analysis
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 text-xs">
          {/* Live Stage / Connection Badge */}
          <div
            className={`inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 font-medium ${stageBadge.pillClass}`}
          >
            <span className="relative flex h-2 w-2">
              <span
                className={`absolute inline-flex h-full w-full rounded-full opacity-75 ${stageBadge.dotClass}`}
              />
              <span
                className={`relative inline-flex h-2 w-2 rounded-full ${
                  isOffline && !localRunningStage
                    ? "bg-rose-400"
                    : effectiveStage === "stage1_ijepa"
                      ? "bg-cyan-400"
                      : "bg-emerald-400"
                }`}
              />
            </span>
            <span>{stageBadge.label}</span>
          </div>

          {health ? (
            <>
              {/* GPU & VRAM Telemetry */}
              <div className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-[#111827] px-2.5 py-1.5 text-slate-300">
                <Cpu className="h-3.5 w-3.5 text-cyan-400" />
                <span className="max-w-[170px] truncate font-medium">
                  {health.gpu_name ?? (health.gpu_available ? "CUDA GPU" : "CPU Mode")}
                </span>
                {vramUsedGb !== null && vramTotalGb !== null && (
                  <span className="font-mono text-[11px] text-slate-400">
                    ({vramUsedGb}/{vramTotalGb} GiB)
                  </span>
                )}
              </div>

              {/* Model Readiness */}
              <div className="inline-flex items-center gap-2 rounded-lg border border-slate-800 bg-[#111827] px-2.5 py-1.5 text-slate-300">
                <HardDrive className="h-3.5 w-3.5 text-emerald-400" />
                <span
                  className={
                    health.ijepa_checkpoint_ready ? "text-emerald-300" : "text-amber-300"
                  }
                >
                  I-JEPA {health.ijepa_checkpoint_ready ? "Ready" : "Missing"}
                </span>
                <span className="text-slate-600">|</span>
                <span
                  className={
                    health.medgemma_weights_ready ? "text-emerald-300" : "text-amber-300"
                  }
                >
                  {health.medgemma_model_name || "MedGemma"}{" "}
                  {health.medgemma_weights_ready ? "Ready" : "Missing"}
                </span>
              </div>

              <div className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/20 bg-emerald-950/30 px-2 py-1.5 text-emerald-300">
                <Wifi className="h-3.5 w-3.5" />
                <span>{health.status === "ok" ? "Online" : "Degraded"}</span>
              </div>
            </>
          ) : (
            <div
              title={healthError ?? "FastAPI backend unreachable on :8000"}
              className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/30 bg-rose-950/30 px-2.5 py-1.5 text-rose-200"
            >
              <WifiOff className="h-3.5 w-3.5 text-rose-400" />
              <span>API :8000 Unreachable</span>
            </div>
          )}

          <button
            type="button"
            onClick={onRefreshHealth}
            disabled={isCheckingHealth}
            title="Refresh backend & GPU health status"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-300 transition hover:border-cyan-500/50 hover:text-cyan-300 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isCheckingHealth ? "animate-spin" : ""}`} />
            <span className="sr-only sm:not-sr-only">Refresh</span>
          </button>
        </div>
      </div>
    </header>
  );
}
