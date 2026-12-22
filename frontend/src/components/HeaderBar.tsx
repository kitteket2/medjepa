import { memo } from "react";
import { RefreshCw } from "lucide-react";
import type { ActiveStage, HealthResponse } from "../types/api";

export interface HeaderBarProps {
  health: HealthResponse | null;
  healthError: string | null;
  isCheckingHealth: boolean;
  localRunningStage: ActiveStage | null;
  onRefreshHealth: () => void;
}

function getWorkstationStatus(
  health: HealthResponse | null,
  localRunningStage: ActiveStage | null
): { label: string; dotClass: string } {
  if (health === null) {
    return {
      label: "Offline",
      dotClass: "border border-[#525252] bg-transparent",
    };
  }
  const activeStage: ActiveStage = localRunningStage ?? health.active_stage ?? "idle";
  if (activeStage !== "idle") {
    return {
      label: "Processing",
      dotClass: "bg-[#a3a3a3]",
    };
  }
  if (health.status !== "ok") {
    return {
      label: "Degraded",
      dotClass: "border border-[#a3a3a3] bg-[#2e2e2e]",
    };
  }
  return {
    label: "Ready",
    dotClass: "bg-[#ffffff]",
  };
}

export const HeaderBar = memo(function HeaderBar({
  health,
  healthError,
  isCheckingHealth,
  localRunningStage,
  onRefreshHealth,
}: HeaderBarProps) {
  const status = getWorkstationStatus(health, localRunningStage);

  return (
    <header className="flex h-12 shrink-0 items-center justify-between border-b border-[#242424] bg-[#0d0d0d] px-4">
      <div className="flex items-center gap-2.5 min-w-0">
        <h1 className="text-sm font-semibold tracking-tight text-[#f5f5f5]">MedJEPA</h1>
        <span className="h-3.5 w-px bg-[#2e2e2e]" aria-hidden="true" />
        <span className="truncate text-xs text-[#737373]">
          Clinical Research Workstation
        </span>
      </div>

      <div className="flex items-center gap-3">
        <div
          title={healthError ?? undefined}
          className="inline-flex items-center gap-2 text-xs text-[#a3a3a3]"
        >
          <span className={`inline-block h-1.5 w-1.5 rounded-full ${status.dotClass}`} />
          <span className="font-mono text-[11px]">{status.label}</span>
        </div>

        <button
          type="button"
          onClick={onRefreshHealth}
          disabled={isCheckingHealth}
          title="Refresh workstation status"
          aria-label="Refresh workstation status"
          className="inline-flex h-7 w-7 items-center justify-center rounded border border-[#242424] bg-[#111111] text-[#a3a3a3] transition-colors hover:border-[#404040] hover:text-[#f5f5f5] disabled:opacity-40"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${isCheckingHealth ? "animate-spin" : ""}`} />
        </button>
      </div>
    </header>
  );
});
