import { memo } from "react";
import type { AnalyzeMetrics, AnalyzeTimings, VramTelemetry } from "../types/api";

export interface MetricsPanelProps {
  metrics: AnalyzeMetrics | null;
  timings: AnalyzeTimings | null;
  vramTelemetry: VramTelemetry | null;
  noiseApplied: boolean;
  vramTotalMb?: number | null;
}

function formatMs(ms: number): string {
  if (!Number.isFinite(ms)) return "N/A";
  if (ms >= 1000) {
    return `${(ms / 1000).toFixed(2)} s`;
  }
  return `${ms.toFixed(1)} ms`;
}

function formatSigned(val: number | null, digits: number, suffix = ""): string {
  if (val === null || !Number.isFinite(val)) return "N/A";
  const prefix = val >= 0 ? "+" : "";
  return `${prefix}${val.toFixed(digits)}${suffix}`;
}

export const MetricsPanel = memo(function MetricsPanel({
  metrics,
  timings,
  vramTelemetry,
  noiseApplied,
  vramTotalMb = null,
}: MetricsPanelProps) {
  if (!metrics || !timings || !vramTelemetry) {
    return (
      <section className="rounded-md border border-[#242424] bg-[#111111] p-4">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-[#f5f5f5]">
          Quantitative Metrics &amp; VRAM Telemetry
        </h2>
        <p className="mt-2 text-xs text-[#737373]">
          PSNR, SSIM, Laplacian edge energy, per-stage latencies, and GPU VRAM peaks will appear
          here after execution.
        </p>
      </section>
    );
  }

  const vramSteps: Array<{ label: string; value: number | null; barClass: string }> = [
    { label: "Baseline", value: vramTelemetry.baseline_mb, barClass: "bg-[#525252]" },
    { label: "Stage 1 Peak", value: vramTelemetry.peak_stage1_mb, barClass: "bg-[#d4d4d4]" },
    {
      label: "Post-S1 Unload",
      value: vramTelemetry.after_stage1_unload_mb,
      barClass: "bg-[#737373]",
    },
    { label: "Stage 2 Peak", value: vramTelemetry.peak_stage2_mb, barClass: "bg-[#ffffff]" },
    {
      label: "Post-S2 Unload",
      value: vramTelemetry.after_stage2_unload_mb,
      barClass: "bg-[#737373]",
    },
  ];

  const numericVramValues = vramSteps
    .map((s) => s.value)
    .filter((v): v is number => v !== null && Number.isFinite(v));
  const hasAnyVramTelemetry = numericVramValues.length > 0;
  const maxObservedVramMb = hasAnyVramTelemetry ? Math.max(...numericVramValues) : 0;
  const hasKnownTotalVram =
    vramTotalMb !== null &&
    vramTotalMb !== undefined &&
    Number.isFinite(vramTotalMb) &&
    vramTotalMb > 0;

  // Normalize bar widths against total reported GPU VRAM (or peak observed value when
  // total VRAM is unavailable), ensuring peaks never overflow 100%.
  const safeCapMb = hasKnownTotalVram
    ? Math.max(vramTotalMb, maxObservedVramMb)
    : Math.max(1, maxObservedVramMb);

  const vramCapLabel = !hasAnyVramTelemetry
    ? "CPU Mode (No GPU)"
    : hasKnownTotalVram
      ? `Cap ${safeCapMb.toFixed(0)} MiB`
      : `Peak ${maxObservedVramMb.toFixed(0)} MiB`;

  return (
    <section className="space-y-4 rounded-md border border-[#242424] bg-[#111111] p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#242424] pb-2.5">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-[#f5f5f5]">
          Restoration Metrics &amp; VRAM Telemetry
        </h2>
        <span className="font-mono text-xs tabular-nums text-[#a3a3a3]">
          Total: <strong className="text-[#f5f5f5]">{formatMs(timings.total_ms)}</strong>
        </span>
      </div>

      {/* Quantitative Image Quality Cards */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        <div className="rounded border border-[#242424] bg-[#141414] p-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium text-[#a3a3a3]">PSNR (dB)</span>
            <span className="font-mono text-[11px] tabular-nums text-[#f5f5f5]">
              {noiseApplied && metrics.psnr_gain_db !== null
                ? formatSigned(metrics.psnr_gain_db, 2, " dB")
                : "No Ref"}
            </span>
          </div>
          {noiseApplied &&
          metrics.psnr_noisy_db !== null &&
          metrics.psnr_enhanced_db !== null ? (
            <div className="mt-2 flex items-baseline justify-between font-mono tabular-nums">
              <div>
                <span className="block text-[10px] uppercase text-[#6b6b6b]">Input</span>
                <span className="text-sm text-[#a3a3a3]">
                  {metrics.psnr_noisy_db.toFixed(2)}
                </span>
              </div>
              <span className="text-[#525252]">&rarr;</span>
              <div className="text-right">
                <span className="block text-[10px] uppercase text-[#a3a3a3]">Restored</span>
                <span className="text-base font-semibold text-[#f5f5f5]">
                  {metrics.psnr_enhanced_db.toFixed(2)}
                </span>
              </div>
            </div>
          ) : (
            <p className="mt-2 text-xs text-[#6b6b6b]">
              Requires synthetic noise &gt; 0.00 for reference PSNR.
            </p>
          )}
        </div>

        <div className="rounded border border-[#242424] bg-[#141414] p-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium text-[#a3a3a3]">SSIM</span>
            <span className="font-mono text-[11px] tabular-nums text-[#f5f5f5]">
              {noiseApplied && metrics.ssim_gain !== null
                ? formatSigned(metrics.ssim_gain, 3)
                : "No Ref"}
            </span>
          </div>
          {noiseApplied &&
          metrics.ssim_noisy !== null &&
          metrics.ssim_enhanced !== null ? (
            <div className="mt-2 flex items-baseline justify-between font-mono tabular-nums">
              <div>
                <span className="block text-[10px] uppercase text-[#6b6b6b]">Input</span>
                <span className="text-sm text-[#a3a3a3]">{metrics.ssim_noisy.toFixed(3)}</span>
              </div>
              <span className="text-[#525252]">&rarr;</span>
              <div className="text-right">
                <span className="block text-[10px] uppercase text-[#a3a3a3]">Restored</span>
                <span className="text-base font-semibold text-[#f5f5f5]">
                  {metrics.ssim_enhanced.toFixed(3)}
                </span>
              </div>
            </div>
          ) : (
            <p className="mt-2 text-xs text-[#6b6b6b]">
              Requires synthetic noise &gt; 0.00 for reference SSIM.
            </p>
          )}
        </div>

        <div className="rounded border border-[#242424] bg-[#141414] p-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-medium text-[#a3a3a3]">Laplacian Var</span>
            <span className="font-mono text-[10px] text-[#737373]">Edge Energy</span>
          </div>
          <div className="mt-2 flex items-baseline justify-between font-mono tabular-nums">
            <div>
              <span className="block text-[10px] uppercase text-[#6b6b6b]">Input</span>
              <span className="text-sm text-[#a3a3a3]">
                {metrics.laplacian_var_noisy.toFixed(1)}
              </span>
            </div>
            <span className="text-[#525252]">&rarr;</span>
            <div className="text-right">
              <span className="block text-[10px] uppercase text-[#a3a3a3]">Restored</span>
              <span className="text-base font-semibold text-[#f5f5f5]">
                {metrics.laplacian_var_enhanced.toFixed(1)}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Timings + VRAM Telemetry */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <div className="rounded border border-[#242424] bg-[#141414] p-3">
          <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-[#a3a3a3]">
            Sequential Stage Runtimes
          </div>
          <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 font-mono text-[11px] tabular-nums">
            <div className="flex justify-between text-[#737373]">
              <span>S1 Load</span>
              <span className="text-[#f5f5f5]">{formatMs(timings.stage1_load_ms)}</span>
            </div>
            <div className="flex justify-between text-[#737373]">
              <span>S2 Start</span>
              <span className="text-[#f5f5f5]">{formatMs(timings.stage2_start_ms)}</span>
            </div>
            <div className="flex justify-between text-[#737373]">
              <span>S1 Infer</span>
              <span className="text-[#f5f5f5]">{formatMs(timings.stage1_infer_ms)}</span>
            </div>
            <div className="flex justify-between text-[#737373]">
              <span>S2 Infer</span>
              <span className="text-[#f5f5f5]">{formatMs(timings.stage2_infer_ms)}</span>
            </div>
            <div className="flex justify-between text-[#737373]">
              <span>S1 Unload</span>
              <span className="text-[#f5f5f5]">{formatMs(timings.stage1_unload_ms)}</span>
            </div>
            <div className="flex justify-between text-[#737373]">
              <span>S2 Stop</span>
              <span className="text-[#f5f5f5]">{formatMs(timings.stage2_stop_ms)}</span>
            </div>
          </div>
        </div>

        <div className="rounded border border-[#242424] bg-[#141414] p-3">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#a3a3a3]">
              VRAM Handover
            </span>
            <span className="font-mono text-[10px] tabular-nums text-[#737373]">
              {vramCapLabel}
            </span>
          </div>
          <div className="space-y-1.5">
            {vramSteps.map((step) => {
              const hasValue = step.value !== null && Number.isFinite(step.value);
              const rawPct = hasValue ? ((step.value as number) / safeCapMb) * 100 : 0;
              // Keep 0 MiB at 0% width while giving strictly positive non-zero values a
              // 2% minimum visual sliver so small baseline allocations remain legible.
              const pct =
                !hasValue || (step.value as number) <= 0
                  ? 0
                  : Math.max(2, Math.min(100, rawPct));
              return (
                <div
                  key={step.label}
                  className="grid grid-cols-[105px_1fr_76px] items-center gap-2 text-[11px]"
                >
                  <span className="truncate text-[#737373]">{step.label}</span>
                  <div className="h-1.5 overflow-hidden rounded-sm bg-[#242424]">
                    <div
                      className={`h-full ${step.barClass}`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span className="text-right font-mono tabular-nums text-[#e5e5e5]">
                    {hasValue ? `${(step.value as number).toFixed(0)} MiB` : "N/A"}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
});
