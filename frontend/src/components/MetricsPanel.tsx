import { memo } from "react";
import { Clock, Cpu, Gauge, Layers } from "lucide-react";
import type { AnalyzeMetrics, AnalyzeTimings, VramTelemetry } from "../types/api";

interface MetricsPanelProps {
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
      <section className="rounded-2xl border border-slate-800/90 bg-[#111827] p-4 shadow-xl shadow-black/30 sm:p-5">
        <div className="flex items-center gap-2">
          <Gauge className="h-4 w-4 text-cyan-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Quantitative Metrics &amp; VRAM Telemetry
          </h2>
        </div>
        <p className="mt-2 text-xs text-slate-400">
          PSNR, SSIM, Laplacian edge energy, per-stage latencies, and GPU VRAM peaks across the
          I-JEPA &rarr; unload &rarr; MedGemma 2 sequence will appear here after execution.
        </p>
      </section>
    );
  }

  const vramSteps: Array<{ label: string; value: number | null; accent: string }> = [
    { label: "Baseline", value: vramTelemetry.baseline_mb, accent: "bg-slate-500" },
    { label: "Stage 1 Peak", value: vramTelemetry.peak_stage1_mb, accent: "bg-cyan-400" },
    {
      label: "Post-S1 Unload",
      value: vramTelemetry.after_stage1_unload_mb,
      accent: "bg-slate-400",
    },
    { label: "Stage 2 Peak", value: vramTelemetry.peak_stage2_mb, accent: "bg-emerald-400" },
    {
      label: "Post-S2 Unload",
      value: vramTelemetry.after_stage2_unload_mb,
      accent: "bg-slate-400",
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
  // total VRAM is unavailable), ensuring peaks never overflow 100% even if driver
  // telemetry spikes slightly above reported capacity.
  const safeCapMb = hasKnownTotalVram
    ? Math.max(vramTotalMb, maxObservedVramMb)
    : Math.max(1, maxObservedVramMb);

  const vramCapLabel = !hasAnyVramTelemetry
    ? "CPU Mode (No GPU)"
    : hasKnownTotalVram
      ? `Cap ${safeCapMb.toFixed(0)} MiB`
      : `Peak ${maxObservedVramMb.toFixed(0)} MiB`;

  const psnrPositive = (metrics.psnr_gain_db ?? 0) >= 0;
  const ssimPositive = (metrics.ssim_gain ?? 0) >= 0;

  return (
    <section className="space-y-4 rounded-2xl border border-slate-800/90 bg-[#111827] p-4 shadow-xl shadow-black/30 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Gauge className="h-4 w-4 text-cyan-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Restoration Metrics &amp; VRAM Telemetry
          </h2>
        </div>
        <span className="font-mono text-xs text-slate-400">
          Total Pipeline: <strong className="text-cyan-300">{formatMs(timings.total_ms)}</strong>
        </span>
      </div>

      {/* Quantitative Image Quality Cards */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
        {/* PSNR */}
        <div className="rounded-xl border border-slate-800 bg-[#0b1120] p-3.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">PSNR (dB)</span>
            {noiseApplied && metrics.psnr_gain_db !== null ? (
              <span
                className={`rounded-md px-1.5 py-0.5 font-mono text-[11px] font-semibold ${
                  psnrPositive
                    ? "bg-emerald-500/15 text-emerald-300"
                    : "bg-amber-500/15 text-amber-300"
                }`}
              >
                {formatSigned(metrics.psnr_gain_db, 2, " dB")}
              </span>
            ) : (
              <span className="rounded-md bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                No Ref
              </span>
            )}
          </div>
          {noiseApplied &&
          metrics.psnr_noisy_db !== null &&
          metrics.psnr_enhanced_db !== null ? (
            <div className="mt-2 flex items-baseline justify-between font-mono">
              <div>
                <span className="block text-[10px] uppercase text-slate-500">Noisy</span>
                <span className="text-sm text-slate-300">
                  {metrics.psnr_noisy_db.toFixed(2)}
                </span>
              </div>
              <span className="text-slate-600">&rarr;</span>
              <div className="text-right">
                <span className="block text-[10px] uppercase text-cyan-400">Enhanced</span>
                <span className="text-lg font-bold text-slate-50">
                  {metrics.psnr_enhanced_db.toFixed(2)}
                </span>
              </div>
            </div>
          ) : (
            <p className="mt-2 text-xs text-slate-500">
              Requires synthetic noise &gt; 0.00 for clean reference PSNR.
            </p>
          )}
        </div>

        {/* SSIM */}
        <div className="rounded-xl border border-slate-800 bg-[#0b1120] p-3.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">SSIM</span>
            {noiseApplied && metrics.ssim_gain !== null ? (
              <span
                className={`rounded-md px-1.5 py-0.5 font-mono text-[11px] font-semibold ${
                  ssimPositive
                    ? "bg-emerald-500/15 text-emerald-300"
                    : "bg-amber-500/15 text-amber-300"
                }`}
              >
                {formatSigned(metrics.ssim_gain, 3)}
              </span>
            ) : (
              <span className="rounded-md bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                No Ref
              </span>
            )}
          </div>
          {noiseApplied &&
          metrics.ssim_noisy !== null &&
          metrics.ssim_enhanced !== null ? (
            <div className="mt-2 flex items-baseline justify-between font-mono">
              <div>
                <span className="block text-[10px] uppercase text-slate-500">Noisy</span>
                <span className="text-sm text-slate-300">{metrics.ssim_noisy.toFixed(3)}</span>
              </div>
              <span className="text-slate-600">&rarr;</span>
              <div className="text-right">
                <span className="block text-[10px] uppercase text-emerald-400">Enhanced</span>
                <span className="text-lg font-bold text-slate-50">
                  {metrics.ssim_enhanced.toFixed(3)}
                </span>
              </div>
            </div>
          ) : (
            <p className="mt-2 text-xs text-slate-500">
              Requires synthetic noise &gt; 0.00 for clean reference SSIM.
            </p>
          )}
        </div>

        {/* Laplacian Edge Energy */}
        <div className="rounded-xl border border-slate-800 bg-[#0b1120] p-3.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-400">Laplacian Var</span>
            <span className="rounded-md bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
              Edge Energy
            </span>
          </div>
          <div className="mt-2 flex items-baseline justify-between font-mono">
            <div>
              <span className="block text-[10px] uppercase text-slate-500">Input</span>
              <span className="text-sm text-slate-300">
                {metrics.laplacian_var_noisy.toFixed(1)}
              </span>
            </div>
            <span className="text-slate-600">&rarr;</span>
            <div className="text-right">
              <span className="block text-[10px] uppercase text-cyan-400">Enhanced</span>
              <span className="text-lg font-bold text-slate-50">
                {metrics.laplacian_var_enhanced.toFixed(1)}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Timings + VRAM Telemetry */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        {/* Stage Timings */}
        <div className="rounded-xl border border-slate-800 bg-[#0b1120] p-3.5">
          <div className="mb-2.5 flex items-center gap-1.5 text-xs font-semibold text-slate-200">
            <Clock className="h-3.5 w-3.5 text-cyan-400" />
            <span>Sequential Stage Runtimes</span>
          </div>
          <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 font-mono text-[11px]">
            <div className="flex justify-between text-slate-400">
              <span>S1 I-JEPA Load</span>
              <span className="text-slate-200">{formatMs(timings.stage1_load_ms)}</span>
            </div>
            <div className="flex justify-between text-slate-400">
              <span>S2 Server Start</span>
              <span className="text-slate-200">{formatMs(timings.stage2_start_ms)}</span>
            </div>
            <div className="flex justify-between text-slate-400">
              <span>S1 Restore Infer</span>
              <span className="text-cyan-300">{formatMs(timings.stage1_infer_ms)}</span>
            </div>
            <div className="flex justify-between text-slate-400">
              <span>S2 MedGemma Infer</span>
              <span className="text-emerald-300">{formatMs(timings.stage2_infer_ms)}</span>
            </div>
            <div className="flex justify-between text-slate-400">
              <span>S1 GPU Unload</span>
              <span className="text-slate-200">{formatMs(timings.stage1_unload_ms)}</span>
            </div>
            <div className="flex justify-between text-slate-400">
              <span>S2 Server Stop</span>
              <span className="text-slate-200">{formatMs(timings.stage2_stop_ms)}</span>
            </div>
          </div>
        </div>

        {/* VRAM Lifecycle */}
        <div className="rounded-xl border border-slate-800 bg-[#0b1120] p-3.5">
          <div className="mb-2.5 flex items-center justify-between">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
              <Cpu className="h-3.5 w-3.5 text-emerald-400" />
              <span>VRAM Handover Telemetry</span>
            </div>
            <span className="inline-flex items-center gap-1 font-mono text-[10px] text-slate-400">
              <Layers className="h-3 w-3" /> {vramCapLabel}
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
                  <span className="truncate text-slate-400">{step.label}</span>
                  <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full rounded-full ${step.accent}`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span className="text-right font-mono text-slate-200">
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
