import { memo, useEffect, useState } from "react";
import {
  CheckCircle2,
  ClipboardList,
  GitCompare,
  Sparkles,
  Stethoscope,
} from "lucide-react";
import type { ClinicalReport } from "../types/api";

interface ClinicalReportViewProps {
  reportEnhanced: ClinicalReport | null;
  reportNoisy: ClinicalReport | null;
  comparisonSummary: string | null;
  medgemmaModel: string | null;
  requestId: string | null;
  noiseApplied: boolean;
}

type ReportTab = "enhanced" | "noisy" | "side_by_side";

function ReportCard({
  title,
  badge,
  accent,
  report,
}: {
  title: string;
  badge: string;
  accent: "emerald" | "amber";
  report: ClinicalReport;
}) {
  const borderClass =
    accent === "emerald" ? "border-emerald-500/35" : "border-amber-500/35";
  const badgeClass =
    accent === "emerald"
      ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
      : "bg-amber-500/15 text-amber-300 border-amber-500/30";

  return (
    <div className={`space-y-3.5 rounded-xl border bg-[#0b1120] p-4 ${borderClass}`}>
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2.5">
        <h3 className="text-sm font-semibold text-slate-100">{title}</h3>
        <span className={`rounded-md border px-2 py-0.5 text-[11px] font-medium ${badgeClass}`}>
          {badge}
        </span>
      </div>

      <div>
        <h4 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Clinical Summary
        </h4>
        <p className="mt-1 text-xs leading-relaxed text-slate-200 sm:text-sm">
          {report.summary || "Not reported."}
        </p>
      </div>

      <div>
        <h4 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
          Structured Findings
        </h4>
        {report.findings.length > 0 ? (
          <ul className="mt-1.5 space-y-1.5">
            {report.findings.map((finding, idx) => (
              <li
                key={`${idx}-${finding.slice(0, 20)}`}
                className="flex items-start gap-2 text-xs leading-relaxed text-slate-200"
              >
                <CheckCircle2
                  className={`mt-0.5 h-3.5 w-3.5 shrink-0 ${
                    accent === "emerald" ? "text-emerald-400" : "text-amber-400"
                  }`}
                />
                <span>{finding}</span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="mt-1 text-xs text-slate-500">No discrete findings listed.</p>
        )}
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="rounded-lg border border-slate-800/80 bg-[#090d16] p-3">
          <h4 className="text-[11px] font-semibold uppercase tracking-wider text-cyan-400">
            Image Quality Assessment
          </h4>
          <p className="mt-1 text-xs leading-relaxed text-slate-300">
            {report.image_quality_assessment || "Not reported."}
          </p>
        </div>

        <div className="rounded-lg border border-slate-800/80 bg-[#090d16] p-3">
          <h4 className="text-[11px] font-semibold uppercase tracking-wider text-cyan-400">
            Anatomical Observations
          </h4>
          <p className="mt-1 text-xs leading-relaxed text-slate-300">
            {report.anatomical_observations || "Not reported."}
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <div className="rounded-lg border border-slate-800/80 bg-[#090d16] p-3">
          <h4 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Recommended Follow-Up
          </h4>
          <p className="mt-1 text-xs leading-relaxed text-slate-300">
            {report.recommended_follow_up || "Not reported."}
          </p>
        </div>

        <div className="rounded-lg border border-slate-800/80 bg-[#090d16] p-3">
          <h4 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Confidence Note
          </h4>
          <p className="mt-1 text-xs leading-relaxed text-slate-300">
            {report.confidence_note || "Not reported."}
          </p>
        </div>
      </div>

      {report.raw_text && (
        <details className="rounded-lg border border-slate-800 bg-[#090d16] px-3 py-2 text-xs">
          <summary className="cursor-pointer font-medium text-slate-400 hover:text-slate-200">
            Inspect Raw Model Output
          </summary>
          <pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap break-words font-mono text-[11px] text-slate-400">
            {report.raw_text}
          </pre>
        </details>
      )}
    </div>
  );
}

export const ClinicalReportView = memo(function ClinicalReportView({
  reportEnhanced,
  reportNoisy,
  comparisonSummary,
  medgemmaModel,
  requestId,
  noiseApplied,
}: ClinicalReportViewProps) {
  const [activeTab, setActiveTab] = useState<ReportTab>("enhanced");

  useEffect(() => {
    setActiveTab("enhanced");
  }, [requestId]);

  const effectiveTab: ReportTab =
    reportNoisy === null ? "enhanced" : activeTab;

  const baselineLabel = noiseApplied ? "Noisy Baseline Report" : "Original Input Report";
  const cardKeyPrefix = requestId ?? "current";

  if (!reportEnhanced) {
    return (
      <section className="rounded-2xl border border-slate-800/90 bg-[#111827] p-4 shadow-xl shadow-black/30 sm:p-5">
        <div className="flex items-center gap-2">
          <Stethoscope className="h-4 w-4 text-emerald-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            MedGemma 2 Clinical Vision Report
          </h2>
        </div>
        <div className="mt-3 flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-[#090d16] px-4 py-8 text-center">
          <ClipboardList className="mb-2 h-7 w-7 text-slate-600" />
          <p className="text-xs font-medium text-slate-300">
            Awaiting Stage 2 MedGemma 2 analysis
          </p>
          <p className="mt-1 max-w-md text-xs text-slate-500">
            Once Stage 1 (I-JEPA) completes and releases GPU memory, Stage 2 launches{" "}
            <code className="font-mono text-slate-400">llama-server</code> to generate structured
            findings and optional Before vs After comparison.
          </p>
        </div>
      </section>
    );
  }

  return (
    <section className="space-y-4 rounded-2xl border border-slate-800/90 bg-[#111827] p-4 shadow-xl shadow-black/30 sm:p-5">
      {/* Section Header + Comparison Tabs */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <Stethoscope className="h-4 w-4 text-emerald-400" />
            <h2 className="text-sm font-semibold text-slate-100">
              MedGemma 2 Clinical Vision Report
            </h2>
            {medgemmaModel && (
              <span className="rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
                {medgemmaModel}
              </span>
            )}
          </div>
          {requestId && (
            <p className="mt-0.5 font-mono text-[10px] text-slate-500">
              Request ID: {requestId}
            </p>
          )}
        </div>

        {reportNoisy ? (
          <div
            role="tablist"
            aria-label="Clinical report view"
            className="flex flex-wrap items-center gap-1.5 text-xs"
          >
            <button
              type="button"
              role="tab"
              aria-selected={effectiveTab === "enhanced"}
              onClick={() => setActiveTab("enhanced")}
              className={`rounded-lg border px-2.5 py-1.5 font-medium transition ${
                effectiveTab === "enhanced"
                  ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-200"
                  : "border-slate-800 bg-[#0b1120] text-slate-400 hover:text-slate-200"
              }`}
            >
              Enhanced Report
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={effectiveTab === "noisy"}
              onClick={() => setActiveTab("noisy")}
              className={`rounded-lg border px-2.5 py-1.5 font-medium transition ${
                effectiveTab === "noisy"
                  ? "border-amber-500/50 bg-amber-500/15 text-amber-200"
                  : "border-slate-800 bg-[#0b1120] text-slate-400 hover:text-slate-200"
              }`}
            >
              {baselineLabel}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={effectiveTab === "side_by_side"}
              onClick={() => setActiveTab("side_by_side")}
              className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1.5 font-medium transition ${
                effectiveTab === "side_by_side"
                  ? "border-cyan-500/50 bg-cyan-500/15 text-cyan-200"
                  : "border-slate-800 bg-[#0b1120] text-slate-400 hover:text-slate-200"
              }`}
            >
              <GitCompare className="h-3.5 w-3.5" />
              <span>Side-by-Side</span>
            </button>
          </div>
        ) : (
          <span className="rounded-lg border border-slate-800 bg-[#0b1120] px-2.5 py-1 text-[11px] text-slate-400">
            Enhanced Scan Only (Baseline comparison disabled)
          </span>
        )}
      </div>

      {/* Comparison Summary Callout */}
      {comparisonSummary && (
        <div className="rounded-xl border border-cyan-500/35 bg-gradient-to-r from-cyan-950/40 to-emerald-950/30 p-3.5">
          <div className="mb-1 flex items-center gap-2 text-xs font-semibold text-cyan-200">
            <Sparkles className="h-3.5 w-3.5 text-cyan-400" />
            <span>Before vs After Diagnostic Impact Summary</span>
          </div>
          <p className="text-xs leading-relaxed text-slate-200 sm:text-sm">
            {comparisonSummary}
          </p>
        </div>
      )}

      {/* Report Body — keyed by requestId + variant so <details> state never leaks across tabs or runs */}
      {effectiveTab === "side_by_side" && reportNoisy ? (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
          <ReportCard
            key={`${cardKeyPrefix}-side-noisy`}
            title={baselineLabel}
            badge="Before I-JEPA"
            accent="amber"
            report={reportNoisy}
          />
          <ReportCard
            key={`${cardKeyPrefix}-side-enhanced`}
            title="Enhanced Scan Report"
            badge="After I-JEPA"
            accent="emerald"
            report={reportEnhanced}
          />
        </div>
      ) : effectiveTab === "noisy" && reportNoisy ? (
        <ReportCard
          key={`${cardKeyPrefix}-noisy`}
          title={baselineLabel}
          badge="Before I-JEPA"
          accent="amber"
          report={reportNoisy}
        />
      ) : (
        <ReportCard
          key={`${cardKeyPrefix}-enhanced`}
          title="Enhanced Scan Report"
          badge="After I-JEPA"
          accent="emerald"
          report={reportEnhanced}
        />
      )}
    </section>
  );
});
