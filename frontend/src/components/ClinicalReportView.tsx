import { memo, useEffect, useState } from "react";
import type { ClinicalReport } from "../types/api";

interface ClinicalReportViewProps {
  reportEnhanced: ClinicalReport | null;
  reportNoisy: ClinicalReport | null;
  comparisonSummary: string | null;
  medgemmaModel?: string | null;
  requestId: string | null;
  noiseApplied: boolean;
}

type ReportTab = "enhanced" | "noisy" | "side_by_side";

function ReportSection({
  heading,
  report,
}: {
  heading?: string;
  report: ClinicalReport;
}) {
  return (
    <div className="divide-y divide-[#222222]">
      {heading && (
        <div className="pb-2">
          <h3 className="font-mono text-[11px] font-medium uppercase tracking-wider text-[#f5f5f5]">
            {heading}
          </h3>
        </div>
      )}

      <div className={heading ? "py-3" : "pb-3"}>
        <h4 className="text-[10px] font-medium uppercase tracking-[0.12em] text-[#737373]">
          Impression
        </h4>
        <p className="mt-1.5 text-[13px] leading-relaxed text-[#f5f5f5]">
          {report.summary || "Not reported."}
        </p>
      </div>

      <div className="py-3">
        <h4 className="text-[10px] font-medium uppercase tracking-[0.12em] text-[#737373]">
          Findings
        </h4>
        {report.findings.length > 0 ? (
          <ul className="mt-1.5 space-y-1.5">
            {report.findings.map((finding, idx) => (
              <li
                key={`${idx}-${finding.slice(0, 20)}`}
                className="flex items-start gap-2 text-xs leading-relaxed text-[#d4d4d4]"
              >
                <span className="shrink-0 text-[#6b6b6b]" aria-hidden="true">
                  &mdash;
                </span>
                <span>{finding}</span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="mt-1.5 text-xs text-[#6b6b6b]">No discrete findings listed.</p>
        )}
      </div>

      <div className="py-3">
        <h4 className="text-[10px] font-medium uppercase tracking-[0.12em] text-[#737373]">
          Image Quality
        </h4>
        <p className="mt-1.5 text-xs leading-relaxed text-[#d4d4d4]">
          {report.image_quality_assessment || "Not reported."}
        </p>
      </div>

      <div className="py-3">
        <h4 className="text-[10px] font-medium uppercase tracking-[0.12em] text-[#737373]">
          Anatomy
        </h4>
        <p className="mt-1.5 text-xs leading-relaxed text-[#d4d4d4]">
          {report.anatomical_observations || "Not reported."}
        </p>
      </div>

      <div className="py-3">
        <h4 className="text-[10px] font-medium uppercase tracking-[0.12em] text-[#737373]">
          Recommendation
        </h4>
        <p className="mt-1.5 text-xs leading-relaxed text-[#d4d4d4]">
          {report.recommended_follow_up || "Not reported."}
        </p>
      </div>

      {report.confidence_note && (
        <div className="py-3">
          <h4 className="text-[10px] font-medium uppercase tracking-[0.12em] text-[#737373]">
            Confidence
          </h4>
          <p className="mt-1.5 text-xs leading-relaxed text-[#a3a3a3]">
            {report.confidence_note}
          </p>
        </div>
      )}

      {report.raw_text && (
        <div className="pt-3">
          <details className="text-xs">
            <summary className="cursor-pointer font-mono text-[11px] text-[#737373] hover:text-[#d4d4d4]">
              Raw output
            </summary>
            <pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap break-words rounded border border-[#242424] bg-[#090909] p-2.5 font-mono text-[11px] text-[#a3a3a3]">
              {report.raw_text}
            </pre>
          </details>
        </div>
      )}
    </div>
  );
}

export const ClinicalReportView = memo(function ClinicalReportView({
  reportEnhanced,
  reportNoisy,
  comparisonSummary,
  requestId,
  noiseApplied,
}: ClinicalReportViewProps) {
  const [activeTab, setActiveTab] = useState<ReportTab>("enhanced");

  useEffect(() => {
    setActiveTab("enhanced");
  }, [requestId]);

  const effectiveTab: ReportTab = reportNoisy === null ? "enhanced" : activeTab;
  const baselineTabLabel = noiseApplied ? "Original" : "Raw";
  const cardKeyPrefix = requestId ?? "current";

  if (!reportEnhanced) {
    return (
      <section className="flex h-full flex-col bg-[#111111]">
        <div className="flex h-10 shrink-0 items-center justify-between border-b border-[#242424] px-4">
          <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[#f5f5f5]">
            Radiology Report
          </h2>
        </div>
        <div className="flex flex-1 flex-col items-center justify-center p-6 text-center">
          <p className="text-xs font-medium text-[#a3a3a3]">No report generated</p>
          <p className="mt-1 max-w-[240px] text-[11px] leading-relaxed text-[#6b6b6b]">
            Run Analyze Scan to generate structured findings and optional comparison.
          </p>
        </div>
      </section>
    );
  }

  return (
    <section className="flex h-full flex-col bg-[#111111]">
      {/* Slim 40px Report Header + Monochrome Tabs */}
      <div className="flex min-h-[40px] shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[#242424] px-4 py-1.5">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[#f5f5f5]">
          Radiology Report
        </h2>

        {reportNoisy ? (
          <div
            role="tablist"
            aria-label="Radiology report view"
            className="flex items-center gap-1 text-[11px]"
          >
            <button
              type="button"
              role="tab"
              aria-selected={effectiveTab === "enhanced"}
              onClick={() => setActiveTab("enhanced")}
              className={`rounded border px-2 py-0.5 transition-colors ${
                effectiveTab === "enhanced"
                  ? "border-[#404040] bg-[#242424] text-[#f5f5f5]"
                  : "border-transparent text-[#737373] hover:text-[#d4d4d4]"
              }`}
            >
              Restored
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={effectiveTab === "noisy"}
              onClick={() => setActiveTab("noisy")}
              className={`rounded border px-2 py-0.5 transition-colors ${
                effectiveTab === "noisy"
                  ? "border-[#404040] bg-[#242424] text-[#f5f5f5]"
                  : "border-transparent text-[#737373] hover:text-[#d4d4d4]"
              }`}
            >
              {baselineTabLabel}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={effectiveTab === "side_by_side"}
              onClick={() => setActiveTab("side_by_side")}
              className={`rounded border px-2 py-0.5 transition-colors ${
                effectiveTab === "side_by_side"
                  ? "border-[#404040] bg-[#242424] text-[#f5f5f5]"
                  : "border-transparent text-[#737373] hover:text-[#d4d4d4]"
              }`}
            >
              Side-by-Side
            </button>
          </div>
        ) : (
          <span className="font-mono text-[10px] uppercase tracking-wider text-[#6b6b6b]">
            Restored only
          </span>
        )}
      </div>

      {/* Report Content */}
      <div className="flex-1 overflow-y-auto p-4">
        {comparisonSummary && (
          <div className="mb-4 border-b border-[#222222] pb-3.5">
            <h3 className="text-[10px] font-medium uppercase tracking-[0.12em] text-[#737373]">
              Comparison
            </h3>
            <p className="mt-1.5 text-xs leading-relaxed text-[#d4d4d4]">
              {comparisonSummary}
            </p>
          </div>
        )}

        {/* Keyed by requestId + variant so <details> state never leaks across tabs or runs */}
        {effectiveTab === "side_by_side" && reportNoisy ? (
          <div className="space-y-6">
            <ReportSection
              key={`${cardKeyPrefix}-side-enhanced`}
              heading="Restored Scan"
              report={reportEnhanced}
            />
            <div className="border-t border-[#2e2e2e] pt-4">
              <ReportSection
                key={`${cardKeyPrefix}-side-noisy`}
                heading={noiseApplied ? "Original Input" : "Raw Input"}
                report={reportNoisy}
              />
            </div>
          </div>
        ) : effectiveTab === "noisy" && reportNoisy ? (
          <ReportSection key={`${cardKeyPrefix}-noisy`} report={reportNoisy} />
        ) : (
          <ReportSection key={`${cardKeyPrefix}-enhanced`} report={reportEnhanced} />
        )}
      </div>
    </section>
  );
});
