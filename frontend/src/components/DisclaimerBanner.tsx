import { memo } from "react";

interface DisclaimerBannerProps {
  disclaimer?: string | null;
  compact?: boolean;
}

const DEFAULT_DISCLAIMER =
  "MedJEPA is an open-source research and educational prototype. It is NOT a certified medical device and must not be used for clinical diagnosis or patient management.";

export const DisclaimerBanner = memo(function DisclaimerBanner({
  disclaimer,
  compact = false,
}: DisclaimerBannerProps) {
  const text = disclaimer && disclaimer.trim().length > 0 ? disclaimer : DEFAULT_DISCLAIMER;

  return (
    <div
      role="note"
      aria-label="Medical Disclaimer"
      className={`border-t border-[#242424] bg-[#0d0d0d] text-[#737373] ${
        compact ? "px-4 py-1.5 text-[11px]" : "px-4 py-2 text-[11px]"
      }`}
    >
      <p className="leading-relaxed">
        <span className="font-mono uppercase tracking-wider text-[#a3a3a3]">
          Research Use Only
        </span>
        <span className="mx-2 text-[#404040]">&middot;</span>
        <span>{text}</span>
      </p>
    </div>
  );
});
