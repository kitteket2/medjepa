import { memo } from "react";
import { ShieldAlert } from "lucide-react";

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
      className={`border-amber-500/30 bg-amber-950/35 text-amber-100 ${
        compact
          ? "border-b px-4 py-2 text-xs"
          : "rounded-xl border px-4 py-3 text-xs sm:text-sm"
      }`}
    >
      <div className="mx-auto flex max-w-[1440px] items-start gap-2.5 sm:items-center">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-400 sm:mt-0" />
        <p className="leading-relaxed">
          <span className="font-semibold uppercase tracking-wider text-amber-300">
            Research Prototype Only:
          </span>{" "}
          {text}
        </p>
      </div>
    </div>
  );
});
