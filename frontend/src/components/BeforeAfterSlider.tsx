import {
  memo,
  useCallback,
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
} from "react";
import { MoveHorizontal } from "lucide-react";
import type { AnalyzeImages, AnalyzeMetrics, Modality } from "../types/api";

interface BeforeAfterSliderProps {
  images: AnalyzeImages | null;
  metrics?: AnalyzeMetrics | null;
  noiseApplied: boolean;
  noiseType: string;
  noiseLevel: number;
  modality: Modality;
  selectedModality?: Modality;
  isStaleResult?: boolean;
  previewImageUrl: string | null;
  previewLabel: string | null;
}

type ViewMode = "noisy_vs_enhanced" | "clean_vs_enhanced" | "gallery";

export const BeforeAfterSlider = memo(function BeforeAfterSlider({
  images,
  metrics = null,
  noiseApplied,
  noiseType,
  noiseLevel,
  modality,
  selectedModality,
  isStaleResult = false,
  previewImageUrl,
  previewLabel,
}: BeforeAfterSliderProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  // Store active drag pointer ID, cached container rect, and pending rAF state in refs
  // so pointer lifecycle transitions never trigger redundant renders or synchronous layouts.
  const activePointerIdRef = useRef<number | null>(null);
  const cachedRectRef = useRef<DOMRect | null>(null);
  const pendingClientXRef = useRef<number | null>(null);
  const rafIdRef = useRef<number | null>(null);

  const [sliderPos, setSliderPos] = useState(50);
  const [viewMode, setViewMode] = useState<ViewMode>("noisy_vs_enhanced");
  const [crispPixels, setCrispPixels] = useState(false);

  const hasCleanReference = Boolean(images?.reference_clean_base64);

  // Fall back gracefully if clean_vs_enhanced was chosen on a run with noise_applied=false
  const effectiveMode: ViewMode =
    viewMode === "clean_vs_enhanced" && !hasCleanReference ? "noisy_vs_enhanced" : viewMode;

  useEffect(() => {
    return () => {
      if (rafIdRef.current !== null) {
        window.cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
    };
  }, []);

  /**
   * Maps viewport `clientX` into a clamped `[0, 100]` split percentage using the
   * cached container `DOMRect` (measured once on `pointerdown`).
   */
  const applyClientX = useCallback((clientX: number) => {
    const rect = cachedRectRef.current ?? containerRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSliderPos(Math.max(0, Math.min(100, pct)));
  }, []);

  const flushPendingPosition = useCallback(() => {
    rafIdRef.current = null;
    const clientX = pendingClientXRef.current;
    if (clientX === null) return;
    pendingClientXRef.current = null;
    applyClientX(clientX);
  }, [applyClientX]);

  /**
   * Initiates a primary-button/touch drag, captures the active pointer so moves stay
   * bound outside the viewport edges, and caches the bounding rect for rAF moves.
   */
  const handlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    if (
      activePointerIdRef.current !== null &&
      e.currentTarget.hasPointerCapture(activePointerIdRef.current)
    ) {
      return;
    }

    activePointerIdRef.current = e.pointerId;
    cachedRectRef.current = containerRef.current?.getBoundingClientRect() ?? null;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic events where pointer capture cannot be acquired
    }
    applyClientX(e.clientX);
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (activePointerIdRef.current !== e.pointerId) return;
    pendingClientXRef.current = e.clientX;
    if (rafIdRef.current === null) {
      rafIdRef.current = window.requestAnimationFrame(flushPendingPosition);
    }
  };

  /**
   * Terminates an active drag cleanly across `pointerup`, `pointercancel`, and
   * `lostpointercapture`. Checks `hasPointerCapture` first because the browser
   * implicitly releases capture before firing `pointercancel`/`lostpointercapture`.
   */
  const endPointerDrag = (e: PointerEvent<HTMLDivElement>) => {
    if (activePointerIdRef.current !== e.pointerId) return;
    activePointerIdRef.current = null;

    if (rafIdRef.current !== null) {
      window.cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = null;
    }
    if (pendingClientXRef.current !== null) {
      flushPendingPosition();
    }
    cachedRectRef.current = null;

    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 10 : 2;
    switch (e.key) {
      case "ArrowLeft":
      case "ArrowDown":
        e.preventDefault();
        setSliderPos((p) => Math.max(0, p - step));
        break;
      case "ArrowRight":
      case "ArrowUp":
        e.preventDefault();
        setSliderPos((p) => Math.min(100, p + step));
        break;
      case "PageDown":
        e.preventDefault();
        setSliderPos((p) => Math.max(0, p - 10));
        break;
      case "PageUp":
        e.preventDefault();
        setSliderPos((p) => Math.min(100, p + 10));
        break;
      case "Home":
        e.preventDefault();
        setSliderPos(0);
        break;
      case "End":
        e.preventDefault();
        setSliderPos(100);
        break;
      default:
        break;
    }
  };

  if (!images) {
    return (
      <section className="flex h-full min-h-[420px] flex-col bg-[#000000]">
        <div className="flex h-10 shrink-0 items-center justify-between border-b border-[#242424] bg-[#111111] px-3.5">
          <span className="font-mono text-[11px] uppercase tracking-wider text-[#a3a3a3]">
            {modality} &middot; 224&times;224
          </span>
          <span className="font-mono text-[10px] uppercase tracking-wider text-[#6b6b6b]">
            Preview
          </span>
        </div>

        <div className="flex flex-1 flex-col items-center justify-center p-6 text-center">
          {previewImageUrl ? (
            <div className="flex flex-col items-center gap-4">
              <img
                src={previewImageUrl}
                alt={previewLabel ?? "Selected input scan"}
                className="h-64 w-64 border border-[#242424] bg-black object-contain sm:h-80 sm:w-80"
              />
              <div>
                <p className="text-xs font-medium text-[#e5e5e5]">
                  {previewLabel ?? "Custom Scan"}
                </p>
                <p className="mt-1 text-[11px] text-[#737373]">
                  Select Analyze Scan to restore image and generate report.
                </p>
              </div>
            </div>
          ) : (
            <div className="max-w-xs space-y-1.5">
              <p className="text-xs font-medium text-[#a3a3a3]">No study selected</p>
              <p className="text-[11px] text-[#6b6b6b]">
                Select a study or upload an image from the left rail.
              </p>
            </div>
          )}
        </div>
      </section>
    );
  }

  const leftSrc =
    effectiveMode === "clean_vs_enhanced" && images.reference_clean_base64
      ? images.reference_clean_base64
      : images.noisy_input_base64;

  const leftCornerLabel =
    effectiveMode === "clean_vs_enhanced"
      ? "REFERENCE"
      : noiseApplied
        ? `INPUT (${noiseLevel.toFixed(2)})`
        : "INPUT";

  const leftAlt =
    effectiveMode === "clean_vs_enhanced"
      ? "Reference clean scan"
      : noiseApplied
        ? `Noisy input (${noiseType}, ${noiseLevel.toFixed(2)})`
        : "Original input scan";

  const rightSrc = images.enhanced_base64;
  const rightCornerLabel = "RESTORED";
  const roundedSplit = Math.round(sliderPos);

  const hasSummaryMetrics =
    noiseApplied &&
    metrics !== null &&
    metrics.psnr_noisy_db !== null &&
    metrics.psnr_enhanced_db !== null &&
    metrics.ssim_noisy !== null &&
    metrics.ssim_enhanced !== null &&
    Number.isFinite(metrics.psnr_noisy_db) &&
    Number.isFinite(metrics.psnr_enhanced_db) &&
    Number.isFinite(metrics.ssim_noisy) &&
    Number.isFinite(metrics.ssim_enhanced);

  return (
    <section className="flex h-full min-h-[420px] flex-col bg-[#000000]">
      {/* Minimal 40px Viewport Toolbar */}
      <div className="flex min-h-[40px] shrink-0 flex-wrap items-center justify-between gap-2 border-b border-[#242424] bg-[#111111] px-3.5 py-1.5">
        <span className="font-mono text-[11px] uppercase tracking-wider text-[#a3a3a3]">
          {modality} &middot; 224&times;224
        </span>

        <div className="flex flex-wrap items-center gap-1 text-[11px]">
          <button
            type="button"
            aria-pressed={effectiveMode === "noisy_vs_enhanced"}
            onClick={() => setViewMode("noisy_vs_enhanced")}
            className={`rounded border px-2 py-0.5 transition-colors ${
              effectiveMode === "noisy_vs_enhanced"
                ? "border-[#404040] bg-[#242424] text-[#f5f5f5]"
                : "border-transparent text-[#737373] hover:text-[#d4d4d4]"
            }`}
          >
            Split
          </button>

          {hasCleanReference && (
            <button
              type="button"
              aria-pressed={effectiveMode === "clean_vs_enhanced"}
              onClick={() => setViewMode("clean_vs_enhanced")}
              className={`rounded border px-2 py-0.5 transition-colors ${
                effectiveMode === "clean_vs_enhanced"
                  ? "border-[#404040] bg-[#242424] text-[#f5f5f5]"
                  : "border-transparent text-[#737373] hover:text-[#d4d4d4]"
              }`}
            >
              Reference
            </button>
          )}

          <button
            type="button"
            aria-pressed={effectiveMode === "gallery"}
            onClick={() => setViewMode("gallery")}
            className={`rounded border px-2 py-0.5 transition-colors ${
              effectiveMode === "gallery"
                ? "border-[#404040] bg-[#242424] text-[#f5f5f5]"
                : "border-transparent text-[#737373] hover:text-[#d4d4d4]"
            }`}
          >
            {hasCleanReference ? "3-Up" : "2-Up"}
          </button>

          <span className="mx-0.5 h-3 w-px bg-[#242424]" aria-hidden="true" />

          <button
            type="button"
            aria-pressed={crispPixels}
            onClick={() => setCrispPixels((v) => !v)}
            title="Toggle nearest-neighbor vs smooth browser scaling"
            className={`rounded border px-2 py-0.5 font-mono text-[10px] transition-colors ${
              crispPixels
                ? "border-[#404040] bg-[#242424] text-[#f5f5f5]"
                : "border-transparent text-[#737373] hover:text-[#d4d4d4]"
            }`}
          >
            {crispPixels ? "Nearest" : "Smooth"}
          </button>
        </div>
      </div>

      {/* Quiet Stale-Selection Notice */}
      {isStaleResult && (
        <div className="flex shrink-0 items-center justify-between gap-2 border-b border-[#242424] bg-[#141414] px-3.5 py-1.5 text-[11px] text-[#a3a3a3]">
          <p className="truncate">
            Viewing previous <span className="font-mono uppercase">{modality}</span> scan
            &mdash;{" "}
            <span className="text-[#f5f5f5]">{previewLabel ?? "Custom Scan"}</span>
            {selectedModality ? (
              <span className="ml-1 font-mono uppercase text-[#737373]">
                ({selectedModality})
              </span>
            ) : null}{" "}
            selected. Click Analyze Scan to update.
          </p>
        </div>
      )}

      {/* Dominant Scan Canvas */}
      <div className="flex flex-1 items-center justify-center p-4 sm:p-6">
        {effectiveMode === "gallery" ? (
          <div
            className={`grid w-full max-w-[760px] gap-3 ${
              hasCleanReference ? "grid-cols-1 sm:grid-cols-3" : "grid-cols-1 sm:grid-cols-2"
            }`}
          >
            {hasCleanReference && images.reference_clean_base64 && (
              <figure className="border border-[#242424] bg-[#090909] p-2">
                <img
                  src={images.reference_clean_base64}
                  alt="Reference clean scan"
                  style={{ imageRendering: crispPixels ? "pixelated" : "auto" }}
                  className="aspect-square w-full bg-black object-contain"
                />
                <figcaption className="mt-1.5 text-center font-mono text-[10px] uppercase tracking-wider text-[#a3a3a3]">
                  Reference
                </figcaption>
              </figure>
            )}

            <figure className="border border-[#242424] bg-[#090909] p-2">
              <img
                src={images.noisy_input_base64}
                alt="Input scan before restoration"
                style={{ imageRendering: crispPixels ? "pixelated" : "auto" }}
                className="aspect-square w-full bg-black object-contain"
              />
              <figcaption className="mt-1.5 text-center font-mono text-[10px] uppercase tracking-wider text-[#a3a3a3]">
                {noiseApplied ? `Input (${noiseLevel.toFixed(2)})` : "Input"}
              </figcaption>
            </figure>

            <figure className="border border-[#2e2e2e] bg-[#090909] p-2">
              <img
                src={images.enhanced_base64}
                alt="Restored scan"
                style={{ imageRendering: crispPixels ? "pixelated" : "auto" }}
                className="aspect-square w-full bg-black object-contain"
              />
              <figcaption className="mt-1.5 text-center font-mono text-[10px] uppercase tracking-wider text-[#f5f5f5]">
                Restored
              </figcaption>
            </figure>
          </div>
        ) : (
          <div
            ref={containerRef}
            role="slider"
            tabIndex={0}
            aria-label="Before and After image comparison slider"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={roundedSplit}
            aria-valuetext={`${roundedSplit}% ${leftCornerLabel}, ${100 - roundedSplit}% ${rightCornerLabel}`}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={endPointerDrag}
            onPointerCancel={endPointerDrag}
            onLostPointerCapture={endPointerDrag}
            onKeyDown={handleKeyDown}
            className="relative aspect-square w-full max-w-[540px] cursor-ew-resize select-none overflow-hidden border border-[#242424] bg-black touch-none focus:outline-none focus:ring-1 focus:ring-white/70"
          >
            {/* Base layer: Right (Restored) */}
            <img
              src={rightSrc}
              alt="Restored scan"
              draggable={false}
              style={{ imageRendering: crispPixels ? "pixelated" : "auto" }}
              className="pointer-events-none h-full w-full object-contain"
            />

            {/* Clipped top layer: Left (Input / Reference).
                inset(top right bottom left) trims `100 - sliderPos`% from the right edge so
                the top layer covers `[0, sliderPos%]` while exposing the base layer to the right. */}
            <div
              className="pointer-events-none absolute inset-0 overflow-hidden"
              style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
            >
              <img
                src={leftSrc}
                alt={leftAlt}
                draggable={false}
                style={{ imageRendering: crispPixels ? "pixelated" : "auto" }}
                className="h-full w-full object-contain"
              />
            </div>

            {/* Quiet Corner Labels */}
            <div
              title={leftAlt}
              className="pointer-events-none absolute left-2.5 top-2.5 max-w-[46%] truncate rounded-sm border border-[#2e2e2e] bg-black/75 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-[#d4d4d4]"
            >
              {leftCornerLabel}
            </div>
            <div
              title="Restored scan"
              className="pointer-events-none absolute right-2.5 top-2.5 max-w-[46%] truncate rounded-sm border border-[#2e2e2e] bg-black/75 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-[#f5f5f5]"
            >
              {rightCornerLabel}
            </div>

            {/* Razor-Thin 1px White Split Divider & Minimal Handle */}
            <div
              className="pointer-events-none absolute inset-y-0 z-10 w-px bg-white/90"
              style={{ left: `${sliderPos}%`, transform: "translateX(-50%)" }}
            >
              <div className="absolute left-1/2 top-1/2 flex h-7 w-7 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-white/80 bg-[#090909]/90 text-white">
                <MoveHorizontal className="h-3.5 w-3.5" />
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Single Understated Monospace Footer Line */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-t border-[#242424] bg-[#0d0d0d] px-3.5 py-1.5 font-mono text-[11px] tabular-nums text-[#737373]">
        <span>
          {effectiveMode === "gallery"
            ? hasCleanReference
              ? "3-Up View"
              : "2-Up View"
            : `Split ${roundedSplit}%`}
        </span>
        {hasSummaryMetrics ? (
          <span className="text-[#a3a3a3]">
            PSNR {(metrics.psnr_noisy_db as number).toFixed(1)} &rarr;{" "}
            {(metrics.psnr_enhanced_db as number).toFixed(1)} dB &middot; SSIM{" "}
            {(metrics.ssim_noisy as number).toFixed(2)} &rarr;{" "}
            {(metrics.ssim_enhanced as number).toFixed(2)}
          </span>
        ) : (
          <span>Drag or &larr; / &rarr; / Home / End</span>
        )}
      </div>
    </section>
  );
});
