import {
  memo,
  useCallback,
  useEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
} from "react";
import { Columns2, Eye, Info, MoveHorizontal, ScanLine } from "lucide-react";
import type { AnalyzeImages, Modality } from "../types/api";

interface BeforeAfterSliderProps {
  images: AnalyzeImages | null;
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
      <section className="rounded-2xl border border-slate-800/90 bg-[#111827] p-4 shadow-xl shadow-black/30 sm:p-5">
        <div className="mb-3 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <ScanLine className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-slate-100">
              Scan Viewport &amp; Before/After Comparator
            </h2>
          </div>
          <span className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[11px] uppercase text-slate-400">
            {modality} &bull; 224&times;224 RGB
          </span>
        </div>

        <div className="medical-grid-bg flex min-h-[320px] flex-col items-center justify-center rounded-xl border border-slate-800 bg-[#090d16] p-6 text-center">
          {previewImageUrl ? (
            <div className="flex flex-col items-center gap-3">
              <img
                src={previewImageUrl}
                alt={previewLabel ?? "Selected input scan"}
                className="h-56 w-56 rounded-xl border border-slate-700 bg-black object-contain shadow-lg"
              />
              <div>
                <p className="text-xs font-semibold text-slate-200">
                  Selected Input: {previewLabel ?? "Custom Scan"}
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Click <span className="font-semibold text-cyan-300">Run Pipeline</span> to
                  restore via I-JEPA and compare before vs after interactively.
                </p>
              </div>
            </div>
          ) : (
            <div className="max-w-sm space-y-2">
              <Eye className="mx-auto h-8 w-8 text-slate-600" />
              <p className="text-sm font-medium text-slate-300">No scan selected yet</p>
              <p className="text-xs text-slate-500">
                Choose a modality preset or drop a medical scan in the left control panel to
                preview and analyze.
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

  const leftLabel =
    effectiveMode === "clean_vs_enhanced"
      ? "Reference Clean"
      : noiseApplied
        ? `Noisy Input (${noiseType}, ${noiseLevel.toFixed(2)})`
        : "Original Input (Raw)";

  const rightSrc = images.enhanced_base64;
  const rightLabel = "I-JEPA Enhanced";
  const roundedSplit = Math.round(sliderPos);

  const leftBadgeClass =
    effectiveMode === "clean_vs_enhanced"
      ? "border-slate-500/40 text-slate-200"
      : "border-amber-400/40 text-amber-200";

  return (
    <section className="rounded-2xl border border-slate-800/90 bg-[#111827] p-4 shadow-xl shadow-black/30 sm:p-5">
      {/* Header & View Mode Controls */}
      <div className="mb-3 flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-wrap items-center gap-2">
          <ScanLine className="h-4 w-4 text-cyan-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Interactive Before / After Inspector
          </h2>
          <span className="rounded-md border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[11px] uppercase text-slate-300">
            {modality} &bull; 224&times;224
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <button
            type="button"
            aria-pressed={effectiveMode === "noisy_vs_enhanced"}
            onClick={() => setViewMode("noisy_vs_enhanced")}
            className={`rounded-lg border px-2.5 py-1 font-medium transition ${
              effectiveMode === "noisy_vs_enhanced"
                ? "border-cyan-500/50 bg-cyan-500/15 text-cyan-200"
                : "border-slate-800 bg-[#0b1120] text-slate-400 hover:text-slate-200"
            }`}
          >
            {noiseApplied ? "Noisy vs Enhanced" : "Input vs Enhanced"}
          </button>

          {hasCleanReference && (
            <button
              type="button"
              aria-pressed={effectiveMode === "clean_vs_enhanced"}
              onClick={() => setViewMode("clean_vs_enhanced")}
              className={`rounded-lg border px-2.5 py-1 font-medium transition ${
                effectiveMode === "clean_vs_enhanced"
                  ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-200"
                  : "border-slate-800 bg-[#0b1120] text-slate-400 hover:text-slate-200"
              }`}
            >
              Clean Ref vs Enhanced
            </button>
          )}

          <button
            type="button"
            aria-pressed={effectiveMode === "gallery"}
            onClick={() => setViewMode("gallery")}
            className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 font-medium transition ${
              effectiveMode === "gallery"
                ? "border-cyan-500/50 bg-cyan-500/15 text-cyan-200"
                : "border-slate-800 bg-[#0b1120] text-slate-400 hover:text-slate-200"
            }`}
          >
            <Columns2 className="h-3.5 w-3.5" />
            <span>{hasCleanReference ? "3-Up" : "2-Up"}</span>
          </button>

          <button
            type="button"
            aria-pressed={crispPixels}
            onClick={() => setCrispPixels((v) => !v)}
            title="Toggle nearest-neighbor vs smooth browser scaling"
            className={`rounded-lg border px-2 py-1 font-mono text-[11px] transition ${
              crispPixels
                ? "border-amber-500/50 bg-amber-500/15 text-amber-200"
                : "border-slate-800 bg-[#0b1120] text-slate-400 hover:text-slate-200"
            }`}
          >
            {crispPixels ? "Nearest" : "Smooth"}
          </button>
        </div>
      </div>

      {/* Stale-result banner when user switches input scan or modality after a previous run */}
      {isStaleResult && (
        <div className="mb-3 flex items-center gap-3 rounded-xl border border-amber-500/35 bg-amber-950/25 px-3 py-2 text-xs text-amber-100">
          {previewImageUrl && (
            <img
              src={previewImageUrl}
              alt={previewLabel ?? "Newly selected scan preview"}
              className="h-10 w-10 shrink-0 rounded-lg border border-amber-500/40 bg-black object-cover"
            />
          )}
          <Info className="h-4 w-4 shrink-0 text-amber-400" />
          <p className="min-w-0 flex-1 leading-snug">
            Showing previous <span className="font-mono uppercase">{modality}</span> run. Newly
            selected input:{" "}
            <span className="font-semibold text-amber-200">
              {previewLabel ?? "Custom Scan"}
            </span>
            {selectedModality && (
              <span className="ml-1 font-mono uppercase text-amber-300/90">
                ({selectedModality})
              </span>
            )}
            . Click <span className="font-semibold text-cyan-300">Run Pipeline</span> to analyze.
          </p>
        </div>
      )}

      {effectiveMode === "gallery" ? (
        <div
          className={`grid gap-3 ${
            hasCleanReference ? "grid-cols-1 sm:grid-cols-3" : "grid-cols-1 sm:grid-cols-2"
          }`}
        >
          {hasCleanReference && images.reference_clean_base64 && (
            <figure className="rounded-xl border border-slate-800 bg-[#090d16] p-2.5">
              <img
                src={images.reference_clean_base64}
                alt="Reference clean scan"
                style={{ imageRendering: crispPixels ? "pixelated" : "auto" }}
                className="aspect-square w-full rounded-lg bg-black object-contain"
              />
              <figcaption className="mt-2 text-center text-xs font-medium text-slate-300">
                Reference Clean (Ground Truth)
              </figcaption>
            </figure>
          )}

          <figure className="rounded-xl border border-amber-500/30 bg-[#090d16] p-2.5">
            <img
              src={images.noisy_input_base64}
              alt="Input scan before restoration"
              style={{ imageRendering: crispPixels ? "pixelated" : "auto" }}
              className="aspect-square w-full rounded-lg bg-black object-contain"
            />
            <figcaption className="mt-2 text-center text-xs font-medium text-amber-200">
              {noiseApplied ? `Noisy Input (${noiseType})` : "Raw Input"}
            </figcaption>
          </figure>

          <figure className="rounded-xl border border-emerald-500/30 bg-[#090d16] p-2.5">
            <img
              src={images.enhanced_base64}
              alt="I-JEPA enhanced scan"
              style={{ imageRendering: crispPixels ? "pixelated" : "auto" }}
              className="aspect-square w-full rounded-lg bg-black object-contain"
            />
            <figcaption className="mt-2 text-center text-xs font-medium text-emerald-300">
              I-JEPA Enhanced
            </figcaption>
          </figure>
        </div>
      ) : (
        <div className="medical-grid-bg flex flex-col items-center rounded-xl border border-slate-800 bg-[#090d16] p-3 sm:p-5">
          {/* Interactive Split Container */}
          <div
            ref={containerRef}
            role="slider"
            tabIndex={0}
            aria-label="Before and After image comparison slider"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={roundedSplit}
            aria-valuetext={`${roundedSplit}% ${leftLabel}, ${100 - roundedSplit}% ${rightLabel}`}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={endPointerDrag}
            onPointerCancel={endPointerDrag}
            onLostPointerCapture={endPointerDrag}
            onKeyDown={handleKeyDown}
            className="relative aspect-square w-full max-w-[448px] cursor-ew-resize select-none overflow-hidden rounded-xl border border-slate-700 bg-black shadow-2xl touch-none focus:outline-none focus:ring-2 focus:ring-cyan-400/60"
          >
            {/* Base layer: Right (Enhanced) */}
            <img
              src={rightSrc}
              alt={rightLabel}
              draggable={false}
              style={{ imageRendering: crispPixels ? "pixelated" : "auto" }}
              className="pointer-events-none h-full w-full object-contain"
            />

            {/* Clipped top layer: Left (Before / Reference).
                inset(top right bottom left) trims `100 - sliderPos`% from the right edge so
                the top layer covers `[0, sliderPos%]` while exposing the base layer to the right. */}
            <div
              className="pointer-events-none absolute inset-0 overflow-hidden"
              style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
            >
              <img
                src={leftSrc}
                alt={leftLabel}
                draggable={false}
                style={{ imageRendering: crispPixels ? "pixelated" : "auto" }}
                className="h-full w-full object-contain"
              />
            </div>

            {/* Corner Badges */}
            <div
              title={leftLabel}
              className={`pointer-events-none absolute left-2.5 top-2.5 max-w-[46%] truncate rounded-md border bg-slate-950/80 px-2 py-0.5 text-[11px] font-medium backdrop-blur ${leftBadgeClass}`}
            >
              {leftLabel}
            </div>
            <div
              title={rightLabel}
              className="pointer-events-none absolute right-2.5 top-2.5 max-w-[46%] truncate rounded-md border border-emerald-400/40 bg-slate-950/80 px-2 py-0.5 text-[11px] font-medium text-emerald-300 backdrop-blur"
            >
              {rightLabel}
            </div>

            {/* Split Divider & Handle */}
            <div
              className="pointer-events-none absolute inset-y-0 z-10 w-0.5 bg-cyan-400 shadow-[0_0_10px_rgba(6,182,212,0.85)]"
              style={{ left: `${sliderPos}%`, transform: "translateX(-50%)" }}
            >
              <div className="absolute left-1/2 top-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-cyan-300 bg-[#0b1120]/95 text-cyan-300 shadow-lg">
                <MoveHorizontal className="h-4 w-4" />
              </div>
            </div>
          </div>

          <div className="mt-3 flex w-full max-w-[448px] items-center justify-between text-[11px] text-slate-400">
            <span>Drag handle or use &larr; / &rarr; / Home / End keys</span>
            <span className="font-mono text-cyan-300">{roundedSplit}% Split</span>
          </div>
        </div>
      )}
    </section>
  );
});
