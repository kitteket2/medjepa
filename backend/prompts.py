"""Prompt templates and resilient JSON parsing for MedGemma 2 / 1.5."""

from __future__ import annotations

import json
import re
from typing import Any

from backend.schemas import ClinicalReport, Modality

_MODALITY_LABELS: dict[Modality, str] = {
    "mri": "MRI (Magnetic Resonance Imaging)",
    "xray": "Chest X-Ray (Radiograph)",
    "ct": "CT (Computed Tomography)",
}

_THOUGHT_BLOCK_RE = re.compile(
    r"(?:<\|channel>\s*thought.*?<channel\|>|<thought>.*?</thought>|<think>.*?</think>)",
    re.DOTALL | re.IGNORECASE,
)
_UNCLOSED_THOUGHT_RE = re.compile(
    r"(?:<\|channel>\s*thought.*$|<thought>.*$|<think>.*$)",
    re.DOTALL | re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def build_single_image_messages(
    image_data_url: str,
    modality: Modality,
    scan_variant: str,
    clinical_context: str = "",
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible multimodal chat messages for a single medical scan."""
    modality_desc = _MODALITY_LABELS.get(modality, modality.upper())
    variant_desc = (
        "I-JEPA restored / denoised scan"
        if scan_variant == "enhanced"
        else "noisy or raw input scan prior to restoration"
    )
    context_clean = clinical_context.strip()[:500]
    context_line = (
        f"Provided clinical context (for research simulation only): {context_clean}\n"
        if context_clean
        else ""
    )

    system_prompt = (
        "You are an educational medical imaging research assistant analyzing a 224x224 "
        f"{modality_desc} image ({variant_desc}). "
        "Provide an objective, cautious visual assessment strictly for research and educational "
        "purposes—never claim diagnostic certainty or prescribe treatment. "
        "Respond ONLY with a valid JSON object matching the exact schema requested, with no "
        "markdown code fences and no extra commentary."
    )

    user_text = (
        f"Analyze this {modality_desc} scan ({variant_desc}).\n"
        f"{context_line}"
        "Return a single JSON object with these exact keys:\n"
        '{\n'
        '  "summary": "2-3 sentence overview of visible structures and overall scan readability",\n'
        '  "findings": ["concise visual observation 1", "concise visual observation 2"],\n'
        '  "image_quality_assessment": "assessment of noise, contrast, edge sharpness, and artifacts",\n'
        '  "anatomical_observations": "description of visible anatomical regions and boundaries",\n'
        '  "recommended_follow_up": "educational note on standard clinical correlation or higher-res review",\n'
        '  "confidence_note": "limitations due to 224x224 resolution, synthetic/research context, and prototype status"\n'
        '}'
    )

    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ],
        },
    ]


def build_comparison_messages(
    modality: Modality,
    report_noisy: ClinicalReport,
    report_enhanced: ClinicalReport,
    noise_level: float,
    noise_type: str,
) -> list[dict[str, Any]]:
    """Build a compact text-only synthesis prompt comparing noisy vs enhanced reports."""
    modality_desc = _MODALITY_LABELS.get(modality, modality.upper())
    noisy_findings = "; ".join(report_noisy.findings[:4])
    enhanced_findings = "; ".join(report_enhanced.findings[:4])

    system_prompt = (
        "You are a medical imaging research assistant. Compare the assessment of an original/noisy "
        f"{modality_desc} scan against its I-JEPA enhanced version in 2-4 concise sentences. "
        "Highlight differences in image quality, noise suppression, structural clarity, and findings. "
        "Output plain text only without markdown headers."
    )

    user_prompt = (
        f"Modality: {modality_desc} | Degradation: {noise_type} (level={noise_level:.2f})\n\n"
        f"[Noisy/Input Baseline]\n"
        f"Summary: {report_noisy.summary[:350]}\n"
        f"Quality: {report_noisy.image_quality_assessment[:250]}\n"
        f"Findings: {noisy_findings[:300]}\n\n"
        f"[I-JEPA Enhanced Scan]\n"
        f"Summary: {report_enhanced.summary[:350]}\n"
        f"Quality: {report_enhanced.image_quality_assessment[:250]}\n"
        f"Findings: {enhanced_findings[:300]}\n\n"
        "Provide a concise comparison summary:"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def strip_thought_and_fences(text: str) -> str:
    """Remove Gemma/MedGemma thinking tokens and markdown code fences."""
    cleaned = _THOUGHT_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THOUGHT_RE.sub("", cleaned)
    cleaned = cleaned.strip()

    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        inner = fence_match.group(1).strip()
        if inner:
            cleaned = inner
    return cleaned.strip()


def _iter_outermost_json_objects(text: str) -> list[str]:
    """Extract all balanced top-level `{...}` candidate substrings in order."""
    candidates: list[str] = []
    pos = 0
    length = len(text)

    while pos < length:
        start = text.find("{", pos)
        if start == -1:
            break

        depth = 0
        in_string = False
        escape = False
        matched_end: int | None = None

        for idx in range(start, length):
            ch = text[idx]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    matched_end = idx
                    break

        if matched_end is not None:
            candidates.append(text[start : matched_end + 1])
            pos = matched_end + 1
        else:
            pos = start + 1

    return candidates


def _extract_outermost_json_object(text: str) -> str | None:
    """Extract the first balanced outermost `{...}` JSON object substring."""
    candidates = _iter_outermost_json_objects(text)
    return candidates[0] if candidates else None


def _coerce_str(value: Any, default: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        parts = [str(x).strip() for x in value if str(x).strip()]
        if parts:
            return "; ".join(parts)
    return default


def _coerce_findings(value: Any, fallback_summary: str) -> list[str]:
    if isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
        if items:
            return items
    elif isinstance(value, str) and value.strip():
        lines = [
            line.lstrip("-*•0123456789. ").strip()
            for line in value.splitlines()
            if line.strip()
        ]
        items = [line for line in lines if line]
        if items:
            return items
    if fallback_summary:
        return [fallback_summary]
    return ["No discrete structured findings parsed; inspect raw_text."]


def parse_clinical_report(raw_text: str) -> ClinicalReport:
    """Parse MedGemma response into ClinicalReport with resilient prose fallback."""
    cleaned = strip_thought_and_fences(raw_text or "")
    json_candidates = _iter_outermost_json_objects(cleaned)

    parsed: dict[str, Any] | None = None
    for json_candidate in json_candidates:
        for attempt in (json_candidate, _TRAILING_COMMA_RE.sub(r"\1", json_candidate)):
            try:
                obj = json.loads(attempt)
                if isinstance(obj, dict):
                    parsed = obj
                    break
            except json.JSONDecodeError:
                continue
        if parsed is not None:
            break

    if parsed is not None:
        summary = _coerce_str(
            parsed.get("summary"),
            "Structured visual assessment completed for research review.",
        )
        findings = _coerce_findings(parsed.get("findings"), summary)
        quality = _coerce_str(
            parsed.get("image_quality_assessment"),
            "Image quality evaluated within 224x224 prototype constraints.",
        )
        anatomy = _coerce_str(
            parsed.get("anatomical_observations"),
            "Visible anatomical structures reviewed; refer to summary and findings.",
        )
        follow_up = _coerce_str(
            parsed.get("recommended_follow_up"),
            "For research and educational demonstration only; correlate with diagnostic-grade imaging.",
        )
        confidence = _coerce_str(
            parsed.get("confidence_note"),
            "Generated by local MedGemma prototype at 224x224 resolution; not for clinical diagnosis.",
        )
        return ClinicalReport(
            summary=summary,
            findings=findings,
            image_quality_assessment=quality,
            anatomical_observations=anatomy,
            recommended_follow_up=follow_up,
            confidence_note=confidence,
            raw_text=raw_text,
        )

    prose = cleaned if cleaned else "Model returned an empty response."
    summary_fallback = prose[:400].strip()
    return ClinicalReport(
        summary=summary_fallback,
        findings=[summary_fallback],
        image_quality_assessment="Unstructured prose response; inspect summary and raw_text for quality notes.",
        anatomical_observations=prose[:500].strip(),
        recommended_follow_up="Research prototype output only; review original full-resolution study with a qualified clinician.",
        confidence_note="Fallback parser extracted prose because structured JSON was not returned.",
        raw_text=raw_text,
    )


def synthesize_comparison_fallback(
    report_noisy: ClinicalReport,
    report_enhanced: ClinicalReport,
) -> str:
    """Deterministic fallback comparison summary when the 3rd LLM synthesis call fails."""
    return (
        f"Baseline scan quality: {report_noisy.image_quality_assessment} "
        f"Enhanced scan quality: {report_enhanced.image_quality_assessment} "
        f"Baseline documented {len(report_noisy.findings)} finding(s) vs "
        f"{len(report_enhanced.findings)} finding(s) after I-JEPA restoration."
    )
