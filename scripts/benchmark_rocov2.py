"""ROCOv2-radiology Clinical Before-vs-After Benchmark (I-JEPA + MedGemma 2 E4B).

Evaluates out-of-distribution PubMed Central radiology scans (eltorio/ROCOv2-radiology, test split)
through MedJEPA's strict 8 GB VRAM sequential pipeline:
  Stage 1: I-JEPA restoration on synthetic modality-specific noise (level=0.45), then full VRAM unload.
  Stage 2: MedGemma 2 E4B multimodal reporting on BOTH noisy and I-JEPA enhanced scans, then clean stop.

Compares noisy vs enhanced MedGemma clinical reports against real ROCOv2 ground-truth captions
using Clinical Term Recall/F1, ROUGE-1/ROUGE-L F1, noise-limitation/diagnostic quality rates,
structured JSON validity, and Wang et al. (2004) PSNR/SSIM.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import httpx
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

from backend.config import Settings
from backend.llama_client import LlamaServerClient
from backend.orchestrator import (
    compute_psnr,
    compute_ssim,
    pil_to_png_data_url,
    query_vram_info,
)
from backend.schemas import ClinicalReport
from ml.enhancer import IJepaEnhancer
from ml.noise import apply_medical_noise

ROCO_REPO_ID = "eltorio/ROCOv2-radiology"
ROCO_TEST_SHARD = "data/test-00000-of-00006.parquet"
CACHE_DIR = REPO_ROOT / "ml" / "data" / "rocov2_cache"
DEFAULT_OUTPUT = REPO_ROOT / "ml" / "checkpoints" / "rocov2_clinical_benchmark.json"

# UMLS CUI sets for ROCOv2 radiology modalities.
MRI_CUIS = {"C0024485"}
CT_CUIS = {"C0040405"}
XRAY_CUIS = {"C0034579", "C1306645", "C0043299", "C0039985", "C0034571"}

_MULTIPANEL_RE = re.compile(
    r"\(\s*[a-d]\s*\)|\bpanel\b|\bfigures?\s+\d|\btop\s+left\b|\bbottom\s+right\b|\binset\b",
    re.IGNORECASE,
)
_EXCLUDED_MODALITY_RE = re.compile(
    r"\b(?:ultrasound|ultrasonograph\w*|sonograph\w*|echocardiogra\w*|angiogra\w*|fluoroscop\w*|"
    r"pet[\s/-]?ct|scintigraph\w*|mammogra\w*|panoramic|orthopantomogra\w*|dental|histolog\w*|microscop\w*)\b",
    re.IGNORECASE,
)
_MRI_TEXT_RE = re.compile(r"\b(?:mri|mr\s+imag\w*|magnetic\s+resonance|t1[\s-]?w|t2[\s-]?w|flair|dwi)\b", re.IGNORECASE)
_CT_TEXT_RE = re.compile(r"\b(?:ct|computed\s+tomograph\w*|cat\s+scan|hrct|mdct)\b", re.IGNORECASE)
_XRAY_TEXT_RE = re.compile(r"\b(?:x[\s-]?ray|radiograph\w*|chest\s+film|cxr)\b", re.IGNORECASE)

# Words indicating severe noise / degraded / non-diagnostic quality in MedGemma's image_quality_assessment.
_QUALITY_LIMITATION_RE = re.compile(
    r"\b(?:severely\s+degraded|heavily\s+degraded|markedly\s+degraded|significantly\s+degraded|"
    r"degraded|non[\s-]?diagnostic|uninterpretable|severely\s+limited|heavily\s+noisy|"
    r"significant\s+noise|severe\s+noise|high\s+noise|heavy\s+noise|noisy|speckle|grainy|"
    r"compromised|obscured|poor\s+quality|low\s+quality|limited\s+diagnostic|artifact\w*|"
    r"blurred|blurring|motion\s+blur)\b",
    re.IGNORECASE,
)
_QUALITY_CLEAR_NEGATION_RE = re.compile(
    r"\b(?:minimal\s+noise|low\s+noise|no\s+significant\s+noise|minimal\s+artifact|no\s+significant\s+artifact|"
    r"clear\s+visualization|good\s+diagnostic\s+quality|adequate\s+diagnostic\s+quality|well[\s-]?preserved)\b",
    re.IGNORECASE,
)

# Generic English + figure-caption boilerplate stopwords (deliberately retains laterality, organs, pathologies).
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for", "from", "had", "has", "have",
        "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "their", "there", "these", "this",
        "to", "was", "were", "which", "with", "within", "without", "after", "before", "during", "between",
        "through", "over", "under", "about", "also", "both", "can", "could", "may", "might", "no", "not",
        "only", "other", "same", "some", "such", "than", "then", "very", "well", "while", "who", "whose",
        "show", "shows", "showing", "shown", "demonstrate", "demonstrates", "demonstrating", "demonstrated",
        "reveal", "reveals", "revealing", "revealed", "seen", "noted", "present", "presence", "appears",
        "appear", "appearing", "visible", "visualized", "identified", "consistent", "suggestive", "indicating",
        "image", "images", "imaging", "scan", "scans", "view", "views", "section", "slice", "slices", "figure",
        "fig", "arrow", "arrows", "arrowhead", "arrowheads", "asterisk", "star", "white", "black", "red",
        "blue", "yellow", "green", "solid", "dashed", "open", "curved", "straight", "patient", "case", "year",
        "old", "male", "female", "man", "woman", "day", "days", "week", "weeks", "month", "months", "post",
        "pre", "performed", "obtained", "taken", "follow", "followup", "up", "after", "prior", "initial",
        "normal", "mild", "moderate", "severe", "marked", "small", "large", "huge", "multiple", "single",
        "area", "areas", "region", "regions", "level", "size", "cm", "mm", "note", "finding", "findings",
        "observation", "observations", "assessment", "quality", "clinical", "medical", "radiology", "scan",
    }
)


def _normalize_stem(token: str) -> str:
    """Apply lightweight deterministic suffix normalization for clinical terms."""
    t = token.lower().strip()
    # Canonicalize common radiology abbreviations.
    aliases = {
        "radiographs": "xray",
        "radiograph": "xray",
        "radiographic": "xray",
        "roentgenogram": "xray",
        "cxr": "xray",
        "xrays": "xray",
        "tomography": "ct",
        "magnetic": "mri",
        "resonance": "mri",
        "pulmonary": "lung",
        "lungs": "lung",
        "thoracic": "chest",
        "thorax": "chest",
        "cranial": "brain",
        "cerebral": "brain",
        "intracranial": "brain",
        "hepatic": "liver",
        "renal": "kidney",
        "kidneys": "kidney",
        "pleural": "pleura",
        "cardiac": "heart",
        "cardiomegaly": "cardiomegaly",
        "pneumothorax": "pneumothorax",
        "effusions": "effusion",
        "nodules": "nodule",
        "masses": "mass",
        "lesions": "lesion",
        "opacities": "opacity",
        "infiltrates": "infiltrate",
        "fractures": "fracture",
        "calcifications": "calcification",
        "hemorrhage": "hemorrhage",
        "haemorrhage": "hemorrhage",
        "edema": "edema",
        "oedema": "edema",
        "tumour": "tumor",
        "tumors": "tumor",
        "tumours": "tumor",
    }
    if t in aliases:
        return aliases[t]
    for suf in ("ations", "ation", "ities", "ness", "ment", "ings", "ing", "ies", "es", "ed", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            if suf == "ies":
                return t[:-3] + "y"
            return t[: -len(suf)]
    return t


def _extract_clinical_tokens(text: str) -> list[str]:
    """Tokenize text into normalized clinical content tokens with boilerplate stopwords removed."""
    cleaned = re.sub(r"\bx[\s-]?rays?\b", " xray ", text.lower())
    raw_tokens = re.findall(r"[a-z][a-z0-9]{1,}", cleaned)
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        stem = _normalize_stem(tok)
        if len(stem) >= 2 and stem not in _STOPWORDS:
            tokens.append(stem)
    return tokens


def _compute_term_overlap(pred_tokens: list[str], ref_tokens: list[str]) -> dict[str, float]:
    """Compute set-based Clinical Term Recall, Precision, and F1 against ground-truth caption terms."""
    ref_set = set(ref_tokens)
    pred_set = set(pred_tokens)
    if not ref_set:
        return {"recall": 0.0, "precision": 0.0, "f1": 0.0, "matched_terms": []}
    matched = sorted(ref_set & pred_set)
    recall = len(matched) / len(ref_set)
    precision = len(matched) / len(pred_set) if pred_set else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "recall": float(recall),
        "precision": float(precision),
        "f1": float(f1),
        "matched_terms": matched,
    }


def _compute_rouge(pred_tokens: list[str], ref_tokens: list[str]) -> dict[str, float]:
    """Compute ROUGE-1 F1 (bag-of-tokens) and ROUGE-L F1 (LCS) on clinical content tokens."""
    if not pred_tokens or not ref_tokens:
        return {"rouge1_f1": 0.0, "rougeL_f1": 0.0}

    pred_cnt = Counter(pred_tokens)
    ref_cnt = Counter(ref_tokens)
    overlap = sum((pred_cnt & ref_cnt).values())
    r1_p = overlap / len(pred_tokens)
    r1_r = overlap / len(ref_tokens)
    rouge1_f1 = (2.0 * r1_p * r1_r / (r1_p + r1_r)) if (r1_p + r1_r) > 0 else 0.0

    # Longest Common Subsequence length (DP over O(len(pred)*len(ref)), small token lists).
    m, n = len(ref_tokens), len(pred_tokens)
    dp = [0] * (n + 1)
    for i in range(m):
        prev = 0
        ri = ref_tokens[i]
        for j in range(n):
            cur = dp[j + 1]
            if ri == pred_tokens[j]:
                dp[j + 1] = prev + 1
            elif dp[j] > dp[j + 1]:
                dp[j + 1] = dp[j]
            prev = cur
    lcs = dp[n]
    rl_p = lcs / n
    rl_r = lcs / m
    rougeL_f1 = (2.0 * rl_p * rl_r / (rl_p + rl_r)) if (rl_p + rl_r) > 0 else 0.0
    return {"rouge1_f1": float(rouge1_f1), "rougeL_f1": float(rougeL_f1)}


def _is_quality_limited(quality_text: str) -> bool:
    """Return True if MedGemma's image_quality_assessment flags noise/degradation limiting diagnosis."""
    if not quality_text:
        return False
    # If explicitly praising clear/minimal noise without severe degradation qualifiers, treat as not limited.
    has_limit = bool(_QUALITY_LIMITATION_RE.search(quality_text))
    if not has_limit:
        return False
    if _QUALITY_CLEAR_NEGATION_RE.search(quality_text) and not re.search(
        r"\b(?:severely|heavily|markedly|significantly|non[\s-]?diagnostic|compromised|poor|obscured|degraded)\b",
        quality_text,
        re.IGNORECASE,
    ):
        return False
    return True


def _is_valid_structured_report(report: ClinicalReport) -> bool:
    """Return True if MedGemma produced a genuine structured JSON report (not empty/prose fallback)."""
    if not report.raw_text.strip():
        return False
    if report.summary.strip() == "Model returned an empty response.":
        return False
    if "structured JSON fallback" in report.confidence_note:
        return False
    return len(report.findings) >= 1


def _report_clinical_text(report: ClinicalReport) -> str:
    """Concatenate clinically substantive fields from a parsed MedGemma report."""
    parts = [report.summary]
    parts.extend(report.findings)
    if report.anatomical_observations:
        parts.append(report.anatomical_observations)
    return " ".join(p.strip() for p in parts if p and p.strip())


def _classify_rocov2_modality(cuis: list[str], caption: str) -> str | None:
    """Strictly classify a ROCOv2 row into 'mri', 'xray', or 'ct' (or None if ambiguous/excluded)."""
    if _EXCLUDED_MODALITY_RE.search(caption) or _MULTIPANEL_RE.search(caption):
        return None
    cui_set = set(cuis or [])
    has_mri_text = bool(_MRI_TEXT_RE.search(caption))
    has_ct_text = bool(_CT_TEXT_RE.search(caption))
    has_xray_text = bool(_XRAY_TEXT_RE.search(caption))

    # Require unambiguous single-modality match between UMLS CUI and caption text.
    if (cui_set & MRI_CUIS) and has_mri_text and not has_ct_text and not has_xray_text:
        return "mri"
    if (cui_set & CT_CUIS) and has_ct_text and not has_mri_text and not has_xray_text:
        return "ct"
    if ((cui_set & XRAY_CUIS) or has_xray_text) and has_xray_text and not has_ct_text and not has_mri_text:
        if not (cui_set & (MRI_CUIS | CT_CUIS)):
            return "xray"
    return None


def _is_clean_radiology_image(im: Image.Image) -> bool:
    """Check that image is non-tiny, single-panel aspect ratio, and predominantly grayscale radiology."""
    w, h = im.size
    if min(w, h) < 224:
        return False
    aspect = max(w, h) / max(min(w, h), 1)
    if aspect > 1.45:
        return False
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    # Reject colorized 3D renders / overlays with strong chroma saturation.
    chroma = float(np.mean(np.abs(rgb[..., 0] - rgb[..., 1]) + np.abs(rgb[..., 1] - rgb[..., 2])))
    if chroma > 12.0:
        return False
    # Reject near-blank or overexposed frames.
    mean_luma = float(rgb.mean())
    std_luma = float(rgb.std())
    return 18.0 <= mean_luma <= 225.0 and std_luma >= 20.0


def load_rocov2_cases(
    per_modality: int = 6,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Download/read ROCOv2 test shard 0 and deterministically select ``per_modality`` scans per modality."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    local_path = hf_hub_download(
        repo_id=ROCO_REPO_ID,
        filename=ROCO_TEST_SHARD,
        repo_type="dataset",
        local_dir=str(CACHE_DIR),
    )
    tbl = pq.read_table(local_path)
    n_rows = tbl.num_rows

    candidates: dict[str, list[dict[str, Any]]] = {"mri": [], "xray": [], "ct": []}
    for i in range(n_rows):
        caption = str(tbl["caption"][i].as_py() or "").strip()
        if len(caption) < 45 or len(caption) > 320:
            continue
        cuis = list(tbl["cui"][i].as_py() or [])
        mod = _classify_rocov2_modality(cuis, caption)
        if mod is None:
            continue
        # Ensure caption has enough clinical tokens for meaningful recall/F1 evaluation.
        if len(set(_extract_clinical_tokens(caption))) < 4:
            continue

        img_obj = tbl["image"][i].as_py()
        raw = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
        try:
            with Image.open(io.BytesIO(raw)) as im:
                if not _is_clean_radiology_image(im):
                    continue
                orig_size = im.size
                canonical_pil = ImageOps.fit(im.convert("RGB"), (224, 224), method=Image.Resampling.BICUBIC)
        except Exception:
            continue

        candidates[mod].append(
            {
                "image_id": str(tbl["image_id"][i].as_py()),
                "modality": mod,
                "caption": caption,
                "cui": cuis,
                "orig_size": list(orig_size),
                "clean_pil": canonical_pil,
            }
        )

    rng = np.random.default_rng(seed)
    selected: list[dict[str, Any]] = []
    for mod in ("mri", "xray", "ct"):
        pool = candidates[mod]
        if len(pool) < per_modality:
            raise RuntimeError(
                f"Only found {len(pool)} qualifying {mod} cases in {ROCO_TEST_SHARD}; need {per_modality}"
            )
        chosen_idx = sorted(int(x) for x in rng.choice(len(pool), size=per_modality, replace=False))
        print(f"[rocov2] {mod.upper():4s}: selected {per_modality} from {len(pool)} qualifying test scans", flush=True)
        for ci in chosen_idx:
            selected.append(pool[ci])
    return selected


def _sample_vram_mb() -> float | None:
    info = query_vram_info()
    if isinstance(info, dict):
        return info.get("vram_used_mb") if info.get("gpu_available") else None
    return info.vram_used_mb if getattr(info, "gpu_available", False) else None


def _summarize_group(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregate image-restoration and clinical NLP metrics across a list of benchmark cases."""
    n = max(len(cases), 1)

    def _mean(vals: list[float]) -> float:
        return float(np.mean(vals)) if vals else 0.0

    noisy_psnr = [c["image_metrics"]["psnr_noisy"] for c in cases]
    enh_psnr = [c["image_metrics"]["psnr_enhanced"] for c in cases]
    noisy_ssim = [c["image_metrics"]["ssim_noisy"] for c in cases]
    enh_ssim = [c["image_metrics"]["ssim_enhanced"] for c in cases]

    n_rec = [c["clinical_metrics"]["noisy"]["term_recall"] for c in cases]
    e_rec = [c["clinical_metrics"]["enhanced"]["term_recall"] for c in cases]
    n_f1 = [c["clinical_metrics"]["noisy"]["term_f1"] for c in cases]
    e_f1 = [c["clinical_metrics"]["enhanced"]["term_f1"] for c in cases]
    n_r1 = [c["clinical_metrics"]["noisy"]["rouge1_f1"] for c in cases]
    e_r1 = [c["clinical_metrics"]["enhanced"]["rouge1_f1"] for c in cases]
    n_rl = [c["clinical_metrics"]["noisy"]["rougeL_f1"] for c in cases]
    e_rl = [c["clinical_metrics"]["enhanced"]["rougeL_f1"] for c in cases]

    n_qual_lim = sum(1 for c in cases if c["clinical_metrics"]["noisy"]["quality_limited"])
    e_qual_lim = sum(1 for c in cases if c["clinical_metrics"]["enhanced"]["quality_limited"])
    n_valid = sum(1 for c in cases if c["clinical_metrics"]["noisy"]["valid_json"])
    e_valid = sum(1 for c in cases if c["clinical_metrics"]["enhanced"]["valid_json"])
    n_find = [c["clinical_metrics"]["noisy"]["findings_count"] for c in cases]
    e_find = [c["clinical_metrics"]["enhanced"]["findings_count"] for c in cases]

    return {
        "n_cases": len(cases),
        "psnr_noisy_mean": _mean(noisy_psnr),
        "psnr_enhanced_mean": _mean(enh_psnr),
        "psnr_gain_mean": _mean([e - n_ for e, n_ in zip(enh_psnr, noisy_psnr)]),
        "ssim_noisy_mean": _mean(noisy_ssim),
        "ssim_enhanced_mean": _mean(enh_ssim),
        "ssim_gain_mean": _mean([e - n_ for e, n_ in zip(enh_ssim, noisy_ssim)]),
        "term_recall_noisy": _mean(n_rec),
        "term_recall_enhanced": _mean(e_rec),
        "term_recall_delta": _mean([e - n_ for e, n_ in zip(e_rec, n_rec)]),
        "term_f1_noisy": _mean(n_f1),
        "term_f1_enhanced": _mean(e_f1),
        "term_f1_delta": _mean([e - n_ for e, n_ in zip(e_f1, n_f1)]),
        "rouge1_f1_noisy": _mean(n_r1),
        "rouge1_f1_enhanced": _mean(e_r1),
        "rouge1_f1_delta": _mean([e - n_ for e, n_ in zip(e_r1, n_r1)]),
        "rougeL_f1_noisy": _mean(n_rl),
        "rougeL_f1_enhanced": _mean(e_rl),
        "rougeL_f1_delta": _mean([e - n_ for e, n_ in zip(e_rl, n_rl)]),
        "quality_limitation_rate_noisy": n_qual_lim / n,
        "quality_limitation_rate_enhanced": e_qual_lim / n,
        "quality_limitation_count_noisy": n_qual_lim,
        "quality_limitation_count_enhanced": e_qual_lim,
        "valid_json_rate_noisy": n_valid / n,
        "valid_json_rate_enhanced": e_valid / n,
        "mean_findings_noisy": _mean(n_find),
        "mean_findings_enhanced": _mean(e_find),
    }


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Execute strict sequential Stage 1 (I-JEPA) -> unload -> Stage 2 (MedGemma 2) benchmark."""
    t_total_start = time.perf_counter()
    cases = load_rocov2_cases(per_modality=args.per_modality, seed=args.seed)

    vram_baseline_mb = _sample_vram_mb()
    print(f"[vram] Baseline before Stage 1: {vram_baseline_mb} MiB", flush=True)

    # ------------------------------------------------------------------
    # STAGE 1: I-JEPA Restoration ONLY (strict 8 GB VRAM isolation)
    # ------------------------------------------------------------------
    t_s1_start = time.perf_counter()
    enhancer = IJepaEnhancer(checkpoint_path=args.checkpoint, precision="bf16")
    peak_stage1_mb = vram_baseline_mb or 0.0
    try:
        enhancer.load(device="cuda")
        s1_loaded_mb = _sample_vram_mb() or 0.0
        peak_stage1_mb = max(peak_stage1_mb, s1_loaded_mb)

        for idx, case in enumerate(cases):
            clean_arr = np.asarray(case["clean_pil"], dtype=np.float32) / np.float32(255.0)
            rng = np.random.default_rng(args.seed + 1000 + idx)
            noisy_arr, noise_type = apply_medical_noise(clean_arr, case["modality"], args.noise_level, rng=rng)
            noisy_u8 = np.clip(np.round(noisy_arr * 255.0), 0.0, 255.0).astype(np.uint8)
            noisy_pil = Image.fromarray(noisy_u8, mode="RGB")
            noisy_eval = noisy_u8.astype(np.float32) / np.float32(255.0)

            enh_pil = enhancer.enhance(noisy_pil, modality=case["modality"])
            enh_eval = np.asarray(enh_pil, dtype=np.float32) / np.float32(255.0)

            cur_vram = _sample_vram_mb()
            if cur_vram is not None:
                peak_stage1_mb = max(peak_stage1_mb, cur_vram)

            psnr_n = compute_psnr(clean_arr, noisy_eval)
            psnr_e = compute_psnr(clean_arr, enh_eval)
            ssim_n = compute_ssim(clean_arr, noisy_eval)
            ssim_e = compute_ssim(clean_arr, enh_eval)

            case["noise_type"] = noise_type
            case["noisy_data_url"] = pil_to_png_data_url(noisy_pil)
            case["enhanced_data_url"] = pil_to_png_data_url(enh_pil)
            case["image_metrics"] = {
                "psnr_noisy": float(psnr_n),
                "psnr_enhanced": float(psnr_e),
                "psnr_gain": float(psnr_e - psnr_n),
                "ssim_noisy": float(ssim_n),
                "ssim_enhanced": float(ssim_e),
                "ssim_gain": float(ssim_e - ssim_n),
            }
            # Drop raw PIL images to keep RAM lean.
            del case["clean_pil"]
    finally:
        enhancer.unload()

    stage1_sec = time.perf_counter() - t_s1_start
    vram_after_stage1_mb = _sample_vram_mb()
    print(
        f"[stage1] Restored {len(cases)} ROCOv2 scans in {stage1_sec:.1f}s | "
        f"peak_vram={peak_stage1_mb:.0f} MiB | post_unload_vram={vram_after_stage1_mb} MiB",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STAGE 2: MedGemma 2 E4B ONLY (warm llama-server across all 36 calls)
    # ------------------------------------------------------------------
    settings = Settings.from_env()
    client = LlamaServerClient(settings)
    t_s2_start = time.perf_counter()
    peak_stage2_mb = vram_after_stage1_mb or 0.0

    try:
        start_ms = await client.start(mmproj_offload=settings.medgemma_mmproj_offload)
        print(f"[stage2] llama-server started in {start_ms / 1000.0:.1f}s ({settings.medgemma_model_name})", flush=True)
        s2_start_vram = _sample_vram_mb()
        if s2_start_vram is not None:
            peak_stage2_mb = max(peak_stage2_mb, s2_start_vram)

        async with httpx.AsyncClient(timeout=settings.llama_request_timeout_s) as http_client:
            client._http_client = http_client
            try:
                for idx, case in enumerate(cases, start=1):
                    mod = case["modality"]
                    t0 = time.perf_counter()
                    rep_noisy = await client.analyze_single_image(
                        case["noisy_data_url"],
                        modality=mod,
                        scan_variant="noisy",
                        clinical_context="",
                    )
                    t_n = time.perf_counter() - t0
                    cur_vram = _sample_vram_mb()
                    if cur_vram is not None:
                        peak_stage2_mb = max(peak_stage2_mb, cur_vram)

                    t1 = time.perf_counter()
                    rep_enh = await client.analyze_single_image(
                        case["enhanced_data_url"],
                        modality=mod,
                        scan_variant="enhanced",
                        clinical_context="",
                    )
                    t_e = time.perf_counter() - t1
                    cur_vram = _sample_vram_mb()
                    if cur_vram is not None:
                        peak_stage2_mb = max(peak_stage2_mb, cur_vram)

                    ref_tokens = _extract_clinical_tokens(case["caption"])
                    noisy_tokens = _extract_clinical_tokens(_report_clinical_text(rep_noisy))
                    enh_tokens = _extract_clinical_tokens(_report_clinical_text(rep_enh))

                    ov_n = _compute_term_overlap(noisy_tokens, ref_tokens)
                    ov_e = _compute_term_overlap(enh_tokens, ref_tokens)
                    rg_n = _compute_rouge(noisy_tokens, ref_tokens)
                    rg_e = _compute_rouge(enh_tokens, ref_tokens)

                    case["clinical_metrics"] = {
                        "ref_terms": sorted(set(ref_tokens)),
                        "noisy": {
                            "term_recall": ov_n["recall"],
                            "term_precision": ov_n["precision"],
                            "term_f1": ov_n["f1"],
                            "matched_terms": ov_n["matched_terms"],
                            "rouge1_f1": rg_n["rouge1_f1"],
                            "rougeL_f1": rg_n["rougeL_f1"],
                            "quality_limited": _is_quality_limited(rep_noisy.image_quality_assessment),
                            "valid_json": _is_valid_structured_report(rep_noisy),
                            "findings_count": len(rep_noisy.findings),
                            "latency_s": round(t_n, 2),
                        },
                        "enhanced": {
                            "term_recall": ov_e["recall"],
                            "term_precision": ov_e["precision"],
                            "term_f1": ov_e["f1"],
                            "matched_terms": ov_e["matched_terms"],
                            "rouge1_f1": rg_e["rouge1_f1"],
                            "rougeL_f1": rg_e["rougeL_f1"],
                            "quality_limited": _is_quality_limited(rep_enh.image_quality_assessment),
                            "valid_json": _is_valid_structured_report(rep_enh),
                            "findings_count": len(rep_enh.findings),
                            "latency_s": round(t_e, 2),
                        },
                    }
                    case["reports"] = {
                        "noisy": rep_noisy.model_dump(exclude={"raw_text"}),
                        "enhanced": rep_enh.model_dump(exclude={"raw_text"}),
                    }
                    # Drop base64 URLs before saving JSON report.
                    del case["noisy_data_url"]
                    del case["enhanced_data_url"]

                    print(
                        f"  [{idx:2d}/{len(cases)}] {mod.upper():4s} {case['image_id']} | "
                        f"PSNR {case['image_metrics']['psnr_noisy']:.1f}->{case['image_metrics']['psnr_enhanced']:.1f} dB | "
                        f"TermRec {ov_n['recall']:.2f}->{ov_e['recall']:.2f} | "
                        f"QualLim {case['clinical_metrics']['noisy']['quality_limited']}->{case['clinical_metrics']['enhanced']['quality_limited']} "
                        f"({t_n + t_e:.1f}s)",
                        flush=True,
                    )
            finally:
                client._http_client = None
    finally:
        await client.stop()

    stage2_sec = time.perf_counter() - t_s2_start
    vram_after_stage2_mb = _sample_vram_mb()
    total_sec = time.perf_counter() - t_total_start

    by_modality = {
        mod: _summarize_group([c for c in cases if c["modality"] == mod])
        for mod in ("mri", "xray", "ct")
    }
    overall = _summarize_group(cases)

    # Select 1 representative qualitative example per modality (highest term_f1 delta, tie-broken by quality improvement).
    qualitative_examples: list[dict[str, Any]] = []
    for mod in ("mri", "xray", "ct"):
        mod_cases = [c for c in cases if c["modality"] == mod]
        best = max(
            mod_cases,
            key=lambda c: (
                int(c["clinical_metrics"]["noisy"]["quality_limited"] and not c["clinical_metrics"]["enhanced"]["quality_limited"]),
                c["clinical_metrics"]["enhanced"]["term_recall"] - c["clinical_metrics"]["noisy"]["term_recall"],
                c["clinical_metrics"]["enhanced"]["rouge1_f1"] - c["clinical_metrics"]["noisy"]["rouge1_f1"],
            ),
        )
        qualitative_examples.append(
            {
                "modality": mod,
                "image_id": best["image_id"],
                "ground_truth_caption": best["caption"],
                "image_metrics": best["image_metrics"],
                "noisy_summary": best["reports"]["noisy"]["summary"],
                "noisy_quality": best["reports"]["noisy"]["image_quality_assessment"],
                "noisy_quality_limited": best["clinical_metrics"]["noisy"]["quality_limited"],
                "noisy_term_recall": best["clinical_metrics"]["noisy"]["term_recall"],
                "enhanced_summary": best["reports"]["enhanced"]["summary"],
                "enhanced_quality": best["reports"]["enhanced"]["image_quality_assessment"],
                "enhanced_quality_limited": best["clinical_metrics"]["enhanced"]["quality_limited"],
                "enhanced_term_recall": best["clinical_metrics"]["enhanced"]["term_recall"],
            }
        )

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": ROCO_REPO_ID,
        "dataset_shard": ROCO_TEST_SHARD,
        "split": "test",
        "checkpoint_path": str(args.checkpoint),
        "medgemma_model": settings.medgemma_model_name,
        "noise_level": float(args.noise_level),
        "seed": int(args.seed),
        "n_cases_total": len(cases),
        "vram_telemetry_mb": {
            "baseline": vram_baseline_mb,
            "peak_stage1_ijepa": peak_stage1_mb,
            "after_stage1_unload": vram_after_stage1_mb,
            "peak_stage2_medgemma": peak_stage2_mb,
            "after_stage2_stop": vram_after_stage2_mb,
        },
        "timings_sec": {
            "stage1_ijepa_sec": round(stage1_sec, 2),
            "stage2_medgemma_sec": round(stage2_sec, 2),
            "total_sec": round(total_sec, 2),
        },
        "overall": overall,
        "by_modality": by_modality,
        "qualitative_examples": qualitative_examples,
        "cases": cases,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[rocov2] Saved full benchmark report to {out_path}", flush=True)
    print(
        f"[rocov2] OVERALL ({overall['n_cases']} cases) | "
        f"PSNR {overall['psnr_noisy_mean']:.2f} -> {overall['psnr_enhanced_mean']:.2f} dB (+{overall['psnr_gain_mean']:.2f}) | "
        f"SSIM {overall['ssim_noisy_mean']:.4f} -> {overall['ssim_enhanced_mean']:.4f} (+{overall['ssim_gain_mean']:.4f}) | "
        f"TermRec {overall['term_recall_noisy']:.3f} -> {overall['term_recall_enhanced']:.3f} ({overall['term_recall_delta']:+.3f}) | "
        f"ROUGE-1 {overall['rouge1_f1_noisy']:.3f} -> {overall['rouge1_f1_enhanced']:.3f} ({overall['rouge1_f1_delta']:+.3f}) | "
        f"QualLim {overall['quality_limitation_count_noisy']}/{overall['n_cases']} -> {overall['quality_limitation_count_enhanced']}/{overall['n_cases']}",
        flush=True,
    )
    return report


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the ROCOv2 clinical before-vs-after benchmark."""
    parser = argparse.ArgumentParser(description="Run ROCOv2 clinical before-vs-after benchmark.")
    parser.add_argument("--checkpoint", type=str, default="ml/checkpoints/ijepa_med_restorer.pt")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT))
    parser.add_argument("--per-modality", type=int, default=6)
    parser.add_argument("--noise-level", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run_benchmark(parse_args()))
