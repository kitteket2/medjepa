#!/usr/bin/env python3
"""Standalone real-GPU end-to-end verification script for MedJEPA."""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _verify_png_data_url(data_url: str | None) -> bool:
    if not data_url or not data_url.startswith("data:image/png;base64,"):
        return False
    raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
    with Image.open(io.BytesIO(raw)) as img:
        img.load()
        return img.size == (224, 224) and img.mode == "RGB"


def _fmt_num(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val:{fmt}}{suffix}"


def _truncate(text: str, limit: int = 72) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3] + "..."


def _run_checks(
    get_fn,
    post_fn,
    *,
    noise_level: float,
    vram_limit_mb: float,
    release_tol_mb: float,
) -> tuple[bool, list[dict[str, Any]], dict[str, Any]]:
    health_status, health = get_fn("/api/health")
    if health_status != 200 or health.get("status") != "ok":
        print(f"[FAIL] /api/health returned status={health_status}: {health}", file=sys.stderr)
        return False, [], health

    print(
        f"[OK] Health: status={health['status']} | gpu={health.get('gpu_name')} | "
        f"vram_free={health.get('vram_free_mb')}/{health.get('vram_total_mb')} MiB | "
        f"model={health.get('medgemma_model_name')}"
    )

    presets_status, presets_body = get_fn("/api/presets")
    if presets_status != 200:
        print(f"[FAIL] /api/presets returned status={presets_status}: {presets_body}", file=sys.stderr)
        return False, [], health

    by_modality: dict[str, dict[str, Any]] = {}
    for item in presets_body.get("presets", []):
        mod = item.get("modality")
        if mod in {"mri", "xray", "ct"} and mod not in by_modality:
            by_modality[mod] = item

    if not {"mri", "xray", "ct"}.issubset(by_modality):
        print(f"[FAIL] Missing required modality presets. Found: {list(by_modality)}", file=sys.stderr)
        return False, [], health

    all_passed = True
    records: list[dict[str, Any]] = []

    for modality in ("mri", "xray", "ct"):
        preset = by_modality[modality]
        print(f"[RUN] Analyzing {modality.upper()} preset '{preset['id']}' (noise_level={noise_level:.2f})...")
        status, body = post_fn(
            "/api/analyze",
            data={
                "preset_id": preset["id"],
                "modality": modality,
                "apply_synthetic_noise": "true",
                "noise_level": f"{noise_level:.2f}",
                "compare_noisy": "true",
                "clinical_context": f"Standalone E2E verification ({modality})",
            },
        )
        if status != 200:
            print(f"[FAIL] {modality.upper()} /api/analyze returned HTTP {status}: {body}", file=sys.stderr)
            all_passed = False
            continue

        metrics = body.get("metrics", {})
        timings = body.get("timings_ms", {})
        vram = body.get("vram_telemetry", {})
        images = body.get("images", {})
        report_enh = body.get("report_enhanced") or {}
        report_noisy = body.get("report_noisy") or {}
        comp = body.get("comparison_summary") or ""

        failures: list[str] = []
        for k in ("reference_clean_base64", "noisy_input_base64", "enhanced_base64"):
            if not _verify_png_data_url(images.get(k)):
                failures.append(f"invalid 224x224 RGB PNG for {k}")

        psnr_gain = metrics.get("psnr_gain_db")
        ssim_gain = metrics.get("ssim_gain")
        if psnr_gain is None or psnr_gain <= 0.0:
            failures.append(f"non-positive PSNR gain ({psnr_gain})")
        if ssim_gain is None or ssim_gain <= 0.0:
            failures.append(f"non-positive SSIM gain ({ssim_gain})")

        if not str(report_enh.get("summary", "")).strip():
            failures.append("empty report_enhanced.summary")
        if not str(report_noisy.get("summary", "")).strip():
            failures.append("empty report_noisy.summary")
        if not str(comp).strip():
            failures.append("empty comparison_summary")

        base_mb = vram.get("baseline_mb")
        p1_mb = vram.get("peak_stage1_mb")
        a1_mb = vram.get("after_stage1_unload_mb")
        p2_mb = vram.get("peak_stage2_mb")
        a2_mb = vram.get("after_stage2_unload_mb")

        if base_mb is None or p1_mb is None or p2_mb is None or a1_mb is None or a2_mb is None:
            failures.append(f"incomplete VRAM telemetry: {vram}")
        else:
            if p1_mb >= vram_limit_mb:
                failures.append(f"peak_stage1_mb={p1_mb} >= {vram_limit_mb}")
            if p2_mb >= vram_limit_mb:
                failures.append(f"peak_stage2_mb={p2_mb} >= {vram_limit_mb}")
            if a1_mb > base_mb + release_tol_mb:
                failures.append(f"after_stage1_unload_mb={a1_mb} > baseline+tol ({base_mb + release_tol_mb:.1f})")
            if a2_mb > base_mb + release_tol_mb:
                failures.append(f"after_stage2_unload_mb={a2_mb} > baseline+tol ({base_mb + release_tol_mb:.1f})")

        record = {
            "modality": modality,
            "preset_id": preset["id"],
            "noise_type": body.get("noise_type"),
            "psnr_noisy_db": metrics.get("psnr_noisy_db"),
            "psnr_enhanced_db": metrics.get("psnr_enhanced_db"),
            "psnr_gain_db": psnr_gain,
            "ssim_noisy": metrics.get("ssim_noisy"),
            "ssim_enhanced": metrics.get("ssim_enhanced"),
            "ssim_gain": ssim_gain,
            "stage1_ms": (
                float(timings.get("stage1_load_ms", 0.0))
                + float(timings.get("stage1_infer_ms", 0.0))
                + float(timings.get("stage1_unload_ms", 0.0))
            ),
            "stage2_ms": (
                float(timings.get("stage2_start_ms", 0.0))
                + float(timings.get("stage2_infer_ms", 0.0))
                + float(timings.get("stage2_stop_ms", 0.0))
            ),
            "total_ms": timings.get("total_ms"),
            "vram": vram,
            "summary_snippet": _truncate(str(report_enh.get("summary", ""))),
            "passed": len(failures) == 0,
            "failures": failures,
        }
        records.append(record)
        if failures:
            all_passed = False
            print(f"[FAIL] {modality.upper()} checks failed: {'; '.join(failures)}", file=sys.stderr)

    return all_passed, records, health


def _print_summary_table(records: list[dict[str, Any]]) -> None:
    if not records:
        return
    print("\n=== MedJEPA Real-GPU E2E Verification Summary ===")
    header = (
        f"{'Modality':<8} | {'PSNR (Noisy->Enh, Gain)':<25} | {'SSIM (Noisy->Enh, Gain)':<24} | "
        f"{'Timings S1/S2/Tot (s)':<21} | {'VRAM Base/P1/A1/P2/A2 (MiB)':<31} | {'Status':<6}"
    )
    print(header)
    print("-" * len(header))
    for r in records:
        psnr_str = (
            f"{_fmt_num(r['psnr_noisy_db'])}->{_fmt_num(r['psnr_enhanced_db'])} "
            f"(+{_fmt_num(r['psnr_gain_db'])})"
        )
        ssim_str = (
            f"{_fmt_num(r['ssim_noisy'], '.3f')}->{_fmt_num(r['ssim_enhanced'], '.3f')} "
            f"(+{_fmt_num(r['ssim_gain'], '.3f')})"
        )
        t_str = (
            f"{r['stage1_ms'] / 1000.0:.2f}/"
            f"{r['stage2_ms'] / 1000.0:.2f}/"
            f"{(r['total_ms'] or 0.0) / 1000.0:.2f}"
        )
        v = r["vram"]
        v_str = (
            f"{_fmt_num(v.get('baseline_mb'), '.0f')}/"
            f"{_fmt_num(v.get('peak_stage1_mb'), '.0f')}/"
            f"{_fmt_num(v.get('after_stage1_unload_mb'), '.0f')}/"
            f"{_fmt_num(v.get('peak_stage2_mb'), '.0f')}/"
            f"{_fmt_num(v.get('after_stage2_unload_mb'), '.0f')}"
        )
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"{r['modality'].upper():<8} | {psnr_str:<25} | {ssim_str:<24} | "
            f"{t_str:<21} | {v_str:<31} | {status:<6}"
        )
    print("\nMedGemma Enhanced Report Snippets:")
    for r in records:
        print(f"  - [{r['modality'].upper()}] {r['summary_snippet']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MedJEPA real-GPU end-to-end verification.")
    parser.add_argument(
        "--base-url",
        type=str,
        default="",
        help="Optional live server URL (e.g. http://127.0.0.1:8000). Defaults to in-process TestClient.",
    )
    parser.add_argument("--noise-level", type=float, default=0.40)
    parser.add_argument("--vram-limit-mb", type=float, default=8192.0)
    parser.add_argument("--release-tolerance-mb", type=float, default=250.0)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    if args.base_url:
        base = args.base_url.rstrip("/")
        with httpx.Client(base_url=base, timeout=180.0) as client:
            passed, records, health = _run_checks(
                lambda path: (lambda r: (r.status_code, r.json()))(client.get(path)),
                lambda path, data: (lambda r: (r.status_code, r.json()))(client.post(path, data=data)),
                noise_level=args.noise_level,
                vram_limit_mb=args.vram_limit_mb,
                release_tol_mb=args.release_tolerance_mb,
            )
    else:
        from fastapi.testclient import TestClient

        from backend.app import app

        with TestClient(app) as client:
            passed, records, health = _run_checks(
                lambda path: (lambda r: (r.status_code, r.json()))(client.get(path)),
                lambda path, data: (lambda r: (r.status_code, r.json()))(client.post(path, data=data)),
                noise_level=args.noise_level,
                vram_limit_mb=args.vram_limit_mb,
                release_tol_mb=args.release_tolerance_mb,
            )

    _print_summary_table(records)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"passed": passed, "health": health, "results": records}, indent=2) + "\n")
        print(f"\n[INFO] Wrote verification JSON to {out_path}")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
