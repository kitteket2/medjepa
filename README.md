# MedJEPA

> **Local AI pipeline combining a fine-tuned I-JEPA denoiser with MedGemma 2 to restore noisy MRI, CT, and X-ray scans and deliver private, clear clinical insights on consumer hardware.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

## Overview

**MedJEPA** is a 100% local, privacy-preserving two-stage medical imaging assistant designed to run on a single 8 GB VRAM consumer GPU:

1. **Stage 1 — Semantic Medical Restoration (Fine-tuned I-JEPA):** Uses Meta's `facebook/ijepa_vith14_1k` (LoRA) paired with a Residual CNN/U-Net decoder to remove Rician (MRI), Poisson/Gaussian (X-ray/CT), and motion noise while preserving fine anatomical structures.
2. **Stage 2 — Local Clinical Analysis (MedGemma 2):** Runs 4-bit quantized MedGemma 2 locally via `llama.cpp` (CUDA) to analyze the restored scan and compare results before vs. after denoising.

## Planned Architecture

```text
Noisy Scan (MRI / X-Ray / CT)
   └─▶ Stage 1: Fine-tuned I-JEPA Restorer (GPU, ~2 GB VRAM)
          └─▶ Unload I-JEPA & clear CUDA cache
                 └─▶ Stage 2: MedGemma 2 via llama.cpp (GPU, ~5-6 GB VRAM)
                        └─▶ Structured Report + Before/After PSNR & SSIM
```

## License

This project and the fine-tuned I-JEPA restoration weights are released under the **Apache License 2.0** — see [LICENSE](LICENSE). Base MedGemma weights remain subject to Google's Health AI Developer Foundations (HAI-DEF) terms of use.

> **Medical Disclaimer:** MedJEPA is an open-source research and educational prototype. It is **not** a certified medical device and must not be used for clinical diagnosis or patient management.
