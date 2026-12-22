# MedJEPA — GenHacks Devpost Submission

## Project Title
**MedJEPA**

## Tagline
100% local, privacy-preserving medical scan restoration and structured clinical vision analysis — pairing fine-tuned I-JEPA with MedGemma 2 E4B completely offline.

---

## Inspiration
In rural clinics, mobile imaging units, and low-dose screening programs, MRI, X-ray, and CT scans frequently suffer from acquisition noise and motion blur that obscure subtle anatomy and force repeat imaging. While cloud multimodal AI could help interpret degraded scans, strict healthcare privacy regulations (HIPAA, GDPR) and unreliable clinic connectivity prohibit sending raw patient scans to external cloud servers.

At the same time, deploying modern foundation models locally for clinical restoration faces two core technical barriers:
1. **Self-supervised encoders like Meta's I-JEPA (`facebook/ijepa_vith14_1k`) learn rich semantic representations — not pixel-level denoising out of the box.** Pure transformer decoders also tend to oversmooth fine anatomical structures like cortical folds, hairline fractures, or vascular margins.
2. **Co-hosting a Vision Transformer restorer and a multimodal clinical vision-language model (`MedGemma 2 E4B`) locally requires disciplined sequential memory management** so clinics can run both models reliably without expensive cloud infrastructure.

We built **MedJEPA** to bring clinical-grade, multi-modality image restoration and structured medical vision analysis **100% locally and offline**, keeping every patient scan strictly on-premise.

---

## What It Does
MedJEPA is an end-to-end local web workstation and REST API that transforms degraded medical scans into restored imagery and structured radiological observations in a single click:
- **Multi-Modality Restoration (MRI, X-Ray, CT):** Removes physically realistic Rician magnitude noise (MRI), Poisson shot + Gaussian readout noise (X-Ray), and low-dose Poisson-Gaussian + directional motion blur (CT) while leaving clean scans virtually untouched (**48.4–49.8 dB PSNR / 0.999 SSIM** identity preservation).
- **100% Local Sequential Execution:** Runs Stage 1 (fine-tuned I-JEPA) locally, releases GPU memory cleanly, and then launches Stage 2 (`MedGemma 2 E4B Q4_K_M` via local `llama-server`) before shutting the server down — zero cloud API calls, zero patient data leaving the machine.
- **Minimalist Monochrome Clinical PACS Workstation (`:5173`):** Designed in strict reading-room monochrome (inspired by OHIF / Horos / Sectra viewers) with a 3-column layout: left study rail (6 Brain MRI, Chest X-Ray, and Abdominal CT presets + custom upload), dominant `#000000` center split comparator (`Split`, `Reference`, `3-Up`, `Nearest/Smooth`), and right structured radiology report pane — keeping technical telemetry out of the clinical screen and in the backend terminal.
- **Before vs After Diagnostic Impact Comparison:** Runs MedGemma 2 on both the original degraded scan and the I-JEPA restored scan, presenting a **Side-by-Side** structured report (`IMPRESSION`, `FINDINGS`, `IMAGE QUALITY`, `ANATOMY`, `RECOMMENDATION`, `CONFIDENCE`) plus a clear comparison summary and mandatory research-use disclaimer.

---

## How We Built It
1. **Stage 1 — Fine-tuned I-JEPA + Residual UNet (`ml/model.py`, `ml/losses.py`, `ml/train.py`):**
   - **Backbone:** `facebook/ijepa_vith14_1k` (`bfloat16`, frozen base weights) with **LoRA** (`r=8`, `lora_alpha=16`, `lora_dropout=0.05`) targeting Q/K/V projections in the final 4 ViT blocks (`layers 28–31`).
   - **Decoder (`ResidualUNetDecoder`):** A shallow multi-scale skip stem extracts spatial features at `224×224`, `112×112`, `56×56`, and `28×28` directly from the input scan, fuses them via bilinear upsampling with the `16×16` (`1280 → 256 ch`) I-JEPA latent map, and predicts a zero-initialized residual `delta` (`restored = clamp(noisy + delta, 0, 1)`).
   - **JEPA Latent Consistency Loss:** Trained with `L1 + 0.5 * (1 - SSIM) + 0.1 * SmoothL1(latent_restored, latent_clean)` (strict FP32 Wang et al. 2004 SSIM + ImageNet normalization) on a balanced **238,597-scan unified multi-source dataset** (`Alzheimer_MRI + BrainTumorMRI` for genuine Brain MRI, `PneumoniaMNIST + ChestMNIST` for Chest X-Ray, and multi-plane `OrganAMNIST + OrganCMNIST + OrganSMNIST` for Abdominal CT). Teacher latents are computed with **zero extra VRAM** using `with self.encoder.disable_adapter():` inside `torch.no_grad()`.
   - **Compact Deliverable:** Only the LoRA + decoder weights are saved to `ml/checkpoints/ijepa_med_restorer.pt` (**23.44 MiB**), and LoRA weights are merged at inference via `merge_and_unload()`.
2. **Stage 2 — Local MedGemma 2 via `llama.cpp` (`backend/llama_client.py`, `backend/prompts.py`):**
   - Launches local `llama-server` on demand with `medgemma-2-E4B-it-Q4_K_M.gguf` + `mmproj-medgemma-2-E4B-it-Q8_0.gguf`, disabling verbose thinking tokens (`--reasoning off`), with automatic OOM fallback (`--no-mmproj-offload`), `MedGemma 1.5 4B` env fallback, and a resilient structured JSON report parser.
3. **Sequential Orchestrator & FastAPI (`backend/orchestrator.py`, `backend/app.py`):**
   - Serializes GPU access with `asyncio.Lock` and shielded worker threads, offloads preprocessing/metrics/I/O via `asyncio.to_thread`, guarantees cleanup in `try / finally`, and logs technical telemetry cleanly to the terminal.
4. **Monochrome Clinical Web UI (`frontend/`):**
   - Built with **Vite + React 18 + TypeScript + Tailwind CSS**, featuring an accessible `requestAnimationFrame` pointer-capture split comparator and zero visual clutter.

---

## Challenges We Ran Into
- **Preventing Hallucinations & Preserving Fine Anatomy:** Naive transformer decoders blur delicate edges or alter clean scans. Adding a `224 → 28` spatial skip stem, zero-initialized residual prediction, 5% clean-identity training pairs, and JEPA latent consistency loss kept clean scans at **~49 dB / 0.999 SSIM** while recovering heavy noise.
- **FP32 Precision in Differentiable SSIM:** Running SSIM inside `bfloat16` autocast caused catastrophic cancellation in covariance terms on X-rays. Enforcing strict FP32 Wang et al. 2004 SSIM and fixing persistent `DataLoader` epoch propagation lifted held-out X-Ray PSNR from `22.17 dB` to **`33.91 dB`**.
- **Reliable Local Multimodal Lifecycle:** Managing `llama-server` with isolated process groups, shielded cancellation cleanup, `--reasoning off`, and two separate single-image calls for Before vs After comparison achieved **100% valid structured JSON reports** across all tests.

---

## Accomplishments That We're Proud Of
- **Strong Restoration Gains Across All 3 Modalities (450 Held-Out Unified Test Scans × 3 Noise Levels):**
  - **Brain MRI (`Alzheimer_MRI + BrainTumorMRI`, Rician):** `21.74 → 32.77 dB` (**+11.04 dB** PSNR), `0.4026 → 0.8993` (**+0.4967** SSIM)
  - **Chest X-Ray (`PneumoniaMNIST + ChestMNIST`, Poisson-Gaussian):** `20.84 → 33.91 dB` (**+13.07 dB** PSNR), `0.2600 → 0.9027` (**+0.6427** SSIM)
  - **Abdominal CT (`OrganA + OrganC + OrganS`, Poisson-Gaussian + Motion):** `22.42 → 32.95 dB` (**+10.54 dB** PSNR), `0.3904 → 0.8999` (**+0.5094** SSIM)
  - **Grand Mean (Macro Avg):** `21.66 → 33.21 dB` (**+11.55 dB** PSNR) and `0.3510 → 0.9006` (**+0.5496** SSIM)
- **Zero-Shot Clinical Validation on `ROCOv2` (`eltorio/ROCOv2-radiology`, 18 Unseen PubMed Central Scans):**
  - **+4.07 dB OOD PSNR** (`21.56 → 25.63 dB`) and **+0.2170 OOD SSIM** (`0.3843 → 0.6012`), cutting MedGemma 2's noise/degraded-quality limitation flags by **57%** (`14/18 → 6/18`, and `6/6 → 1/6` on MRI) with **100% (36/36)** valid structured JSON reports.
- **Verified on Real Raw Inputs (Zero Synthetic Noise):**
  - **Clean scans preserved near-losslessly:** `48.43–49.75 dB PSNR` / `0.9985–0.9991 SSIM` (zero blur or hallucination).
  - **Naturally noisy clinical ROCOv2 scans:** removes **65.3%** real blind noise on Brain MRI and **49.7%** on Chest CT with lobar pneumonia, shifting MedGemma 2's assessment from *"high levels of noise, low contrast"* to *"relatively clean with minimal visible noise"*.
- **Verified Engineering Quality:** `59/59` automated unit/API/orchestrator tests passing, clean TypeScript + Vite production build, and `100%` pass rate on end-to-end local verification.

---

## What We Learned
- **Semantic Latent Consistency Protects Diagnostic Detail:** Pairing spatial skip connections with JEPA latent consistency prevents over-smoothing while guiding realistic noise suppression.
- **Clinical UX Should Stay Distraction-Free:** Moving technical GPU/runtime telemetry to the terminal and styling the interface like a real monochrome PACS workstation makes the tool immediately readable for clinical review.

---

## What's Next
- **Native 16-bit DICOM & 3D Volumetric Support:** Direct `.dcm` / `.nii.gz` series ingestion with radiological window/level presets (bone, lung, soft tissue).
- **Higher-Resolution Tiled Inference:** Sliding-window `ResidualUNetDecoder` inference for native `512×512` and `1024×1024` clinical radiographs.
- **Clinical Reader Studies & Joint VLM Adaptation:** Evaluating radiologist preference scores and adapting MedGemma with LoRA on restored clinical datasets with physician reports.

---

## Built With
- **ML & Vision:** PyTorch (`bfloat16`), Hugging Face `transformers` (`facebook/ijepa_vith14_1k`), `peft` (LoRA), `medmnist`, `scikit-image`, Pillow, NumPy
- **Local VLM Inference:** `llama.cpp` (`llama-server`), `MedGemma 2 E4B` (`Q4_K_M` GGUF + `Q8_0` mmproj), `httpx`
- **Backend:** Python, FastAPI, Uvicorn, Pydantic v2
- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Lucide Icons
- **Testing & Release:** Pytest, `pytest-asyncio`, GitHub Releases (`Apache-2.0`)

---

> **Medical Disclaimer:** MedJEPA is an open-source research and educational prototype. It is **not** a certified medical device and must not be used for clinical diagnosis or patient management.
