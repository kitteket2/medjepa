# MedJEPA — GenHacks Devpost Submission

## Project Title
**MedJEPA**

## Tagline
100% local, privacy-preserving medical scan denoising and clinical vision reasoning—orchestrating fine-tuned I-JEPA ViT-H/14 and MedGemma 2 E4B sequentially inside 8 GB VRAM.

---

## Inspiration
In rural clinics, mobile imaging units, and low-dose screening programs, MRI, X-ray, and CT scans frequently suffer from acquisition noise and motion blur. While cloud multimodal models could help interpret degraded scans, strict healthcare privacy regulations (HIPAA, GDPR) and unreliable connectivity often prohibit sending patient images off-site.

At the same time, running modern foundation models locally on consumer hardware faces two major roadblocks:
1. **Self-supervised encoders like Meta's I-JEPA (`facebook/ijepa_vith14_1k`) learn rich semantic representations—not pixel-level denoising out of the box.** Pure transformer decoders also tend to oversmooth tiny anatomical structures like hairline fractures or vascular margins.
2. **A 632M-parameter ViT-H/14 restorer and a multimodal clinical LLM (`MedGemma 2 E4B`, Effective 4B active / 7.5B total parameters in GGUF) cannot fit into an 8 GB consumer GPU at the same time.**

We built **MedJEPA** to prove that clinical-grade, multi-modality image restoration and structured medical vision analysis can run **completely offline on an 8 GB laptop GPU**—with zero cloud calls and zero out-of-memory crashes.

---

## What It Does
MedJEPA is an end-to-end local web application and REST API that transforms noisy medical scans into restored imagery and structured clinical insights in a single click:
- **Multi-Modality Restoration (MRI, X-Ray, CT):** Removes physically realistic Rician magnitude noise (MRI), Poisson shot + Gaussian readout noise (X-Ray), and low-dose Poisson-Gaussian + directional motion blur (CT).
- **Strict 8 GB VRAM Sequential Orchestration:** Runs Stage 1 (I-JEPA) on GPU, drops the model reference and clears CUDA caches (`gc.collect()` + `torch.cuda.synchronize()` + `empty_cache()` + `ipc_collect()`), and only then boots Stage 2 (`MedGemma 2 E4B Q4_K_M` via `/usr/bin/llama-server`) before shutting the inference server down cleanly.
- **Interactive Clinical Inspector (`:5173` Dark UI):** Supports custom drag-and-drop uploads (`PNG`, `JPEG`, `BMP`, `WEBP`, `TIFF`) or 6 bundled Brain MRI, Chest X-Ray, and Abdominal CT presets, a synthetic noise intensity slider (`0.00–1.00`), a draggable **Before / After** split-screen slider (`Noisy vs Enhanced`, `Clean Ref vs Enhanced`, and `3-Up` gallery), live stage progress badges, real-time VRAM handover telemetry bars, and quantitative PSNR, SSIM, and Laplacian sharpness metrics.
- **Before vs After Diagnostic Impact Comparison:** Optionally runs MedGemma 2 on both the noisy input and the I-JEPA restored scan, presenting a **Side-by-Side** structured clinical report (`summary`, `findings`, `image_quality_assessment`, `anatomical_observations`, `recommended_follow_up`, `confidence_note`) plus a diagnostic impact summary.

---

## How We Built It
1. **Stage 1 — Fine-tuned I-JEPA + Residual UNet (`ml/model.py`, `ml/losses.py`, `ml/train.py`):**
   - **Backbone:** `facebook/ijepa_vith14_1k` (`bfloat16`, frozen base weights) with **LoRA** (`r=8`, `lora_alpha=16`, `lora_dropout=0.05`) targeting Q/K/V projections in the final 4 ViT blocks (`layers 28–31`).
   - **Decoder (`ResidualUNetDecoder`):** A shallow multi-scale skip stem extracts features at `224×224`, `112×112`, `56×56`, and `28×28` directly from the noisy image, fuses them via explicit bilinear upsampling with the `16×16` (`1280 → 256 ch`) I-JEPA latent map, and predicts a zero-initialized residual `delta` (`restored = clamp(noisy + delta, 0, 1)`).
   - **JEPA Latent Consistency Loss:** Trained with `L1 + 0.5 * (1 - SSIM) + 0.1 * SmoothL1(latent_restored, latent_clean)` (strict FP32 Wang et al. 2004 SSIM + ImageNet normalization) on a balanced **238,597-scan unified multi-source dataset** (`Alzheimer_MRI + BrainTumorMRI` for genuine Brain MRI, `PneumoniaMNIST + ChestMNIST` for Chest X-Ray, and multi-plane `OrganAMNIST + OrganCMNIST + OrganSMNIST` for Abdominal CT). Teacher latents are computed with **zero extra VRAM** using `with self.encoder.disable_adapter():` inside `torch.no_grad()`.
   - **Compact Deliverable:** Only the LoRA + decoder state dicts are saved to `ml/checkpoints/ijepa_med_restorer.pt` (**23.44 MiB**), and LoRA weights are merged at inference via `merge_and_unload()`.
2. **Stage 2 — Local MedGemma 2 via `llama.cpp` (`backend/llama_client.py`, `backend/prompts.py`):**
   - Launches `/usr/bin/llama-server` (`llama.cpp-cuda-git`) on demand with `medgemma-2-E4B-it-Q4_K_M.gguf` + `mmproj-medgemma-2-E4B-it-Q8_0.gguf` (`-c 2048 -fa on -ctk q8_0 -ctv q8_0 -ngl auto --fit on --fit-target 512 --reasoning off -np 1 --jinja --no-webui`).
   - Includes automatic one-shot CUDA OOM retry with `--no-mmproj-offload`, environment fallback to `MedGemma 1.5 4B`, and a resilient JSON report parser.
3. **Sequential VRAM Orchestrator & FastAPI (`backend/orchestrator.py`, `backend/app.py`):**
   - Serializes GPU access with an `asyncio.Lock`, runs synchronous PyTorch calls in `asyncio.to_thread(...)` so `/api/health` stays responsive for live UI polling, enforces deterministic `224×224` RGB preprocessing, and guarantees cleanup in `try / finally` blocks.
4. **Dark Medical Web UI (`frontend/`):**
   - Built from scratch with **Vite + React 18 + TypeScript + Tailwind CSS**, polling `/api/health` every 750 ms during execution to display live stage progression and rendering per-stage VRAM bars.

---

## Challenges We Ran Into
- **Fitting Both Models Inside 8 GB VRAM Under a Desktop Compositor:** With ~7.1–7.4 GiB of usable VRAM on an RTX 3070 Laptop GPU running Linux X11/Wayland, even minor tensor leaks cause Stage 2 to OOM. We solved this with strict sequential lifecycles, moving the encoder to CPU and dropping references before `gc.collect()` + `torch.cuda.empty_cache()` + `torch.cuda.ipc_collect()`, plus process-group termination (`os.killpg`) for `llama-server` and a `--no-mmproj-offload` fallback.
- **Gemma 4 Reasoning Tokens Breaking JSON & Context Budgets:** `medgemma-2-E4B-it` uses the `gemma4` template, which emits verbose thinking tokens by default—exhausting `-c 2048` and breaking structured JSON output. Passing `--reasoning off`, running two separate single-image calls for `compare_noisy=true` instead of packing two images into one context, and stripping residual thought/fence markers made Stage 2 both fast and reliable.
- **Zero-Extra-VRAM Teacher Latents During Training:** Computing JEPA latent consistency normally requires a frozen teacher copy of ViT-H/14 (+1.3 GB VRAM). By calling `self.encoder.disable_adapter()` on the single PEFT-wrapped model alongside backbone gradient checkpointing, training stayed well inside 8 GB VRAM and completed locally on our RTX 3070.
- **Preserving High-Frequency Anatomy:** A naive ViT latent decoder blurs fine edges. Adding a `224 → 28` spatial skip stem and zero-initialized residual prediction kept anatomical edges sharp while letting I-JEPA's semantic latents guide denoising.

---

## Accomplishments That We're Proud Of
- **Real Measured Gains Across All 3 Modalities (450 Held-Out Unified Test Scans × 3 Noise Levels):**
  - **Brain MRI (`Alzheimer_MRI + BrainTumorMRI`, Rician):** `21.74 → 32.77 dB` (**+11.04 dB** PSNR), `0.4026 → 0.8993` (**+0.4967** SSIM)
  - **Chest X-Ray (`PneumoniaMNIST + ChestMNIST`, Poisson-Gaussian):** `20.84 → 33.91 dB` (**+13.07 dB** PSNR), `0.2600 → 0.9027` (**+0.6427** SSIM)
  - **Abdominal CT (`OrganA + OrganC + OrganS`, Poisson-Gaussian + Motion):** `22.42 → 32.95 dB` (**+10.54 dB** PSNR), `0.3904 → 0.8999` (**+0.5094** SSIM)
  - **Grand Mean (Macro Avg):** `21.66 → 33.21 dB` (**+11.55 dB** PSNR) and `0.3510 → 0.9006` (**+0.5496** SSIM)
- **Out-of-Distribution Clinical Benchmark (`eltorio/ROCOv2-radiology`, 18 Real PubMed Central Scans):**
  - Zero-shot on unseen PMC clinical anatomies at `noise_level=0.45`: **+4.07 dB PSNR** (`21.56 → 25.63 dB`) and **+0.2170 SSIM** (`0.3843 → 0.6012`), cutting MedGemma 2's noise/degraded-quality limitation flags by **57%** (`14/18 [77.8%] → 6/18 [33.3%]`, and `6/6 → 1/6` on MRI) with **100% (36/36)** valid structured JSON reports inside `4,918 MiB` peak VRAM. *(Lexical caption overlap remains roughly flat [`Term Recall 0.178 → 0.154`, `ROUGE-1 0.058 → 0.053`] because PMC captions contain clinical-history/post-op details not visible in a single uncontexted `224×224` slice.)*
- **Rock-Solid 8 GB VRAM Footprint in Live E2E Runs (`scripts/e2e_verify.py`):**
  - **Stage 1 Peak:** `2033–2111 MiB` (~2.06 GiB) → **Post-S1 Unload:** `659–675 MiB`
  - **Stage 2 Peak:** `4878–4894 MiB` (~4.78 GiB) → **Post-S2 Unload:** `659–675 MiB`
  - **Total E2E Time (including `compare_noisy=true`):** `11.2–20.1 seconds` per scan across Brain MRI, Chest X-Ray, and Abdominal CT with zero OOMs.
- **Verified Engineering Quality:** `59/59` non-GPU unit/API/VRAM-orchestrator tests passing (`<10s`), clean `tsc --noEmit` + Vite production build, and `100%` pass rate on real-GPU E2E verification (`scripts/e2e_verify.py` and `tests/test_e2e_gpu.py`).

---

## What We Learned
- **Semantic Latent Consistency Matters for Medical Denoising:** Combining spatial skip connections with a JEPA latent consistency loss prevents the decoder from hallucinating or erasing subtle structures when cleaning heavy Rician or motion noise.
- **Subprocess Lifecycle Hygiene Is Critical for Local Multimodal AI:** Wrapping `llama-server` in an isolated process group with deterministic `SIGTERM`/`SIGKILL` cleanup and health-check polling turns a heavy C++ inference binary into a reliable microservice component.

---

## What's Next
- **Native 16-bit DICOM & Multi-Slice 3D Volume Support:** Extend `224×224` PNG/TIFF ingestion to direct `.dcm` / `.nii.gz` series with window/level presets (bone, lung, soft tissue).
- **Higher-Resolution Tiled Inference:** Sliding-window `ResidualUNetDecoder` inference for native `512×512` and `1024×1024` radiographs while preserving Stage 1's ~2.1 GiB VRAM footprint.
- **Domain-Specific Radiology Benchmarks:** Evaluate downstream pathology classification and radiologist preference scores on full-resolution clinical datasets.

---

## Built With
- **ML & Vision:** PyTorch (`bfloat16`), Hugging Face `transformers` (`facebook/ijepa_vith14_1k`), `peft` (LoRA), `medmnist`, `scikit-image`, Pillow, NumPy
- **Local VLM Inference:** `llama.cpp` (`/usr/bin/llama-server` CUDA), `MedGemma 2 E4B` (`Q4_K_M` GGUF + `Q8_0` mmproj), `httpx`
- **Backend:** Python 3.14, FastAPI, Uvicorn, Pydantic v2
- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Lucide Icons
- **Testing & Release:** Pytest, `pytest-asyncio`, GitHub Releases (`Apache-2.0`)

---

> **Medical Disclaimer:** MedJEPA is an open-source research and educational prototype. It is **not** a certified medical device and must not be used for clinical diagnosis or patient management.
