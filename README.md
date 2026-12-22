# MedJEPA

> **100% local, privacy-preserving medical imaging pipeline combining a fine-tuned I-JEPA restorer with MedGemma 2 E4B to denoise degraded MRI, X-ray, and CT scans and generate structured clinical vision insights on a single 8 GB consumer GPU.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v1.0.0-8b5cf6.svg)](https://github.com/kitteket2/medjepa/releases/tag/v1.0.0)
[![Hardware](https://img.shields.io/badge/Tested_GPU-RTX_3070_8GB-76b900.svg)](#measured-benchmarks-rtx-3070-laptop-8-gb-vram)
[![Stage 1](https://img.shields.io/badge/Stage_1-I--JEPA_ViT--H%2F14_%2B_LoRA-06b6d4.svg)](#architecture)
[![Stage 2](https://img.shields.io/badge/Stage_2-MedGemma_2_E4B_Q4__K__M-10b981.svg)](#architecture)

> **Medical Disclaimer:** MedJEPA is an open-source research and educational prototype. It is **NOT** a certified medical device and must not be used for clinical diagnosis or patient management.

**Contents:** [Overview](#overview) · [Quick Start (Step-by-Step)](#quick-start-step-by-step) · [How to Use the App](#how-to-use-the-app) · [Configuration](#configuration) · [Troubleshooting](#troubleshooting) · [Architecture](#architecture) · [Measured Benchmarks](#measured-benchmarks-rtx-3070-laptop-8-gb-vram) · [Training, Evaluation & Tests](#training-evaluation--tests) · [HTTP API Contract](#http-api-contract) · [Repository Structure](#repository-structure)

---

## Overview

Clinical scans acquired in low-dose, portable, or resource-constrained settings often suffer from modality-specific noise and motion artifacts, while patient-privacy rules (HIPAA/GDPR) prevent sending raw scans to external cloud APIs. **MedJEPA** runs completely offline on a single **8 GB VRAM consumer GPU**:

1. **Stage 1 — Semantic Medical Restoration (`ml/enhancer.py`):** Fine-tuned `facebook/ijepa_vith14_1k` (`bfloat16` + LoRA `r=8, alpha=16` on ViT blocks `28..31`) + multi-scale `ResidualUNetDecoder` (`restored = clamp(noisy + residual)`), trained with `L1 + (1 - SSIM) + JEPA latent consistency loss` to suppress Rician (MRI), Poisson-Gaussian (X-Ray), and Poisson-Gaussian + motion blur (CT) noise while preserving anatomical edges.
2. **Strict Sequential VRAM Handover (`backend/orchestrator.py`):** Serialized via `asyncio.Lock`. After Stage 1, I-JEPA is moved to CPU and freed (`gc.collect()` + `torch.cuda.empty_cache()` + `torch.cuda.ipc_collect()`) so Stage 1 and Stage 2 **never** share GPU memory simultaneously.
3. **Stage 2 — Local Clinical Vision Analysis (`backend/llama_client.py`):** Launches `llama-server` (`llama.cpp` CUDA) on demand with **MedGemma 2 E4B** (`Q4_K_M` + `mmproj`, `--reasoning off`), produces a structured clinical report, and optionally compares **Before (noisy)** vs **After (I-JEPA restored)** analyses before stopping the server to release VRAM.

```mermaid
flowchart LR
    A["Noisy Medical Scan<br/>(MRI / X-Ray / CT)"] --> B["Stage 1: Fine-tuned I-JEPA Restorer<br/>(GPU ~2.1 GiB)"]
    B --> C["Full Unload +<br/>torch.cuda.empty_cache()"]
    C --> D["Stage 2: MedGemma 2 E4B Q4_K_M<br/>via llama-server (GPU ~4.9 GiB)"]
    D --> E["Structured Clinical Report +<br/>Before/After PSNR &amp; SSIM"]
```

---

## Quick Start (Step-by-Step)

### Prerequisites

| Requirement | Minimum / Tested |
|---|---|
| **OS** | Linux (tested on Arch Linux x86_64; works on Ubuntu/Debian/WSL2) |
| **GPU** | NVIDIA GPU with **≥ 8 GB VRAM** and working CUDA driver (`nvidia-smi`) |
| **Disk Space** | **~10 GB free** (~5.8 GB MedGemma 2 GGUF + ~2.5 GB cached I-JEPA base model on first run + venv/node_modules) |
| **Python** | Python **3.11+** (tested on 3.14) |
| **Node.js** | Node.js **20+** and `npm` |
| **`llama.cpp`** | Recent `llama-server` with CUDA, `--mmproj`, `--fit`, and `--reasoning` support (Gemma 4 architecture) |

### Step 1: Install `llama-server` (`llama.cpp` with CUDA)

Check if `llama-server` is already installed:
```bash
which llama-server && llama-server --version
```

If not installed:
- **Arch Linux (AUR):**
  ```bash
  yay -S llama.cpp-cuda-git
  # Installs /usr/bin/llama-server
  ```
- **Ubuntu / Debian / Other Linux (build from source with CUDA):**
  ```bash
  git clone https://github.com/ggml-org/llama.cpp.git
  cd llama.cpp
  cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build build --target llama-server -j
  # Binary will be at: $(pwd)/build/bin/llama-server
  ```
  *(Alternatively, download a recent Linux CUDA release binary from [ggml-org/llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) and set `LLAMA_SERVER_BIN` in `.env`.)*

### Step 2: Clone the Repository & Install Python Dependencies

```bash
git clone https://github.com/kitteket2/medjepa.git
cd medjepa

python3 -m venv .venv
.venv/bin/python -m ensurepip --upgrade
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

Verify PyTorch sees your NVIDIA GPU:
```bash
.venv/bin/python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```
> If `CUDA: False` on Linux, install a CUDA-enabled PyTorch wheel matching your driver from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) inside `.venv`.

### Step 3: Create `.env`

```bash
cp .env.example .env
```

If your `llama-server` binary is not at `/usr/bin/llama-server`, update `LLAMA_SERVER_BIN` in `.env`:
```env
LLAMA_SERVER_BIN=/path/to/llama-server
```

### Step 4: Download MedGemma Weights (~5.8 GB, No HF Token Needed)

- **Stage 1 weights (`ml/checkpoints/ijepa_med_restorer.pt`, 23.44 MB)** are **already included** in this repository (and mirrored in [Release v1.0.0](https://github.com/kitteket2/medjepa/releases/tag/v1.0.0)). On your **first** analysis run, Hugging Face will automatically cache the frozen `facebook/ijepa_vith14_1k` backbone (~2.5 GB) into `~/.cache/huggingface`.
- **Stage 2 weights (MedGemma 2 E4B `Q4_K_M` + `mmproj`):** run the resumable download script (verifies file size and `GGUF` magic headers):
  ```bash
  bash scripts/download_medgemma.sh
  ```
  This saves `medgemma-2-E4B-it-Q4_K_M.gguf` (~5.3 GB) and `mmproj-medgemma-2-E4B-it-Q8_0.gguf` (~534 MB) into `models/medgemma/`.

  > **Tight VRAM or older `llama.cpp` fallback:** Download the lighter MedGemma 1.5 4B model (~3.4 GB) instead:
  > ```bash
  > MEDGEMMA_VARIANT=1.5 bash scripts/download_medgemma.sh
  > ```
  > When `MEDGEMMA_VARIANT=auto` (default), the backend automatically detects and uses MedGemma 1.5 if only 1.5 files are present (or set `MEDGEMMA_VARIANT=1.5` in `.env`).

### Step 5: Install Frontend Dependencies & Launch

```bash
cd frontend && npm ci && cd ..
bash scripts/run_dev.sh
```

`scripts/run_dev.sh` launches both services and shuts them down cleanly on `Ctrl+C`:
- **Web UI:** [http://127.0.0.1:5173](http://127.0.0.1:5173) *(Vite proxies `/api/*` → `:8000`)*
- **FastAPI Backend:** [http://127.0.0.1:8000](http://127.0.0.1:8000) *(Swagger UI at `/docs`)*

<details>
<summary>Alternative: Start Backend and Frontend in Separate Terminals</summary>

Terminal 1 (Backend on `:8000`):
```bash
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Terminal 2 (Frontend on `:5173`):
```bash
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```
</details>

### Step 6: Verify Health

In another terminal, check `/api/health`:
```bash
curl -s http://127.0.0.1:8000/api/health | python3 -m json.tool
```
You should see:
- `"status": "ok"`
- `"gpu_available": true`
- `"ijepa_checkpoint_ready": true`
- `"medgemma_weights_ready": true`

---

## How to Use the App

1. Open [http://127.0.0.1:5173](http://127.0.0.1:5173).
2. Choose one of the **6 bundled presets** across **MRI**, **X-Ray**, and **CT** (or drag-and-drop your own PNG/JPEG/BMP/WEBP/TIFF scan up to 15 MB).
3. Adjust the **Synthetic Noise** slider (`0.00` to `1.00`, default `0.35`) to test real-time denoising + PSNR/SSIM calculation, or set it to `0.00` to restore an already noisy uploaded scan without adding synthetic noise.
4. Keep **Compare Noisy vs Enhanced** enabled to see how MedGemma 2's report changes before and after I-JEPA restoration.
5. Click **Run Pipeline** (~13–16 seconds total on RTX 3070 after first-run backbone cache):
   - Drag the interactive **Before / After** slider to inspect fine anatomical details.
   - Review **PSNR / SSIM** gains, per-stage latencies, and **5-point VRAM telemetry** proving clean GPU handover.
   - Compare the structured **MedGemma 2** clinical reports side by side.

---

## Configuration

All runtime settings live in `.env` (see [`.env.example`](.env.example)):

| Variable | Default | Purpose |
|---|---|---|
| `MEDJEPA_HOST` / `MEDJEPA_PORT` | `127.0.0.1` / `8000` | FastAPI listen address and port |
| `IJEPA_CHECKPOINT` | `ml/checkpoints/ijepa_med_restorer.pt` | Path to fine-tuned I-JEPA LoRA + decoder checkpoint |
| `LLAMA_SERVER_BIN` | `/usr/bin/llama-server` | Path to CUDA `llama-server` executable |
| `LLAMA_SERVER_PORT` | `8081` | Internal localhost port for on-demand `llama-server` |
| `MEDGEMMA_VARIANT` | `auto` | `auto`, `2` (MedGemma 2 E4B), or `1.5` (MedGemma 1.5 4B) |
| `MEDGEMMA_MODEL_PATH` | `models/medgemma/medgemma-2-E4B-it-Q4_K_M.gguf` | Override GGUF model file path |
| `MEDGEMMA_MMPROJ_PATH` | `models/medgemma/mmproj-medgemma-2-E4B-it-Q8_0.gguf` | Override vision projector GGUF path |
| `MEDGEMMA_NGL` | `auto` | GPU layer offload strategy passed to `llama-server` |
| `MEDGEMMA_CTX_SIZE` | `2048` | Context window for multimodal prompts (lower to `1024` if VRAM is tight) |
| `MEDGEMMA_FIT_TARGET_MB` | `512` | Free VRAM reserve target passed to `--fit-target` |
| `MEDGEMMA_MMPROJ_OFFLOAD` | `true` | Offload vision projector to GPU (auto-falls back to CPU on CUDA OOM) |
| `LLAMA_STARTUP_TIMEOUT_S` | `90.0` | Max seconds to wait for `llama-server /health` |
| `LLAMA_REQUEST_TIMEOUT_S` | `120.0` | Max seconds per MedGemma inference request |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `/api/health` returns `"status": "degraded"` | Check `ijepa_checkpoint_ready` and `medgemma_weights_ready` in the JSON response. Run `bash scripts/download_medgemma.sh` if MedGemma weights are missing, or verify `IJEPA_CHECKPOINT` exists. |
| `llama-server` not found (`FileNotFoundError`) | Install `llama.cpp` with CUDA (Step 1) and set `LLAMA_SERVER_BIN=/full/path/to/llama-server` in `.env`. |
| `llama-server` rejects `--reasoning` or `gemma4` | Your `llama.cpp` build is too old for MedGemma 2 E4B. Update `llama.cpp` to a current build, or switch to MedGemma 1.5 (`MEDGEMMA_VARIANT=1.5 bash scripts/download_medgemma.sh` and set `MEDGEMMA_VARIANT=1.5` in `.env`). |
| First analysis takes 1–3 minutes | On the very first Stage 1 run, Hugging Face downloads `facebook/ijepa_vith14_1k` (~2.5 GB) into `~/.cache/huggingface`. Subsequent runs take ~13–16 s total. |
| CUDA Out-Of-Memory on 6–8 GB GPU (desktop apps using VRAM) | Close heavy GPU apps (browsers/games), set `MEDGEMMA_MMPROJ_OFFLOAD=false` and `MEDGEMMA_CTX_SIZE=1024` in `.env`, or use `MEDGEMMA_VARIANT=1.5`. |
| Port `8000` or `5173` already in use | Stop the conflicting process, or change `MEDJEPA_PORT` in `.env` (and update `frontend/vite.config.ts` proxy target accordingly). |

---

## Architecture

### Stage 1: Semantic Medical Restoration (Fine-tuned I-JEPA)
- **Backbone:** `facebook/ijepa_vith14_1k` (`hidden_size=1280`, `224x224` RGB, `14x14` patches → `256` tokens reshaped to `16x16` latent map). Loaded in `torch.bfloat16` with base parameters frozen and **LoRA** (`r=8`, `lora_alpha=16`, `lora_dropout=0.05`) attached to Q/K/V projections of ViT blocks `28, 29, 30, 31`.
- **Decoder (`ResidualUNetDecoder`):** A shallow convolutional skip stem extracts multi-scale spatial features at `224x224` (`32 ch`), `112x112` (`64 ch`), `56x56` (`128 ch`), and `28x28` (`192 ch`) directly from the noisy input, fuses them via bilinear upsampling with the projected `16x16` I-JEPA latent map (`1280 → 256 ch`), and outputs a zero-initialized residual `delta` (`restored = clamp(noisy + delta, 0, 1)`).
- **Zero-Extra-VRAM JEPA Latent Consistency Loss:**
  $$\mathcal{L}_{\text{total}} = 1.0 \cdot \mathcal{L}_1(\hat{x}, x) + 0.5 \cdot (1 - \text{SSIM}(\hat{x}, x)) + 0.1 \cdot \text{SmoothL1}(E_{\text{LoRA}}(\hat{x}), \text{sg}[E_{\text{base}}(x)])$$
  Teacher latents $E_{\text{base}}(x)$ are computed without loading a second ViT-H/14 by calling `with self.encoder.disable_adapter():` under `torch.no_grad()`.
- **Compact Checkpoint:** `ml/checkpoints/ijepa_med_restorer.pt` stores only the trainable LoRA + decoder state dicts (**23.44 MB**).

### Stage 2: Local Clinical Vision Analysis (MedGemma 2)
- **Runtime:** `llama-server` (`llama.cpp` CUDA) launched per request as an isolated process group (`start_new_session=True`), terminated cleanly with `SIGTERM` → `SIGKILL` in `finally:` blocks.
- **Gemma 4 Reasoning Guard:** `medgemma-2-E4B-it` uses `model_type: gemma4`; `--reasoning off` disables verbose thinking blocks, and `backend/prompts.py` strips any residual thought/fence tokens before parsing the structured JSON report.
- **OOM & Variant Resilience:** If `llama-server` hits CUDA OOM with `--mmproj` on GPU, `LlamaServerClient` automatically retries once with `--no-mmproj-offload`. Setting `MEDGEMMA_VARIANT=1.5` (or `auto` when only 1.5 weights exist) falls back to `medgemma-1.5-4b-it-Q4_K_M`.

---

## Measured Benchmarks (RTX 3070 Laptop, 8 GB VRAM)

All benchmarks below were measured on an **NVIDIA GeForce RTX 3070 Laptop GPU (8192 MiB VRAM)**, **AMD Ryzen 5 5600**, **15 GiB RAM**, Arch Linux.

### 1. Offline Multi-Modality Restoration (`ml/checkpoints/eval_metrics.json`)

Evaluated via `ml/eval.py` on held-out MedMNIST test splits (`n = 150` images per modality across noise levels `0.25`, `0.40`, `0.60`; checkpoint size `23.442 MB`):

| Modality (Dataset) | Noise Type | Noise Level | PSNR Noisy → Enhanced (Gain) | SSIM Noisy → Enhanced (Gain) |
|---|---|---:|---|---|
| **MRI** (`BreastMNIST`) | Rician | `0.25` | `24.42 → 30.65 dB` (**+6.22 dB**) | `0.5641 → 0.8586` (**+0.2945**) |
| **MRI** (`BreastMNIST`) | Rician | `0.40` | `21.51 → 29.07 dB` (**+7.56 dB**) | `0.4321 → 0.8120` (**+0.3800**) |
| **MRI** (`BreastMNIST`) | Rician | `0.60` | `18.69 → 27.07 dB` (**+8.37 dB**) | `0.3038 → 0.7438` (**+0.4400**) |
| **MRI Overall** | Rician | `all` | `21.54 → 28.93 dB` (**+7.38 dB**) | `0.4333 → 0.8048` (**+0.3715**) |
| **X-Ray** (`PneumoniaMNIST`) | Poisson + Gaussian | `0.25` | `22.19 → 22.40 dB` (**+0.21 dB**) | `0.3363 → 0.5478` (**+0.2115**) |
| **X-Ray** (`PneumoniaMNIST`) | Poisson + Gaussian | `0.40` | `21.19 → 22.21 dB` (**+1.02 dB**) | `0.2935 → 0.5359` (**+0.2424**) |
| **X-Ray** (`PneumoniaMNIST`) | Poisson + Gaussian | `0.60` | `19.76 → 21.92 dB` (**+2.16 dB**) | `0.2376 → 0.5172` (**+0.2795**) |
| **X-Ray Overall** | Poisson + Gaussian | `all` | `21.05 → 22.17 dB` (**+1.13 dB**) | `0.2891 → 0.5336` (**+0.2445**) |
| **CT** (`OrganAMNIST`) | Poisson + Gaussian + Motion | `0.25` | `23.81 → 25.48 dB` (**+1.67 dB**) | `0.4669 → 0.7558` (**+0.2889**) |
| **CT** (`OrganAMNIST`) | Poisson + Gaussian + Motion | `0.40` | `22.83 → 25.16 dB` (**+2.34 dB**) | `0.4100 → 0.7426` (**+0.3326**) |
| **CT** (`OrganAMNIST`) | Poisson + Gaussian + Motion | `0.60` | `21.56 → 24.89 dB` (**+3.33 dB**) | `0.3500 → 0.7290` (**+0.3790**) |
| **CT Overall** | Poisson + Gaussian + Motion | `all` | `22.73 → 25.18 dB` (**+2.45 dB**) | `0.4090 → 0.7425` (**+0.3335**) |
| **Grand Mean** | All Modalities | `all` | `21.77 → 25.43 dB` (**+3.65 dB**) | `0.3771 → 0.6936` (**+0.3165**) |

### 2. End-to-End Real-GPU Pipeline Telemetry (`scripts/e2e_verify.py`)

Full sequential run (`Stage 1 I-JEPA → Unload → Stage 2 MedGemma 2 E4B Q4_K_M with compare_noisy=true → Stop`) at `noise_level=0.40`:

| Modality | Preset | PSNR Noisy → Enhanced | SSIM Noisy → Enhanced | Latency S1 / S2 / Total | VRAM Base / Peak S1 / After S1 / Peak S2 / After S2 | Status |
|---|---|---|---|---|---|---|
| **MRI** | `mri_sample_1` | `21.72 → 27.85 dB` (`+6.13`) | `0.526 → 0.848` (`+0.322`) | `2.68s / 12.67s / 15.65s` | `501 / 2106 / 670 / 4892 / 670 MiB` | **PASS** |
| **X-Ray** | `xray_sample_1` | `23.69 → 25.17 dB` (`+1.48`) | `0.404 → 0.793` (`+0.389`) | `2.64s / 11.36s / 14.25s` | `670 / 2106 / 670 / 4892 / 670 MiB` | **PASS** |
| **CT** | `ct_sample_1` | `23.62 → 26.71 dB` (`+3.08`) | `0.579 → 0.878` (`+0.299`) | `1.90s / 11.14s / 13.29s` | `670 / 2106 / 675 / 4892 / 670 MiB` | **PASS** |

- **Peak VRAM:** `2106 MiB` (~2.06 GiB) in Stage 1 and `4892 MiB` (~4.78 GiB) in Stage 2 — leaving **> 3.2 GiB headroom** inside 8192 MiB with zero OOMs.
- **Clean Handover:** Post-Stage-1 and Post-Stage-2 VRAM both return to desktop baseline (`670–675 MiB`).

---

## Training, Evaluation & Tests

Pre-trained weights (`ml/checkpoints/ijepa_med_restorer.pt`) and demo presets (`demo_samples/`) are already committed. To retrain, re-evaluate, or run the full verification suite:

```bash
# Retrain I-JEPA (bf16 + LoRA) + ResidualUNetDecoder on MedMNIST (~20 min on RTX 3070, ~3.9 GiB peak VRAM)
.venv/bin/python -m ml.train --epochs 10 --samples-per-modality 600 --batch-size 8 --grad-accum 2 --max-minutes 20.0

# Evaluate held-out MedMNIST test splits and regenerate ml/checkpoints/eval_metrics.json
.venv/bin/python -m ml.eval --checkpoint ml/checkpoints/ijepa_med_restorer.pt

# Unit & mocked API/orchestrator tests (59 tests, no GPU required)
.venv/bin/pytest tests/ -m "not gpu_e2e" -v

# Frontend TypeScript check & production build
cd frontend && npx tsc --noEmit && npm run build && cd ..

# Standalone real-GPU E2E verification across MRI, X-Ray, and CT
.venv/bin/python scripts/e2e_verify.py

# Real-GPU E2E pytest check
.venv/bin/pytest tests/test_e2e_gpu.py -v
```

---

## HTTP API Contract

The FastAPI backend (`backend/app.py`, `backend/schemas.py`) and React frontend (`frontend/src/types/api.ts`) share the contract below:

### `GET /api/health`
Returns GPU availability, VRAM stats, active pipeline stage (`"idle" | "stage1_ijepa" | "stage2_medgemma"`), model readiness, and disclaimer.
```json
{
  "status": "ok",
  "active_stage": "idle",
  "gpu_available": true,
  "gpu_name": "NVIDIA GeForce RTX 3070 Laptop GPU",
  "vram_total_mb": 8192.0,
  "vram_free_mb": 7350.0,
  "vram_used_mb": 842.0,
  "ijepa_checkpoint_ready": true,
  "medgemma_weights_ready": true,
  "medgemma_model_name": "medgemma-2-E4B-it-Q4_K_M",
  "disclaimer": "Research and educational prototype only. Not a certified medical device; do not use for clinical diagnosis."
}
```

### `GET /api/presets` & `GET /api/presets/{preset_id}/image`
Lists the 6 bundled MedMNIST demo presets (`mri_sample_1`, `mri_sample_2`, `xray_sample_1`, `xray_sample_2`, `ct_sample_1`, `ct_sample_2`) with base64 previews, and serves raw `image/png` by ID (`404` if unknown).

### `POST /api/analyze`
Accepts `multipart/form-data`:

| Field | Type | Default | Description |
|---|---|---|---|
| `file` | `UploadFile \| null` | `null` | Uploaded scan (`PNG`, `JPEG`, `BMP`, `WEBP`, `TIFF`, max 15 MB). Provide **exactly one** of `file`, `preset_id`, or `image_base64`. |
| `preset_id` | `str \| null` | `null` | ID from `GET /api/presets`. |
| `image_base64` | `str \| null` | `null` | Raw base64 or `data:image/...;base64,...` payload. |
| `modality` | `"mri" \| "xray" \| "ct" \| "auto"` | `"xray"` | Imaging modality; `"auto"` infers modality from `preset_id` or `file.filename` (defaults to `"xray"`). |
| `apply_synthetic_noise` | `bool` | `true` | Inject modality-specific synthetic degradation before Stage 1. |
| `noise_level` | `float` (`0.0–1.0`) | `0.35` | Degradation intensity (`422` if outside `[0.0, 1.0]`). |
| `add_synthetic_noise` | `float \| null` | `null` | Convenience alias (`0.0–1.0`); sets `noise_level = add_synthetic_noise` and `apply_synthetic_noise = add_synthetic_noise > 0.0`. |
| `compare_noisy` | `bool` | `true` | Runs MedGemma 2 on both noisy (`report_noisy`) and restored (`report_enhanced`) scans and generates `comparison_summary`. |
| `clinical_context` | `str` (max 500 chars) | `""` | Optional clinical context prompt passed to MedGemma 2. |

Example `curl` request:
```bash
curl -s -X POST http://127.0.0.1:8000/api/analyze \
  -F "preset_id=mri_sample_1" \
  -F "modality=mri" \
  -F "noise_level=0.40" \
  -F "compare_noisy=true" | python3 -m json.tool
```

**Response (`200 OK`, `AnalyzeResponse`):**
```json
{
  "request_id": "a7f3c8d2-...",
  "modality": "mri",
  "noise_applied": true,
  "noise_level": 0.4,
  "noise_type": "rician",
  "images": {
    "reference_clean_base64": "data:image/png;base64,...",
    "noisy_input_base64": "data:image/png;base64,...",
    "enhanced_base64": "data:image/png;base64,..."
  },
  "metrics": {
    "psnr_noisy_db": 21.72,
    "psnr_enhanced_db": 27.85,
    "psnr_gain_db": 6.13,
    "ssim_noisy": 0.526,
    "ssim_enhanced": 0.848,
    "ssim_gain": 0.322,
    "laplacian_var_noisy": 412.5,
    "laplacian_var_enhanced": 298.1
  },
  "timings_ms": {
    "stage1_load_ms": 2410.0,
    "stage1_infer_ms": 95.0,
    "stage1_unload_ms": 175.0,
    "stage2_start_ms": 4820.0,
    "stage2_infer_ms": 7490.0,
    "stage2_stop_ms": 360.0,
    "total_ms": 15650.0
  },
  "vram_telemetry": {
    "baseline_mb": 501.0,
    "peak_stage1_mb": 2106.0,
    "after_stage1_unload_mb": 670.0,
    "peak_stage2_mb": 4892.0,
    "after_stage2_unload_mb": 670.0
  },
  "medgemma_model": "medgemma-2-E4B-it-Q4_K_M",
  "report_enhanced": {
    "summary": "...",
    "findings": ["..."],
    "image_quality_assessment": "...",
    "anatomical_observations": "...",
    "recommended_follow_up": "...",
    "confidence_note": "...",
    "raw_text": "..."
  },
  "report_noisy": {
    "summary": "...",
    "findings": ["..."],
    "image_quality_assessment": "...",
    "anatomical_observations": "...",
    "recommended_follow_up": "...",
    "confidence_note": "...",
    "raw_text": "..."
  },
  "comparison_summary": "...",
  "disclaimer": "MedJEPA is an open-source research and educational prototype. It is NOT a certified medical device and must not be used for clinical diagnosis or patient management."
}
```
- When `noise_applied` is `false` (`apply_synthetic_noise=false` or `noise_level=0.0`), `noise_type` is `"none"`, `reference_clean_base64` is `null`, and `psnr_*` / `ssim_*` are `null` (`laplacian_var_*` remain populated).
- When `compare_noisy=false`, `report_noisy` and `comparison_summary` are `null`.
- Errors (`400`, `404`, `422`, `500`, `503`, `504`) return `{"detail": "...", "code": "...", "stage": "stage1_ijepa | stage2_medgemma | validation"}`.

---

## Repository Structure

```text
medjepa/
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml
├── requirements.txt
├── demo_samples/               # 6 MedMNIST 224x224 presets + manifest.json
├── docs/
│   ├── DEMO_SCRIPT.md          # 2-minute demo video walkthrough script
│   └── DEVPOST.md              # GenHacks Devpost submission text
├── ml/
│   ├── checkpoints/
│   │   ├── ijepa_med_restorer.pt   # Fine-tuned LoRA + decoder weights (23.44 MB)
│   │   └── eval_metrics.json       # Multi-modality PSNR/SSIM benchmark results
│   ├── dataset.py              # Balanced MedMNIST loader (Pneumonia/OrganA/Breast)
│   ├── enhancer.py             # Clean IJepaEnhancer (load / enhance / unload)
│   ├── eval.py                 # Held-out PSNR/SSIM evaluator
│   ├── losses.py               # L1 + (1 - SSIM) + JEPA latent consistency loss
│   ├── model.py                # bf16 I-JEPA ViT-H/14 + LoRA + ResidualUNetDecoder
│   ├── noise.py                # Physical Rician, Poisson-Gaussian & motion-blur noise
│   └── train.py                # 8 GB VRAM safe training loop
├── backend/
│   ├── app.py                  # FastAPI application (/api/health, /api/presets, /api/analyze)
│   ├── config.py               # .env settings & MedGemma 2 / 1.5 resolution
│   ├── llama_client.py         # llama-server lifecycle & OOM fallback client
│   ├── orchestrator.py         # Strict sequential 8 GB VRAM orchestrator & metrics
│   ├── presets.py              # Demo preset store
│   ├── prompts.py              # Clinical prompts & resilient JSON report parser
│   └── schemas.py              # Pydantic API schemas
├── frontend/                   # Vite + React 18 + TypeScript + Tailwind dark UI (:5173)
├── scripts/
│   ├── download_medgemma.sh    # Resumable Hugging Face GGUF + mmproj downloader
│   ├── e2e_verify.py           # Real-GPU end-to-end verification & telemetry table
│   ├── export_demo_samples.py  # Exports 6 MedMNIST test samples into demo_samples/
│   └── run_dev.sh              # Starts FastAPI (:8000) + Vite (:5173)
└── tests/                      # Unit, API, orchestrator VRAM & GPU E2E tests
```

---

## License & Medical Disclaimer

This project, source code, and the fine-tuned I-JEPA restoration checkpoint (`ml/checkpoints/ijepa_med_restorer.pt`) are released under the **Apache License 2.0** — see [LICENSE](LICENSE). Base `facebook/ijepa_vith14_1k` and MedGemma (`medgemma-2-E4B-it` / `medgemma-1.5-4b-it`) weights remain subject to their respective upstream model licenses and Google's Health AI Developer Foundations (HAI-DEF) terms of use.

> **Medical Disclaimer:** MedJEPA is an open-source research and educational prototype. It is **not** a certified medical device and must not be used for clinical diagnosis or patient management.
