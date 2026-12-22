# MedJEPA

> **100% local, privacy-preserving medical imaging pipeline combining a fine-tuned I-JEPA restorer with MedGemma 2 E4B to denoise degraded MRI, X-ray, and CT scans and generate structured clinical vision insights on a single 8 GB consumer GPU.**

[![License](https://img.shields.io/badge/License-Apache_2.0-111111?style=flat-square&labelColor=262626)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v1.0.0-111111?style=flat-square&labelColor=262626)](https://github.com/kitteket2/medjepa/releases/tag/v1.0.0)
[![Hardware](https://img.shields.io/badge/GPU-RTX_3070_8GB-111111?style=flat-square&labelColor=262626)](#measured-benchmarks-rtx-3070-laptop-8-gb-vram)
[![Stage 1](https://img.shields.io/badge/Stage_1-I--JEPA_ViT--H%2F14_%2B_LoRA-111111?style=flat-square&labelColor=262626)](#architecture)
[![Stage 2](https://img.shields.io/badge/Stage_2-MedGemma_2_E4B_Q4__K__M-111111?style=flat-square&labelColor=262626)](#architecture)

> **Medical Disclaimer:** MedJEPA is an open-source research and educational prototype. It is **NOT** a certified medical device and must not be used for clinical diagnosis or patient management.

**Contents:** [Overview](#overview) · [Quick Start (Step-by-Step)](#quick-start-step-by-step) · [How to Use the App](#how-to-use-the-app) · [Configuration](#configuration) · [Troubleshooting](#troubleshooting) · [Architecture](#architecture) · [Measured Benchmarks](#measured-benchmarks-rtx-3070-laptop-8-gb-vram) · [Training, Evaluation & Tests](#training-evaluation--tests) · [HTTP API Contract](#http-api-contract) · [Repository Structure](#repository-structure)

---

## Overview

Clinical scans acquired in low-dose, portable, or resource-constrained settings often suffer from modality-specific noise and motion artifacts, while patient-privacy rules (HIPAA/GDPR) prevent sending raw scans to external cloud APIs. **MedJEPA** runs completely offline on a single **8 GB VRAM consumer GPU**:

1. **Stage 1 — Semantic Medical Restoration (`ml/enhancer.py`):** Fine-tuned `facebook/ijepa_vith14_1k` (`bfloat16` + LoRA `r=8, alpha=16` on ViT blocks `28..31`, merged at inference via `merge_and_unload()`) + multi-scale `ResidualUNetDecoder` (`restored = clamp(noisy + residual)`), trained with `L1 + 0.5 * (1 - SSIM) + 0.1 * JEPA latent consistency loss` (strict FP32 Wang et al. 2004 SSIM) on a **238,597-scan unified multi-source dataset** to suppress Rician (Brain MRI), Poisson-Gaussian (Chest X-Ray), and low-dose Poisson-Gaussian + motion blur (multi-plane CT) noise while preserving anatomical edges.
2. **Strict Sequential VRAM Handover (`backend/orchestrator.py`):** Serialized via `asyncio.Lock` with shielded worker threads. After Stage 1, the I-JEPA model reference is dropped and freed (`gc.collect()` + `torch.cuda.synchronize()` + `torch.cuda.empty_cache()` + `torch.cuda.ipc_collect()`) so Stage 1 and Stage 2 **never** share GPU memory simultaneously.
3. **Stage 2 — Local Clinical Vision Analysis (`backend/llama_client.py`):** Launches `llama-server` (`llama.cpp` CUDA) on demand with **MedGemma 2 E4B** (`Q4_K_M` + `mmproj`, `--reasoning off`), produces a structured clinical report, and optionally compares **Before (noisy)** vs **After (I-JEPA restored)** analyses before stopping the server to release VRAM.

![MedJEPA Architecture & Verified Benchmarks](docs/assets/architecture_infographic.svg)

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

- **Stage 1 weights (`ml/checkpoints/ijepa_med_restorer.pt`, 23.44 MiB)** are **already included** in this repository (and mirrored in [Release v1.0.0](https://github.com/kitteket2/medjepa/releases/tag/v1.0.0)). On your **first** analysis run, Hugging Face will automatically cache the frozen `facebook/ijepa_vith14_1k` backbone (~2.5 GiB) into `~/.cache/huggingface`.
- **Stage 2 weights (MedGemma 2 E4B `Q4_K_M` + `mmproj`):** run the resumable download script (verifies file size and `GGUF` magic headers):
  ```bash
  bash scripts/download_medgemma.sh
  ```
  This saves `medgemma-2-E4B-it-Q4_K_M.gguf` (~5.26 GiB) and `mmproj-medgemma-2-E4B-it-Q8_0.gguf` (~534 MiB) into `models/medgemma/`.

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

MedJEPA ships with a **strict monochrome clinical PACS workstation** (inspired by OHIF / Horos / Sectra reading-room viewers) so the screen stays focused on the scan and structured radiology report, while GPU/VRAM/timing telemetry is logged cleanly to the backend terminal (`uvicorn` stdout).

![MedJEPA Monochrome Clinical Workstation](docs/assets/ui_workstation.png)

1. Open [http://127.0.0.1:5173](http://127.0.0.1:5173).
2. In the left study rail, choose one of the **6 bundled presets** across **MRI**, **X-Ray**, and **CT** (or drop your own PNG/JPEG/BMP/WEBP/TIFF scan up to 15 MiB).
3. Adjust **Synthetic noise** (`0.00` to `1.00`, defaulting to the selected preset's level such as `0.40` for `mri_sample_1`; API default `0.35`) to evaluate restoration with ground-truth PSNR/SSIM, or toggle **Synthetic noise** OFF to restore a naturally noisy uploaded scan directly.
4. Keep **Compare before / after** enabled to contrast MedGemma 2's report on the original vs I-JEPA restored scan.
5. Click **Analyze Scan** (~11–20 seconds total on RTX 3070 after first-run backbone cache):
   - Drag the center monochrome **Split** comparator (or switch to **Reference** / **3-Up** / **Nearest**) to inspect fine anatomical details.
   - Read the structured **Radiology Report** on the right (**Restored** / **Original** / **Side-by-Side** tabs).
   - Inspect full per-stage timings and 5-stage 8 GB VRAM handover telemetry directly in the backend terminal log.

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
| `MEDGEMMA_MODEL_NAME` | `medgemma-2-E4B-it-Q4_K_M` | Override model display name reported in API responses |
| `DEMO_SAMPLES_DIR` | `demo_samples` | Directory containing `manifest.json` and preset PNG scans |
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
| `/api/health` returns `"status": "degraded"` | Check GPU availability (`gpu_available`), `ijepa_checkpoint_ready`, `medgemma_weights_ready`, and `LLAMA_SERVER_BIN`. Run `bash scripts/download_medgemma.sh` if MedGemma weights are missing, or verify `IJEPA_CHECKPOINT` and `LLAMA_SERVER_BIN` exist. |
| `llama-server` not found (`503 MODEL_NOT_READY`) | Install `llama.cpp` with CUDA (Step 1) and set `LLAMA_SERVER_BIN=/full/path/to/llama-server` in `.env`. |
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
- **Compact Checkpoint:** `ml/checkpoints/ijepa_med_restorer.pt` stores only the trainable LoRA + decoder state dicts (**23.44 MiB**), with ImageNet normalization metadata (`normalization="imagenet"`) and LoRA merged into the backbone at load time (`merge_and_unload()`).

### Stage 2: Local Clinical Vision Analysis (MedGemma 2)
- **Runtime:** `llama-server` (`llama.cpp` CUDA) launched per request as an isolated process group (`start_new_session=True`), terminated cleanly with `SIGTERM` → `SIGKILL` in `finally:` blocks.
- **Gemma 4 Reasoning Guard:** `medgemma-2-E4B-it` uses `model_type: gemma4`; `--reasoning off` disables verbose thinking blocks, and `backend/prompts.py` strips any residual thought/fence tokens before parsing the structured JSON report.
- **OOM & Variant Resilience:** If `llama-server` hits CUDA OOM with `--mmproj` on GPU, `LlamaServerClient` automatically retries once with `--no-mmproj-offload`. Setting `MEDGEMMA_VARIANT=1.5` (or `auto` when only 1.5 weights exist) falls back to `medgemma-1.5-4b-it-Q4_K_M`.

---

## Measured Benchmarks (RTX 3070 Laptop, 8 GB VRAM)

All benchmarks below were measured on an **NVIDIA GeForce RTX 3070 Laptop GPU (8192 MiB VRAM)**, **AMD Ryzen 5 5600**, **15 GiB RAM**, Arch Linux.

### 1. Offline Multi-Modality Restoration (`ml/checkpoints/eval_metrics.json`)

Trained on the unified **238,597-scan multi-source dataset** (`ml/data/unified/`: genuine Brain MRI `Alzheimer_MRI + BrainTumorMRI` [9,618 train / 1,069 val / 2,310 test, SHA-256 deduplicated], Chest X-Ray `PneumoniaMNIST + ChestMNIST` [83,176 / 11,743 / 23,057], multi-plane Abdominal CT `OrganAMNIST + OrganCMNIST + OrganSMNIST` [61,468 / 11,335 / 34,821]) and evaluated via `ml/eval.py` on held-out test splits (`n = 150` images per modality across noise levels `0.25`, `0.40`, `0.60`; Wang et al. 2004 Gaussian-11 SSIM; checkpoint size `23.44 MiB`):

| Modality (Datasets) | Noise Type | Noise Level | PSNR Noisy → Enhanced (Gain) | SSIM Noisy → Enhanced (Gain) |
|---|---|---:|---|---|
| **Brain MRI** (`Alzheimer_MRI + BrainTumorMRI`) | Rician | `0.25` | `25.67 → 35.17 dB` (**+9.50 dB**) | `0.5127 → 0.9294` (**+0.4166**) |
| **Brain MRI** (`Alzheimer_MRI + BrainTumorMRI`) | Rician | `0.40` | `21.54 → 32.71 dB` (**+11.18 dB**) | `0.3975 → 0.9008` (**+0.5033**) |
| **Brain MRI** (`Alzheimer_MRI + BrainTumorMRI`) | Rician | `0.60` | `18.00 → 30.43 dB` (**+12.43 dB**) | `0.2975 → 0.8677` (**+0.5702**) |
| **Brain MRI Overall** | Rician | `all` | `21.74 → 32.77 dB` (**+11.04 dB**) | `0.4026 → 0.8993` (**+0.4967**) |
| **Chest X-Ray** (`PneumoniaMNIST + ChestMNIST`) | Poisson + Gaussian | `0.25` | `23.48 → 35.37 dB` (**+11.89 dB**) | `0.3615 → 0.9240` (**+0.5625**) |
| **Chest X-Ray** (`PneumoniaMNIST + ChestMNIST`) | Poisson + Gaussian | `0.40` | `20.70 → 33.89 dB` (**+13.19 dB**) | `0.2485 → 0.9044` (**+0.6559**) |
| **Chest X-Ray** (`PneumoniaMNIST + ChestMNIST`) | Poisson + Gaussian | `0.60` | `18.33 → 32.46 dB` (**+14.13 dB**) | `0.1700 → 0.8796` (**+0.7096**) |
| **Chest X-Ray Overall** | Poisson + Gaussian | `all` | `20.84 → 33.91 dB` (**+13.07 dB**) | `0.2600 → 0.9027` (**+0.6427**) |
| **Abdominal CT** (`OrganA + OrganC + OrganS`) | Poisson + Gaussian + Motion | `0.25` | `25.19 → 34.99 dB` (**+9.80 dB**) | `0.5260 → 0.9352` (**+0.4092**) |
| **Abdominal CT** (`OrganA + OrganC + OrganS`) | Poisson + Gaussian + Motion | `0.40` | `22.28 → 32.86 dB` (**+10.58 dB**) | `0.3793 → 0.9012` (**+0.5219**) |
| **Abdominal CT** (`OrganA + OrganC + OrganS`) | Poisson + Gaussian + Motion | `0.60` | `19.78 → 31.00 dB` (**+11.22 dB**) | `0.2660 → 0.8633` (**+0.5972**) |
| **Abdominal CT Overall** | Poisson + Gaussian + Motion | `all` | `22.42 → 32.95 dB` (**+10.54 dB**) | `0.3904 → 0.8999` (**+0.5094**) |
| **Grand Mean (Macro Avg)** | All Modalities | `all` | `21.66 → 33.21 dB` (**+11.55 dB**) | `0.3510 → 0.9006` (**+0.5496**) |

### 2. End-to-End Real-GPU Pipeline Telemetry (`scripts/e2e_verify.py`)

Full sequential run (`Stage 1 I-JEPA → Unload → Stage 2 MedGemma 2 E4B Q4_K_M with compare_noisy=true → Stop`) at `noise_level=0.40`:

| Modality | Preset | PSNR Noisy → Enhanced | SSIM Noisy → Enhanced | Latency S1 / S2 / Total | VRAM Base / Peak S1 / After S1 / Peak S2 / After S2 | Status |
|---|---|---|---|---|---|---|
| **Brain MRI** | `mri_sample_1` | `21.18 → 34.53 dB` (`+13.35`) | `0.341 → 0.946` (`+0.605`) | `2.68s / 14.31s / 20.12s` | `487 / 2033 / 675 / 4894 / 675 MiB` | **PASS** |
| **Chest X-Ray** | `xray_sample_1` | `22.89 → 33.86 dB` (`+10.97`) | `0.340 → 0.919` (`+0.579`) | `3.30s / 10.12s / 13.51s` | `675 / 2111 / 675 / 4894 / 659 MiB` | **PASS** |
| **Abdominal CT** | `ct_sample_1` | `23.34 → 31.59 dB` (`+8.25`) | `0.483 → 0.924` (`+0.441`) | `1.18s / 9.91s / 11.19s` | `659 / 2095 / 659 / 4878 / 659 MiB` | **PASS** |

- **Peak VRAM:** `2111 MiB` (~2.06 GiB) in Stage 1 and `4894 MiB` (~4.78 GiB) in Stage 2 — leaving **> 3.2 GiB headroom** inside 8192 MiB with zero OOMs.
- **Clean Handover:** Post-Stage-1 and Post-Stage-2 VRAM both return to desktop baseline (`659–675 MiB`).

### 3. Out-of-Distribution Clinical Benchmark on ROCOv2 (`ml/checkpoints/rocov2_clinical_benchmark.json`)

Evaluated zero-shot via `scripts/benchmark_rocov2.py` on **18 real PubMed Central clinical scans** (`eltorio/ROCOv2-radiology`, `test` split: 6 MRI, 6 X-Ray, 6 CT; `noise_level=0.45`, `seed=2026`, zero training overlap), comparing **MedGemma 2 E4B** reports on noisy inputs vs I-JEPA enhanced outputs against ground-truth PMC radiology captions. Strictly sequential VRAM telemetry: `Baseline 506 MiB` → `Stage 1 Peak 2134 MiB` (18 scans in `6.05s`) → `Post-S1 Unload 698 MiB` → `Stage 2 Peak 4918 MiB` (36 multimodal calls in `127.29s`) → `Post-S2 Stop 694 MiB`.

| Modality (`n`) | OOD PSNR (dB) | OOD SSIM (Wang04) | Clinical Term Recall | ROUGE-1 / ROUGE-L F1 | Noise/Quality-Limited Reports | Valid JSON |
|---|---:|---:|---:|---:|---:|---:|
| **MRI (`6`)** | `21.05 → 26.11` (**+5.06**) | `0.3639 → 0.5945` (**+0.2306**) | `0.189 → 0.129` (`-0.061`) | `0.055 → 0.046` / `0.043 → 0.033` | **`6/6 (100%) → 1/6 (16.7%)`** | `100% → 100%` |
| **X-Ray (`6`)** | `21.33 → 26.68` (**+5.36**) | `0.3154 → 0.5789` (**+0.2635**) | **`0.148 → 0.156` (+0.008)** | `0.057 → 0.046` / `0.057 → 0.041` | **`6/6 (100%) → 4/6 (66.7%)`** | `100% → 100%` |
| **CT (`6`)** | `22.30 → 24.10` (**+1.80**) | `0.4735 → 0.6304` (**+0.1569**) | `0.196 → 0.178` (`-0.018`) | **`0.063 → 0.066` / `0.063 → 0.066`** | **`2/6 (33.3%) → 1/6 (16.7%)`** | `100% → 100%` |
| **Overall (`18`)** | **`21.56 → 25.63` (+4.07)** | **`0.3843 → 0.6012` (+0.2170)** | `0.178 → 0.154` (`-0.024`) | `0.058 → 0.053` / `0.054 → 0.046` | **`14/18 (77.8%) → 6/18 (33.3%)`** | **`100% → 100%`** |

- **Honest Interpretation:** Even on unseen PMC anatomies outside Stage 1's training domains (pelvic/hip X-rays, ankle/extremity CTs, diverse clinical MRI sequences), I-JEPA delivers **+4.07 dB PSNR** / **+0.2170 SSIM** and cuts MedGemma's severe-noise/degraded-quality limitation flags by **57%** (`14/18 → 6/18`; `6/6 → 1/6` on MRI) with **100% (36/36)** valid structured JSON. Lexical caption overlap (`Term Recall` / `ROUGE`) remains roughly flat because PMC captions include patient-history, post-operative, and subspecialty terms not inferable from a single uncontexted `224×224` slice, and noisy-scan reports often emit broader hedged differentials.

<details>
<summary>Representative ROCOv2 Side-by-Side Qualitative Examples (MRI, X-Ray, CT)</summary>

1. **MRI (`ROCOv2_2023_test_000321`, PSNR `19.78 → 31.21 dB` [+11.43], SSIM `0.1937 → 0.7022` [+0.5085]):**
   - *ROCOv2 Ground Truth:* *"Hyperintense areas are seen in the pons and both middle cerebellar peduncles (RT > LT) on FLAIR images..."*
   - *Noisy MedGemma (`Quality-Limited = True`, `TermRec = 0.00`):* *"low-resolution, noisy MRI scan, likely of the head or brain region. Visible structures are indistinct due to significant noise and low contrast."*
   - *Enhanced MedGemma (`Quality-Limited = False`, `TermRec = 0.07`):* *"cross-sectional view of the head, likely a T2-weighted or similar MRI sequence. The central structure appears to be the brainstem or a portion of the cerebellum, with surrounding soft tissues visible."* (`"exhibiting relatively low noise levels"`)
2. **X-Ray (`ROCOv2_2023_test_001416`, PSNR `22.37 → 23.47 dB` [+1.11], SSIM `0.3486 → 0.4067` [+0.0581]):**
   - *ROCOv2 Ground Truth:* *"Plain radiograph at 3 years after surgery shows no signs of bone absorption or implant loosening."*
   - *Noisy MedGemma (`Quality-Limited = True`):* *"overall image quality is poor due to significant noise and low contrast, making detailed anatomical assessment challenging."*
   - *Enhanced MedGemma (`Quality-Limited = False`):* *"frontal view of the pelvic region, including the hip joints and lower lumbar spine... relatively clean with minimal noise... Contrast is sufficient to delineate major bony structures."*
3. **CT (`ROCOv2_2023_test_001298`, PSNR `22.20 → 23.63 dB` [+1.43], SSIM `0.5392 → 0.5369`):**
   - *ROCOv2 Ground Truth:* *"Immediate postreduction coronal CT image showing realignment of the ankle and subtalar joints with fracturing of the posterolateral fibula."*
   - *Noisy MedGemma (`Quality-Limited = True`, `TermRec = 0.182`):* *"cross-sectional view of the lower leg... overall image quality is poor due to significant noise and low contrast."*
   - *Enhanced MedGemma (`Quality-Limited = False`, `TermRec = 0.364`):* *"coronal view of the lower extremities, focusing on the ankle and foot region. The structures appear relatively clear... adequate for basic anatomical identification, with minimal visible noise."*
</details>

### 4. Real-World Raw-Input Checks (`apply_synthetic_noise=false`, `noise_level=0.0`)

Verified directly on the RTX 3070 with zero synthetic noise injected:
- **Clean-Scan Identity Preservation:** Passing clean Brain MRI, Chest X-Ray, and Abdominal CT test scans yields **PSNR 48.43–49.75 dB** and **SSIM 0.9985–0.9991** (`mean |Δ| = 0.0011–0.0016`), confirming I-JEPA does not blur clean scans or hallucinate artifacts.
- **Naturally Noisy Clinical ROCOv2 Scans (Zero Synthetic Noise):** Running the noisiest raw PubMed Central scans from `ROCOv2` (`test` split) directly through the pipeline reduces blind Immerkaer noise estimates by **65.3%** on Brain MRI (`ROCOv2_2023_test_000685`, `σ: 0.0234 → 0.0081`) and **49.7%** on Chest CT with lobar pneumonia (`ROCOv2_2023_test_000370`, `σ: 0.0326 → 0.0164`), shifting MedGemma 2's image quality assessment from *"high levels of noise, low contrast, poor edge sharpness"* to *"relatively clean with minimal visible noise"* while keeping anatomical edges crisp.

---

## Training, Evaluation & Tests

Pre-trained weights (`ml/checkpoints/ijepa_med_restorer.pt`) and demo presets (`demo_samples/`) are already committed. To retrain, re-evaluate, or run the full verification suite:

```bash
# Prepare unified 238,597-scan multi-source dataset (Brain MRI + Chest X-Ray + multi-plane CT)
.venv/bin/python -m ml.dataset --prepare

# Retrain I-JEPA (bf16 + LoRA + channels_last + fused AdamW) + ResidualUNetDecoder (~26 min on RTX 3070, ~3.77 GiB peak VRAM)
.venv/bin/python -m ml.train --epochs 12 --samples-per-modality 1000 --val-samples-per-modality 150 --batch-size 8 --grad-accum 2 --num-workers 4 --precision bf16 --channels-last --fused-optim --max-minutes 26

# Evaluate held-out unified test splits and regenerate ml/checkpoints/eval_metrics.json
.venv/bin/python -m ml.eval --checkpoint ml/checkpoints/ijepa_med_restorer.pt --samples-per-modality 150 --batch-size 16

# Unit & mocked API/orchestrator tests (59 tests, no GPU required)
.venv/bin/pytest tests/ -m "not gpu_e2e" -v

# Frontend TypeScript check & production build
cd frontend && npx tsc --noEmit && npm run build && cd ..

# Standalone real-GPU E2E verification across MRI, X-Ray, and CT
.venv/bin/python scripts/e2e_verify.py

# Real-GPU E2E pytest check
.venv/bin/pytest tests/test_e2e_gpu.py -v

# Out-of-distribution ROCOv2 clinical benchmark (18 PMC scans, 36 MedGemma 2 calls)
.venv/bin/python scripts/benchmark_rocov2.py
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
├── demo_samples/               # 6 Brain MRI, Chest X-Ray & CT 224x224 presets + manifest.json
├── docs/
│   ├── assets/
│   │   ├── architecture_infographic.svg  # Monochrome architecture & benchmark infographic
│   │   ├── ui_workstation.png            # Monochrome 3-column PACS workstation screenshot
│   │   └── ui_side_by_side.png           # Side-by-side MedGemma 2 comparison screenshot
│   ├── DEMO_SCRIPT.md          # 2-minute demo video walkthrough script
│   └── DEVPOST.md              # GenHacks Devpost submission text
├── ml/
│   ├── checkpoints/
│   │   ├── ijepa_med_restorer.pt   # Fine-tuned LoRA + decoder weights (23.44 MiB)
│   │   ├── eval_metrics.json       # Multi-modality PSNR/SSIM benchmark results
│   │   └── rocov2_clinical_benchmark.json # OOD ROCOv2 clinical before/after benchmark
│   ├── dataset.py              # Balanced unified 238,597-scan loader (Brain MRI / X-Ray / CT)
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
│   ├── benchmark_rocov2.py     # OOD ROCOv2 clinical before-vs-after benchmark
│   ├── download_medgemma.sh    # Resumable Hugging Face GGUF + mmproj downloader
│   ├── e2e_verify.py           # Real-GPU end-to-end verification & telemetry table
│   ├── export_demo_samples.py  # Exports 6 MedMNIST test samples into demo_samples/
│   └── run_dev.sh              # Starts FastAPI (:8000) + Vite (:5173)
└── tests/                      # Unit, API, orchestrator VRAM & GPU E2E tests
```

---

## License & Medical Disclaimer

This project, source code, and the fine-tuned I-JEPA adapter/decoder checkpoint (`ml/checkpoints/ijepa_med_restorer.pt`) are released under the **Apache License 2.0** — see [LICENSE](LICENSE). Upstream base weights are **not redistributed** in this repository and remain subject to their respective original licenses:
- **`facebook/ijepa_vith14_1k` (Meta AI):** downloaded directly by the user from Hugging Face under **CC-BY-NC-4.0** (non-commercial research and educational use).
- **`MedGemma 2 E4B` / `MedGemma 1.5` (Google):** downloaded locally by the user via `scripts/download_medgemma.sh` under **Google's Health AI Developer Foundations (HAI-DEF) Terms of Use**.

> **Medical Disclaimer:** MedJEPA is an open-source research and educational prototype. It is **not** a certified medical device and must not be used for clinical diagnosis or patient management.
