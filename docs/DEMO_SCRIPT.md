# MedJEPA — 2-Minute Demo Video Script (`0:00–2:00`)

**Target Runtime:** 2:00 (120 seconds)  
**Resolution / Layout:** 1080p screen capture of `http://127.0.0.1:5173` (dark medical UI) with terminal/benchmark overlays at start and end.  
**Pre-flight before recording:**
1. Start the local stack with `bash scripts/run_dev.sh`.
2. Open `http://127.0.0.1:5173` in a clean browser window; confirm the header bar shows `Pipeline Idle`, `NVIDIA GeForce RTX 3070 Laptop GPU`, `I-JEPA Ready`, and `medgemma-2-E4B-it-Q4_K_M Ready`.

---

### `0:00 – 0:20` | Hook: Local Privacy + The 8 GB VRAM Challenge
- **Visual:** Full-screen view of MedJEPA at `http://127.0.0.1:5173`. Hover briefly over the top amber **Research Prototype Only** disclaimer banner and the **HeaderBar** showing `8 GB VRAM Sequential` and live `NVIDIA GeForce RTX 3070 Laptop GPU` telemetry (`~0.65 / 8.0 GiB`).
- **Spoken Narration:**
  > "Low-dose medical scans—like portable X-rays, abdominal CTs, or brain MRIs—are noisy, but sending patient scans to cloud AI violates strict privacy rules. We built **MedJEPA**: a 100% local, offline pipeline that restores degraded scans with a fine-tuned **I-JEPA ViT-H/14** model and analyzes them with **MedGemma 2 E4B** (Effective 4B active, 7.5B total parameters)—all on a single 8-gigabyte RTX 3070 laptop GPU. Because a Vision Transformer and a 7.5-billion-parameter multimodal LLM can't fit in 8 gigabytes at once, MedJEPA orchestrates them **strictly sequentially** with full GPU memory unloading in between."

---

### `0:20 – 0:45` | Selecting Modality, Presets & Synthetic Noise
- **Visual:**
  1. In the left **ControlPanel**, click through the three modality buttons (`MRI`, `X-Ray`, `CT`) to highlight the modality-specific noise tags (`Rician magnitude noise`, `Poisson shot + Gaussian`, `Low-dose Poisson + motion`), then select **`Brain MRI / Rician Denoising Demo`** (`mri_sample_1`).
  2. Point cursor briefly at the **Or Upload Custom Scan** dropzone (`PNG, JPEG, BMP, WEBP, TIFF • Max 15 MB`).
  3. Confirm **Synthetic Noise Injection** is ON with **Degradation Intensity** at `0.40` (preset default for `mri_sample_1`).
  4. Ensure **Compare Noisy vs Enhanced Report** is toggled ON, and optionally type `"Assess cortical and ventricular margin clarity"` into **Optional Clinical Context**.
- **Spoken Narration:**
  > "In the dark clinical UI, we can drag and drop any scan or pick from our bundled Brain MRI, Chest X-Ray, and Abdominal CT presets. Let's select this brain MRI scan with realistic Rician magnitude noise at intensity `0.40`. We also enable **Compare Noisy vs Enhanced Report** so MedGemma 2 evaluates both the degraded scan and the restored output side by side."

---

### `0:45 – 1:15` | Live Sequential Execution & VRAM Handover
- **Visual:**
  1. Click the cyan-emerald **`Run Pipeline`** button.
  2. Keep the camera on the **HeaderBar** status pill and the **Sequential 8 GB VRAM Execution** progress card as it transitions live:
     - `Stage 1: I-JEPA Restoring & Unloading GPU...` (~2.6s; VRAM rises to ~2.1 GiB, then drops back to ~670 MiB).
     - `Stage 2: MedGemma 2 Analyzing via llama-server...` (~12s; `/usr/bin/llama-server` spins up with Q4_K_M + mmproj at ~4.9 GiB, runs inference, and shuts down cleanly).
  3. Once results land, zoom in on **Restoration Metrics & 8 GB VRAM Telemetry** (`MetricsPanel`): highlight representative live metrics for `mri_sample_1` at `0.40` (exact values vary slightly per stochastic noise draw) — e.g., **PSNR** (`21.18 → 34.53 dB`, `+13.35 dB`), **SSIM** (`0.341 → 0.946`, `+0.605`), and the **VRAM Handover Telemetry** bars (`Baseline 487 MiB` → `Stage 1 Peak 2033 MiB` → `Post-S1 Unload 675 MiB` → `Stage 2 Peak 4894 MiB` → `Post-S2 Unload 675 MiB`).
- **Spoken Narration:**
  > "When we click **Run Pipeline**, Stage 1 loads our `bf16` I-JEPA backbone with merged LoRA weights and a Residual UNet decoder—peaking at just `2.0` gigabytes—restores the scan in under 100 milliseconds of inference, and completely unloads back down to `675` megabytes. Only then does Stage 2 launch local `llama-server` with MedGemma 2 E4B Q4_K_M, peaking at `4.9` gigabytes—well under our 8-gigabyte ceiling—and cleanly releasing the GPU again when finished. On this Brain MRI scan, PSNR jumps by over **+13 dB** and SSIM climbs from **0.341 to 0.946**."

---

### `1:15 – 1:40` | Interactive Before/After Slider & MedGemma 2 Comparison Mode
- **Visual:**
  1. In **Interactive Before / After Inspector** (`BeforeAfterSlider`), drag the cyan split handle left and right across the `224×224` scan (`Noisy Input (rician, 0.40)` vs `I-JEPA Enhanced`), click **`Clean Ref vs Enhanced`**, and briefly click **`3-Up`** to show Reference Clean, Noisy Input, and I-JEPA Enhanced side by side.
  2. Scroll down to **MedGemma 2 Clinical Vision Report** (`ClinicalReportView`). Highlight the **`Before vs After Diagnostic Impact Summary`** callout, then click **`Side-by-Side`** to contrast **Noisy Baseline Report** (`Before I-JEPA`) against **Enhanced Scan Report** (`After I-JEPA`).
- **Spoken Narration:**
  > "Using the interactive Before/After slider and 3-Up gallery, you can see Rician grain eliminated while tissue boundaries stay crisp—thanks to our L1, SSIM, and JEPA latent consistency loss. Below, MedGemma 2's structured report compares the noisy baseline against the enhanced scan side by side, showing clearer image quality assessment and sharper anatomical observations after I-JEPA restoration."

---

### `1:40 – 2:00` | Multi-Modality Benchmarks & Disclaimer Close
- **Visual:** Briefly switch to a clean terminal / slide overlay showing the measured RTX 3070 benchmark table (`Brain MRI +11.04 dB / +0.4967 SSIM`, `Chest X-Ray +13.07 dB / +0.6427 SSIM`, `Abdominal CT +10.54 dB / +0.5094 SSIM`, Grand Mean `+11.55 dB / +0.5496 SSIM`; plus zero-shot **ROCOv2** PMC clinical benchmark: `+4.07 dB / +0.217 SSIM`, cutting MedGemma noise-limitation flags by `57%` from `14/18 → 6/18`) and repo URL `github.com/kitteket2/medjepa`, then return to the UI footer showing the **Research Prototype Only** Medical Disclaimer banner.
- **Spoken Narration:**
  > "Trained on 238,000 multi-source Brain MRI, Chest X-Ray, and Abdominal CT scans and evaluated across 450 held-out test scans, MedJEPA delivers a grand-mean gain of **+11.55 dB PSNR** and **+0.550 SSIM**—reaching `0.90` SSIM across all three modalities—and on zero-shot PubMed Central ROCOv2 clinical scans it cuts MedGemma's noise-limited reports by **57%**, all under `4.9` gigabytes peak VRAM. MedJEPA is an open-source Apache 2.0 research prototype—not a certified medical device. Everything runs locally on your machine. Thanks for watching!"
