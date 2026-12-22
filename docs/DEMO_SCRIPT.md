# MedJEPA — 2-Minute Demo Video Script

**Target length:** `~1:50` (strictly under 2:00)  
**Resolution:** `1920×1080`, 30 fps, monochrome PACS workstation UI  
**Tone:** Calm, clinical, privacy-first — focused on medical value and 100% local execution.

---

## Shot-by-Shot Walkthrough

### `0:00 – 0:12` | Intro: Clinical Problem & Local Privacy
- **Visual:** Clean monochrome title card showing the 2-stage local clinical workflow (`Degraded Medical Scan → Stage 1: Fine-tuned I-JEPA → Stage 2: MedGemma 2 → Structured Radiology Report`).
- **Voiceover:**
  > "Meet MedJEPA — a completely local, privacy-preserving clinical imaging assistant designed to restore degraded medical scans and support structured radiological review."

### `0:12 – 0:26` | Monochrome Clinical PACS Workstation
- **Visual:** Full-screen view of MedJEPA at `http://127.0.0.1:5173`. Show the 3-column monochrome reading-room layout: left study rail (MRI, X-Ray, CT presets + upload), center scan viewport, right radiology report pane, and quiet research-use disclaimer at the bottom.
- **Voiceover:**
  > "In low-dose, portable, or resource-limited clinics, MRI, X-ray, and CT scans are often degraded by acquisition noise and motion artifacts — yet strict patient privacy regulations prevent uploading raw scans to external cloud services. MedJEPA keeps every scan strictly local."

### `0:26 – 0:50` | Live 2-Stage Local Restoration & Analysis
- **Visual:** Select **Brain MRI / Rician Denoising Demo** (`level = 0.40`, `Compare before / after` ON) and click **Analyze Scan**. Show the clean transition through Stage 1 (restoring scan) and Stage 2 (generating report).
- **Voiceover:**
  > "Here, we select a Brain MRI scan degraded by Rician noise and click Analyze Scan. First, our fine-tuned I-JEPA restoration model removes acquisition noise while preserving delicate anatomical boundaries. Next, MedGemma 2 analyzes both the original degraded scan and the restored scan locally."

### `0:50 – 1:12` | Interactive Split Comparator & 3-Up Verification
- **Visual:** Smoothly drag the monochrome `1px` white split line back and forth across the Brain MRI (highlighting the jump in clarity and the understated footer `PSNR 21.2 → 34.6 dB · SSIM 0.34 → 0.95`). Switch briefly to **3-Up** (Clean Ref / Noisy Input / Restored) and back to **Split**.
- **Voiceover:**
  > "Within seconds, the interactive monochrome split view reveals clear recovery of cortical folds and ventricular margins — improving image fidelity by over 13 decibels while keeping fine structures intact. In 3-up view, clinicians can verify the reference, degraded input, and restored scan side by side."

### `1:12 – 1:30` | Structured MedGemma 2 Before vs After Clinical Report
- **Visual:** Focus on the right **Radiology Report** pane. Switch between **Original** and **Side-by-Side** tabs, highlighting the shift from *"overall image quality is poor due to significant noise and low contrast"* to *"relatively clear, with discernible anatomical features"* and the **Comparison** summary at top.
- **Voiceover:**
  > "On the right, MedGemma 2 generates a structured radiology report and compares the degraded baseline against the restored scan side by side — moving from poor, noise-obscured visibility to clear anatomical observations, accompanied by a research-use disclaimer."

### `1:30 – 1:52` | Verified Medical Impact & Open Source Outro
- **Visual:** Clean monochrome benchmark summary card showing:
  - **238,597-Scan Unified Test:** `33.21 dB` average PSNR (`+11.55 dB`), `0.9006` SSIM across Brain MRI, Chest X-Ray, and Multi-Plane CT
  - **Clean & Naturally Noisy Raw Scans:** `~49 dB / 0.999 SSIM` on clean inputs; `−65.3%` real noise on naturally noisy ROCOv2 Brain MRI and `−49.7%` on Chest CT
  - **Zero-Shot ROCOv2 Clinical Validation:** `−57%` fewer noise-limited MedGemma 2 reports (`14/18 → 6/18`), `100%` valid structured JSON
  - `github.com/kitteket2/medjepa` · Apache 2.0 · Research prototype only
- **Voiceover:**
  > "Trained across 238 thousand Brain MRI, Chest X-Ray, and multi-plane CT scans, MedJEPA improves image quality across modalities, leaves clean scans virtually untouched at 49 decibels, and cuts noise-limited MedGemma reports by 57 percent on unseen clinical cases from ROCOv2 — all running 100 percent locally under Apache 2.0."
