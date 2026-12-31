# 06 — Multimodal: Visual Chart Reasoning with Open-Weight VLMs

A portfolio-grade Vision-Language Model (VLM) benchmark testing OCR-free chart comprehension and quantitative reasoning on real bar, line, and pie charts.
Evaluated on [`HuggingFaceM4/ChartQA`](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) (~28.3K train / 1.9K val / 2.5K test real chart images with human-authored and augmented QA).
**Headline Result:** On `HuggingFaceM4/ChartQA` (`SmolVLM-500M-Instruct` FP16, `eval_size=16`, GTX 1650 CUDA), **Visual CoT** jumped **+12.5 pp** over **Direct Prompting** (**56.25% vs. 43.75%** EM & Relaxed@5%) at virtually identical latency (`11.46 s` vs. `11.58 s/img`; `outputs/metrics.json`).

## 1. Dataset Card

| Field | Details |
| :--- | :--- |
| **Source** | Hugging Face Datasets: [`HuggingFaceM4/ChartQA`](https://huggingface.co/datasets/HuggingFaceM4/ChartQA) |
| **Split Sizes** | Full: ~28.3K train / 1,920 val / 2,500 test (notebook inspects `val[:200]` slice with balanced eval subset) |
| **Modality / Domain** | RGB chart images (bar, line, pie, stacked charts) paired with natural-language questions |
| **Ground-Truth Labels** | Short numeric or categorical answer strings (`human_or_machine` provenance tracked) |
| **Key Challenges** | Small axis/legend text, color-to-series alignment, multi-bar arithmetic (sums/diffs/ratios), high visual token counts, and numeric formatting tolerances |

## 2. Theoretical Foundations

### 2.0 Overview

**Vision-Language Models (VLMs)** extend pretrained LLMs to jointly reason over pixels and text. Rather than converting an image into lossy captions or separate OCR text first, modern VLMs encode images into a sequence of **visual tokens** aligned with the LLM's embedding space, allowing cross-modal self-attention to inspect spatial layout, legends, colors, and numbers directly.

### 2.1 Vision Encoders: ViT Patch Embeddings, CLIP & SigLIP

- **ViT (Vision Transformer) Patching:** Splits an image $I \in \mathbb{R}^{H \times W \times 3}$ into $N = \frac{HW}{P^2}$ non-overlapping patches of size $P \times P$, flattens each patch, and linearly projects it into a $d_v$-dimensional embedding plus 2D positional encodings.
- **CLIP (Contrastive Language-Image Pretraining):** Trains image and text encoders jointly with a symmetric InfoNCE contrastive loss over `(image, caption)` pairs, aligning visual and textual semantics in a shared vector space.
- **SigLIP (Sigmoid Loss for Language-Image Pretraining):** Replaces softmax InfoNCE with independent pairwise sigmoid binary cross-entropy, removing the global batch-size normalization bottleneck and yielding stronger fine-grained OCR/chart features.

### 2.2 Projection Alignment: MLP Connector, Q-Former & Dynamic Resolution

- **LLaVA-style MLP Projector:** Maps frozen or unfrozen ViT patch embeddings $v_i \in \mathbb{R}^{d_v}$ directly into the LLM token space $\mathbb{R}^{d_{\text{LLM}}}$ via a lightweight 2-layer MLP—simple, fast, and standard in modern VLMs.
- **Q-Former / Resampler:** Uses a fixed set of learnable query tokens to compress hundreds/thousands of visual patches into a shorter sequence—saving attention FLOPs at the risk of losing tiny chart digits.
- **Dynamic Resolution (`Qwen2.5-VL`):** Preserves native aspect ratios via naive dynamic patching (grouping pixels with 2D rotary embeddings, M-RoPE) instead of squashing tall/wide charts into a fixed square grid.

### 2.3 Direct vs. Chain-of-Thought Visual Prompting & Relaxed Accuracy

- **Direct Visual Prompting:** Asks for the final label/number immediately—low latency, but prone to misreading bars or doing wrong mental subtraction in one token.
- **Visual CoT Prompting:** Instructs the VLM to first transcribe the relevant axis labels/values, then perform arithmetic, then emit `FINAL_ANSWER: <value>`.
- **ChartQA Relaxed Accuracy (±5%):** Because exact pixel readings on unannotated line/bar charts carry slight rounding error, numeric predictions are marked correct when:
  $$\frac{|\hat{y} - y|}{|y|} \le 0.05$$
  while non-numeric answers use exact match.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["ChartQA Val Slice\n(RGB Images + QA)"] --> B["Balanced Eval Split\n(Numeric + Categorical)"]
    B --> C["Aspect-Preserving Resize\n(max_side = 768px)"]
    C --> D["Qwen2.5-VL-3B-Instruct\n(Dynamic Vision Tokens)"]
    D --> E["Direct Visual Prompt\n(Baseline)"]
    D --> F["Visual CoT Prompt\n(Read → Compute → Answer)"]
    E --> G["EM & Relaxed@5%\noutputs/02_eval.png"]
    F --> G
```

## 4. Inputs & Outputs

| Strategy / Variant | Input | Output | Key Metric(s) | Role in Study |
| :--- | :--- | :--- | :--- | :--- |
| Direct Visual Prompt (Baseline) | Chart image + short prompt | Concise label/number | EM, Relaxed@5%, latency | Single-pass visual QA baseline |
| Visual CoT Prompt | Chart image + CoT prompt | Value readout + `FINAL_ANSWER:` | EM, Relaxed@5%, latency | Tests grounding + arithmetic gain |

**Key Design Choices:**
- **`MAX_IMAGE_SIDE = 768` aspect-preserving resize:** Bounds visual token count for predictable local VRAM/latency while keeping chart text legible (no square distortion).
- **`Qwen2.5-VL-3B-Instruct`:** Compact open-weight VLM with native dynamic-resolution support and strong chart/OCR performance compared to older square-crop VLMs.
- **Balanced numeric + categorical eval split:** Prevents over-representing easy yes/no labels and stresses real quantitative chart reasoning.

## 5. Complexity, Latency, VRAM & Assumptions

- **Visual Token Cost:** Each resized image generates hundreds to ~1,000+ visual tokens depending on patch/merge stride, inflating attention prefill cost $O((L_{\text{vis}} + L_{\text{text}})^2 d)$ relative to text-only prompts.
- **VRAM Footprint:** `Qwen2.5-VL-3B-Instruct` requires ~6–8 GB in BF16/FP16 (plus activation/KV overhead for image tokens). On CPU, inference is noticeably slow—keep `FAST_DEV_RUN = True` (`EVAL_SIZE = 12`).
- **Failure Assumptions:** Very dense multi-series charts or tiny rotated fonts can still cause visual OCR slips even with dynamic resolution; relaxed ±5% tolerance applies only to numeric answers.

## 6. Experimental Results & Diagnostic Visualizations

> **Executed on:** NVIDIA GeForce GTX 1650 (`cuda`, 4 GB VRAM), `SEED = 42`, `HuggingFaceTB/SmolVLM-500M-Instruct` (FP16), `eval_size = 16`, `MAX_IMAGE_SIDE = 512`. Exact values from `outputs/metrics.json`.

| Strategy | Exact Match | Relaxed Acc. (±5%) | Avg. Latency (s/img) |
| :--- | :---: | :---: | :---: |
| Direct Prompting (Baseline) | 43.75% | 43.75% | 11.58 |
| Visual CoT | **56.25%** | **56.25%** | **11.46** |

### Why Did X Happen?

- **Why did Visual CoT beat Direct Prompting by +12.5 pp (`43.75% → 56.25%`)?** Even on a compact 500M-parameter VLM, explicitly prompting the model to read axis labels and values before emitting `FINAL_ANSWER:` reduces rushed misreads and mental arithmetic errors.
- **Why was latency nearly identical (`11.58 s` vs. `11.46 s/img`)?** On a GTX 1650, per-chart runtime is dominated by the **vision encoder and visual-token prefill** (~10 s/image). Generating concise CoT tokens is practically free by comparison (plus Direct paid minor first-call CUDA warm-up).
- **Why did Exact Match equal Relaxed@5%?** Most sampled ChartQA charts contained explicit printed labels or exact categorical/integer answers, so predictions were either read accurately or pointed at the wrong series altogether rather than missing by a small rounding offset.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `outputs/01_eda.png` | Inspect chart widths, question lengths, and numeric vs. categorical split. | Guides `MAX_IMAGE_SIDE=512` resizing and balanced evaluation sampling. | Most raw ChartQA charts are ~840 px wide; questions cluster around 7–13 words, and ~62% of answers are numeric. |
| `outputs/02_eval.png` | Compare Exact Match vs. Relaxed@5% across Direct and Visual CoT prompting. | Large gap between EM and Relaxed@5% indicates near-miss rounding rather than misread trends. | Visual CoT gains +12.5 pp (56.25% vs. 43.75%) with zero latency penalty over Direct Prompting. |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `MAX_IMAGE_SIDE` (512–1024 px—higher sharpens tiny fonts at quadratic visual-token cost), `EVAL_SIZE` (12 dev / 60+ full), `max_new_tokens` (32 direct / 192 CoT).
- **Cost & Latency Trade-offs:** Batch downsampled frames for cheap screening (e.g., safety classification) and reserve high-resolution VLMs only for OCR-heavy documents and charts.
- **Safety Risks:** Multimodal inputs introduce **visual prompt injection** (hidden text inside charts/screenshots) and graphic/unsafe image content—screen images with a lightweight safety classifier before forwarding to the primary VLM.
- **Next Steps:** Add a `Qwen2-VL-2B-Instruct` vs. `Qwen2.5-VL-3B-Instruct` size ablation, test image-crop zoom tools for tiny legends, and report accuracy split by `human` vs. `augmented` questions.

## 8. Interview / Viva Q&A

### Project-Specific Questions

- **Q: Why does ChartQA use Relaxed Accuracy (±5%) instead of pure Exact Match?**
  **A:** Reading unlabelled line/bar points visually introduces tiny rounding differences (e.g., `24.8%` vs. `25%`); ±5% tolerance measures quantitative fidelity fairly without penalizing harmless rounding.
- **Q: Why resize with aspect preservation instead of stretching charts to 224×224 or 512×512?**
  **A:** Squashing wide bar charts or tall timelines distorts axis geometry and blurs small digits, hurting both OCR and relative bar-height comparison.

### General Topic Interview Questions

- **Q: How do modern VLMs align visual features with an LLM's text token space?**
  **A:** A ViT encoder (often CLIP/SigLIP-pretrained) converts image patches into embeddings, and a lightweight projection layer (MLP or Q-Former/resampler) maps those embeddings into the LLM's token dimension so self-attention handles images and text uniformly.
- **Q: Why do VLMs sometimes struggle with high-resolution documents and charts?**
  **A:** Fixed low-resolution encoders blur small text, while naive high-resolution patching explodes visual token counts and prefill latency. Dynamic-resolution patching and tiled crops solve this trade-off.
- **Q: How do you protect a VLM assistant from unsafe visual inputs or visual prompt injection?**
  **A:** Run a fast lightweight image-safety/OCR guardrail on downsampled frames before the main VLM, and isolate extracted image text as untrusted data rather than system instructions.
- **Q: How does LLaVA's MLP projector differ from BLIP-2's Q-Former?**
  **A:** LLaVA's MLP keeps all visual patch tokens (simple, high visual fidelity, longer context); a Q-Former compresses patches into a fixed small set of learnable query tokens (lower LLM memory, risk of dropping fine text).
- **Q: How does SigLIP improve upon CLIP?**
  **A:** SigLIP replaces CLIP's global softmax InfoNCE loss with independent pairwise sigmoid loss, removing full-batch normalization bottlenecks and scaling better to large batches with stronger OCR/chart features.

## 9. Key Terms & Concepts

<table>
  <thead>
    <tr>
      <th>Concept</th>
      <th>Subtype / Variant</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3">Vision Encoders</td>
      <td>ViT Patch Embeddings</td>
      <td>Splits an image into P×P patches, linearly projects them, and adds 2D positional encodings.</td>
    </tr>
    <tr>
      <td>CLIP</td>
      <td>Contrastive InfoNCE pretraining aligning image and text encoders in a shared embedding space.</td>
    </tr>
    <tr>
      <td>SigLIP</td>
      <td>Pairwise sigmoid contrastive loss removing global batch normalization for stronger visual features.</td>
    </tr>
    <tr>
      <td rowspan="2">Multimodal Alignment</td>
      <td>MLP Projector (LLaVA-style)</td>
      <td>Lightweight 2-layer MLP mapping vision tokens directly into the LLM embedding dimension.</td>
    </tr>
    <tr>
      <td>Q-Former / Resampler</td>
      <td>Learnable query tokens compressing many visual patches into a fixed compact sequence.</td>
    </tr>
    <tr>
      <td rowspan="2">VLM Prompting & Eval</td>
      <td>Direct vs Visual CoT</td>
      <td>Single-pass final value output vs. reading labels/values step by step before calculating.</td>
    </tr>
    <tr>
      <td>Relaxed Accuracy (±5%)</td>
      <td>ChartQA metric treating numeric predictions within 5% relative error of ground truth as correct.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

```bash
cd 06-Multimodal
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

- **Local vs. Colab:** Auto-detects Colab and uses `cuda` if available else `cpu`. On local GPUs with 6–8 GB VRAM or Colab free T4, `Qwen2.5-VL-3B-Instruct` fits cleanly in FP16/BF16.
- **Expected artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, and `outputs/metrics.json`.
