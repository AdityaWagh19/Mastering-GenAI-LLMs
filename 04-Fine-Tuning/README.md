# 04 — Fine-Tuning: LoRA vs. QLoRA Instruction-Tuning Ablation

A parameter-efficient fine-tuning (PEFT) benchmark comparing an **untuned base model**, **16-bit LoRA**, and **4-bit NF4 QLoRA** on human-written instructions across 8 task categories.
Evaluated on [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (15,011 human-authored instruction-response pairs, CC-BY-SA-3.0).
**Headline Result:** *Pending execution — run `walkthrough.ipynb` to populate validation perplexity, ROUGE-L, trainable parameter %, peak VRAM, and training time in `outputs/metrics.json`.*

## 1. Dataset Card

| Field | Details |
| :--- | :--- |
| **Source** | Hugging Face Datasets: [`databricks/databricks-dolly-15k`](https://huggingface.co/datasets/databricks/databricks-dolly-15k) |
| **Split Sizes** | 15,011 total rows → stratified 85/15 train/eval split across 8 categories (capped cleanly by `FAST_DEV_RUN`) |
| **Modality / Domain** | Human-written English instructions spanning QA, summarization, classification, extraction, and brainstorming |
| **Ground-Truth Labels** | Human-authored target `response` text conditioned on `instruction` and optional `context` |
| **Key Challenges** | Variable response lengths, mixed open-ended vs. extractive tasks, catastrophic forgetting risk, and quantization noise under 4-bit NF4 |

## 2. Theoretical Foundations

### 2.0 Overview

**Supervised Fine-Tuning (SFT)** adapts a pretrained causal LM to follow instructions by minimizing cross-entropy loss on target response tokens. While **full fine-tuning** updates every parameter (requiring 12–16 bytes/param in FP16/AdamW states—easily 60+ GB for a 7B model), **Parameter-Efficient Fine-Tuning (PEFT)** freezes the base weights and learns a tiny low-rank adapter, cutting memory dramatically while preserving general capabilities.

### 2.1 Full Fine-Tuning vs. LoRA (Low-Rank Adaptation)

- **How it works:** LoRA assumes weight updates during task adaptation have low intrinsic rank. For a frozen pretrained weight matrix $W_0 \in \mathbb{R}^{d \times k}$, LoRA learns two small matrices $B \in \mathbb{R}^{d \times r}$ (zero-initialized) and $A \in \mathbb{R}^{r \times k}$ (Gaussian-initialized) with $r \ll \min(d, k)$:
  $$h = W_0 x + \frac{\alpha}{r} B A x$$
  Here **rank $r$** controls adapter capacity and **$\alpha$** sets the scaling multiplier ($\alpha / r$).
- **Advantages:** Trains <1–2% of parameters, eliminates optimizer state memory for $W_0$, and merges cleanly into $W = W_0 + \frac{\alpha}{r}BA$ with **zero extra inference latency**.
- **Disadvantages:** Slightly lower ceiling than full fine-tuning on massive distribution shifts (e.g., teaching a wholly new language).
- **When to use:** Default choice for domain adaptation, tone/format tuning, and multi-tenant adapter hot-swapping.

### 2.2 QLoRA: 4-Bit NF4, Double Quantization & Paged Optimizers

- **How it works:** QLoRA freezes $W_0$ in **4-bit NormalFloat (NF4)**—an information-theoretically optimal quantile format for normally distributed weights—while keeping LoRA adapters and matmul compute in BF16/FP16. It adds two key innovations:
  1. **Double Quantization:** Quantizes the quantization scaling constants themselves, saving ~0.37 bits per parameter.
  2. **Paged Optimizers:** Uses CUDA unified memory to offload optimizer states to CPU RAM during memory spikes, preventing OOM crashes.
- **Advantages:** Enables fine-tuning 7B–70B models on single consumer GPUs or free Colab T4s with near-FP16 task quality.
- **Disadvantages:** Modest training-step slowdown from on-the-fly dequantization; requires CUDA + `bitsandbytes` (Linux/Colab; auto-skipped on Windows CPU).
- **When to use:** Whenever VRAM is constrained or scaling past 3B–7B parameters.

### 2.3 Related Syllabus Concept: Alignment via RLHF & DPO

- **RLHF (PPO):** Trains a separate Reward Model on human preference pairs, then optimizes the policy with Proximal Policy Optimization + KL penalty against the reference SFT model. Powerful, but complex and unstable.
- **DPO (Direct Preference Optimization):** Eliminates the reward model by optimizing a closed-form binary cross-entropy loss directly on `(prompt, chosen, rejected)` triplets:
  $$\mathcal{L}_{\text{DPO}} = -\mathbb{E}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right]$$
  Preferred in practice for stability and simplicity after SFT.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["Dolly-15k\n(15,011 rows)"] --> B["Stratified 85/15 Split\nAcross 8 Categories"]
    B --> C["Instruction Template\nFormatting"]
    C --> D["Base Model Eval\n(Untuned Baseline)"]
    C --> E["LoRA (r=16, alpha=32)\nSFTTrainer"]
    C --> F["QLoRA (4-bit NF4)\nCUDA / bitsandbytes"]
    D --> G["PPL / ROUGE-L / VRAM\noutputs/02_eval.png"]
    E --> G
    F --> G
```

## 4. Inputs & Outputs

| Configuration | Input | Output | Key Metric(s) | Role in Study |
| :--- | :--- | :--- | :--- | :--- |
| Base (`Qwen2.5-1.5B-Instruct`) | Formatted val prompts | Zero-shot predictions | Val PPL, ROUGE-L, VRAM | Untuned baseline |
| LoRA (`r=16, alpha=32`) | Formatted train split | Saved PEFT adapter + eval | Val PPL, ROUGE-L, trainable %, VRAM, time | Standard precision PEFT |
| QLoRA (4-bit NF4, `r=16`) | Formatted train split | Saved 4-bit adapter + eval | Val PPL, ROUGE-L, trainable %, VRAM, time | Memory-efficient PEFT (CUDA) |

**Key Design Choices:**
- **Targeting `q_proj, k_proj, v_proj, o_proj`:** Standard lightweight attention adapter config; can be expanded to MLP (`gate_proj`, `up_proj`, `down_proj`) for higher capacity.
- **Stratified split across Dolly's 8 categories:** Prevents imbalanced evaluation dominated by open QA.
- **Graceful `HAS_BNB` guard:** Keeps the notebook cleanly executable on local Windows/CPU while unlocking full QLoRA automatically on Linux/Colab CUDA.

## 5. Complexity, Latency, VRAM & Assumptions

- **Trainable Parameter Cost:** For rank $r$ on a matrix $d \times k$, LoRA stores only $r(d + k)$ trainable weights instead of $dk$—typically ~0.2%–1% of total parameters.
- **VRAM Trade-offs:** Rough weight footprint for a 1.5B model: ~6.0 GB (FP32 CPU), ~3.0 GB (FP16/BF16 LoRA), ~1.1 GB (4-bit NF4 QLoRA).
- **Compute & Latency:** Adapter merge yields zero inference overhead; training throughput on free T4 favors FP16/BF16 LoRA for small models, while QLoRA unlocks much larger models (7B–14B+).
- **Failure Assumptions:** Short 1-epoch dev runs validate pipeline mechanics and loss trend rather than peak benchmark quality; aggressive LR or many epochs risk **catastrophic forgetting**.

## 6. Experimental Results & Diagnostic Visualizations

> **Status:** Not yet executed. Run `walkthrough.ipynb` (ideally on CUDA/Colab for QLoRA) and populate exact numbers from `outputs/metrics.json`.

| Model | Val Perplexity | ROUGE-L | Trainable (%) | Peak VRAM (GB) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base (Untuned) | *pending* | *pending* | 0.0% | *pending* | 0.0 |
| LoRA (`r=16`) | *pending* | *pending* | *pending* | *pending* | *pending* |
| QLoRA (4-bit NF4) | *pending* | *pending* | *pending* | *pending* | *pending* |

### Why Did X Happen?

*To be populated after executing `walkthrough.ipynb` — compare VRAM savings vs. quantization noise between LoRA and QLoRA, and inspect perplexity/ROUGE-L deltas over the untuned base model.*

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `outputs/01_eda.png` | Verify Dolly category balance and instruction/response word lengths. | Long tails inform `MAX_SEQ_LEN=384` truncation trade-offs. | *Pending run* |
| `outputs/02_eval.png` | Side-by-side comparison of perplexity, ROUGE-L, and peak GPU VRAM. | Lower PPL, higher ROUGE-L, and lower VRAM mark the Pareto-optimal adapter config. | *Pending run* |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `r` (8, 16, 32, 64), `lora_alpha` (typically `2 * r`), `lora_dropout` (0.05–0.1), `learning_rate` (`1e-4` to `3e-4` for LoRA—higher than full FT), `MAX_SEQ_LEN`, `NUM_EPOCHS` (1–3).
- **Mitigating Catastrophic Forgetting:** Freeze base weights via LoRA, mix general instruction data into narrow domain sets, and track held-out benchmarks—not just training loss.
- **Safety & Adapter Hygiene:** Do not commit adapter weights >50 MB to Git (ignored via `.gitignore`); evaluate fine-tuned models for safety regressions before deployment.
- **Next Steps:** Expand `target_modules` to MLP layers, add a **DPO** alignment stage on preference pairs, and benchmark merged vs. hot-swapped adapter serving in vLLM.

## 8. Interview / Viva Q&A

### Project-Specific Questions

- **Q: Why is `lora_alpha` always discussed alongside rank `r`?**
  **A:** LoRA scales updates by $\alpha / r$. Fixing $\alpha$ or tuning both together stabilizes effective update magnitude when sweeping adapter ranks.
- **Q: Why does QLoRA remain safe to run inside this notebook on Windows CPU?**
  **A:** `requirements.txt` scopes `bitsandbytes` with a Linux platform marker, and Step 2 checks `HAS_BNB` before executing the QLoRA cell so CPU runs skip cleanly.

### General Topic Interview Questions

- **Q: How does LoRA reduce VRAM and achieve zero inference latency overhead?**
  **A:** It freezes $W_0$ (no gradients/optimizer states for base weights) and learns only low-rank matrices $A, B$. At deployment, merging $W = W_0 + (\alpha/r)BA$ leaves architecture and FLOPs unchanged.
- **Q: What is NF4 in QLoRA, and why does it beat standard INT4?**
  **A:** NF4 (NormalFloat4) places quantization bins at equal-probability quantiles of a standard normal distribution, matching pretrained neural weight distributions with lower rounding error.
- **Q: How does DPO differ from traditional RLHF (PPO)?**
  **A:** DPO skips training a separate reward model and unstable PPO rollouts, optimizing human preferences directly via a simple cross-entropy loss on `(prompt, chosen, rejected)` triplets.
- **Q: When should you choose Fine-Tuning over RAG?**
  **A:** Use **RAG** for dynamic, private, verifiable facts needing citations; use **Fine-Tuning** to adapt tone, output format/schema, specialized reasoning style, or compact domain behavior.
- **Q: How do you prevent catastrophic forgetting during fine-tuning?**
  **A:** Freeze base weights via PEFT/LoRA, mix general instruction data into narrow domain datasets, use conservative learning rates, and monitor held-out general benchmarks alongside task loss.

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
      <td rowspan="3">Fine-Tuning Paradigms</td>
      <td>Full Fine-Tuning</td>
      <td>Updates all base model weights and optimizer states; highest memory cost and forgetting risk.</td>
    </tr>
    <tr>
      <td>LoRA (PEFT)</td>
      <td>Freezes W₀ and trains low-rank adapter matrices B·A scaled by α / r; merges with zero latency.</td>
    </tr>
    <tr>
      <td>QLoRA</td>
      <td>Combines 4-bit NF4 base weights, double quantization, and paged optimizers with BF16/FP16 LoRA.</td>
    </tr>
    <tr>
      <td rowspan="2">Quantization Mechanics</td>
      <td>NF4 (NormalFloat4)</td>
      <td>Quantile-based 4-bit data type optimal for normally distributed neural network weights.</td>
    </tr>
    <tr>
      <td>Double Quantization</td>
      <td>Quantizes the quantization scaling constants themselves to save ~0.37 bits/parameter.</td>
    </tr>
    <tr>
      <td rowspan="2">Preference Alignment</td>
      <td>RLHF (PPO)</td>
      <td>Trains a separate reward model and optimizes the policy with PPO + KL regularization.</td>
    </tr>
    <tr>
      <td>DPO</td>
      <td>Direct Preference Optimization using closed-form cross-entropy loss on chosen/rejected pairs.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

```bash
cd 04-Fine-Tuning
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

- **Local vs. Colab:** Runs cleanly locally (Base + LoRA) and automatically enables 4-bit QLoRA on Linux/Colab CUDA with `bitsandbytes`.
- **Expected artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json` (plus gitignored adapter weights in `outputs/adapters/`).
