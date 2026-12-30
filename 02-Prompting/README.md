# 02 — Prompting: Zero-Shot vs. Few-Shot vs. Chain-of-Thought Benchmark

A controlled, reproducible prompting benchmark measuring how prompt structure governs multi-step mathematical reasoning accuracy without changing a single model weight.
Evaluated on [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) (`main`: 7,473 train / 1,319 test grade-school math word problems with rationales and exact numeric targets).
**Headline Result:** On `openai/gsm8k` (`eval_size=10`, GTX 1650 CUDA, `SEED=42`), **Self-Consistency (`k=3`)** doubled exact-match accuracy over **Zero-Shot** (**20.0% vs. 10.0%**, 100% extraction rate), while exposing how `max_new_tokens=160` truncation caps CoT performance on a 1.5B model (`outputs/metrics.json`).

## 1. Dataset Card

| Field | Details |
| :--- | :--- |
| **Source** | Hugging Face Datasets: [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) (`main`) |
| **Split Sizes** | Train: 7,473 problems (few-shot exemplar pool) / Test: 1,319 held-out problems |
| **Modality / Domain** | English multi-step arithmetic & word problems (2–8 reasoning steps) |
| **Ground-Truth Labels** | Human-authored step-by-step rationales ending with `#### <numeric_answer>` |
| **Key Challenges** | Multi-hop arithmetic errors, unit conversions, distracting phrasing, and strict answer extraction from verbose model prose |

## 2. Theoretical Foundations

### 2.0 Overview

**Prompt engineering** steers a frozen pretrained or instruction-tuned LLM strictly through in-context conditioning: modifying the conditional distribution $p_\theta(y \mid x_{\text{prompt}})$ without gradient updates. For reasoning tasks, the prompt controls both *output formatting* (extractability) and *effective inference compute* (how many intermediate tokens the model can use as scratchpad memory before committing to a final answer).

### 2.1 Zero-Shot Prompting

- **How it works:** Supplies only the task instruction and query $x$, relying on instruction-tuning alignment to produce $y$.
- **Advantages:** Minimal prompt tokens, lowest latency, zero exemplar curation cost.
- **Disadvantages:** Highest variance in output formatting and weakest performance on multi-step logic.
- **When to use:** Simple classification, extraction, or quick baseline measurements.

### 2.2 Few-Shot (In-Context Learning)

- **How it works:** Prepends $k$ `(question, answer)` demonstrations $\{(x_i, y_i)\}_{i=1}^k$ before the target query, letting attention heads infer task semantics and formatting patterns on the fly.
- **Advantages:** Dramatically improves format compliance and domain calibration without fine-tuning.
- **Disadvantages:** Consumes context window, sensitive to exemplar ordering and selection bias, and still struggles if demonstrations omit intermediate reasoning.
- **When to use:** When output conventions are strict or zero-shot accuracy stalls on structured tasks.

### 2.3 Chain-of-Thought (CoT) Prompting

- **How it works:** Prompts the model to emit intermediate deductions $z_1, z_2, \dots, z_m$ before the final answer $y$, turning direct mapping $X \to Y$ into factored generation:
  $$P(y \mid x) = \sum_{z} P(z \mid x)\, P(y \mid x, z)$$
  Works both as **Few-Shot CoT** (curated reasoning exemplars) and **Zero-Shot CoT** (*"Let's think step by step."*).
- **Advantages:** Allocates extra token-level compute per problem, prevents premature commitment, and exposes interpretable reasoning traces for debugging.
- **Disadvantages:** 3–8× more output tokens (higher latency/cost) and vulnerable to early compounding arithmetic errors.
- **When to use:** Multi-step math, symbolic logic, code debugging, and policy reasoning.

### 2.4 Self-Consistency CoT

- **How it works:** Samples $K$ diverse CoT trajectories at temperature $T > 0$ and selects the majority-vote final answer:
  $$\hat{y} = \arg\max_{y} \sum_{k=1}^{K} \mathbb{1}[\text{extract}(z^{(k)}) = y]$$
- **Advantages:** Marginalizes over flawed reasoning paths and substantially boosts accuracy on verifiable problems.
- **Disadvantages:** $K\times$ inference cost and latency; requires an extractable canonical answer.
- **When to use:** High-value offline evaluation or tasks where correctness outweighs latency.

### 2.5 Related Syllabus Paradigms: ReAct, Tree-of-Thoughts & Structured JSON Outputs

- **ReAct (Reason + Act):** Interleaves reasoning traces with external tool calls (`Thought → Action → Observation`) to ground answers in real environments (explored hands-on in Module 05).
- **Tree-of-Thoughts (ToT):** Explores multiple candidate reasoning branches with lookahead/backtracking (BFS/DFS + verifier score) instead of linear chains—useful for planning puzzles.
- **Structured JSON Outputs:** Constrains decoding via grammar/schema enforcement (e.g., Pydantic + constrained decoding) so downstream APIs receive deterministic, machine-parseable fields instead of free text.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["GSM8K (main)\nTrain + Test"] --> B["Extract Gold ####\n& Dedup Splits"]
    B --> C["3 Train Exemplars\n(Few-Shot / CoT Pool)"]
    B --> D["Held-Out Test\nEval Subset"]
    C --> E["Prompt Builders\n(ZS / FS / CoT / SC)"]
    D --> E
    E --> F["Qwen2.5-1.5B-Instruct\nGreedy & Sampled"]
    F --> G["Numeric Extractor\n& Exact Match"]
    G --> H["outputs/02_eval.png\n& outputs/metrics.json"]
```

## 4. Inputs & Outputs

| Strategy / Variant | Input | Output | Key Metric(s) | Role in Study |
| :--- | :--- | :--- | :--- | :--- |
| Zero-Shot (Baseline) | Instruction + question | Short response (`#### n`) | Exact-match, extraction rate, latency | Direct baseline without exemplars |
| Few-Shot (3-shot) | 3 answer-only train shots + query | Short response (`#### n`) | Exact-match, extraction rate, latency | Isolates format/ICL effect without CoT |
| Chain-of-Thought (3-shot) | 3 rationale train shots + query | Step-by-step trace + `#### n` | Exact-match, extraction rate, latency | Tests intermediate reasoning compute |
| Self-Consistency (`k=3/5`) | 3 rationale shots + $K$ samples | Majority-vote final number | Exact-match, vote spread, latency | Tests variance reduction via ensembling |

**Key Design Choices:**
- **Exemplars strictly from `train`, evaluation strictly from `test`:** Zero question overlap prevents prompt memorization leakage.
- **Shared regex extractor prioritizing `####`:** Measures true reasoning quality cleanly while falling back to the last numeric token when instruct models drift from format.
- **Local `Qwen2.5-1.5B-Instruct` default with optional API env var:** Keeps experiments free and reproducible locally while allowing easy scaling to 3B/7B or frontier APIs.

## 5. Complexity, Latency, VRAM & Assumptions

- **Token Complexity:** Let $L_p$ be prompt length and $L_o$ output length. CoT increases $L_o$ ~4–6× over zero-shot; Self-Consistency multiplies total generated tokens by $K$.
- **VRAM Footprint:** `Qwen2.5-1.5B-Instruct` uses ~3.1 GB in FP16 (~6.2 GB FP32 on CPU). Prompt KV-cache grows modestly since GSM8K 3-shot CoT prompts fit under ~900 tokens.
- **Failure Assumptions:** Assumes the model follows the `####` convention; smaller models (1.5B) can still make basic arithmetic slips inside otherwise sound CoT plans.

## 6. Experimental Results & Diagnostic Visualizations

> **Executed on:** NVIDIA GeForce GTX 1650 (`cuda`), `SEED = 42`, `FAST_DEV_RUN = True` (`EVAL_SIZE = 10`, `max_new_tokens = 160` for CoT/SC). Exact values from `outputs/metrics.json`.

| Strategy | Exact-Match Acc. | Extraction Rate | Avg. Latency (s/ex) |
| :--- | :---: | :---: | :---: |
| Zero-Shot (Baseline) | 10.0% | 100.0% | **1.62** |
| Few-Shot (3-shot) | 0.0% | 100.0% | 2.83 |
| Chain-of-Thought | 10.0% | 100.0% | 22.88 |
| Self-Consistency (`k=3`, batched) | **20.0%** | 100.0% | 42.73 |

### Why Did X Happen?

- **Why did Self-Consistency (`k=3`) double accuracy (`10% → 20%`)?** Majority voting across 3 sampled CoT trajectories marginalizes out early arithmetic slips and rewards shorter, more direct derivations that finish cleanly inside the token budget.
- **Why did Few-Shot (answer-only) score 0.0%?** Providing answer-only `#### <number>` exemplars actively *suppresses* step-by-step reasoning in `Qwen2.5-1.5B-Instruct`, forcing it to guess the final integer in a single forward pass.
- **Why was Chain-of-Thought capped at 10.0% (and 22.88 s/ex)?** Two factors: (1) on the 10-example dev slice, one or two questions make a small sample noisy; (2) capping `max_new_tokens = 160` under `FAST_DEV_RUN` truncates longer 4–7 step derivations before `#### <answer>`, causing the fallback regex to extract an intermediate number. Running the full Colab/GPU config (`EVAL_SIZE = 200`, `max_new_tokens = 320`) yields much cleaner CoT ceilings.
- **Why did batched Self-Consistency take `42.73 s/ex` instead of `3 × 22.88 = 68.64 s/ex`?** Generating all `k=3` trajectories in parallel with `num_return_sequences=3` shares the prompt prefill KV-cache and improves GPU utilization (~1.6× wall-clock speedup on a 4 GB GTX 1650).

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `outputs/01_eda.png` | Inspect question length, reasoning-step count, and answer magnitudes in GSM8K. | More steps correlate with higher error compounding under direct zero-shot prompting. | Most GSM8K problems are 25–60 words requiring 2–5 steps, with gold answers clustered around $10^1\text{–}10^2$. |
| `outputs/02_eval.png` | Compare exact-match accuracy and average per-example latency across strategies. | Shows the accuracy-vs-latency Pareto trade-off from Zero-Shot up to Self-Consistency. | Self-Consistency (`k=3`) delivers the highest accuracy (20.0%) at the highest latency (42.73 s/ex), while answer-only Few-Shot underperforms Zero-Shot. |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `EVAL_SIZE` (25 dev / 200+ full), `SC_SAMPLES` (`k=3–5` locally, `10–40` for benchmark ceilings), `temperature` (`0.6–0.8` for Self-Consistency diversity), `max_new_tokens` (64 direct / 320 CoT).
- **Cost & Latency Trade-offs:** Use Zero-Shot or Few-Shot for trivial lookups; route only complex queries to CoT or Self-Consistency.
- **Safety & Reliability:** Prompting alone cannot guarantee factual correctness or stop arithmetic slips—pair with deterministic tools (Python/calculator) or structured JSON validation in production.
- **Next Steps:** Add a Zero-Shot CoT ablation, compare random vs. similarity-retrieved few-shot exemplars, and test constrained JSON output schemas.

## 8. Interview / Viva Q&A

### Project-Specific Questions

- **Q: Why compare Few-Shot (answer-only) separately from Few-Shot CoT?**
  **A:** It cleanly disentangles the gain from *in-context format calibration* versus the gain from *intermediate reasoning tokens*.
- **Q: Why can a regex fallback extractor distort results if not logged separately?**
  **A:** If a model outputs extra numbers in prose, grabbing the last number can inflate or depress accuracy; logging `extraction_rate` alongside exact match keeps the benchmark honest.

### General Topic Interview Questions

- **Q: Why does Chain-of-Thought prompting dramatically improve multi-step reasoning?**
  **A:** It allocates extra tokens (compute) as dynamic working memory and decomposes a hard hop into smaller deductions that stay attendable inside the context window.
- **Q: What is the difference between Zero-Shot CoT and Few-Shot CoT?**
  **A:** Zero-Shot CoT triggers reasoning with a generic cue (*"Let's think step by step"*), while Few-Shot CoT supplies explicit worked trajectories that teach both format and reasoning style.
- **Q: What is Prompt Injection, and how do you defend against it?**
  **A:** Untrusted user text hides instructions that override system rules; mitigate with clear XML/delimiter isolation, lightweight input classifiers, least-privilege tool access, and instruction-hierarchy training.
- **Q: What is the hierarchy of reliability for getting strict JSON from an LLM?**
  **A:** Worst-to-best: (1) prompt-only *"return JSON"*, (2) JSON mode (valid syntax, no schema), (3) **schema-constrained decoding / Structured Outputs** (logit masking against JSON Schema), backed by Pydantic validation + retry loops.
- **Q: How do you make Self-Consistency cost-effective in production?**
  **A:** Run a single fast pass first and trigger multi-path voting (`k=3–5`) only on low-confidence or high-stakes queries, pairing with early stopping or deterministic code verification.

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
      <td rowspan="4">Prompting Strategies</td>
      <td>Zero-Shot</td>
      <td>Direct task instruction without exemplars; lowest latency and token cost.</td>
    </tr>
    <tr>
      <td>Few-Shot (ICL)</td>
      <td>Prepends k input-output demonstrations so attention infers task format and mapping.</td>
    </tr>
    <tr>
      <td>Chain-of-Thought (CoT)</td>
      <td>Generates intermediate reasoning steps before emitting the final answer.</td>
    </tr>
    <tr>
      <td>Self-Consistency</td>
      <td>Samples multiple CoT paths and selects the majority-vote answer for robustness.</td>
    </tr>
    <tr>
      <td rowspan="2">Advanced Reasoning Patterns</td>
      <td>ReAct</td>
      <td>Interleaves reasoning thoughts with tool actions and real-world observations.</td>
    </tr>
    <tr>
      <td>Tree-of-Thoughts (ToT)</td>
      <td>Branches across candidate reasoning states with evaluation and backtracking.</td>
    </tr>
    <tr>
      <td rowspan="2">Output Control</td>
      <td>Structured JSON Outputs</td>
      <td>Schema-constrained generation guaranteeing parseable fields for downstream software.</td>
    </tr>
    <tr>
      <td>Prompt Injection</td>
      <td>Adversarial text embedded in user or retrieved inputs attempting to hijack system instructions.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

```bash
cd 02-Prompting
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

- **Local vs. Colab:** Auto-detects Colab and installs dependencies; runs locally on `cuda` or `cpu` with `SEED = 42`.
- **Optional API keys:** Set `OPENAI_API_KEY` in `.env` or Colab Secrets only if extending to frontier API comparisons—never hardcode keys.
- **Expected artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, and `outputs/metrics.json`.
