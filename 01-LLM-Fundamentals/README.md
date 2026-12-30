# 01 — LLM Fundamentals: Tokenization, Embedding Geometry & Decoding Lab

A self-contained engineering lab exploring the three foundational mechanics of modern Large Language Models—**subword tokenization**, **dense embedding geometry**, and **autoregressive decoding**—on curated Wikipedia prose.
Evaluated on [`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-2-raw-v1`: ~36.7K train / 3.7K val / 4.3K test lines, ~2M tokens; scalable to `wikitext-103-raw-v1`).
**Headline Result:** On `wikitext-2-raw-v1` (CUDA, `SEED = 42`), `Qwen/Qwen2.5-0.5B` achieved a validation perplexity of **19.95**; switching from **Greedy** to **Top-p (`p=0.9`)** raised Distinct-2 diversity from **0.533 → 0.843** while cutting 3-gram repetition from **0.343 → 0.062** (see `outputs/metrics.json`).

## 1. Dataset Card

| Field | Details |
| :--- | :--- |
| **Source** | Hugging Face Datasets: [`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-2-raw-v1`) |
| **Split Sizes** | Train: 36,718 lines / Validation: 3,760 lines / Test: 4,358 lines (~2M raw tokens) |
| **Modality / Domain** | Raw encyclopedic English text (featured Wikipedia articles preserving punctuation, casing, and rare words) |
| **Ground-Truth Labels** | Self-supervised next-token targets for perplexity; article section headings (`= Title =`) used for structural grouping |
| **Key Challenges** | Mixed-length paragraphs, formatting artifacts (`= = Section = =`), rare named entities/numbers that stress subword fertility, and long-tail vocabulary tokens |

## 2. Theoretical Foundations

### 2.0 Overview

Every autoregressive Transformer language model converts raw text into discrete integer IDs (**tokenization**), maps each ID into a continuous geometric vector combined with position information (**embeddings**), and produces probability distributions over the next token step by step (**decoding**). Modeling quality and inference latency depend directly on the interaction of these three stages: a poor tokenizer fragments text and inflates attention cost, weak embeddings collapse semantic neighborhoods, and mismatched decoding turns high-probability distributions into either repetitive loops or incoherent drift.

### 2.1 Subword Tokenization: BPE vs. WordPiece vs. SentencePiece

- **How it works:**
  - **Byte-Pair Encoding (BPE)** starts with bytes/characters and iteratively merges the most frequent adjacent pair $(u, v)$ into a new token until reaching vocabulary size $|V|$. Byte-level BPE (used by GPT-2 and `cl100k_base`) guarantees zero out-of-vocabulary (OOV) symbols on any UTF-8 string.
  - **WordPiece** merges the adjacent pair that maximizes the training corpus likelihood ratio $\frac{P(uv)}{P(u)P(v)}$ rather than raw frequency, favoring statistically cohesive morphemes (used in BERT).
  - **SentencePiece** operates directly on raw Unicode streams without assuming whitespace pre-tokenization, representing spaces explicitly with `▁`. It supports both BPE and **Unigram LM** (pruning down from a large seed vocabulary by removing tokens that minimally hurt corpus log-likelihood).
- **Advantages:** Bounded vocabulary size, zero OOV failures, graceful handling of morphology, and strong compression on in-distribution text.
- **Disadvantages:** Higher **fertility** (tokens per word) on non-English scripts, arithmetic digits, and code; sensitivity to whitespace and capitalization.
- **When to use:** Byte-level BPE for general-purpose LLMs and code; SentencePiece Unigram for multilingual models needing language-agnostic whitespace handling; WordPiece for compact encoder-only NLU models.

### 2.2 Token Embeddings, Positional Encodings & RoPE

- **How it works:** Token IDs index a learned matrix $E \in \mathbb{R}^{|V| \times d}$. Because self-attention is permutation-equivariant, models inject order via:
  - **Sinusoidal / Learned Absolute Positional Embeddings** added directly to token embeddings ($h_0 = E[x_i] + P_i$).
  - **Rotary Position Embedding (RoPE)** rotates Query ($Q$) and Key ($K$) vectors in 2D subspaces by angle $m\theta_j$ proportional to token index $m$, so the inner product satisfies $\langle R_m q, R_n k \rangle = g(q, k, m - n)$—encoding *relative* distance cleanly.
  - **Sentence Embeddings** pool contextual hidden states into a normalized vector $u \in \mathbb{R}^d$, comparing meaning via cosine similarity:
    $$\cos(u, v) = \frac{u^\top v}{\|u\|_2 \|v\|_2}$$
- **Advantages:** RoPE integrates cleanly with FlashAttention, generalizes across relative offsets, and supports context extension (NTK-aware scaling / YaRN). Normalized sentence embeddings enable fast inner-product search.
- **Disadvantages:** Absolute embeddings degrade beyond training context length; isotropic pooling of raw decoder tokens produces weaker semantic clusters than contrastively trained sentence encoders.
- **When to use:** RoPE for all modern causal LLMs; contrastively trained bi-encoders (e.g., MiniLM, BGE) for retrieval and semantic clustering.

### 2.3 Autoregressive Decoding, Repetition Penalty & KV-Cache

Given logits $z \in \mathbb{R}^{|V|}$ at step $t$, **temperature** $T > 0$ rescales logits before softmax:

$$p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$

- **Greedy Decoding** picks $\arg\max_i p_i$ at every step. *Pros:* fast, deterministic. *Cons:* repetitive, generic, prone to degenerate loops. *Use:* short deterministic extraction.
- **Beam Search** tracks the top-$b$ highest log-probability partial sequences. *Pros:* higher global likelihood, useful for translation. *Cons:* $b\times$ compute/memory, still dull/repetitive on open-ended prose. *Use:* constrained sequence transduction.
- **Top-$k$ Sampling** truncates sampling to the $k$ most probable tokens. *Pros:* prevents tail gibberish. *Cons:* fixed $k$ fails when the distribution is very sharp or very flat.
- **Top-$p$ (Nucleus) Sampling** selects the smallest set $V^{(p)}$ such that $\sum_{i \in V^{(p)}} p_i \ge p$. *Pros:* adapts dynamically to entropy. *Cons:* can still loop without a repetition penalty.
- **Repetition Penalty** down-weights logits of previously generated tokens ($z_i \leftarrow z_i / \gamma$ if $z_i > 0$, else $z_i \cdot \gamma$ for $\gamma > 1$).
- **KV-Cache** stores past layer Keys and Values so step $t$ computes attention only for the new token rather than recomputing $O(t)$ prefixes—turning generation from compute-bound into **HBM memory-bandwidth bound**.
- **Perplexity** evaluates next-token predictive fit over $N$ tokens:
  $$\text{PPL} = \exp\left(-\frac{1}{N}\sum_{t=1}^{N} \log p_\theta(x_t \mid x_{<t})\right)$$

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["WikiText-2 Raw Split"] --> B["Parse Headings & Dedup"]
    B --> C["Tokenization Lab\n(cl100k vs GPT-2 vs Qwen)"]
    B --> D["MiniLM Embeddings\n& PCA / Cosine NN"]
    B --> E["Decoding Prompts\n(Validation Slice)"]
    E --> F["Greedy / Temp / Top-k /\nTop-p / Beam + PPL"]
    C --> G["outputs/02_eval.png\n& outputs/metrics.json"]
    D --> G
    F --> G
```

## 4. Inputs & Outputs

| Component / Variant | Input | Output | Key Metric(s) | Role in Study |
| :--- | :--- | :--- | :--- | :--- |
| `tiktoken (cl100k_base)` | Eval paragraphs | Token IDs & counts | Tokens/word, Chars/token | Frontier API reference tokenizer |
| `gpt2 (BPE)` | Eval paragraphs | Token IDs & counts | Tokens/word, Chars/token | Classic byte-level BPE baseline |
| `Qwen/Qwen2.5-0.5B` tokenizer | Eval paragraphs | Token IDs & counts | Tokens/word, Chars/token | Modern large-vocab LLM tokenizer |
| `all-MiniLM-L6-v2` embeddings | Corpus + query text | 384-d unit vectors, PCA coords | Cosine similarity, top-3 NN | Semantic geometry & retrieval check |
| Greedy decoding (Baseline) | 6 validation prompts | Continuations (64 tokens) | Distinct-1/2, Rep-3, latency | Deterministic lower-diversity baseline |
| Temperature (`T=0.7`, `T=1.2`) | 6 validation prompts | Sampled continuations | Distinct-1/2, Rep-3, latency | Entropy control ablation |
| Top-$k$ (`k=40, T=0.9`) | 6 validation prompts | Filtered sampled continuations | Distinct-1/2, Rep-3, latency | Fixed-cutoff truncation |
| Top-$p$ (`p=0.9, T=0.8`) | 6 validation prompts | Nucleus continuations | Distinct-1/2, Rep-3, latency | Adaptive-entropy sampling |
| Beam search (`n=4`) + PPL | 6 prompts + 1024-tok val | Beam output & val perplexity | Distinct-1/2, Rep-3, PPL | Global likelihood vs. diversity |

**Key Design Choices:**
- **WikiText-2 (`raw`) over cleaned/toy snippets:** Preserves real casing, punctuation, and rare entities so tokenizer fertility and perplexity reflect authentic text.
- **`Qwen2.5-0.5B` (with `gpt2` fallback) over 7B+ models:** Small enough to inspect decoding strategies interactively on a local CPU or modest GPU while representing modern RoPE-based decoder architectures.
- **Disjoint section/text deduplication:** Prevents exact paragraph leaks between the embedding corpus and validation queries.

## 5. Complexity, Latency, VRAM & Assumptions

- **Self-Attention Complexity:** Full prefill scales as $O(L^2 d)$ in sequence length $L$ and hidden width $d$; with KV-cache, per-token decode attention is $O(L d)$ compute and $O(2 \cdot n_{\text{layers}} \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot L \cdot \text{bytes})$ memory.
- **Model Footprint:** `Qwen2.5-0.5B` uses ~1.0 GB in FP16 (or ~2.0 GB in FP32 on CPU); `all-MiniLM-L6-v2` adds ~90 MB.
- **Latency Trade-off:** Beam search (`num_beams=4`) multiplies decoding FLOPs and KV-cache footprint by ~4× versus greedy/sampling.
- **Context Bounds & Assumptions:** Perplexity is evaluated on a truncated 1,024-token window for speed; WikiText-2 skews toward encyclopedic English, so fertility results will differ on code, JSON, or non-Latin scripts.

## 6. Experimental Results & Diagnostic Visualizations

> **Executed on:** NVIDIA GeForce GTX 1650 (`cuda`), `SEED = 42`, `FAST_DEV_RUN = True`. All values below are sourced directly from `outputs/metrics.json`.

**Validation Perplexity (`Qwen/Qwen2.5-0.5B`, 1024-token window):** `19.946`

| Tokenizer | Total Tokens | Tokens / Word (Fertility) | Chars / Token |
| :--- | :---: | :---: | :---: |
| `gpt2` (BPE) | 18,423 | **1.123** | **4.738** |
| `tiktoken` (`cl100k_base`) | 19,084 | 1.163 | 4.573 |
| `Qwen/Qwen2.5-0.5B` | 19,858 | 1.210 | 4.395 |

| Strategy | Distinct-1 | Distinct-2 | 3-Gram Rep. Rate | Latency (s) |
| :--- | :---: | :---: | :---: | :---: |
| Greedy (Baseline) | 0.336 | 0.533 | 0.343 | 46.99 |
| Temp = 0.7 | 0.466 | 0.809 | 0.043 | 22.96 |
| Temp = 1.2 | **0.603** | **0.957** | **0.000** | 23.74 |
| Top-$k$ ($k=40$) | 0.489 | 0.828 | 0.077 | 24.13 |
| Top-$p$ ($p=0.9$) | 0.476 | 0.843 | 0.062 | 25.41 |
| Beam ($n=4$, no-repeat-3) | 0.474 | 0.794 | 0.010 | 27.58 |

### Why Did X Happen?

- **Why did Greedy repeat 34.3% of 3-grams?** Always choosing $\arg\max_i p_i$ traps a small 0.5B model in high-probability local cycles. Adding stochasticity (`Temp=0.7`) immediately collapses repetition from **0.343 → 0.043** (nearly an 8× drop), and `no_repeat_ngram_size=3` in Beam search keeps it at **0.010**.
- **Why was Greedy slower (46.99s) than Sampling (~23–25s)?** In this run, Greedy was the very first generation call, paying one-time CUDA kernel warm-up overhead (`~23s`), whereas subsequent calls ran on already-warmed kernels.
- **Why did `Temp=1.2` hit Distinct-2 = 0.957 and Rep-3 = 0.000?** Flattening the logit distribution injects mass into tail tokens, maximizing n-gram novelty—but diversity alone does not guarantee factual coherence. `Top-p (p=0.9)` provides a balanced middle ground (Distinct-2 = **0.843**, Rep-3 = **0.062**).
- **Why did `gpt2` show slightly lower fertility (1.123) than `Qwen2.5-0.5B` (1.210) on WikiText-2?** WikiText-2 is heavily English Wikipedia prose with space-tokenized punctuation artifacts (` , `, ` . `). `gpt2`'s English-centric merges compress those patterns slightly tighter, whereas `Qwen2.5`'s vocabulary spends capacity on multilingual scripts, code, and individual digits (which raises token count on numbers).

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `outputs/01_eda.png` | Verify paragraph lengths, word-to-token scaling, and section skew before experiments. | Steep scatter slope means higher subword fertility; heavy right tail indicates long paragraphs. | Most paragraphs are 80–220 `cl100k` tokens with a nearly linear word-to-token relationship; *History*, *Background*, and *Reception* are the most common sections. |
| `outputs/02_eval.png` | Compare tokenizer fertility, embedding clusters (PCA), and decoding diversity vs. repetition side by side. | Lower tokens/word is denser; tighter same-section PCA clusters indicate semantic cohesion; high Distinct-2 with low Rep-3 signals balanced generation. | `gpt2` is densest on English WikiText (1.123 tok/word), PCA projections overlap across generic Wikipedia headings (*Other* dominates), and stochastic/beam decoding eliminate Greedy's 0.343 repetition spike. |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `temperature` (0.0 for deterministic extraction, 0.7–0.9 for balanced prose), `top_p` (0.85–0.95 typical), `top_k` (20–50), `no_repeat_ngram_size` / repetition penalty (1.05–1.15), `MAX_NEW_TOKENS`, and `FAST_DEV_RUN`.
- **Latency & Cost Trade-offs:** Higher fertility increases both prompt token billing and KV-cache size; beam search boosts likelihood but rarely beats well-tuned top-$p$ sampling on throughput or naturalness.
- **Safety & Limitations:** Base (non-instruct) models continue text rather than follow instructions and lack safety alignment; never expose raw base completions directly to end users.
- **Next Steps:** Add sliding-window strided perplexity across the full test split, inspect attention entropy maps, and benchmark KV-cache memory growth vs. sequence length.

## 8. Interview / Viva Q&A

### Project-Specific Questions

- **Q: Why does WikiText-2 matter for comparing `cl100k_base`, `gpt2`, and `Qwen2.5-0.5B` tokenizers?**
  **A:** It preserves real punctuation, casing, and rare encyclopedic entities, exposing vocabulary efficiency differences (fertility & chars/token) without toy-sentence bias.
- **Q: Why evaluate Distinct-2 alongside 3-gram repetition rate?**
  **A:** Perplexity measures likelihood fit on gold text, not generation quality; Distinct-2 and repetition rate directly expose greedy loops and high-temperature randomness.

### General Topic Interview Questions

- **Q: Why are subword tokenizers (BPE, WordPiece) preferred over word- or character-level tokenization?**
  **A:** Word-level suffers from huge vocabularies and OOV failures; character-level inflates sequence lengths under $O(L^2)$ attention. Subword methods keep vocabularies bounded while eliminating OOV errors.
- **Q: Why has RoPE become the default positional encoding in modern LLMs?**
  **A:** Rotating $Q$ and $K$ by position-dependent angles makes their dot product depend only on relative distance $(m - n)$, scaling cleanly with FlashAttention and context-extension methods like NTK/YaRN.
- **Q: Why is autoregressive generation with KV-cache memory-bandwidth bound rather than compute bound?**
  **A:** Each generated token only multiplies a single query vector against cached historical $K/V$ tensors, so the bottleneck shifts from FLOPs to streaming the entire KV-cache from HBM into compute cores on every step.
- **Q: How do you reduce KV-cache memory explosion in production?**
  **A:** Grouped-Query Attention (GQA) shares $K/V$ heads across query groups, KV quantization (INT8/FP8/INT4) halves or quarters footprint, and PagedAttention (vLLM) eliminates fragmentation.
- **Q: Compare Top-$k$, Top-$p$ (Nucleus), and Temperature sampling in one sentence each.**
  **A:** Temperature rescales logit sharpness before softmax; Top-$k$ truncates to the $k$ likeliest tokens; Top-$p$ keeps the smallest token set summing to probability $\ge p$, adapting dynamically to uncertainty.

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
      <td rowspan="3">Subword Tokenization</td>
      <td>BPE (Byte-Pair Encoding)</td>
      <td>Iteratively merges the most frequent adjacent byte/character pair until reaching target vocab size.</td>
    </tr>
    <tr>
      <td>WordPiece</td>
      <td>Merges pairs maximizing corpus likelihood ratio P(uv) / (P(u)P(v)); standard in BERT encoders.</td>
    </tr>
    <tr>
      <td>SentencePiece (Unigram / BPE)</td>
      <td>Treats raw Unicode as a continuous stream with explicit space markers (▁); ideal for multilingual corpora.</td>
    </tr>
    <tr>
      <td rowspan="2">Positional Encoding</td>
      <td>Absolute (Sinusoidal / Learned)</td>
      <td>Adds position vectors directly to token embeddings; degrades when extrapolating beyond trained length.</td>
    </tr>
    <tr>
      <td>RoPE (Rotary)</td>
      <td>Rotates Q and K in 2D subspaces so inner products depend solely on relative token distance (m − n).</td>
    </tr>
    <tr>
      <td rowspan="4">Decoding Strategies</td>
      <td>Greedy Decoding</td>
      <td>Selects argmax token probability at each step; deterministic but prone to repetitive loops.</td>
    </tr>
    <tr>
      <td>Beam Search</td>
      <td>Maintains top-b sequences by cumulative log-probability; higher compute and often dull prose.</td>
    </tr>
    <tr>
      <td>Top-k Sampling</td>
      <td>Samples strictly from the k highest-probability tokens to cut off noisy distribution tails.</td>
    </tr>
    <tr>
      <td>Top-p (Nucleus) Sampling</td>
      <td>Dynamically keeps the smallest token set summing to probability ≥ p, adapting to entropy.</td>
    </tr>
    <tr>
      <td rowspan="2">Inference Optimization</td>
      <td>KV-Cache</td>
      <td>Caches past layer Keys and Values so decoding computes attention only for the newest token.</td>
    </tr>
    <tr>
      <td>Perplexity (PPL)</td>
      <td>Exponentiated average negative log-likelihood per token; lower indicates better next-token fit.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

```bash
cd 01-LLM-Fundamentals
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

- **Local vs. Colab:** `walkthrough.ipynb` auto-detects `google.colab` and installs dependencies there; locally it uses your active environment and auto-selects `cuda` if available else `cpu`.
- **Fast dev mode:** Keep `FAST_DEV_RUN = True` for quick CPU checks; flip to `False` for larger WikiText-2 slices.
- **Expected artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, and `outputs/metrics.json`.
