# 03 — RAG: Hybrid Retrieval, Reranking & IR Evaluation on SciFact

An end-to-end Retrieval-Augmented Generation (RAG) benchmark on scientific literature that evaluates every retrieval stage—**Dense (FAISS)**, **BM25**, **Hybrid (RRF)**, and **Cross-Encoder Reranking**—with real Information Retrieval metrics rather than vibes.
Evaluated on [`BeIR/scifact`](https://huggingface.co/datasets/BeIR/scifact) (`corpus`: 5,183 scientific abstracts + `scifact-qrels` test relevance judgments).
**Headline Result:** On `BeIR/scifact` (100 eval queries, 8,854 chunks, GTX 1650 CUDA), **Hybrid (RRF)** beat every single-stage retriever across all 4 IR metrics (**Recall@10 = 0.9433**, **MRR@10 = 0.7890**, **NDCG@10 = 0.8214**; see `outputs/metrics.json`).

## 1. Dataset Card

| Field | Details |
| :--- | :--- |
| **Source** | Hugging Face Datasets: [`BeIR/scifact`](https://huggingface.co/datasets/BeIR/scifact) + [`BeIR/scifact-qrels`](https://huggingface.co/datasets/BeIR/scifact-qrels) |
| **Split Sizes** | Corpus: 5,183 scientific abstracts / Queries: 1,109 claims / Test qrels: gold doc-level relevance pairs |
| **Modality / Domain** | Biomedical & scientific research abstracts paired with factual verification claims |
| **Ground-Truth Labels** | Binary relevance judgments linking each claim to supporting/refuting abstract IDs |
| **Key Challenges** | Dense domain terminology (acronyms, gene/drug names) where pure vectors miss exact tokens, abstract chunk boundaries, and multi-document evidence synthesis |

## 2. Theoretical Foundations

### 2.0 Overview

**Retrieval-Augmented Generation (RAG)** decouples a system's *knowledge store* (external searchable corpus) from its *reasoning engine* (parametric LLM). Instead of memorizing static facts in weights, RAG retrieves relevant passages at query time and injects them into the prompt—enabling fresh updates, verifiable citations, and reduced hallucination. Retrieval quality strictly upper-bounds generation quality: if the right document is never retrieved, the LLM cannot cite it.

### 2.1 Chunking Strategies: Fixed vs. Recursive vs. Semantic

- **Fixed-Size Overlapping Chunking:** Slices text into windows of $W$ tokens/words with stride $W - O$. *Pros:* simple, predictable vector sizing. *Cons:* can split sentences or tables mid-thought.
- **Recursive Character/Sentence Chunking:** Splits hierarchically on paragraphs → sentences → words while respecting a maximum length. *Pros:* preserves natural prose boundaries. *Cons:* variable chunk lengths.
- **Semantic Chunking:** Splits where adjacent sentence embedding cosine similarity drops below a percentile threshold. *Pros:* keeps topically coherent blocks together. *Cons:* extra embedding compute at ingestion time.

### 2.2 Sparse Lexical Retrieval (BM25)

- **How it works:** Scores query $Q$ against document $D$ using term frequency saturation and length normalization:
  $$\text{BM25}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot \frac{f(t, D)(k_1 + 1)}{f(t, D) + k_1\left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
- **Advantages:** Exact-match precision on acronyms, IDs, biomedical names, and rare jargon; zero GPU needed.
- **Disadvantages:** Fails on synonymy and paraphrased queries (vocabulary mismatch).
- **When to use:** Technical docs, legal/medical corpora, or paired with dense retrieval in hybrid search.

### 2.3 Dense Retrieval (Bi-Encoder + FAISS)

- **How it works:** Independently encodes queries $e_q = f(Q)$ and chunks $e_d = f(D)$ into normalized vectors; retrieves top-$k$ via Maximum Inner Product Search (MIPS) in FAISS.
- **Advantages:** Captures semantic meaning, paraphrases, and conceptual similarity; sub-millisecond ANN lookup at scale.
- **Disadvantages:** Can under-weight rare exact identifiers and degrade out-of-domain without fine-tuning.
- **When to use:** Natural-language semantic search and broad candidate recall.

### 2.4 Hybrid Retrieval via Reciprocal Rank Fusion (RRF)

- **How it works:** Combines ranked lists $R_i$ from dense and sparse retrievers using rank positions rather than incompatible raw score scales:
  $$\text{RRF}(d) = \sum_{i} \frac{1}{k + \text{rank}_i(d)}, \quad k = 60$$
- **Advantages:** Parameter-light, robust to score-scale mismatches, consistently lifts Recall@K over either retriever alone.
- **Disadvantages:** Slightly higher retrieval latency (must run two indices and fuse).
- **When to use:** Default baseline for almost all production RAG systems.

### 2.5 Cross-Encoder Reranking & Lost-in-the-Middle

- **Bi-Encoder vs. Cross-Encoder:** A bi-encoder embeds query and document separately (fast, reusable, $O(N)$ indexing). A **cross-encoder** concatenates `[CLS] query [SEP] doc [SEP]` and runs full joint cross-attention across both texts—far more accurate for fine-grained relevance, but too slow to scan the whole corpus. Standard two-stage architecture: retrieve top-25–50 with Hybrid RRF, then rerank down to top-3–5 with a cross-encoder (`BAAI/bge-reranker-base`).
- **Context Window & Lost-in-the-Middle:** LLMs pay disproportionate attention to the *beginning* and *end* of long contexts while ignoring middle passages. Reranking shrinks context bloat and puts the highest-signal evidence at the edges.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["SciFact Corpus\n(5,183 Abstracts)"] --> B["Overlapping Chunker\n(180w / 40w overlap)"]
    B --> C["BM25 Lexical Index"]
    B --> D["BGE-small + FAISS\nDense Index"]
    Q["SciFact Claims"] --> C
    Q --> D
    C --> E["Hybrid RRF Fusion\n(k=60, top-25)"]
    D --> E
    E --> F["BGE-Reranker-Base\n(Cross-Encoder, top-5)"]
    F --> G["Qwen2.5-1.5B-Instruct\nGrounded Citation"]
    F --> H["IR Eval: R@K / MRR / NDCG\noutputs/02_eval.png"]
```

## 4. Inputs & Outputs

| Pipeline Stage / Variant | Input | Output | Key Metric(s) | Role in Study |
| :--- | :--- | :--- | :--- | :--- |
| Dense (FAISS, Baseline) | Embedded query | Top-25 parent doc IDs | R@5, R@10, MRR@10, NDCG@10 | Pure semantic retrieval baseline |
| BM25 (Sparse) | Tokenized claim | Top-25 parent doc IDs | R@5, R@10, MRR@10, NDCG@10 | Lexical exact-match baseline |
| Hybrid (RRF, `k=60`) | Dense + BM25 rankings | Fused top-25 doc IDs | R@5, R@10, MRR@10, NDCG@10 | Combines semantic & lexical recall |
| Hybrid + Cross-Encoder | Query + top-25 docs | Reranked top-5 doc IDs | R@5, R@10, MRR@10, NDCG@10 | High-precision second-stage ranking |
| Grounded Generation | Claim + top-5 abstracts | Cited assessment | Qualitative faithfulness check | End-to-end RAG synthesis |

**Key Design Choices:**
- **Overlapping 180-word chunks (40-word overlap) collapsed back to parent `doc_id`:** Mirrors production chunking while evaluating fairly against SciFact's document-level qrels.
- **`BAAI/bge-small-en-v1.5` + `bge-reranker-base`:** Strong open-weight retrieval/reranking pair that runs comfortably on local CPU or consumer GPU.
- **RRF (`k=60`) over weighted linear score blend:** Avoids brittle tuning between unbounded BM25 scores and bounded cosine similarities.

## 5. Complexity, Latency, VRAM & Assumptions

- **Index Size:** ~5.2K abstracts yield ~6K–8K chunks; 384-d float32 FAISS flat index occupies only ~10–12 MB in RAM.
- **Query Complexity:** BM25 is $O(|Q| \cdot \text{postings})$; exact FAISS search is $O(N_{\text{chunks}} \cdot d)$; cross-encoder reranking is $O(K_{\text{cand}} \cdot L^2 d)$ per query—hence capping $K_{\text{cand}} = 25$.
- **VRAM Footprint:** `bge-small` (~130 MB) + `bge-reranker-base` (~1.1 GB) + optional `Qwen2.5-1.5B` (~3.1 GB FP16).
- **Assumptions:** Binary document-level relevance treats all supporting abstracts equally; real enterprise RAG must also handle access control (ACLs), document staleness, and tables/PDFs.

## 6. Experimental Results & Diagnostic Visualizations

> **Executed on:** NVIDIA GeForce GTX 1650 (`cuda`), `SEED = 42`, `eval_queries = 100`, `num_chunks = 8,854`. Exact values from `outputs/metrics.json`.

| Method | Recall@5 | Recall@10 | MRR@10 | NDCG@10 |
| :--- | :---: | :---: | :---: | :---: |
| Dense (FAISS, Baseline) | 0.8742 | 0.9267 | 0.7649 | 0.8033 |
| BM25 (Sparse) | 0.8258 | 0.8633 | 0.7301 | 0.7574 |
| Hybrid (RRF, `k=60`) | **0.8783** | **0.9433** | **0.7890** | **0.8214** |
| Hybrid + Reranker (`bge-reranker-base`) | 0.8458 | 0.9042 | 0.7797 | 0.8043 |

### Why Did X Happen?

- **Why did Hybrid (RRF) outperform both Dense and BM25 on every metric?** Dense (`bge-small`) excelled at paraphrased claims (R@10 = `0.9267`), while BM25 caught exact biomedical terms that embeddings smoothed over (`0.8633`). Fusing both rank lists via scale-free RRF lifted Recall@10 to **`0.9433`** (+1.66% over Dense, +8.00% over BM25) and NDCG@10 to **`0.8214`**.
- **Why did the Cross-Encoder reranker (`0.8043` NDCG@10) slightly trail Hybrid RRF (`0.8214`)?** Two pipeline factors: (1) candidate abstracts were truncated to `[:1200]` characters before reranking, occasionally clipping the key finding/conclusion sentence at the end of an abstract; (2) reranking full parent abstracts with a general-domain cross-encoder can occasionally demote exact-match biomedical hits already ranked highly by RRF. Reranking the *best-matching chunk* (instead of truncated parent text) or using a biomedical reranker typically recovers that gain.
- **Why is evaluating before generation critical?** Even with zero LLM tuning, switching from BM25 to Hybrid RRF jumps MRR@10 by **+0.0589**, meaning the right scientific abstract reaches rank #1–#2 far more often.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| `outputs/01_eda.png` | Check abstract lengths, claim lengths, and gold-evidence multiplicity. | Helps justify the 180-word chunk size and top-$k$ retrieval cutoff. | Most abstracts are 120–300 words, claims are 6–20 words, and >90% of queries have 1 gold supporting abstract. |
| `outputs/02_eval.png` | Compare R@5, R@10, MRR@10, and NDCG@10 across all four retrieval stages. | Higher bars across both recall and rank-sensitive metrics validate retrieval fusion. | Hybrid (RRF) wins every metric (R@10 = `0.9433`, NDCG@10 = `0.8214`); always benchmark rerankers empirically rather than assuming monotonic gains. |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs:** `chunk_words` (180–350), `overlap_words` (15–25% of chunk), `TOP_K_CANDIDATES` (20–50 for reranking), `TOP_K_FINAL` (3–5 for prompt context), `RRF_K` (60 default).
- **Cost & Latency Trade-offs:** Cross-encoder reranking is the main retrieval latency cost; cache embeddings and run `HNSW`/`IVF` ANN indices when corpora exceed ~100K chunks.
- **Hallucination & Safety Risks:** Instruct the generator to answer *"NOT ENOUGH INFO"* when evidence is absent, enforce bracketed citations, and sanitize retrieved docs against **indirect prompt injection**.
- **Next Steps:** Evaluate generation faithfulness with RAGAS (faithfulness, answer relevance, context precision) and add metadata filtering + semantic chunking ablations.

## 8. Interview / Viva Q&A

### Project-Specific Questions

- **Q: Why evaluate SciFact retrieval with MRR@10 and NDCG@10 instead of only Recall@5?**
  **A:** Recall ignores rank order; MRR and NDCG reward placing the gold supporting abstract at position #1–#2 where the LLM pays the most attention (mitigating lost-in-the-middle).
- **Q: Why fuse Dense and BM25 with Reciprocal Rank Fusion instead of averaging raw scores?**
  **A:** BM25 scores are unbounded positive numbers while cosine similarities lie in $[-1, 1]$; RRF uses rank positions, making fusion scale-invariant and calibration-free.

### General Topic Interview Questions

- **Q: When should you choose RAG over fine-tuning?**
  **A:** Use RAG for dynamic, private, or verifiable factual knowledge needing citations; use fine-tuning to adapt tone, output schema, style, or specialized reasoning behavior.
- **Q: How do you mitigate hallucinations in a production RAG pipeline?**
  **A:** Combine hybrid search (BM25 + dense), cross-encoder reranking, strict grounding prompts (*"say I don't know if missing"*), citation checks, and RAGAS evaluation.
- **Q: What is the difference between a bi-encoder and a cross-encoder?**
  **A:** A bi-encoder embeds query and document separately for fast vector indexing; a cross-encoder processes them jointly with cross-attention for higher accuracy at higher inference cost.
- **Q: How does HNSW work in vector databases, and what is its main trade-off?**
  **A:** HNSW builds layered navigable proximity graphs where sparse upper layers route fast to dense base layers in $O(\log N)$ query time—great recall/speed, at the cost of high RAM and slower index builds.
- **Q: What is the "Lost in the Middle" problem, and how do you fix it?**
  **A:** LLMs attend strongly to the start and end of long contexts while ignoring middle chunks; mitigate by reranking down to top-3–5 chunks, placing best hits at the edges, and compressing boilerplate.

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
      <td rowspan="3">Chunking Strategies</td>
      <td>Fixed-Size + Overlap</td>
      <td>Slices text into uniform token/word windows with stride overlap for boundary continuity.</td>
    </tr>
    <tr>
      <td>Recursive Splitting</td>
      <td>Splits hierarchically on paragraphs, sentences, and words up to a target max length.</td>
    </tr>
    <tr>
      <td>Semantic Chunking</td>
      <td>Places boundaries where adjacent sentence embedding similarity drops sharply.</td>
    </tr>
    <tr>
      <td rowspan="3">Retrieval Paradigms</td>
      <td>BM25 (Sparse)</td>
      <td>Exact lexical matching with TF saturation, IDF weighting, and length normalization.</td>
    </tr>
    <tr>
      <td>Dense (Bi-Encoder + FAISS)</td>
      <td>Vectorizes query and passages independently for semantic inner-product search.</td>
    </tr>
    <tr>
      <td>Hybrid (RRF)</td>
      <td>Fuses sparse and dense rank lists via 1 / (k + rank) to capture both exact and semantic hits.</td>
    </tr>
    <tr>
      <td rowspan="2">Two-Stage Ranking & Context</td>
      <td>Cross-Encoder Reranker</td>
      <td>Jointly attends over (query, doc) pairs to reorder top candidates with high precision.</td>
    </tr>
    <tr>
      <td>Lost-in-the-Middle</td>
      <td>LLM tendency to attend better to start/end context tokens while under-using middle passages.</td>
    </tr>
    <tr>
      <td rowspan="3">IR Evaluation Metrics</td>
      <td>Recall@K</td>
      <td>Fraction of gold relevant documents appearing within the top-K retrieved results.</td>
    </tr>
    <tr>
      <td>MRR@10</td>
      <td>Mean reciprocal rank of the first relevant document in the top 10.</td>
    </tr>
    <tr>
      <td>NDCG@10</td>
      <td>Discounted cumulative gain normalized by the ideal ranking; rewards high-ranked hits.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

```bash
cd 03-RAG
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

- **Local vs. Colab:** Auto-detects Colab and uses `cuda` if available else `cpu`. FAISS CPU runs fast on local laptops with zero external database setup.
- **Note:** Toggle `RUN_GENERATION = False` if you only want to benchmark retrieval speed/metrics without loading `Qwen2.5-1.5B-Instruct`.
- **Expected artifacts:** `outputs/01_eda.png`, `outputs/02_eval.png`, and `outputs/metrics.json`.
