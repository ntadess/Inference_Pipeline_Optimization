# LLM Inference Optimization: KV-Caching, Batching, and Quantization

A from-scratch exploration of how large language models are actually served efficiently in production, built by manually implementing and benchmarking each major inference optimization on top of a raw Hugging Face model — rather than relying on `.generate()` or a pre-built serving framework.

**Models tested:** GPT-2 small (124M params) and TinyLlama-1.1B-Chat (1.1B params, grouped-query attention)
**Hardware:** Google Colab free tier (NVIDIA T4, 15GB VRAM)
**Stack:** PyTorch, Hugging Face `transformers`, `bitsandbytes`, FastAPI

---

## Headline finding

Every optimization here was benchmarked, not assumed — and several results ran counter to the naive expectation. Most notably: **the "obviously correct" caching strategy (`StaticCache`) that won clearly on GPT-2 actually lost to the simpler `DynamicCache` on TinyLlama**, because TinyLlama's grouped-query attention changes which cost dominates. Similarly, **int8/int4 quantization made single-token decoding slower, not faster, on both models at this scale** — a real, explainable result tied to fixed per-operation overhead outweighing memory-bandwidth savings on small matrices. These reversals are the actual point of the project: production inference optimization is workload- and architecture-dependent, not a fixed checklist.

---

## 1. Baseline: naive autoregressive generation

**Setup:** greedy decoding, no caching — every step recomputes the full growing sequence from scratch, deliberately exposing self-attention's O(N²) cost.

| Metric | Value |
|---|---|
| Tokens/sec | 72.93 |
| First step time | 0.0140s |
| Last step time (step 200) | 0.0212s |
| Ratio (last/first) | 1.52x |

The per-step growth is real but modest at this scale (200 tokens, 124M params) — fixed kernel-launch overhead and linear-cost feedforward layers dominate total per-step cost until sequences get much longer, at which point the quadratic attention term would dominate more visibly.

![Baseline latency](results/baseline_latency.png)

---

## 2. KV-Caching: DynamicCache vs. StaticCache

**The concept:** cache each token's Key/Value vectors instead of recomputing them every step, so each decode step only processes the one new token.

### GPT-2 small (full multi-head attention)

| Method | Total (s) | Tok/s | Steady-state per-step (s) |
|---|---|---|---|
| No cache | 2.742 | 72.93 | 0.0194 |
| DynamicCache | 4.106 | 48.71 | 0.0132 |
| StaticCache | 2.643 | 75.66 | — (flat, ~0.014 throughout) |

DynamicCache's naive tensor-concatenation cache update triggers repeated memory reallocation as the cache grows, producing latency spikes that dominate aggregate timing on short sequences — masking a real 32% steady-state per-step improvement. StaticCache's pre-allocated buffer eliminates reallocation entirely, trading a small amount of wasted computation (masked unused buffer slots) for consistently flat, predictable per-step latency.

![GPT-2 caching comparison](results/gpt2_caching_comparison.png)

### TinyLlama-1.1B (grouped-query attention: 32 query heads, 4 KV heads)

| Method | Total (s) | Tok/s | Steady-state per-step (s) |
|---|---|---|---|
| No cache | 7.860 | 12.72 | 0.0540 |
| DynamicCache | 3.527 | 28.35 | 0.0262 |
| StaticCache | 5.332 | 18.76 | 0.0607 |

**The result reverses.** GQA reduces DynamicCache's cache size (and therefore its reallocation cost) by roughly 8x per token relative to full attention, while StaticCache's wasted-computation cost scales with the model's much larger per-token compute regardless of caching strategy. The optimal caching strategy is architecture-dependent, not universal — a finding consistent with Hugging Face's own documentation, which notes StaticCache "may be sub-optimal" outside of use cases with many similarly-lengthed sequences.

![TinyLlama caching comparison](results/tinyllama_caching_comparison.png)

---

## 3. Batching: throughput vs. latency

**The concept:** single-token decode steps leave most of the GPU idle (memory-bandwidth bound, not compute bound); processing multiple sequences together amortizes the same weight-loading cost across more useful work.

| Batch size | Total time (s) | Aggregate tok/sec |
|---|---|---|
| 1 | 0.433 | 115.55 |
| 2 | 0.452 | 221.00 |
| 4 | 0.527 | 379.80 |
| 8 | 0.545 | 733.33 |
| 16 | 0.504 | 1587.99 |
| 32 | 0.543 | 2949.13 |
| 64 | 0.621 | 5156.22 |
| 128 | 1.095 | 5846.20 |
| 256 | 2.090 | 6123.64 |

Throughput scales close to linearly (occasionally superlinearly, from fixed-overhead amortization) up to roughly batch size 64 on a T4, with total wall-clock time barely increasing — clear evidence of a memory-bound regime where batching is nearly free. Beyond ~64, the GPU transitions to compute-bound, and returns diminish sharply. This is a concrete, hardware-grounded answer to "what's the right batch size for this model on this hardware."

![Batch scaling](results/batch_scaling.png)

Implementation notes: batching variable-length prompts requires left-padding (not the tokenizer default) so that every sequence's last real token — not a padding token — sits in the position used to predict the next token, plus explicit `position_ids` computed from the attention mask to correct for the position shift padding introduces.

---

## 4. Quantization: int8 / int4 via `bitsandbytes`

**The concept:** store weights in 8-bit or 4-bit representations instead of 32-bit floats, trading precision for reduced memory-bandwidth cost.

### GPT-2 small

| Precision | Tok/s | Perplexity | Δ vs. fp32 |
|---|---|---|---|
| fp32 | 115.80 | 32.861 | — |
| int8 | 30.98 | 33.269 | +1.24% |
| int4 | 28.76 | 37.368 | +13.72% |

### TinyLlama-1.1B

| Precision | Perplexity | Δ vs. fp32 |
|---|---|---|
| fp32 | 5.065 | — |
| int8 | 5.194 | +2.54% |
| int4 | 6.643 | +31.16% |

**Both models got slower under quantization at single-token decode, not faster.** `bitsandbytes`' int8 scheme (LLM.int8()) performs outlier-aware mixed-precision computation per matmul — real overhead that's roughly fixed regardless of matrix size, and that fixed cost outweighs memory-bandwidth savings on matrices this small. Int4 adds further unpacking overhead on top. Quantization's benefit is expected to reverse at larger model scales (billions of parameters, larger batched workloads) where the same fixed overhead becomes negligible relative to genuine bandwidth savings — this project's models (124M–1.1B params) sit below that crossover point.

Quality degradation was modest for int8 on both models (~1–2.5%) but substantially worse for int4, and notably worse on TinyLlama's GQA architecture (+31% vs. +14% on GPT-2) — plausibly because int4's coarser approximation of shared Key/Value projections propagates error across all 8 query heads sharing each KV group, rather than affecting one independent head at a time as in full attention. Greedy decoding text output stayed coherent at every precision tested, with occasional divergent (but still grammatical) word choices from small numerical shifts flipping argmax decisions at some generation step.

---

## 5. Serving layer: FastAPI

A minimal two-endpoint inference server (`main.py`) demonstrating the throughput-vs-latency tradeoff as an API design decision, not just a benchmark:

- **`POST /generate`** — single-prompt generation, optimized for per-request latency, returns `tokens_per_second` and `total_time_seconds` alongside generated text.
- **`POST /generate_batch`** — accepts a list of prompts, processed together with left-padding and a shared attention mask, optimized for aggregate throughput, returns `aggregate_tokens_per_second`.
- **`GET /health`** — standard liveness endpoint.

The model loads once at server startup (not per-request) via FastAPI's `startup` event. Verified working end-to-end locally (CPU-only test environment): single-request generation measured ~11.3 tok/s; a batch of 2 measured ~21.4 tok/s aggregate — consistent near-linear batching scaling even without a GPU, confirming the effect isn't hardware-specific.

![FastAPI /generate response](results/fastapi_generate.png)
![FastAPI /generate_batch response](results/fastapi_generate_batch.png)

---git

## Key takeaways

1. **KV-caching's naive implementation isn't free** — `DynamicCache`'s tensor-concatenation cost can dominate on short sequences, and the better strategy (`StaticCache` vs. `DynamicCache`) depends on the model's attention architecture (full multi-head vs. grouped-query), not just sequence length.
2. **Batching is close to free until it isn't** — near-linear throughput scaling holds until the GPU's actual compute capacity, not memory bandwidth, becomes the bottleneck; that crossover point is measurable and hardware-specific.
3. **Quantization's benefit depends on scale and workload shape** — it wins by trading memory-bandwidth cost for approximation error, but has fixed per-operation overhead that dominates at small model sizes and single-token (non-batched) decoding; it's not a strict win at every scale.
4. **Correctness and speed are separate questions** — every optimization here was verified to produce identical (caching, batching) or acceptably close (quantization, measured via perplexity) output before its speed claim was trusted.

## Repository structure

```
├── README.md
├── benchmark_utils.py       # shared timing helpers, benchmark_generation()
├── baseline.py               # naive generation loop
├── kv_cache.py                # DynamicCache + StaticCache implementations
├── batching.py                # padded batch generation + batch-size sweep
├── quantization.py            # int8/int4 loading + perplexity evaluation
├── main.py                    # FastAPI serving layer
├── requirements.txt
└── results/                   # saved plots and benchmark output
```