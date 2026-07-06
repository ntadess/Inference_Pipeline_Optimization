"""
Step 1: Naive autoregressive generation, no KV-caching.

Every decode step recomputes the full growing sequence from scratch --
deliberately wasteful, to expose self-attention's O(N^2) cost as a
baseline that KV-caching (kv_cache.py) is measured against.

Run directly: python baseline.py
"""

import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_utils import get_device, benchmark_generation


def main():
    device = get_device()
    print(f"Device: {device}")

    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()

    result = benchmark_generation(model, tokenizer, max_new_tokens=200, use_cache=False)

    print(f"Total time: {result['total_time']:.3f}s")
    print(f"Tokens/sec: {result['tokens_per_second']:.2f}")
    print(f"First step time: {result['step_times'][0]:.4f}s")
    print(f"Last step time: {result['step_times'][-1]:.4f}s")
    print(f"Ratio (last/first): {result['step_times'][-1] / result['step_times'][0]:.2f}x")
    print(f"\nGenerated text:\n{result['text']}")

    plt.figure(figsize=(8, 5))
    plt.plot(result["step_times"])
    plt.xlabel("Generation step")
    plt.ylabel("Time per step (seconds)")
    plt.title("Baseline: per-step latency, no KV-cache")
    plt.savefig("results/baseline_latency.png", dpi=150, bbox_inches="tight")
    print("\nSaved plot to results/baseline_latency.png")


if __name__ == "__main__":
    main()