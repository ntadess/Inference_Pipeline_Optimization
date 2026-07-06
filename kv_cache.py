"""
Step 2: KV-caching comparison -- no cache vs. DynamicCache vs. StaticCache.

DynamicCache (Hugging Face's default) eliminates redundant attention
recomputation but grows via tensor concatenation, which triggers memory
reallocation every step. StaticCache pre-allocates a fixed-size buffer,
eliminating reallocation at the cost of some wasted computation over
unused buffer slots.

Which one wins is architecture-dependent -- see README for the GPT-2 vs.
TinyLlama (grouped-query attention) comparison, where the result reverses.

Run directly: python kv_cache.py [--model MODEL_NAME]
"""

import argparse

import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_utils import get_device, benchmark_generation, benchmark_static_cache


def steady_state_avg(step_times, skip=10, tail=30):
    return sum(step_times[skip:skip + tail]) / tail


def main(model_name="gpt2", max_new_tokens=200):
    device = get_device()
    print(f"Device: {device}, model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()

    print("\nRunning no-cache baseline...")
    result_nocache = benchmark_generation(model, tokenizer, max_new_tokens=max_new_tokens, use_cache=False)

    print("Running DynamicCache...")
    result_dynamic = benchmark_generation(model, tokenizer, max_new_tokens=max_new_tokens, use_cache=True)

    print("Running StaticCache...")
    result_static = benchmark_static_cache(model, tokenizer, max_new_tokens=max_new_tokens)

    print(f"\n{'Method':<15} {'Total (s)':<12} {'Tok/s':<10} {'Steady-state (s)':<18}")
    for name, result in [("No cache", result_nocache), ("DynamicCache", result_dynamic), ("StaticCache", result_static)]:
        print(f"{name:<15} {result['total_time']:<12.3f} {result['tokens_per_second']:<10.2f} {steady_state_avg(result['step_times']):<18.4f}")

    same_output = result_nocache["text"] == result_dynamic["text"] == result_static["text"]
    print(f"\nAll three produced identical text (correctness check): {same_output}")

    plt.figure(figsize=(9, 5))
    plt.plot(result_nocache["step_times"], label="No cache", alpha=0.7)
    plt.plot(result_dynamic["step_times"], label="DynamicCache", alpha=0.7)
    plt.plot(result_static["step_times"], label="StaticCache", alpha=0.9, linewidth=2)
    plt.xlabel("Generation step")
    plt.ylabel("Time per step (seconds)")
    plt.title(f"Per-step latency: caching strategies ({model_name})")
    plt.legend()
    out_path = f"results/{model_name.replace('/', '_')}_caching_comparison.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2", help="Hugging Face model name, e.g. gpt2 or TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    args = parser.parse_args()
    main(model_name=args.model, max_new_tokens=args.max_new_tokens)