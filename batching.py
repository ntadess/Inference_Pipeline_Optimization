"""
Step 3: Batch-size sweep -- measuring throughput scaling on a T4.

Single-token decode steps are memory-bandwidth bound, leaving most of the
GPU idle; batching multiple sequences together amortizes the same weight
load across more useful work, at near-zero marginal wall-clock cost,
until the GPU's actual compute capacity becomes the bottleneck.

Run directly: python batching.py [--model MODEL_NAME]
"""

import argparse

import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_utils import get_device, run_batched_generation


def main(model_name="gpt2", max_new_tokens=50, batch_sizes=None):
    device = get_device()
    print(f"Device: {device}, model: {model_name}")

    if batch_sizes is None:
        batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128, 256]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()

    results = []
    for bs in batch_sizes:
        try:
            r = run_batched_generation(model, tokenizer, batch_size=bs, max_new_tokens=max_new_tokens)
            results.append((bs, r["total_time"], r["aggregate_tokens_per_second"]))
            print(f"Batch size {bs:>4}: total_time={r['total_time']:.3f}s, "
                  f"aggregate_tokens/sec={r['aggregate_tokens_per_second']:.2f}")
        except torch.cuda.OutOfMemoryError:
            print(f"Batch size {bs:>4}: OUT OF MEMORY -- stopping sweep")
            torch.cuda.empty_cache()
            break

    sizes = [r[0] for r in results]
    tps = [r[2] for r in results]

    plt.figure(figsize=(9, 5))
    plt.plot(sizes, tps, marker="o")
    plt.xscale("log", base=2)
    plt.xlabel("Batch size (log scale)")
    plt.ylabel("Aggregate tokens/sec")
    plt.title(f"Throughput scaling with batch size ({model_name})")
    plt.grid(True, alpha=0.3)
    out_path = f"results/{model_name.replace('/', '_')}_batch_scaling.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--max_new_tokens", type=int, default=50)
    args = parser.parse_args()
    main(model_name=args.model, max_new_tokens=args.max_new_tokens)