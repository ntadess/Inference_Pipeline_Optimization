"""
Step 4: Quantization comparison -- fp32 vs. int8 vs. int4 via bitsandbytes.

Quantization trades weight precision for reduced memory-bandwidth cost.
At small model scales / single-token decoding, bitsandbytes' outlier
handling (int8) and unpacking overhead (int4) can outweigh the bandwidth
savings, making quantized inference *slower* than fp32 -- this is a real,
measured finding in this project, not an expected universal speedup.
Perplexity is used to quantify the quality cost independent of greedy
decoding's discrete argmax divergence.

Run directly: python quantization.py [--model MODEL_NAME]
"""

import argparse
import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from benchmark_utils import get_device, benchmark_generation, compute_perplexity, EVAL_TEXT


def load_and_bench(model_name, tokenizer, quant_config=None, dtype=None, label="fp32"):
    kwargs = {}
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
        kwargs["device_map"] = "auto"
    if dtype is not None:
        kwargs["dtype"] = dtype

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if quant_config is None:
        model = model.to(get_device())
    model.eval()

    speed_result = benchmark_generation(model, tokenizer, max_new_tokens=100)
    perplexity = compute_perplexity(model, tokenizer, EVAL_TEXT)

    print(f"{label:<8} total={speed_result['total_time']:.3f}s  "
          f"tok/s={speed_result['tokens_per_second']:.2f}  "
          f"perplexity={perplexity:.3f}")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "label": label,
        "total_time": speed_result["total_time"],
        "tokens_per_second": speed_result["tokens_per_second"],
        "perplexity": perplexity,
        "text": speed_result["text"],
    }


def main(model_name="gpt2"):
    device = get_device()
    print(f"Device: {device}, model: {model_name}\n")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"{'Precision':<8} {'Total(s)':<10} {'Tok/s':<10} {'Perplexity':<12}")

    # Each precision is loaded, benchmarked, and freed before the next loads,
    # to avoid GPU memory-state confounds from multiple resident models.
    result_fp32 = load_and_bench(model_name, tokenizer, dtype=torch.float32, label="fp32")
    result_int8 = load_and_bench(model_name, tokenizer, quant_config=BitsAndBytesConfig(load_in_8bit=True), label="int8")
    result_int4 = load_and_bench(model_name, tokenizer, quant_config=BitsAndBytesConfig(load_in_4bit=True), label="int4")

    print("\nRelative perplexity change vs. fp32:")
    for result in (result_int8, result_int4):
        delta = (result["perplexity"] - result_fp32["perplexity"]) / result_fp32["perplexity"] * 100
        print(f"  {result['label']}: {delta:+.2f}%")

    print("\nGenerated text by precision:")
    for result in (result_fp32, result_int8, result_int4):
        print(f"  {result['label']}: {result['text']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt2")
    args = parser.parse_args()
    main(model_name=args.model)