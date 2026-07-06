import torch
import time


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def benchmark_generation(model, tokenizer, prompt="Once upon a time", max_new_tokens=100, use_cache=True):
    """Single-sequence greedy generation with optional KV-caching (DynamicCache by default)."""
    device = model.device
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    generated = input_ids
    past_key_values = None
    next_input = input_ids
    step_times = []

    sync(device.type if hasattr(device, "type") else device)
    t_start = time.perf_counter()

    with torch.no_grad():
        for step in range(max_new_tokens):
            sync(device.type if hasattr(device, "type") else device)
            step_start = time.perf_counter()

            if use_cache:
                outputs = model(next_input, past_key_values=past_key_values, use_cache=True)
                past_key_values = outputs.past_key_values
                next_token = outputs.logits[:, -1, :].argmax(dim=-1)
                generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)
                next_input = next_token.unsqueeze(0)
            else:
                outputs = model(generated)
                next_token = outputs.logits[:, -1, :].argmax(dim=-1)
                generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)

            sync(device.type if hasattr(device, "type") else device)
            step_end = time.perf_counter()
            step_times.append(step_end - step_start)

    sync(device.type if hasattr(device, "type") else device)
    total_time = time.perf_counter() - t_start

    return {
        "total_time": total_time,
        "tokens_per_second": max_new_tokens / total_time,
        "step_times": step_times,
        "text": tokenizer.decode(generated[0]),
    }


def compute_perplexity(model, tokenizer, text, stride=512):
    """Standard next-token-prediction perplexity over a held-out text sample."""
    device = model.device
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids.to(device)
    seq_len = input_ids.shape[1]

    nlls = []
    with torch.no_grad():
        for i in range(0, seq_len - 1, stride):
            end = min(i + stride, seq_len)
            chunk = input_ids[:, i:end]
            outputs = model(chunk, labels=chunk)
            nlls.append(outputs.loss * (end - i - 1))

    total_nll = torch.stack(nlls).sum()
    total_tokens = seq_len - 1
    return torch.exp(total_nll / total_tokens).item()


EVAL_TEXT = """It is a truth universally acknowledged, that a single man in possession
of a good fortune, must be in want of a wife. However little known the feelings
or views of such a man may be on his first entering a neighbourhood, this truth
is so well fixed in the minds of the surrounding families, that he is considered
as the rightful property of some one or other of their daughters. My dear Mr.
Bennet, said his lady to him one day, have you heard that Netherfield Park is
let at last? Mr. Bennet replied that he had not. But it is, returned she; for
Mrs. Long has just been here, and she told me all about it. Mr. Bennet made no
answer. Do you not want to know who has taken it? cried his wife impatiently.
You want to tell me, and I have no objection to hearing it. This was invitation
enough. Why, my dear, you must know, Mrs. Long says that Netherfield is taken
by a young man of large fortune from the north of England; that he came down
on Monday in a chaise and four to see the place, and was so much delighted
with it, that he agreed with Mr. Morris immediately; that he is to take
possession before Michaelmas, and some of his servants are to be in the house
by the end of next week."""