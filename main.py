# main.py
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import time

app = FastAPI(title="LLM Inference Server")

MODEL_NAME = "gpt2"
device = "cuda" if torch.cuda.is_available() else "cpu"

model = None
tokenizer = None

@app.on_event("startup")
def load_model():
    global model, tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
    model.eval()

class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 50

class GenerateResponse(BaseModel):
    text: str
    tokens_per_second: float
    total_time_seconds: float

@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest):
    input_ids = tokenizer.encode(request.prompt, return_tensors="pt").to(device)
    generated = input_ids
    past_key_values = None
    next_input = input_ids

    if device == "cuda":
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    with torch.no_grad():
        for _ in range(request.max_new_tokens):
            outputs = model(next_input, past_key_values=past_key_values, use_cache=True)
            past_key_values = outputs.past_key_values
            next_token = outputs.logits[:, -1, :].argmax(dim=-1)
            generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)
            next_input = next_token.unsqueeze(0)

    if device == "cuda":
        torch.cuda.synchronize()
    total_time = time.perf_counter() - t_start

    return GenerateResponse(
        text=tokenizer.decode(generated[0]),
        tokens_per_second=request.max_new_tokens / total_time,
        total_time_seconds=total_time,
    )

@app.get("/health")
def health():
    return {"status": "ok", "device": device}


class BatchGenerateRequest(BaseModel):
    prompts: list[str]
    max_new_tokens: int = 50

class BatchGenerateResponse(BaseModel):
    texts: list[str]
    aggregate_tokens_per_second: float
    total_time_seconds: float

@app.post("/generate_batch", response_model=BatchGenerateResponse)
def generate_batch(request: BatchGenerateRequest):
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    batch_inputs = tokenizer(request.prompts, return_tensors="pt", padding=True).to(device)
    batch_size = batch_inputs["input_ids"].shape[0]

    generated = batch_inputs["input_ids"]
    attention_mask = batch_inputs["attention_mask"]
    past_key_values = None
    next_input = batch_inputs["input_ids"]

    if device == "cuda":
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    with torch.no_grad():
        for step in range(request.max_new_tokens):
            current_position_ids = attention_mask.cumsum(dim=-1) - 1
            current_position_ids = current_position_ids.masked_fill(attention_mask == 0, 1)
            if past_key_values is not None:
                current_position_ids = current_position_ids[:, -1:]

            outputs = model(
                next_input,
                attention_mask=attention_mask,
                position_ids=current_position_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = outputs.past_key_values
            next_token = outputs.logits[:, -1, :].argmax(dim=-1)

            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
            next_input = next_token.unsqueeze(1)
            attention_mask = torch.cat(
                [attention_mask, torch.ones((batch_size, 1), device=device, dtype=attention_mask.dtype)],
                dim=1,
            )

    if device == "cuda":
        torch.cuda.synchronize()
    total_time = time.perf_counter() - t_start

    texts = [tokenizer.decode(generated[i], skip_special_tokens=True) for i in range(batch_size)]
    aggregate_tps = (request.max_new_tokens * batch_size) / total_time

    return BatchGenerateResponse(
        texts=texts,
        aggregate_tokens_per_second=aggregate_tps,
        total_time_seconds=total_time,
    )