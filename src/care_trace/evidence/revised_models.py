"""Sequential chat models for the diagnostic. One model is loaded at a time.

Qwen3 and Llama load in bf16. gpt-oss-120b keeps the checkpoint's MXFP4 dtype.
Mistral-Small-3.2 is a vision-language checkpoint and is loaded with the
image-text class, then given text only. DeepSeek-R1-Distill-Qwen-32B uses its
official chat template, which opens a think block, and a longer generation cap.
A B200 has 193 GB, which is enough for each of these one at a time.
"""

from __future__ import annotations

import gc

DIAGNOSTIC_MODELS = (
    {
        "name": "qwen3-8b",
        "model_id": "Qwen/Qwen3-8B",
        "family": "qwen3",
        "dtype": "bfloat16",
        "min_gpu_gib": 20,
    },
    {
        "name": "llama-3.3-70b",
        "model_id": "meta-llama/Llama-3.3-70B-Instruct",
        "family": "llama3",
        "dtype": "bfloat16",
        "min_gpu_gib": 150,
    },
    {
        "name": "gpt-oss-120b",
        "model_id": "openai/gpt-oss-120b",
        "family": "gpt-oss",
        "dtype": "auto",
        "min_gpu_gib": 90,
        "max_new_tokens": 800,
    },
    {
        "name": "qwen3-32b",
        "model_id": "Qwen/Qwen3-32B",
        "family": "qwen3",
        "dtype": "bfloat16",
        "min_gpu_gib": 70,
        "max_new_tokens": 800,
    },
    {
        "name": "deepseek-r1-qwen-32b",
        "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "family": "deepseek_r1",
        "dtype": "bfloat16",
        "min_gpu_gib": 70,
        "max_new_tokens": 4096,
    },
    {
        "name": "mistral-small-3.2-24b",
        "model_id": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        "family": "mistral3",
        "dtype": "bfloat16",
        "min_gpu_gib": 55,
        "max_new_tokens": 800,
    },
)


def render_chat(tokenizer, family: str, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if family == "qwen3":
        kwargs["enable_thinking"] = False
    if family == "gpt-oss":
        try:
            return tokenizer.apply_chat_template(messages, reasoning_effort="low", **kwargs)
        except TypeError:
            return tokenizer.apply_chat_template(messages, **kwargs)
    return tokenizer.apply_chat_template(messages, **kwargs)


def _mistral_inputs(processor, prompt: str, device):
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    encoded = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    return encoded.to(device)


def complete_with_model(model_spec: dict, prompts: list[str], max_new_tokens: int) -> list[dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    free = torch.cuda.get_device_properties(0).total_memory / 1024**3
    if free < model_spec["min_gpu_gib"]:
        raise RuntimeError(
            f"{model_spec['model_id']} wants about {model_spec['min_gpu_gib']} GiB and "
            f"this GPU reports {free:.0f} GiB"
        )
    dtype = "auto" if model_spec["dtype"] == "auto" else getattr(torch, model_spec["dtype"])
    if model_spec["family"] == "mistral3":
        from transformers import AutoModelForImageTextToText

        tokenizer = AutoTokenizer.from_pretrained(model_spec["model_id"])
        model = AutoModelForImageTextToText.from_pretrained(
            model_spec["model_id"],
            dtype=dtype,
            device_map={"": 0},
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_spec["model_id"])
        model = AutoModelForCausalLM.from_pretrained(
            model_spec["model_id"],
            dtype=dtype,
            device_map={"": 0},
        )
    completions = []
    try:
        for prompt in prompts:
            family = "llama3" if model_spec["family"] == "mistral3" else model_spec["family"]
            chat = render_chat(tokenizer, family, prompt)
            tokens = tokenizer(chat, return_tensors="pt").to(model.device)
            input_len = tokens["input_ids"].shape[1]
            with torch.no_grad():
                output = model.generate(**tokens, max_new_tokens=max_new_tokens, do_sample=False)
            new_tokens = int(output.shape[1] - input_len)
            text = tokenizer.decode(output[0][input_len:], skip_special_tokens=True)
            completions.append(
                {
                    "text": text,
                    "new_tokens": new_tokens,
                    "truncated": new_tokens >= max_new_tokens,
                    "max_new_tokens": max_new_tokens,
                }
            )
    finally:
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return completions
