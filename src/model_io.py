"""Loads Qwen2.5-1.5B-Instruct and exposes batched chat generation.

vLLM is named on the resume for fast generation; on this machine's one
12 GB RTX 4070 SUPER, running a vLLM server is unnecessary for a single
1.5B model doing short, few-hundred-token completions, and Transformers'
own batched `generate` is simpler to control per-call token accounting
with. This is a disclosed deviation, not a hidden one (see README).
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


class ChatModel:
    def __init__(self, model_name: str = MODEL_NAME, device: str = "cuda"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16
        ).to(device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def generate_batch(
        self,
        user_messages: list[str],
        max_new_tokens: int,
        do_sample: bool = True,
        temperature: float = 0.8,
    ) -> tuple[list[str], list[int]]:
        """Returns (completions, output_token_counts), one pair per input message."""
        prompts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": m}], tokenize=False, add_generation_prompt=True
            )
            for m in user_messages
        ]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        out = self.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        )
        input_len = enc["input_ids"].shape[1]
        new_tokens = out[:, input_len:]
        completions = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        counts = [int((row != self.tokenizer.pad_token_id).sum()) for row in new_tokens]
        return completions, counts
