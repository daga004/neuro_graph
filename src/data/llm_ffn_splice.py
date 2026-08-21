"""Splice a trained student into one FFN slot and score teacher-forced PPL.

Stage 3 of the FFN-replacement recipe (see transformer_ffn_distillation_plan.md).
The student maps h_in[.,d]->y[.,d] per token; we wrap it to the [B,T,d] MLP
contract, swap it into block `layer_idx`, and measure ΔPPL vs the original.
"""
from __future__ import annotations

import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class _MLPWrap(torch.nn.Module):
    """Adapt a [.,d]->[.,d] student to the transformer MLP [B,T,d] contract."""

    def __init__(self, student: torch.nn.Module):
        super().__init__()
        self.student = student

    def forward(self, x):
        b, t, d = x.shape
        return self.student(x.reshape(b * t, d)).reshape(b, t, d)


@torch.no_grad()
def perplexity(model, tokenizer, texts, max_len=256, batch_size=8, device=None):
    """Teacher-forced perplexity of `model` over `texts`."""
    device = device or next(model.parameters()).device
    model.eval()
    total_loss, total_tok = 0.0, 0
    for i in range(0, len(texts), batch_size):
        batch = [t for t in texts[i:i + batch_size] if t.strip()]
        if not batch:
            continue
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        truncation=True, max_length=max_len).to(device)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        out = model(**enc, labels=labels)
        n = int((labels != -100).sum().item()) - (labels != -100).any(1).sum().item()
        total_loss += out.loss.item() * max(n, 1)
        total_tok += max(n, 1)
    return math.exp(total_loss / max(total_tok, 1))


def splice_and_score(model_name, layer_idx, student, texts, tokenizer=None,
                     model=None, device=None, **kw):
    """Return (ppl_original, ppl_spliced) for block `layer_idx`."""
    device = device or ("cuda" if torch.cuda.is_available()
                        else "mps" if torch.backends.mps.is_available() else "cpu")
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32).to(device)
    ppl_orig = perplexity(model, tokenizer, texts, device=device, **kw)

    block = model.model.layers[layer_idx]
    original_mlp = block.mlp
    block.mlp = _MLPWrap(student.to(device).eval())
    try:
        ppl_new = perplexity(model, tokenizer, texts, device=device, **kw)
    finally:
        block.mlp = original_mlp
    return ppl_orig, ppl_new
