"""Cache one transformer block's FFN input/output for cheap distillation.

Transformer analog of VGGExtractor (src/data/extractor.py): load a frozen HF
decoder ONCE, hook one block's MLP, run a text corpus, and persist per-token
(h_in, y*=FFN(h_in)) pairs to HDF5. The full model is touched only here; the
student then trains on the cached tensors alone (teacher never reloaded).

Schema (mirrors store.py, LLM variant):
    /train/h_in   [N, d_model] float32   FFN input  (post-attn-norm hidden)
    /train/y_star [N, d_model] float32   FFN output (pre-residual)
    /val/h_in, /val/y_star     same

See submodule role: paired with scripts/xfmr/distill_ffn_t0.py (stage 2/3).
"""
from __future__ import annotations

from pathlib import Path

import h5py
import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer


def _mlp_module(model, layer_idx: int):
    """Return the FFN/MLP submodule of decoder block `layer_idx`."""
    return model.model.layers[layer_idx].mlp


@torch.no_grad()
def collect_ffn_io(
    model_name: str,
    layer_idx: int,
    texts: list[str],
    tokenizer=None,
    model=None,
    max_len: int = 256,
    batch_size: int = 8,
    device: str | None = None,
) -> tuple[Tensor, Tensor]:
    """Run `texts` through frozen `model_name`, capture block `layer_idx` FFN I/O.

    Returns (h_in [N, d_model], y_star [N, d_model]) float32 on CPU, where N is
    the total count of non-padding token positions across all texts.
    """
    device = device or ("cuda" if torch.cuda.is_available()
                        else "mps" if torch.backends.mps.is_available() else "cpu")
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.float32).to(device)
    model.eval()

    captured: dict[str, Tensor] = {}

    def pre_hook(_mod, args):
        captured["in"] = args[0].detach()

    def post_hook(_mod, _args, out):
        captured["out"] = (out[0] if isinstance(out, tuple) else out).detach()

    mlp = _mlp_module(model, layer_idx)
    h1 = mlp.register_forward_pre_hook(pre_hook)
    h2 = mlp.register_forward_hook(post_hook)

    h_in_chunks, y_chunks = [], []
    try:
        for i in range(0, len(texts), batch_size):
            batch = [t for t in texts[i:i + batch_size] if t.strip()]
            if not batch:
                continue
            enc = tokenizer(batch, return_tensors="pt", padding=True,
                            truncation=True, max_length=max_len).to(device)
            model(**enc)
            mask = enc["attention_mask"].bool().reshape(-1)          # [B*T]
            h_in = captured["in"].reshape(-1, captured["in"].shape[-1])[mask]
            y = captured["out"].reshape(-1, captured["out"].shape[-1])[mask]
            h_in_chunks.append(h_in.float().cpu())
            y_chunks.append(y.float().cpu())
    finally:
        h1.remove()
        h2.remove()

    return torch.cat(h_in_chunks), torch.cat(y_chunks)


def write_store(path: str, train: tuple[Tensor, Tensor],
                val: tuple[Tensor, Tensor]) -> None:
    """Persist (h_in, y_star) train/val pairs to HDF5 (LLM schema)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    d = train[0].shape[1]
    with h5py.File(path, "w") as f:
        for split, (h_in, y) in (("train", train), ("val", val)):
            f.create_dataset(f"{split}/h_in", data=h_in.numpy(),
                             dtype="float32", chunks=(min(256, len(h_in)) or 1, d))
            f.create_dataset(f"{split}/y_star", data=y.numpy(),
                             dtype="float32", chunks=(min(256, len(y)) or 1, d))
        f.attrs["d_model"] = d


def read_store(path: str, split: str) -> tuple[Tensor, Tensor]:
    """Load (h_in, y_star) for a split as CPU float32 tensors."""
    with h5py.File(path, "r") as f:
        return (torch.from_numpy(f[f"{split}/h_in"][:]),
                torch.from_numpy(f[f"{split}/y_star"][:]))
