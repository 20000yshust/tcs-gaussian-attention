"""Evaluate the first full causal attention layer of Qwen3.5-27B or Qwen3.5-122B-A10B."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from safetensors import safe_open
from transformers.models.qwen3_5 import modeling_qwen3_5 as dense
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as moe

from trained_attention import COLUMN_KEYS, FIELDS, MARK_FACTOR, angles, encode, rotary, sample_rows
from trained_corpus import CHECKPOINTS, LENGTHS, MODEL_35_DENSE, MODEL_35_MOE


class Prefix35(nn.Module):
    """The three complete Gated DeltaNet blocks and the fourth block's input norm and attention."""
    def __init__(self, config, modeling, decoder_type, attention_type, norm_type, rotary_type):
        super().__init__()
        self.config = config
        self.modeling = modeling
        self.rotary_type = rotary_type
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([decoder_type(config, i) for i in range(3)])
        fourth = nn.Module()
        fourth.input_layernorm = norm_type(config.hidden_size, eps=config.rms_norm_eps)
        fourth.self_attn = attention_type(config, 3)
        self.layers.append(fourth)

    @property
    def attention(self):
        return self.layers[3].self_attn

    def forward(self, ids, cache):
        x = self.embed_tokens(ids)
        for layer in self.layers[:3]:
            x = layer(x, position_embeddings=None, attention_mask=None, cache=cache)
        return self.layers[3].input_layernorm(x)


def load_model(folder, checkpoint):
    arch = json.loads((folder / "config.json").read_text())["text_config"]
    if checkpoint == MODEL_35_DENSE and arch["model_type"] == "qwen3_5_text":
        cfg = dense.Qwen3_5TextConfig.from_pretrained(folder, local_files_only=True)
        classes = (dense, dense.Qwen3_5DecoderLayer, dense.Qwen3_5Attention,
                   dense.Qwen3_5RMSNorm, dense.Qwen3_5TextRotaryEmbedding)
    elif checkpoint == MODEL_35_MOE and arch["model_type"] == "qwen3_5_moe_text":
        cfg = moe.Qwen3_5MoeTextConfig.from_pretrained(folder, local_files_only=True)
        classes = (moe, moe.Qwen3_5MoeDecoderLayer, moe.Qwen3_5MoeAttention,
                   moe.Qwen3_5MoeRMSNorm, moe.Qwen3_5MoeTextRotaryEmbedding)
    else:
        raise ValueError("configuration does not match the requested Qwen3.5 checkpoint")
    if cfg.layer_types[:4] != ["linear_attention"] * 3 + ["full_attention"]:
        raise ValueError("unexpected position of the first full attention layer")
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    with torch.device("meta"):
        model = Prefix35(cfg, *classes)
    weights = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    state = model.state_dict()
    by_file = defaultdict(list)
    base = "model.language_model."
    for name in state:
        by_file[weights[base + name]].append(name)
    for filename, names in by_file.items():
        with safe_open(folder / filename, framework="pt", device="cpu") as shard:
            for name in names:
                tensor = shard.get_tensor(base + name)
                if tensor.shape != state[name].shape:
                    raise ValueError(f"checkpoint shape mismatch for {name}")
                state[name] = tensor.to("cuda")
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False)


def prepare(model, x, positions, mode, tile=8192):
    """Project every K/V and keep the rotated Q only at requested indices."""
    attn, cfg = model.attention, model.config
    rope = rotary(cfg, mode, x.device, model.rotary_type)
    keys = x.new_empty((cfg.num_key_value_heads, len(x), attn.head_dim))
    values = torch.empty_like(keys)
    selected = x.new_empty((len(positions), cfg.num_attention_heads, attn.head_dim))
    for start in range(0, len(x), tile):
        h = x[start:start + tile]
        end = start + len(h)
        q, _ = attn.q_proj(h).reshape(1, len(h), -1, 2 * attn.head_dim).chunk(2, -1)
        k = attn.k_proj(h).reshape(1, len(h), -1, attn.head_dim)
        pos = torch.arange(start, end, device=x.device)
        q, k = model.modeling.apply_rotary_pos_emb(attn.q_norm(q), attn.k_norm(k),
                                                   *angles(rope, h, pos), unsqueeze_dim=2)
        keys[:, start:end] = k[0].transpose(0, 1)
        values[:, start:end] = attn.v_proj(h).view(len(h), -1, attn.head_dim).transpose(0, 1)
        lo, hi = positions.searchsorted([start, end])
        if hi > lo:
            local = torch.as_tensor(positions[lo:hi] - start, device=x.device)
            selected[lo:hi] = q[0, local]
    return selected, keys, values


def dense_rows(q, keys, values, positions, stop, scaling, return_vectors=False):
    """Every token up to each sampled position enters its normalized causal softmax."""
    kv, rows, width = keys.shape[0], len(q), q.shape[-1]
    grouped = q.reshape(rows, kv, -1, width).transpose(0, 1).reshape(kv, -1, width)
    logits = torch.bmm(grouped, keys[:, :stop].transpose(1, 2)) * scaling
    logits = logits.view(kv, rows, -1, stop)
    future = torch.arange(stop, device=q.device)[None, :] > positions[:, None]
    logits.masked_fill_(future[None, :, None, :], -torch.inf)
    probabilities = logits.softmax(dim=-1, dtype=torch.float32)
    del logits
    mark = MARK_FACTOR * probabilities.norm(dim=-1)
    rounded = probabilities.view(kv, -1, stop).to(values.dtype)
    del probabilities
    out = torch.bmm(rounded, values[:, :stop]).reshape(kv, rows, -1, width)
    if return_vectors:
        return mark.transpose(0, 1).reshape(rows, q.shape[1]), out.transpose(0, 1).reshape(rows, q.shape[1], width)
    amplitude = out.float().norm(dim=-1) / math.sqrt(width)
    return torch.stack((mark, amplitude), dim=-1).transpose(0, 1).reshape(rows, q.shape[1], 2)


def measure(model, hidden, panels, mode, batch=32):
    sample = np.concatenate([arr.ravel() for arr in panels.values()])
    positions, inverse = np.unique(sample, return_inverse=True)
    q, keys, values = prepare(model, hidden, positions, mode)
    outputs = []
    for start in range(0, len(positions), batch):
        idx = positions[start:start + batch]
        pos = torch.as_tensor(idx, device=hidden.device)
        # Rounding up the tensor stride improves GEMM alignment. The causal mask excludes its suffix.
        stop = min(len(hidden), 128 * ((int(idx[-1]) + 128) // 128))
        outputs.append(dense_rows(q[start:start + len(idx)], keys, values, pos, stop, model.attention.scaling))
    data = torch.cat(outputs).cpu().numpy()
    floor = MARK_FACTOR / np.sqrt(positions + 1)
    if not np.isfinite(data).all() or np.any(data[..., 0] < floor[:, None] - 1e-6) or data[..., 0].max() > MARK_FACTOR + 1e-6:
        raise ArithmeticError("invalid dense-attention response")
    shape = next(iter(panels.values())).shape
    return data[inverse].reshape(len(panels), *shape, *data.shape[1:]).mean(axis=2, dtype=np.float64)


def run(args):
    manifest = json.loads((args.contexts / "manifest.json").read_text())
    name = manifest["model"]
    revision = manifest["model_revision"]
    if name not in (MODEL_35_DENSE, MODEL_35_MOE) or revision != CHECKPOINTS[name][0]:
        raise ValueError("unexpected token stream revision")
    model = load_model(args.model, name)
    args.out.mkdir(parents=True, exist_ok=True)
    for context in args.ids:
        start = time.monotonic()
        tokens = np.load(args.contexts / f"context-{context:03}.npy")
        if len(tokens) != LENGTHS[-1] or hashlib.sha256(tokens.tobytes()).hexdigest() != manifest["contexts"][context]["token_sha256"]:
            raise ValueError("context length or SHA mismatch")
        panels = sample_rows(LENGTHS, args.strata, context)
        hidden = encode(model, tokens, args.block_size, model.modeling)
        torch.cuda.synchronize()
        print(f"{name} stream {context} prefix in {time.monotonic()-start:.1f}s", flush=True)
        means = []
        for mode in ("native", "yarn"):
            valid = {n: p for n, p in panels.items() if (mode, n) in COLUMN_KEYS}
            means.append(measure(model, hidden[:max(valid)], valid, mode))
        del hidden
        path = args.out / f"context-{context:03}.npz"
        with path.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, context=context, model_revision=revision, means=np.concatenate(means),
                                fields=FIELDS, strata=args.strata, block_size=args.block_size,
                                modes=[m for m, _ in COLUMN_KEYS], lengths=[n for _, n in COLUMN_KEYS])
        path.with_suffix(".part").replace(path)
        print(f"{name} stream {context} complete in {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--contexts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ids", type=int, nargs="+", required=True)
    parser.add_argument("--strata", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=8192)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.inference_mode():
        run(args)
