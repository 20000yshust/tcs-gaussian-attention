"""Verify the Qwen3.5 cached prefix, dense attention module and million-token rows."""
import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from qwen35_length import dense_rows, load_model, prepare
from trained_attention import MARK_FACTOR, angles, encode, rotary
from trained_corpus import NATIVE_LIMIT


def relative(x, y):
    return ((x.float() - y.float()).norm() / y.float().norm()).item()


def short_check(model, tokens):
    modeling, attn = model.modeling, model.attention
    ids = torch.as_tensor(tokens[:256], device="cuda", dtype=torch.long)
    with patch.object(modeling, "torch_chunk_gated_delta_rule", modeling.torch_recurrent_gated_delta_rule):
        eager = model(ids[None], None)[0]
    cached = encode(model, tokens[:256], 64, modeling)
    prefix = {"tokens": 256, "block_size": 64, "relative_l2_vs_eager_recurrence": relative(cached, eager),
              "relative_l2_vs_one_fast_block": relative(cached, encode(model, tokens[:256], 256, modeling))}
    n = 2307
    x = encode(model, tokens[:n], 1024, modeling)
    indices = np.unique(np.r_[0, 1, 2, 3, 63, 64, 1023, 1024, np.arange(7, n, 37), n-1]).astype(np.int64)
    rows = torch.as_tensor(indices, device=x.device)
    seq = torch.arange(n, device=x.device)
    mask = x.new_zeros((n, n)).masked_fill(seq[None] > seq[:, None], torch.finfo(x.dtype).min)[None, None]
    result = {}
    original = modeling.eager_attention_forward
    for mode in ("native", "yarn"):
        expected = []
        def capture(module, q, k, v, attention_mask, scaling, **kwargs):
            # Run the released attention module, capturing its head output before the output gate.
            out, weights = original(module, q, k, v, attention_mask, scaling=scaling, **kwargs)
            all_keys = modeling.repeat_kv(k, module.num_key_value_groups)
            logits = (q[:, :, rows] @ all_keys.transpose(2, 3)) * scaling + attention_mask[:, :, rows]
            mark = MARK_FACTOR * logits.float().softmax(-1).norm(dim=-1)[0].T
            amp = out[0, rows].float().norm(dim=-1) / math.sqrt(module.head_dim)
            expected.append(torch.stack((mark, amp), -1))
            return out, weights
        rope = rotary(model.config, mode, x.device, model.rotary_type)
        with patch.object(modeling, "eager_attention_forward", capture):
            attn(x[None], position_embeddings=angles(rope, x, seq), attention_mask=mask)
        q, k, v = prepare(model, x, indices, mode, tile=512)
        got = dense_rows(q, k, v, rows, n, attn.scaling)
        ref, = expected
        result[mode] = {"tokens": n, "queries": len(rows), "heads": q.shape[1],
                        "max_abs_mark": (got[..., 0]-ref[..., 0]).abs().max().item(),
                        "relative_l2_value_rms": relative(got[..., 1], ref[..., 1])}
    return prefix, result


def long_check(model, tokens):
    # Independent check processes one unpadded row at a time and sums over disjoint key tiles.
    x = encode(model, tokens, 8192, model.modeling)
    cfg, attn = model.config, model.attention
    results = {}
    for mode, n in (("native", NATIVE_LIMIT), ("yarn", len(tokens))):
        indices = np.unique([0, 32767, NATIVE_LIMIT-1, n-2, n-1]).astype(np.int64)
        q, k, v = prepare(model, x[:n], indices, mode)
        got = dense_rows(q, k, v, torch.as_tensor(indices, device=x.device), n, attn.scaling)
        reference = []
        for row, end in enumerate(indices + 1):
            grouped = q[row].reshape(cfg.num_key_value_heads, -1, attn.head_dim).float()
            pieces = []
            for start in range(0, end, 8192):
                tile = k[:, start:min(end, start + 8192)].float()
                # BF16 output logits as in eager, after independently accumulating each dot in FP32.
                pieces.append((torch.bmm(grouped, tile.transpose(1, 2)).to(q.dtype) * attn.scaling).double())
            prob = torch.cat(pieces, -1).softmax(-1)
            mark = MARK_FACTOR * prob.norm(dim=-1)
            value_sum = torch.zeros_like(grouped, dtype=torch.float64)
            for start in range(0, end, 8192):
                stop = min(end, start + 8192)
                weight = prob[..., start:stop].to(v.dtype).float()
                value_sum += torch.bmm(weight, v[:, start:stop].float()).double()
            amplitude = value_sum.to(v.dtype).float().norm(dim=-1) / math.sqrt(attn.head_dim)
            reference.append(torch.stack((mark.flatten(), amplitude.flatten()), dim=-1))
        ref = torch.stack(reference)
        results[mode] = {"positions": indices.tolist(), "heads": q.shape[1],
                         "max_abs_mark": (got[..., 0] - ref[..., 0]).abs().max().item(),
                         "relative_l2_value_rms": relative(got[..., 1], ref[..., 1])}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--contexts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    manifest = json.loads((args.contexts / "manifest.json").read_text())
    tokens = np.load(args.contexts / "context-000.npy")
    with torch.inference_mode():
        model = load_model(args.model, manifest["model"])
        prefix, short = short_check(model, tokens)
        long = long_check(model, tokens)
    report = {"model": manifest["model"], "revision": manifest["model_revision"], "stream": 0,
              "prefix": prefix, "vs_official_eager": short, "independent_key_tiles": long}
    print(json.dumps(report, indent=2), flush=True)
    if not (prefix["relative_l2_vs_eager_recurrence"] < .05 and prefix["relative_l2_vs_one_fast_block"] < .05):
        raise ArithmeticError("prefix discrepancy exceeds 5% relative L2")
    for check in (short, long):
        for err in check.values():
            if not (err["max_abs_mark"] < .002 and err["relative_l2_value_rms"] < .003):
                raise ArithmeticError("dense readout check failed")
    args.out.write_text(json.dumps(report, indent=2) + "\n")
