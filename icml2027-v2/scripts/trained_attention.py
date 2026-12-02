"""Shared text positions, causal-prefix kernels and row sampling for the trained checkpoints."""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import math
from unittest.mock import patch

import numpy as np
import torch
from transformers import DynamicCache

from trained_corpus import LENGTHS, NATIVE_LIMIT


MARK_FACTOR = math.sqrt(2 / math.pi)
FIELDS = ("gaussian_mark", "native_value_rms")
COLUMN_KEYS = [(mode, n) for mode in ("native", "yarn") for n in LENGTHS
               if mode == "yarn" or n <= NATIVE_LIMIT]
ROW_SEED = 860239


def sample_rows(lengths, count, context):
    # The equal-area strata partition [0,1); the mixture is exactly uniform on integer positions.
    uniforms = np.random.default_rng([ROW_SEED, context]).random((2, count))
    quantiles = (np.arange(count) + uniforms) / count
    return {n: (n * quantiles).astype(np.int64) for n in lengths}


def angles(rope, x, positions):
    return rope(x, positions.view(1, 1, -1))


@contextmanager
def fast_prefix(model, modeling):
    """Dispatch the official decoder to installed FLA, causal-conv1d and grouped MoE kernels."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from causal_conv1d import causal_conv1d_fn

    def delta(q, k, v, **kwargs):
        # FLA 0.4.2 expects one Q/K per value head; upstream eager repeats the same way.
        repeats = v.shape[2] // k.shape[2]
        return chunk_gated_delta_rule(q.repeat_interleave(repeats, dim=2),
                                      k.repeat_interleave(repeats, dim=2), v, **kwargs)

    previous = model.config._experts_implementation
    model.config._experts_implementation = "grouped_mm"
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(modeling, "torch_chunk_gated_delta_rule", delta))
            stack.enter_context(patch.object(modeling, "causal_conv1d_fn", causal_conv1d_fn))
            yield
    finally:
        model.config._experts_implementation = previous


def encode(model, tokens, block_size, modeling):
    device = model.embed_tokens.weight.device
    ids = torch.as_tensor(tokens, device=device, dtype=torch.long)
    hidden = model.embed_tokens.weight.new_empty((len(ids), model.config.hidden_size))
    cache = DynamicCache(config=model.config)
    with fast_prefix(model, modeling):
        for start in range(0, len(ids), block_size):
            chunk = ids[start:start + block_size]
            hidden[start:start + len(chunk)] = model(chunk[None], cache)[0]
    return hidden


def rotary(config, mode, device, embedding_type):
    config = deepcopy(config)
    if mode == "yarn":
        config.rope_parameters.update(rope_type="yarn", factor=4.0,
                                      original_max_position_embeddings=NATIVE_LIMIT)
        config.max_position_embeddings = 1_000_000
    elif mode != "native":
        raise ValueError(mode)
    return embedding_type(config).to(device)
