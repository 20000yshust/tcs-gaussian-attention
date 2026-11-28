"""Single-token GQA on byte-packed V, for full causal Qwen2 BF16 inference on an NVIDIA GPU."""
from contextlib import contextmanager
from dataclasses import dataclass
from types import MethodType

import torch
import triton
import triton.language as tl
from flash_attn import flash_attn_with_kvcache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from packed_cache import PackedPrefix, Segment, encode_prefix, layout_for, prepare_layer


BLOCK = 64


@triton.jit
def _read_segment(Keys, Data, Affine, head, n, d, START, COUNT, PREFIX, D: tl.constexpr, BITS: tl.constexpr):
    valid = n < COUNT
    key_idx = ((head * PREFIX + START + n[:, None]) * D + d[None, :])
    key = tl.load(Keys + key_idx, mask=valid[:, None], other=0)
    row = head * COUNT + n
    if BITS == 16:
        value = tl.load(Data + row[:, None] * D + d[None, :], mask=valid[:, None], other=0)
    else:
        LANES: tl.constexpr = 8 // BITS
        idx = row[:, None] * (D // LANES) + d[None, :] // LANES
        raw = tl.load(Data + idx, mask=valid[:, None], other=0).to(tl.int32)
        code = (raw >> ((d[None, :] % LANES) * BITS)) & ((1 << BITS) - 1)
        low = tl.load(Affine + row * 2, mask=valid, other=0).to(tl.float32)
        step = tl.load(Affine + row * 2 + 1, mask=valid, other=0).to(tl.float32)
        value = (code.to(tl.float32) * step[:, None] + low[:, None]).to(tl.bfloat16)
    return key, value, valid


@triton.jit(do_not_specialize=["N0", "N1", "N2", "CAP", "NT"])
def _partial_attention(Q, Keys, V0, A0, V1, A1, V2, A2, TK, TV, NewK, NewV, Seq,
                       Partial, LSE, H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                       N0, N1, N2,
                       B0: tl.constexpr, B1: tl.constexpr, B2: tl.constexpr,
                       CAP, NT, BN: tl.constexpr, R: tl.constexpr):
    head = tl.program_id(0)
    tile = tl.program_id(1)
    T0 = (N0 + BN - 1) // BN
    T1 = (N1 + BN - 1) // BN
    T2 = (N2 + BN - 1) // BN
    P = N0 + N1 + N2
    d = tl.arange(0, D)
    col = tl.arange(0, BN)
    group = tl.arange(0, R)
    q = tl.load(Q + (head * G + group[:, None]) * D + d[None, :], mask=group[:, None] < G, other=0)
    if tile < T0:
        k, v, valid = _read_segment(Keys, V0, A0, head, tile * BN + col, d, 0, N0, P, D, B0)
    elif tile < T0 + T1:
        k, v, valid = _read_segment(Keys, V1, A1, head, (tile - T0) * BN + col, d, N0, N1, P, D, B1)
    elif tile < T0 + T1 + T2:
        k, v, valid = _read_segment(Keys, V2, A2, head, (tile - T0 - T1) * BN + col, d,
                                    N0 + N1, N2, P, D, B2)
    else:
        n = (tile - T0 - T1 - T2) * BN + col
        previous = tl.load(Seq + head // H) - P
        current = (n == previous) & (n < CAP)
        valid = (n <= previous) & (n < CAP)
        off = (head * CAP + n[:, None]) * D + d[None, :]
        old_k = tl.load(TK + off, mask=(n[:, None] < previous) & (n[:, None] < CAP), other=0)
        old_v = tl.load(TV + off, mask=(n[:, None] < previous) & (n[:, None] < CAP), other=0)
        new_k = tl.load(NewK + head * D + d)
        new_v = tl.load(NewV + head * D + d)
        k = tl.where(current[:, None], new_k[None, :], old_k)
        v = tl.where(current[:, None], new_v[None, :], old_v)
        # Precisely one tile owns the new token for this batch element and KV head.
        tl.store(TK + off, new_k[None, :], mask=current[:, None])
        tl.store(TV + off, new_v[None, :], mask=current[:, None])
    logits = tl.dot(q, tl.trans(k)) * (1.0 / tl.sqrt(float(D)))
    logits = tl.where(valid[None, :], logits, -float("inf"))
    m = tl.max(logits, 1)
    m = tl.where(tl.sum(valid.to(tl.int32), 0) > 0, m, 0.)
    weights = tl.exp(logits - m[:, None])
    total = tl.sum(weights, 1)
    num = tl.dot(weights.to(tl.bfloat16), v)
    out = num / tl.maximum(total[:, None], 1.e-30)
    idx = (head * NT + tile) * G + group
    tl.store(Partial + idx[:, None] * D + d[None, :], out, mask=group[:, None] < G)
    tl.store(LSE + idx, tl.where(total > 0, m + tl.log(total), -float("inf")), mask=group < G)


@triton.jit
def _merge(Partial, LSE, Out, G: tl.constexpr, D: tl.constexpr, NT: tl.constexpr,
           PAD: tl.constexpr):
    head = tl.program_id(0)
    group = tl.program_id(1)
    tile = tl.arange(0, PAD)
    d = tl.arange(0, D)
    off = (head * NT + tile) * G + group
    z = tl.load(LSE + off, mask=tile < NT, other=-float("inf"))
    weight = tl.exp(z - tl.max(z, 0))
    value = tl.load(Partial + off[:, None] * D + d[None, :], mask=tile[:, None] < NT, other=0)
    merged = tl.sum(weight[:, None] * value, 0) / tl.sum(weight, 0)
    tl.store(Out + (head * G + group) * D + d, merged)


@dataclass
class MixedLayer:
    prefix: PackedPrefix
    tail_k: torch.Tensor
    tail_v: torch.Tensor

    def tensors(self):
        yield from self.prefix.tensors()
        yield self.tail_k
        yield self.tail_v


@dataclass
class DenseLayer:
    key: torch.Tensor
    value: torch.Tensor

    def tensors(self):
        return self.key, self.value


def dense_layer(key, value, capacity):
    batch, heads, length, dim = key.shape
    size = (batch, length + capacity, heads, dim)
    k, v = key.new_empty(size), value.new_empty(size)
    k[:, :length].copy_(key.transpose(1, 2))
    v[:, :length].copy_(value.transpose(1, 2))
    return DenseLayer(k, v)


def mixed_layer(prefix, capacity):
    batch, heads, _, dim = prefix.keys.shape
    size = (batch, heads, capacity, dim)
    return MixedLayer(prefix, prefix.keys.new_empty(size), prefix.keys.new_empty(size))


def reserved_layers(pairs, policy, capacity):
    """Allocate a contiguous tensor across all layers for each persistent cache field."""
    key = pairs[0][0]
    batch, heads, length, dim = key.shape
    num_layers = len(pairs)
    if policy == "flash_arena":
        shape = (num_layers, batch, length + capacity, heads, dim)
        keys, values = key.new_empty(shape), key.new_empty(shape)
        return [DenseLayer(keys[i], values[i]) for i in range(num_layers)]
    leading = (num_layers, batch, heads)
    keys = key.new_empty((*leading, length, dim))
    tail_k = key.new_empty((*leading, capacity, dim))
    tail_v = torch.empty_like(tail_k)
    layout = [(16, length)] if policy == "dense_arena" else layout_for("two_four_risk", length)
    slabs = []
    for bits, count in layout:
        if count == 0:
            continue
        data = key.new_empty((*leading, count, dim if bits == 16 else dim*bits//8),
                             dtype=key.dtype if bits == 16 else torch.uint8)
        params = None if bits == 16 else key.new_empty((*leading, count, 2))
        slabs.append(Segment(bits, data, params))
    result = []
    for i in range(num_layers):
        segments = [Segment(s.bits, s.data[i], s.affine[i] if s.affine is not None else None) for s in slabs]
        result.append(MixedLayer(PackedPrefix(keys[i], segments), tail_k[i], tail_v[i]))
    return result


def make_workspace(layer, query_heads):
    batch, heads, _, dim = layer.prefix.keys.shape
    groups = query_heads // heads
    tiles = sum(triton.cdiv(s.data.size(2), BLOCK) for s in layer.prefix.segments)
    tiles += triton.cdiv(layer.tail_k.size(2), BLOCK)
    shape = (batch, heads, tiles, groups)
    new = layer.tail_k.new_empty
    return new((*shape, dim), dtype=torch.float32), new(shape, dtype=torch.float32)


def packed_attention(q, k, v, seq, layer, workspace):
    """seq counts valid tokens before this append. Caller reserves sufficient tail capacity."""
    keys = layer.prefix.keys
    batch, heads, length, dim = keys.shape
    groups = q.size(2) // heads
    partial, lse = workspace
    tiles = lse.size(2)
    ptrs, counts, bits = [], [], []
    for segment in layer.prefix.segments:
        ptrs.extend([segment.data, segment.affine if segment.affine is not None else keys])
        counts.append(segment.data.size(2))
        bits.append(segment.bits)
    while len(counts) < 3:
        ptrs.extend([keys, keys])
        counts.append(0)
        bits.append(16)
    out = torch.empty_like(q)
    _partial_attention[(batch * heads, tiles)](q, keys, *ptrs, layer.tail_k, layer.tail_v, k, v,
        seq, partial, lse, heads, groups, dim, *counts, *bits, layer.tail_k.size(2), tiles, BLOCK,
        max(16, triton.next_power_of_2(groups)), num_warps=4)
    _merge[(batch * heads, groups)](partial, lse, out, groups, dim, tiles, triton.next_power_of_2(tiles))
    return out


def build_layers(model, pairs, queries, policy, capacity):
    if model.config.model_type != "qwen2" or model.model.has_sliding_layers:
        raise ValueError("This prototype supports full causal Qwen2 only")
    if capacity < 1:
        raise ValueError("A nonempty tail is required")
    layers = []
    if policy in ("flash_arena", "dense_arena", "two_four_arena"):
        layers = reserved_layers(pairs, policy, capacity)
        for i, ((key, value), layer) in enumerate(zip(pairs, layers, strict=True)):
            if policy == "flash_arena":
                layer.key[:, :key.size(2)].copy_(key.transpose(1, 2))
                layer.value[:, :key.size(2)].copy_(value.transpose(1, 2))
            elif policy == "dense_arena":
                layer.prefix.keys.copy_(key)
                layer.prefix.segments[0].data.copy_(value)
            else:
                prep = prepare_layer(model, key, value, queries[i], ["two_four_risk"])
                encode_prefix(key, value, prep, "two_four_risk", destination=layer.prefix)
        work = () if policy == "flash_arena" else make_workspace(layers[0], model.config.num_attention_heads)
        return layers, work
    if policy == "bf16":
        return [dense_layer(k, v, capacity) for k, v in pairs], ()
    for i, (k, v) in enumerate(pairs):
        if policy == "dense_split":
            packed = PackedPrefix(k.clone(memory_format=torch.contiguous_format),
                                  [Segment(16, v.clone(memory_format=torch.contiguous_format), None)])
        else:
            query = queries[i] if queries else None
            prepared = prepare_layer(model, k, v, query, [policy])
            packed, _ = encode_prefix(k, v, prepared, policy)
        layers.append(mixed_layer(packed, capacity))
    return layers, make_workspace(layers[0], model.config.num_attention_heads)


@contextmanager
def decoding(model, layers, workspace, seq):
    def attention(module, hidden_states, position_embeddings, **kwargs):
        batch = hidden_states.size(0)
        shape = (batch, 1, -1, module.head_dim)
        q, k, v = (proj(hidden_states).view(shape) for proj in (module.q_proj, module.k_proj, module.v_proj))
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings, unsqueeze_dim=2)
        layer = layers[module.layer_idx]
        if isinstance(layer, DenseLayer):
            out = flash_attn_with_kvcache(q, layer.key, layer.value, k=k, v=v, cache_seqlens=seq)
        else:
            out = packed_attention(q, k, v, seq, layer, workspace)
        return module.o_proj(out.reshape(batch, 1, -1)), None

    modules = [block.self_attn for block in model.model.layers]
    originals = [module.forward for module in modules]
    try:
        for module in modules:
            module.forward = MethodType(attention, module)
        yield
    finally:
        for module, old in zip(modules, originals, strict=True):
            module.forward = old


def next_logits(model, ids, seq):
    pos = seq.long()[:, None]
    return model(ids, position_ids=pos, cache_position=pos[0], attention_mask={"full_attention": None},
                 use_cache=False, logits_to_keep=1).logits[:, -1]
