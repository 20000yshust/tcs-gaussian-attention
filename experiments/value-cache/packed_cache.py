"""Prefix V-cache formats for Qwen2 full causal attention, with BF16 K and an exact recent tail."""
from dataclasses import dataclass

import torch
from transformers.models.qwen2.modeling_qwen2 import rotate_half

from evaluate import CALIBRATION


POLICIES = ("two_full", "mixed_mass", "mixed_risk", "two_four_mass", "two_four_risk", "uniform4")
MATCHED_SCORES = ("two_four_risk", "two_four_row_gain", "two_four_mass_gain", "two_four_mass_rmse")
TWO_FOUR = ("two_four_mass", *MATCHED_SCORES)


def capture_prefix(model, tokens, need_scores=True):
    """Keep only the final calibration queries. Never request a square attention matrix."""
    queries, hooks = [], []
    if need_scores:
        def capture(module, args, output):
            queries.append(output[:, -CALIBRATION:].contiguous().clone())
        hooks = [layer.self_attn.q_proj.register_forward_hook(capture) for layer in model.model.layers]
    try:
        output = model.model(tokens, use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    return output.past_key_values.to_legacy_cache(), queries


def importance(model, raw_query, key, with_row_moment=False):
    batch, kv_heads, length, dim = key.shape
    last = raw_query.size(1)
    pos = torch.arange(length - last, length, device=key.device)
    cos, sin = model.model.rotary_emb(raw_query, pos[None])
    query = raw_query.view(batch, last, -1, dim).transpose(1, 2)
    query = query * cos[:, None] + rotate_half(query) * sin[:, None]
    query = query.reshape(batch, kv_heads, -1, last, dim)
    scores = torch.einsum("bhgtd,bhkd->bhgtk", query.float(), key.float()) * dim**-0.5
    invisible = torch.arange(length, device=key.device)[None, :] > pos[:, None]
    weights = scores.masked_fill_(invisible, -torch.inf).softmax(dim=-1)
    row_moment = weights.square().mean(dim=(2, 3)) if with_row_moment else None
    past = weights.mean(dim=-2)
    del weights
    return past.mean(dim=2), past.square().mean(dim=2), row_moment


@dataclass
class Quantized:
    codes: torch.Tensor
    affine: torch.Tensor
    sq_error: torch.Tensor


def quantize(value, bits, need_legacy=False):
    value32 = value.float()
    low = value32.amin(-1)
    step = (value32.amax(-1) - low) / ((1 << bits) - 1)
    affine = torch.stack((low, step), -1).bfloat16()
    stored_step = affine[..., 1].float()
    scaled = (value32 - low[..., None]) / stored_step.clamp_min(1.e-30)[..., None]
    codes = scaled.round().clamp_(0, (1 << bits) - 1).to(torch.uint8)
    restored = (low[..., None] + stored_step[..., None] * codes.float()).bfloat16()
    error = (restored.float() - value32).square().sum(-1)
    variance = None
    if need_legacy:
        raw = ((value32 - low[..., None]) / step.clamp_min(1.e-30)[..., None]).clamp_(0, 3)
        fraction = raw.frac()
        variance = (fraction * (1 - fraction)).sum(-1) * step.square()
    return Quantized(codes, affine, error), variance


def prepare_layer(model, key, value, raw_query, policies):
    if value.dtype != torch.bfloat16 or value.size(-1) != 64:
        raise ValueError("This layout expects BF16 values and a head dimension of 64")
    needed = set()
    for policy in policies:
        needed.update((2, 4) if policy in TWO_FOUR else
                      {"two_full": (2,), "mixed_mass": (2, 4, 8), "mixed_risk": (2, 4, 8), "uniform4": (4,)}[policy])
    quant = {}
    legacy = None
    for bits in sorted(needed):
        quant[bits], variance = quantize(value, bits, bits == 2 and "two_full" in policies)
        if variance is not None:
            legacy = variance
    mass = risk = row = None
    if any(policy != "uniform4" for policy in policies):
        mass, risk, row = importance(model, raw_query, key, "two_four_row_gain" in policies)
    return quant, legacy, mass, risk, row


def layout_for(policy, length):
    high = length // 8
    if policy == "uniform4":
        return [(4, length)]
    if policy == "two_full":
        return [(2, length - high), (16, high)]
    if policy in TWO_FOUR:
        count = 27 * high // 4
        return [(2, length - count), (4, count)]
    if policy in ("mixed_risk", "mixed_mass"):
        mid = 15 * high // 4
        return [(2, length - mid - high), (4, mid), (8, high)]
    raise ValueError(policy)


def allocate(policy, value, prepared):
    quant, variance, mass, risk, row = prepared
    layout = layout_for(policy, value.size(2))
    if policy == "uniform4":
        return layout, None
    if policy == "two_full":
        high = layout[-1][1]
        rank = (risk * variance).argsort(dim=-1, descending=True, stable=True)
        return layout, torch.cat((rank[..., high:], rank[..., :high]), -1)
    if policy in TWO_FOUR:
        count = layout[-1][1]
        e2, e4 = quant[2].sq_error, quant[4].sq_error
        if policy == "two_four_mass":
            score = mass
        elif policy == "two_four_mass_rmse":
            dim = value.size(-1)
            score = mass * ((e2/dim).sqrt() - (e4/dim).sqrt())
        else:
            weight = {"two_four_risk": risk, "two_four_mass_gain": mass, "two_four_row_gain": row}[policy]
            score = weight * (e2 - e4)
        rank = score.argsort(dim=-1, descending=True, stable=True)
        return layout, torch.cat((rank[..., count:], rank[..., :count]), -1)
    mid, high = layout[1][1], layout[2][1]
    if policy == "mixed_mass":
        rank = mass.argsort(dim=-1, descending=True, stable=True)
        order = torch.cat((rank[..., high + mid:], rank[..., high:high + mid], rank[..., :high]), -1)
    elif policy == "mixed_risk":
        promote = risk * (quant[2].sq_error - quant[4].sq_error)
        rank = promote.argsort(dim=-1, descending=True, stable=True)
        candidates = rank[..., :mid + high]
        upgrade = risk * (quant[4].sq_error - quant[8].sq_error)
        within = upgrade.gather(2, candidates).argsort(dim=-1, descending=True, stable=True)
        promoted = candidates.gather(2, within)
        order = torch.cat((rank[..., mid + high:], promoted[..., high:], promoted[..., :high]), -1)
    else:
        raise ValueError(policy)
    return layout, order


def pack_codes(codes, bits):
    if bits == 8:
        return codes.contiguous()
    lanes = 8 // bits
    shifts = torch.arange(lanes, device=codes.device, dtype=torch.uint8) * bits
    return (codes.unflatten(-1, (-1, lanes)) << shifts).sum(dim=-1, dtype=torch.uint8)


def read_codes(packed, bits):
    if bits == 8:
        return packed
    shifts = torch.arange(8 // bits, device=packed.device, dtype=torch.uint8) * bits
    return ((packed.unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).flatten(-2)


@dataclass
class Segment:
    bits: int
    data: torch.Tensor
    affine: torch.Tensor | None

    def restore(self):
        if self.bits == 16:
            return self.data
        codes = read_codes(self.data, self.bits)
        return (self.affine[..., :1].float() + self.affine[..., 1:].float() * codes.float()).bfloat16()


def take(x, order, out=None):
    return torch.gather(x, 2, order[..., None].expand(*order.shape, x.size(-1)), out=out)


@dataclass
class PackedPrefix:
    keys: torch.Tensor
    segments: list[Segment]

    def tensors(self):
        yield self.keys
        for s in self.segments:
            yield s.data
            if s.affine is not None:
                yield s.affine

    def restore_chronological(self, order):
        values = torch.cat([s.restore() for s in self.segments], dim=2)
        if order is None:
            return self.keys, values
        inverse = order.argsort(dim=-1)
        return take(self.keys, inverse), take(values, inverse)


def encode_prefix(key, value, prepared, policy, destination=None):
    """order is a temporary for offline verification. Decoding keeps only the PackedPrefix."""
    quant = prepared[0]
    layout, order = allocate(policy, value, prepared)
    dest_k = destination.keys if destination is not None else None
    if order is None:
        keys = key.clone(memory_format=torch.contiguous_format) if dest_k is None else dest_k.copy_(key)
    else:
        keys = take(key, order, out=dest_k)
    segments, start = [], 0
    for bits, count in layout:
        if not count:
            continue
        indices = None if order is None else order[..., start:start + count]
        source = value if bits == 16 else quant[bits].codes
        selected = source.contiguous() if indices is None else take(source, indices)
        dst = destination.segments[len(segments)] if destination is not None else None
        if bits == 16:
            segments.append(Segment(bits, selected if dst is None else dst.data.copy_(selected), None))
        else:
            affine = quant[bits].affine
            dest_params = dst.affine if dst is not None else None
            if indices is None:
                params = affine.contiguous() if dest_params is None else dest_params.copy_(affine)
            else:
                params = take(affine, indices, out=dest_params)
            packed = pack_codes(selected, bits)
            segments.append(Segment(bits, packed if dst is None else dst.data.copy_(packed), params))
        start += count
    return PackedPrefix(keys, segments), order


def storage_bytes(tensors):
    """Count unique underlying allocations, including excess storage retained by any view."""
    sizes = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}
    return sum(sizes.values())
