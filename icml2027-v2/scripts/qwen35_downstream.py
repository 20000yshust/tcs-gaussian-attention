"""Teacher-forced suffix interventions in both complete Qwen3.5 text decoders."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
import torch
from torch.nn import functional as F
from transformers import DynamicCache
from flash_attn.cute import flash_attn_func

from qwen35_budget import MODELS, checksum, readings
from qwen35_length import dense, moe, load_model, prepare
from trained_attention import angles, encode, fast_prefix, rotary, sample_rows
from trained_corpus import CHECKPOINTS


class TextWeights:
    """Load one released text layer at a time, including MoE experts."""
    def __init__(self, folder, tag):
        self.folder = folder
        self.index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
        if tag == "dense":
            self.modeling, config, self.decoder, self.norm = (dense, dense.Qwen3_5TextConfig,
                dense.Qwen3_5DecoderLayer, dense.Qwen3_5RMSNorm)
            embedding = dense.Qwen3_5TextRotaryEmbedding
        else:
            self.modeling, config, self.decoder, self.norm = (moe, moe.Qwen3_5MoeTextConfig,
                moe.Qwen3_5MoeDecoderLayer, moe.Qwen3_5MoeRMSNorm)
            embedding = moe.Qwen3_5MoeTextRotaryEmbedding
        self.config = config.from_pretrained(folder, local_files_only=True)
        self.config._attn_implementation = "eager"
        self.config._experts_implementation = "grouped_mm"
        self.rope = rotary(self.config, "yarn", torch.device("cuda"), embedding)
        if self.config.layer_types.index("full_attention") != 3 or self.config.attention_bias:
            raise ValueError("unexpected block-four attention architecture")

    def tensor(self, name):
        with safe_open(self.folder / self.index[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name).to("cuda")

    def layer(self, i):
        with torch.device("meta"):
            layer = self.decoder(self.config, i)
        prefix = f"model.language_model.layers.{i}."
        files = defaultdict(list)
        for name in layer.state_dict():
            files[self.index[prefix + name]].append(name)
        state = {}
        for filename, names in files.items():
            with safe_open(self.folder / filename, framework="pt", device="cpu") as shard:
                for name in names:
                    state[name] = shard.get_tensor(prefix + name).to("cuda")
        layer.load_state_dict(state, strict=True, assign=True)
        return layer.eval().requires_grad_(False)


class KV:
    def __init__(self, cfg, n, like):
        self.k = like.new_empty(1, n, cfg.num_key_value_heads, cfg.head_dim)
        self.v = torch.empty_like(self.k)
        self.length = 0

    def update(self, k, v, layer_idx, **kwargs):
        end = self.length + k.shape[2]
        self.k[:, self.length:end] = k.transpose(1, 2)
        self.v[:, self.length:end] = v.transpose(1, 2)
        self.length = end
        return self.k[:, :end].transpose(1, 2), self.v[:, :end].transpose(1, 2)


def attention(module, q, k, v, attention_mask, scaling, branch="full", window=0, **kwargs):
    # The SM103 head-dimension-256 FA4 kernel requires token-major contiguous tensors.
    # The released Q projection can remain head-major or interleaved after rotation.
    q, k, v = [x.transpose(1, 2).contiguous() for x in (q, k, v)]
    if branch == "zero":
        return torch.zeros_like(q), None
    if branch == "recent" and window < k.shape[1]:
        # Head dimension 256 on Blackwell supports dense FA4. Batch single-query dense calls
        # over their physical windows to implement the sliding mask exactly.
        offset = k.shape[1] - q.shape[1]
        early = max(0, window - offset - 1)
        parts = []
        if early:
            parts.append(flash_attn_func(q[:, :early], k[:, :offset+early], v[:, :offset+early],
                                         causal=True, softmax_scale=scaling)[0])
        kw, vw = [x[0].unfold(0, window, 1).permute(0, 3, 1, 2) for x in (k,v)]
        for j in range(early, q.shape[1], 8):
            length = min(8, q.shape[1] - j)
            start = offset + j + 1 - window
            qb = q[0,j:j+length].unsqueeze(1).contiguous()
            kb, vb = kw[start:start+length].contiguous(), vw[start:start+length].contiguous()
            small = flash_attn_func(qb, kb, vb, causal=False, softmax_scale=scaling)[0]
            parts.append(small[:, 0].unsqueeze(0))
        return torch.cat(parts, dim=1), None
    out = flash_attn_func(q, k, v, causal=True, softmax_scale=scaling)[0]
    return out, None


def distant_mass(q, k, scale, window, probes):
    # FP32 sums of exponentials for uniform, deterministic probe rows in the scored suffix.
    qn, kn = q.shape[2], k.shape[2]
    selected = np.linspace(0, qn - 1, probes, dtype=int)
    groups = q.shape[1] // k.shape[1]
    masses = []
    for row in selected:
        end = kn - qn + int(row) + 1
        qr = q[0, :, row].reshape(k.shape[1], groups, -1).float()
        totals, nearby = [], []
        for begin in range(0, end, 16384):
            stop = min(begin + 16384, end)
            logits = torch.bmm(qr, k[0, :, begin:stop].float().transpose(1, 2)) * scale
            totals.append(logits.logsumexp(-1))
            lo = max(0, end - window - begin)
            if lo < stop - begin:
                nearby.append(logits[..., lo:].logsumexp(-1))
        delta = torch.stack(nearby).logsumexp(0) - torch.stack(totals).logsumexp(0)
        masses.append((-delta.expm1()).clamp(0, 1).mean())
    return torch.stack(masses).cpu().numpy()


def flash_layer(layer, x, cache, pos, branch, w, window, probes, mass):
    def forward(module, q, k, v, attention_mask, scaling, **kwargs):
        if probes:
            mass.append(distant_mass(q, k, scaling, window, probes))
        return attention(module, q, k, v, attention_mask, scaling, branch=branch, window=window)
    positions = torch.arange(pos, pos + x.shape[1], device=x.device)
    with patch.object(w.modeling, "eager_attention_forward", forward):
        return layer(x, position_embeddings=angles(w.rope, x, positions), attention_mask=None, cache=cache)


def streamed(w, tokens, tail, window, probes, tile, verbose):
    ids = torch.as_tensor(tokens[:-1], device="cuda", dtype=torch.long)
    x = F.embedding(ids, w.tensor("model.language_model.embed_tokens.weight"))
    start = len(ids) - tail
    tails = {"full": x[start:][None].clone()}
    x = x[:start]
    mass = []
    with fast_prefix(w, w.modeling):
        for i, kind in enumerate(w.config.layer_types):
            layer = w.layer(i)
            linear = kind == "linear_attention"
            cache = DynamicCache(config=w.config) if linear else KV(w.config, len(ids), x)
            for pos in range(0, start, tile):
                sl = slice(pos, min(start, pos + tile))
                chunk = x[sl][None]
                if linear:
                    out = layer(chunk, position_embeddings=None, attention_mask=None, cache=cache)
                else:
                    out = flash_layer(layer, chunk, cache, pos, "full", w, window, 0, mass)
                x[sl] = out[0]
            if i == 3:
                tails.update(recent=tails["full"], zero=tails["full"], repeat=tails["full"])
            outputs = {}
            for key, h in tails.items():
                if linear:
                    # Fork before any tail update, including its convolutional state.
                    frozen_prefix = deepcopy(cache) if len(tails) > 1 else cache
                    outputs[key] = layer(h, position_embeddings=None, attention_mask=None, cache=frozen_prefix)
                else:
                    cache.length = start
                    treatment = key if i == 3 and key in ("recent", "zero") else "full"
                    outputs[key] = flash_layer(layer, h, cache, start, treatment, w,
                                               window, probes if (i == 3 and key == "full") else 0, mass)
            tails = outputs
            del layer, cache
            if verbose and (i + 1) % 8 == 0:
                torch.cuda.synchronize()
                print(f"{i+1}/{w.config.num_hidden_layers} decoder layers", flush=True)
    return tails, mass[0]


def eager_reference(w, tokens, tail, window):
    """An independent short sequence check using dense, explicit masks and one pass per branch."""
    ids = torch.as_tensor(tokens[:-1], device="cuda", dtype=torch.long)
    x = F.embedding(ids, w.tensor("model.language_model.embed_tokens.weight"))[None]
    n = len(ids)
    positions = torch.arange(n, device=x.device)
    keep = positions[:, None] >= positions[None, :]
    recent = keep & ((positions[:, None] < n - tail) | (positions[None, :] > positions[:, None] - window))
    def mask(keep):
        return x.new_zeros(n, n).masked_fill(~keep, torch.finfo(x.dtype).min)[None, None]
    masks = {"full": mask(keep), "recent": mask(recent)}
    hs = {k: x for k in ("full", "recent", "zero")}
    with fast_prefix(w, w.modeling):
        for i, kind in enumerate(w.config.layer_types):
            layer = w.layer(i)
            if i < 3:
                x = layer(hs["full"], position_embeddings=None, attention_mask=None, cache=None)
                hs = dict.fromkeys(hs, x)
                continue
            for key, h in hs.items():
                attn = kind == "full_attention"
                selected_mask = masks["recent" if i == 3 and key == "recent" else "full"] if attn else None
                with ExitStack() as ctx:
                    if i == 3 and key == "zero":
                        def zero_suffix(module, inputs, output):
                            val = output[0].clone()
                            val[:, -tail:] = 0
                            return val, output[1]
                        ctx.enter_context(layer.self_attn.register_forward_hook(zero_suffix))
                    hs[key] = layer(h, position_embeddings=angles(w.rope, h, positions) if attn else None,
                                    attention_mask=selected_mask, cache=None)
    return {k: value[:, -tail:] for k, value in hs.items()}


def score(w, hs, targets):
    norm = w.norm(w.config.hidden_size, eps=w.config.rms_norm_eps).to("cuda")
    norm.load_state_dict({"weight": w.tensor("model.language_model.norm.weight")}, assign=True)
    output = w.tensor("lm_head.weight")
    ys = torch.as_tensor(targets, device="cuda", dtype=torch.long)
    stats = []
    for pos in range(0, len(targets), 64):
        sl = slice(pos, pos + 64)
        logp = {k: F.linear(norm(v[0, sl]), output).float().log_softmax(-1) for k, v in hs.items()}
        orig = logp["full"]
        top = orig.argmax(-1)
        per = []
        for k in hs:
            lp = logp[k]
            losses = -lp.gather(1, ys[sl, None])[:, 0]
            kl = (orig.exp() * (orig - lp)).sum(-1)
            per.append(torch.stack([losses, kl, (lp.argmax(-1) != top).float()], dim=-1))
        stats.append(torch.stack(per, dim=1).cpu().numpy())
    return np.concatenate(stats)


def check_projection(folder, checkpoint, tokens):
    model = load_model(folder, checkpoint)
    n = len(tokens)
    hidden = encode(model, tokens, 8192, model.modeling)
    panels = sample_rows([n], 32, 0)
    got = readings(model, hidden, panels)[n][0][:, 2]
    positions = torch.arange(n, device="cuda")
    mask = hidden.new_zeros(n, n).masked_fill(positions[None] > positions[:, None], torch.finfo(hidden.dtype).min)
    rope = rotary(model.config, "yarn", hidden.device, model.rotary_type)
    out = model.attention(hidden[None], position_embeddings=angles(rope, hidden, positions), attention_mask=mask[None,None])[0]
    ref = out[0].float().square().mean(-1).sqrt().cpu().numpy()[panels[n]].mean(1, dtype=np.float64)
    return float(np.max(np.abs(got / ref - 1)))


def check_kernels(cfg):
    results = {}
    gen = torch.Generator(device="cuda").manual_seed(186217)
    heads, kv, width = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    for n, count, window in [(255, 32, 32), (1_000_000, 4, 32_768)]:
        # Q deliberately has head-major storage, as can occur after the released rotary operator.
        q = torch.randn(1, heads, count, width, device="cuda", dtype=torch.bfloat16, generator=gen)
        k, v = [torch.randn(1,n,kv,width,device="cuda",dtype=q.dtype,generator=gen).transpose(1,2) for _ in range(2)]
        for branch in ("full", "recent"):
            actual = attention(None, q, k, v, None, width**-.5, branch, window)[0][0].float()
            expected = []
            for row in range(count):
                end = n-count+row+1
                start = 0 if branch=="full" else max(0,end-window)
                qr = q[0,:,row].reshape(kv,heads//kv,width).float()
                logits = torch.bmm(qr,k[0,:,start:end].float().transpose(1,2)) * width**-.5
                expected.append(torch.bmm(logits.softmax(-1),v[0,:,start:end].float()).reshape(heads,width))
            reference = torch.stack(expected)
            relative = float((actual-reference).norm()/reference.norm())
            if relative > .007:
                raise ArithmeticError(f"FA4 attention mismatch on {n} keys with {branch} mask: {relative}")
            results[f"{n}_{branch}"] = relative
    return results


def probe_updates(model, tokens, d):
    """Recompute loss-study probe rows using independent dense FP32 softmax and the learned output map."""
    hidden = encode(model, tokens, 8192, model.modeling)
    start = len(tokens) - 1 - d["targets_per_stream"]
    positions = start + np.linspace(0,d["targets_per_stream"]-1,d["mass_probes"],dtype=int)
    q, keys, values = prepare(model, hidden, positions, "yarn")
    gate = model.attention.q_proj(hidden[torch.as_tensor(positions, device=hidden.device)]).view(len(q),q.shape[1],-1)
    gate = gate.chunk(2,dim=-1)[1].sigmoid()
    stats = []
    for j, pos in enumerate(positions):
        end = int(pos) + 1
        grouped = q[j].reshape(keys.shape[0],-1,q.shape[-1]).float()
        logits = torch.bmm(grouped,keys[:,:end].float().transpose(1,2))*model.attention.scaling
        full = logits.softmax(-1)
        near = logits[:,:,-d["window"]:].softmax(-1)
        all_v = values[:,:end].float()
        vectors = torch.stack([torch.bmm(full,all_v),torch.bmm(near,all_v[:,-d["window"]:])]).to(q.dtype)
        updates = model.attention.o_proj((vectors.reshape(2,*q[j].shape)*gate[j]).reshape(2,-1)).float()
        stats.append(torch.stack([full[:,:,:-d["window"]].sum(-1).mean(),updates[0].square().mean(),
                                  updates[1].square().mean(),(updates[0]-updates[1]).square().mean()]))
    return torch.stack(stats).cpu().numpy()


def run(args):
    p = json.loads(args.protocol.read_text())
    d = p["downstream"]
    checkpoint = MODELS[args.tag]
    revision, tokenizer = CHECKPOINTS[checkpoint]
    manifest = json.loads((args.contexts / "manifest.json").read_text())
    if checksum(args.model / "tokenizer.json") != tokenizer or CHECKPOINTS[manifest["model"]][1] != tokenizer:
        raise ValueError("tokenizer mismatch")
    args.out.mkdir(parents=True, exist_ok=True)
    w = TextWeights(args.model, args.tag)
    if args.check:
        if manifest["seed"] == p["fresh_seed"]:
            raise ValueError("use calibration text for the implementation check")
        tokens = np.load(args.contexts / "context-000.npy", mmap_mode="r")[:256].copy()
        h, _ = streamed(w, tokens, 32, 32, 4, 128, False)
        ref = eager_reference(w, tokens, 32, 32)
        a, b = score(w, h, tokens[-32:]), score(w, ref, tokens[-32:])
        err = np.abs(a[:, :3, 0] - b[..., 0])
        checks = dict(model=checkpoint, revision=revision, branches=d["branches"], tokens=len(tokens),
                      branch_mean_nll_streamed=a[:,:3,0].mean(0).tolist(), branch_mean_nll_eager=b[..., 0].mean(0).tolist(),
                      mean_abs_token_nll_error=err.mean(0).tolist(),
                      duplicate_clean_max_abs_nll=float(np.max(np.abs(a[:,3,0]-a[:,0,0]))),
                      projected_update_max_rel=check_projection(args.model, checkpoint, tokens),
                      attention_relative_l2_vs_dense_fp32=check_kernels(w.config),
                      hidden_relative_l2={k: ((h[k].float()-ref[k].float()).norm()/ref[k].float().norm()).item() for k in ref})
        print(json.dumps(checks), flush=True)
        (args.out / f"downstream-check-{args.tag}.json").write_text(json.dumps(checks, indent=2) + "\n")
        return
    lock = json.loads(args.locked.read_text())
    if (lock["protocol_sha256"] != checksum(args.protocol) or lock["fresh_manifest_sha256"] != checksum(args.contexts / "manifest.json")
            or manifest["seed"] != p["fresh_seed"] or not set(args.ids) <= set(d["stream_ids"])):
        raise ValueError("locked forecast or downstream texts differ from protocol")
    prefix_model = load_model(args.model, checkpoint) if args.probe_updates else None
    for i in args.ids:
        tokens = np.load(args.contexts / f"context-{i:03}.npy")
        if len(tokens) != p["endpoint"] or hashlib.sha256(tokens.tobytes()).hexdigest() != manifest["contexts"][i]["token_sha256"]:
            raise ValueError("invalid evaluation tokens")
        if args.probe_updates:
            rows = probe_updates(prefix_model,tokens,d)
            if not np.isfinite(rows).all() or np.any(rows < 0):
                raise ArithmeticError("invalid projected-update diagnostics")
            path = args.out / f"probes-{args.tag}-{i:03}.npz"
            with path.with_suffix(".part").open("wb") as f:
                np.savez_compressed(f, rows=rows, id=i, revision=revision, frozen_sha256=checksum(args.locked),
                                    token_sha256=manifest["contexts"][i]["token_sha256"])
            path.with_suffix(".part").replace(path)
            print(path.name,flush=True)
            continue
        start_time = time.monotonic()
        h, mass = streamed(w, tokens, d["targets_per_stream"], d["window"], d["mass_probes"], args.tile, True)
        stats = score(w, h, tokens[-d["targets_per_stream"]:])
        if not np.isfinite(stats).all() or not np.all((mass >= 0) & (mass <= 1)):
            raise ArithmeticError("invalid suffix scores")
        path = args.out / f"downstream-{args.tag}-{i:03}.npz"
        with path.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, scores=stats[:,:3], duplicate_clean=stats[:,3], old_mass=mass, id=i, revision=revision, frozen_sha256=checksum(args.locked),
                                token_sha256=manifest["contexts"][i]["token_sha256"], seconds=time.monotonic()-start_time, tile=args.tile)
        path.with_suffix(".part").replace(path)
        print(path.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", choices=MODELS, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--contexts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("data/qwen35-budget-protocol.json"))
    parser.add_argument("--locked", type=Path, default=Path("data/qwen35-budget-forecasts.json"))
    parser.add_argument("--ids", nargs="+", type=int, default=[])
    parser.add_argument("--tile", type=int, default=8192)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--probe-updates", action="store_true", help="compute the descriptive layer-four diagnostics on the same suffix probes")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.inference_mode():
        run(parser.parse_args())
