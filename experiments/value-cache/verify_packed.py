"""Check byte packing, cache appends across tile boundaries, and full Qwen2 predictions."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from evaluate import DATA, DATA_FILE, DATA_REV, MODEL, MODEL_REV, SEED, get_articles
from packed_cache import (POLICIES, allocate, capture_prefix, encode_prefix, pack_codes,
                          prepare_layer, quantize, read_codes, storage_bytes)
from packed_decode import build_layers, decoding, make_workspace, mixed_layer, next_logits, packed_attention


def synthetic():
    B, H, D, G, cap = 2, 2, 64, 7, 69
    results = []
    for bits in (2, 4, 8):
        codes = torch.arange(256, device="cuda").remainder(2**bits).to(torch.uint8).reshape(4, 64)
        packed = pack_codes(codes, bits)
        assert packed.nbytes == codes.numel() * bits // 8
        assert torch.equal(codes, read_codes(packed, bits))
    for p in (7, 137):
        key = torch.randn(B, H, p, D, device="cuda", dtype=torch.bfloat16)
        value = torch.randn_like(key)
        value[:, :, 0] = 1.5
        quant = {bits: quantize(value, bits)[0] for bits in (2, 4, 8)}
        fake = torch.rand(3, B, H, p, device="cuda")
        prepared = quant, *fake.unbind(), None
        for method in POLICIES:
            prefix, order = encode_prefix(key, value, prepared, method)
            restored_k, restored_v = prefix.restore_chronological(order)
            assert torch.equal(restored_k, key)
            # Reconstruct each token directly from independently selected levels in chronological order.
            layout, _ = allocate(method, value, prepared)
            expect = torch.empty_like(value)
            start, v_bytes = 0, 0
            natural = torch.arange(p, device="cuda").expand(B, H, -1)
            for bits, count in layout:
                idx = (natural if order is None else order)[..., start:start+count]
                source = value
                if bits != 16:
                    x = quant[bits]
                    source = (x.affine[..., :1].float() + x.affine[..., 1:].float()*x.codes.float()).bfloat16()
                idx = idx[..., None].expand(B, H, count, D)
                expect.scatter_(2, idx, source.gather(2, idx))
                v_bytes += count * ((D*bits//8 + 4) if bits != 16 else 2*D)
                start += count
            assert torch.equal(restored_v, expect)
            assert torch.all(expect[:, :, 0] == 1.5)
            assert storage_bytes(prefix.tensors()) == B * H * (p*D*2 + v_bytes)
            layer = mixed_layer(prefix, cap)
            work = make_workspace(layer, H*G)
            tail_k, tail_v = torch.randn_like(layer.tail_k), torch.randn_like(layer.tail_v)
            layer.tail_k.copy_(tail_k)
            layer.tail_v.copy_(tail_v)
            offsets = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
            rows = torch.arange(B, device="cuda")
            max_abs, max_rel = 0., 0.
            for t in range(cap - 2):
                q = torch.randn(B, 1, H*G, D, device="cuda", dtype=torch.bfloat16)
                k = torch.randn(B, 1, H, D, device="cuda", dtype=torch.bfloat16)
                v = torch.randn_like(k)
                at = offsets + t
                tail_k[rows, :, at.long()] = k[:, 0]
                tail_v[rows, :, at.long()] = v[:, 0]
                out = packed_attention(q, k, v, p+at, layer, work).reshape(B, H, G, D).float()
                if t in (0, 1, 61, 62, 63, 64, 65, 66):
                    keys, values = torch.cat((key, tail_k), 2), torch.cat((expect, tail_v), 2)
                    scores = torch.einsum("bhgd,bhnd->bhgn", q.reshape(B,H,G,D).float(), keys.float())/8
                    invisible = torch.arange(p+cap, device="cuda")[None, :] > (p+at)[:, None]
                    prob = scores.masked_fill(invisible[:, None, None], -torch.inf).softmax(-1)
                    ref = torch.einsum("bhgn,bhnd->bhgd", prob, values.float())
                    max_abs = max(max_abs, float((ref-out).abs().max()))
                    max_rel = max(max_rel, float((ref-out).norm()/ref.norm()))
            assert torch.equal(tail_k, layer.tail_k) and torch.equal(tail_v, layer.tail_v)
            assert max_abs < 0.04 and max_rel < 0.01, (p, method, max_abs, max_rel)
            results.append(dict(prefix=p, method=method, max_absolute=max_abs, max_relative_l2=max_rel))
    return results


def predictions(model, articles):
    ids = torch.tensor([x[1] for x in articles[:4]], device="cuda")
    p, steps = 512, 32
    pairs, queries = capture_prefix(model, ids[:, :p])
    results = {}
    for method in ("bf16", "two_full", "mixed_risk", "two_four_risk", "uniform4", "two_four_arena"):
        layers, work = build_layers(model, pairs, queries, method, steps)
        ordered = []
        for (k, v), q, layer in zip(pairs, queries, layers, strict=True):
            if method == "bf16":
                ordered.append((k, v))
            else:
                policy = "two_four_risk" if method == "two_four_arena" else method
                prep = prepare_layer(model, k, v, q, [policy])
                prefix, order = encode_prefix(k, v, prep, policy)
                if method == "two_four_arena":
                    assert all(torch.equal(x, y) for x, y in zip(prefix.tensors(),
                               layer.prefix.tensors(), strict=True))
                ordered.append(prefix.restore_chronological(order))
        cache = DynamicCache.from_legacy_cache(tuple(ordered))
        logp = model(ids[:, p:p+steps], past_key_values=cache, use_cache=True).logits.float().log_softmax(-1)
        seq = torch.full((ids.size(0),), p, device="cuda", dtype=torch.int32)
        with decoding(model, layers, work, seq):
            serial = []
            for t in range(steps):
                serial.append(next_logits(model, ids[:, p+t:p+t+1], seq).float().log_softmax(-1))
                seq.add_(1)
        serial = torch.stack(serial, 1)
        kl = (logp.exp() * (logp-serial)).sum(-1)
        top = (logp.argmax(-1) == serial.argmax(-1)).float().mean()
        assert kl.mean() < 0.005 and top > 0.90, (method, kl.mean().item(), top.item())
        results[method] = dict(mean_kl=float(kl.mean()), max_kl=float(kl.max()), top1_agreement=float(top))
    return results


def verify_layout_on_words(model, tok, dataset, previous):
    from packed_quality import greedy_correct, samples_for
    rows = json.loads(previous.read_text())
    assert rows["backend"] == "serial_greedy_packed_or_flash" and rows["model_revision"] == MODEL_REV
    before = {r["id"]: r["two_four_risk"] for r in rows["rows"]}
    groups = defaultdict(list)
    for row in samples_for("lambada", dataset, tok):
        groups[len(row[1])].append(row)
    changed, total, score = [], 0, 0
    for group in groups.values():
        for i in range(0, len(group), 28):
            batch = group[i:i+28]
            prefix = torch.tensor([r[1] for r in batch], device=model.device)
            pairs, qs = capture_prefix(model, prefix)
            layers, _ = build_layers(model, pairs, qs, "two_four_arena", max(len(r[3]) for r in batch))
            for row, flag in zip(batch, greedy_correct(model, batch, layers), strict=True):
                total += 1
                score += flag
                if flag != before[row[0]]:
                    changed.append(row[0])
    assert total == len(before)
    return dict(examples=total, correct=score, changed_correctness_ids=changed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--data-file", type=Path)
    p.add_argument("--lambada-result", type=Path, help="verify the contiguous layout on identical greedy examples")
    p.add_argument("--lambada-file", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    where = str(a.model_dir) if a.model_dir else MODEL
    data = a.data_file or hf_hub_download(DATA, DATA_FILE, repo_type="dataset", revision=DATA_REV)
    tok = AutoTokenizer.from_pretrained(where, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(where, revision=MODEL_REV, dtype=torch.bfloat16,
                attn_implementation="sdpa", use_safetensors=True).cuda().eval()
    with torch.inference_mode():
        report = dict(seed=SEED, model_revision=MODEL_REV, wikitext_revision=DATA_REV,
                      gpu=torch.cuda.get_device_name(), synthetic=synthetic(),
                      first_four_articles_32_positions=predictions(model, get_articles(data, tok)))
        if a.lambada_result:
            from packed_quality import LAMBADA, LAMBADA_FILE, LAMBADA_REV
            words = a.lambada_file or hf_hub_download(LAMBADA, LAMBADA_FILE, repo_type="dataset", revision=LAMBADA_REV)
            report["contiguous_layout_greedy"] = verify_layout_on_words(model, tok, words, a.lambada_result)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["first_four_articles_32_positions"], indent=2))


if __name__ == "__main__":
    main()
