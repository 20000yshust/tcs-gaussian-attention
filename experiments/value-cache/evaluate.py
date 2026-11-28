"""Evaluate prefix-only V-cache precision allocation on a public causal language model.

Default inputs are pinned public Hugging Face revisions. Optional local paths support offline runs.
The intervention stores dequantized floating-point values and measures accuracy, not latency.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


MODEL = "Qwen/Qwen2.5-0.5B"
MODEL_REV = "060db6499f32faf8b98477b0a26969ef7d8b9987"
DATA = "Salesforce/wikitext"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATA_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"
PREFIX, CALIBRATION, SUFFIX, KEEP, SEED = 512, 64, 128, 64, 20261128
METHODS = ("random", "recent", "attention_mass", "normalized_mass", "recent_plus_mass",
           "noise_only", "pooled_weights_only", "pooled_risk", "row_risk")


def get_articles(data_file, tokenizer, required_length=PREFIX + SUFFIX + 1):
    lines = pq.read_table(data_file, columns=["text"])["text"].to_pylist()
    articles, body = [], []
    for line in lines:
        text = line.strip()
        if not text:
            continue
        if re.fullmatch(r"= [^=].*? =", text):
            if body:
                articles.append(body)
            body = [text]
        elif body:
            body.append(text)
    if body:
        articles.append(body)
    samples = []
    for paragraphs in articles:
        ids = tokenizer("\n".join(paragraphs), add_special_tokens=False,
                        truncation=True, max_length=required_length)["input_ids"]
        if len(ids) == required_length:
            samples.append((paragraphs[0], ids))
    return samples


def quantize_2bit(values, rng, rounding):
    """Four affine levels per token and KV head, plus the stochastic error trace."""
    low = values.amin(dim=-1, keepdim=True)
    width = (values.amax(dim=-1, keepdim=True) - low) / 3
    scaled = ((values - low) / width.clamp_min(torch.finfo(values.dtype).tiny)).clamp(0, 3)
    lower_level = scaled.floor()
    fraction = scaled - lower_level
    if rounding == "nearest":
        levels = scaled.round()
    else:
        uniform = torch.rand(fraction.shape, device=values.device, generator=rng)
        levels = lower_level + (uniform < fraction)
    recon = low + width * levels
    variance = (width.square() * fraction * (1 - fraction)).sum(dim=-1)
    return recon, variance


def moments(weights, kv_heads):
    # Query heads belonging to the same KV head are contiguous in Qwen2.
    heads, queries, keys = weights.shape
    grouped = weights.reshape(kv_heads, heads // kv_heads, queries, keys)
    mean = grouped.mean(dim=2)
    return mean, mean.square().mean(dim=1), grouped.square().mean(dim=(1, 2))


def top_mask(scores, count):
    indices = scores.topk(count, dim=1).indices
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(1, indices, True)


def choose_masks(past_weights, variance, rng):
    kv_heads, length = variance.shape
    mean, pooled, row = moments(past_weights, kv_heads)
    mass = mean.mean(dim=1)
    random = torch.rand(variance.shape, device=variance.device, generator=rng)
    recent = torch.arange(length, device=variance.device)[None, :].expand(kv_heads, -1)
    half_recent = top_mask(recent, KEEP // 2)
    visible_queries = (length - recent).clamp(max=CALIBRATION)
    masks = {
        "random": top_mask(random, KEEP),
        "recent": top_mask(recent, KEEP),
        "attention_mass": top_mask(mass, KEEP),
        "normalized_mass": top_mask(mass / visible_queries, KEEP),
        "recent_plus_mass": half_recent | top_mask(mass.masked_fill(half_recent, -torch.inf),
                                                  KEEP - KEEP // 2),
        "noise_only": top_mask(variance, KEEP),
        "pooled_weights_only": top_mask(pooled, KEEP),
        "pooled_risk": top_mask(pooled * variance, KEEP),
        "row_risk": top_mask(row * variance, KEEP),
    }
    assert all(bool(mask.sum(dim=1).eq(KEEP).all()) for mask in masks.values())
    return masks


def run_article(model, ids, device, article_index, rounding):
    tokens = torch.tensor([ids], dtype=torch.long, device=device)
    past_ids = tokens[:, :PREFIX]
    future_ids = tokens[:, PREFIX:PREFIX + SUFFIX]
    targets = tokens[0, PREFIX + 1:]
    noise_rng = torch.Generator(device=device).manual_seed(SEED + 2 * article_index)
    policy_rng = torch.Generator(device=device).manual_seed(SEED + 2 * article_index + 1)
    prefill = model.model(past_ids, use_cache=True, output_attentions=True)
    old_pairs = prefill.past_key_values.to_legacy_cache()
    layer_data = []
    for (_, value), weights in zip(old_pairs, prefill.attentions, strict=True):
        v2, variance = quantize_2bit(value[0], noise_rng, rounding)
        masks = choose_masks(weights[0, :, -CALIBRATION:, :], variance, policy_rng)
        layer_data.append((v2, variance, masks))
    del prefill

    # Only after the masks have been fixed do we inspect held-out queries or labels.
    ref = model(future_ids, past_key_values=DynamicCache.from_legacy_cache(old_pairs),
                use_cache=True, output_attentions=True)
    ref_logp = ref.logits[0].float().log_softmax(dim=-1)
    ref_prob = ref_logp.exp()
    ref_top = ref_logp.argmax(dim=-1)
    ref_nll = -ref_logp.gather(1, targets[:, None]).mean().item()
    if article_index == 0:
        direct = model(tokens[:, :-1], use_cache=False, logits_to_keep=SUFFIX)
        direct_logp = direct.logits[0].log_softmax(dim=-1)
        split_kl = (ref_prob * (ref_logp - direct_logp)).sum(dim=-1).mean().item()
        assert abs(split_kl) < 1e-4, split_kl
        del direct, direct_logp
    methods = {name: {} for name in METHODS}
    layers = len(old_pairs)
    head_stats = {name: torch.zeros(3, device=device) for name in METHODS}
    for (_, value), weights, (v2, variance, masks) in zip(
        old_pairs, ref.attentions, layer_data, strict=True
    ):
        assert weights.shape[-2:] == (SUFFIX, PREFIX + SUFFIX)
        mean, pooled, row = moments(weights[0, :, :, :PREFIX], value.shape[1])
        for name, keep in masks.items():
            low = (~keep).to(variance.dtype)
            # Mean over query heads, summed over dimensions of each head output.
            theory_pool = (pooled * variance * low).sum(dim=1).mean()
            theory_row = (row * variance * low).sum(dim=1).mean()
            actual_pool = (mean @ ((v2 - value[0]) * low[:, :, None])).square().sum(-1).mean()
            head_stats[name] += torch.stack((theory_pool, theory_row, actual_pool))
    del ref
    for name in METHODS:
        active = []
        for (key, value), (v2, variance, masks) in zip(old_pairs, layer_data, strict=True):
            selected = torch.where(masks[name][:, :, None], value[0], v2)
            active.append((key, selected.unsqueeze(0)))
        out = model(future_ids, past_key_values=DynamicCache.from_legacy_cache(tuple(active)),
                    use_cache=True, output_attentions=False)
        logp = out.logits[0].float().log_softmax(dim=-1)
        metrics = methods[name]
        metrics["next_token_kl"] = (ref_prob * (ref_logp - logp)).sum(-1).mean().item()
        metrics["nll"] = -logp.gather(1, targets[:, None]).mean().item()
        metrics["top1_agreement"] = logp.argmax(-1).eq(ref_top).float().mean().item()
        for key, computed in zip(("conditional_pooled_mse", "conditional_row_mse", "pooled_mse_draw"),
                                 (head_stats[name]/layers).tolist(), strict=True):
            metrics[key] = computed
        del out, logp
    return {"reference_nll": ref_nll, "methods": methods}


def summarize(rows):
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(rows), size=(10000, len(rows)))
    summary = {"reference_nll": np.mean([r["reference_nll"] for r in rows]).item()}
    summary["means"] = {name: {m: np.mean([r["methods"][name][m] for r in rows]).item()
                               for m in rows[0]["methods"][name]} for name in METHODS}
    # Article-paired intervals. Positive differences indicate lower candidate error.
    comparisons = {}
    for name in ("pooled_risk", "row_risk"):
        for base in ("attention_mass", "normalized_mass", "recent_plus_mass", "random",
                     "recent", "noise_only", "pooled_weights_only"):
            for metric in ("conditional_pooled_mse", "pooled_mse_draw", "conditional_row_mse",
                           "next_token_kl", "nll"):
                prev = np.array([r["methods"][base][metric] for r in rows])
                new = np.array([r["methods"][name][metric] for r in rows])
                diff = prev-new
                boot = diff[indices].mean(axis=1)
                ratios = 1-new[indices].mean(axis=1)/prev[indices].mean(axis=1)
                comparisons[f"{name}/{base}/{metric}"] = {
                    "difference": diff.mean().item(),
                    "difference_ci95": np.quantile(boot, [.025,.975]).tolist(),
                    "fraction_lower": (1-new.mean()/prev.mean()).item(),
                    "fraction_lower_ci95": np.quantile(ratios, [.025,.975]).tolist(),
                }
    summary["paired_comparisons"] = comparisons
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="local snapshot of the specified model revision")
    parser.add_argument("--data-file", type=Path, help="local WikiText-2 raw test parquet")
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    parser.add_argument("--rounding", choices=("stochastic", "nearest"), default="stochastic")
    parser.add_argument("--limit", type=int, default=0, help="optional cap for a smoke test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    where = str(args.model_dir) if args.model_dir else MODEL
    model = AutoModelForCausalLM.from_pretrained(where, revision=MODEL_REV,
            dtype=torch.float32, attn_implementation="eager", use_safetensors=True).to(args.device).eval()
    tokenizer = AutoTokenizer.from_pretrained(where, revision=MODEL_REV)
    data_file = args.data_file or hf_hub_download(DATA, DATA_FILE, repo_type="dataset", revision=DATA_REV)
    samples = get_articles(data_file, tokenizer)
    if args.limit:
        samples = samples[:args.limit]
    assert samples
    print("eligible articles used",len(samples), flush=True)
    rows = []
    with torch.inference_mode():
        for index, (title, ids) in enumerate(samples):
            row = run_article(model, ids, args.device, index, args.rounding)
            row["article"] = title
            rows.append(row)
            if (index+1) % 10 == 0 or index == len(samples)-1:
                print("evaluated articles",len(rows),flush=True)
    report = {"model": MODEL, "model_revision": MODEL_REV, "dataset": DATA, "data_revision": DATA_REV,
              "split": DATA_FILE, "prefix_tokens": PREFIX, "calibration_queries": CALIBRATION,
              "suffix_tokens_per_article": SUFFIX, "protected_per_kv_head": KEEP, "seed": SEED,
              "rounding": args.rounding,
              "quantizer": "affine 2-bit per token and KV head, FP32 reconstruction",
              "conditional_head_risk": "exact fixed-weight expectation under stochastic rounding; surrogate under nearest",
              "model_dtype": "float32", "torch": str(torch.__version__),
              "transformers": transformers.__version__, "device": args.device,
              "articles": len(rows), "tokens_evaluated": len(rows)*SUFFIX,
              "summary": summarize(rows), "by_article": rows}
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report["summary"]["means"],indent=2),flush=True)


if __name__ == "__main__":
    main()
