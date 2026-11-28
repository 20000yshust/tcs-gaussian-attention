"""Measure packed prefix formats on WikiText and greedy LAMBADA final-word completion."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from evaluate import DATA, DATA_FILE, DATA_REV, MODEL, MODEL_REV, PREFIX, SEED, SUFFIX, get_articles
from packed_cache import MATCHED_SCORES, POLICIES, capture_prefix, encode_prefix, prepare_layer


LAMBADA = "EleutherAI/lambada_openai"
LAMBADA_REV = "900124bf3b8235c6daf21033af9948b3f07346c4"
LAMBADA_FILE = "en/test/en.parquet"


def samples_for(name, path, tokenizer, prefix_length=PREFIX):
    if name == "wikitext":
        return [(i, ids[:prefix_length], ids[prefix_length:-1], ids[prefix_length+1:])
                for i, (_, ids) in enumerate(get_articles(path, tokenizer, prefix_length + SUFFIX + 1))]
    texts = pq.read_table(path, columns=["text"])["text"].to_pylist()
    contexts = [s.rsplit(" ", 1)[0] for s in texts]
    full = tokenizer(texts, add_special_tokens=False)["input_ids"]
    ctx = tokenizer(contexts, add_special_tokens=False)["input_ids"]
    samples = []
    for i, (ids, before) in enumerate(zip(full, ctx, strict=True)):
        if ids[:len(before)] != before or not (1 < len(before) < len(ids)):
            raise ValueError(f"Non-separable final word at example {i}")
        target = ids[len(before):]
        samples.append((i, before[:-1], ids[len(before)-1:-1], target))
    return samples


def format_prefixes(model, past, queries, policies):
    result = {name: [] for name in policies}
    for (key, value), query in zip(past, queries, strict=True):
        prepared = prepare_layer(model, key, value, query, policies)
        for name in policies:
            encoded, order = encode_prefix(key, value, prepared, name)
            result[name].append(encoded.restore_chronological(order))
    return result


def evaluate_batch(model, batch, name, policies):
    device = model.device
    prefix = torch.tensor([r[1] for r in batch], device=device)
    max_len = max(len(r[2]) for r in batch)
    feeds = torch.tensor([r[2] + [0] * (max_len - len(r[2])) for r in batch], device=device)
    targets = torch.tensor([r[3] + [-1] * (max_len - len(r[3])) for r in batch], device=device)
    past, queries = capture_prefix(model, prefix)
    all_pairs = format_prefixes(model, past, queries, policies)
    all_pairs["bf16"] = past
    rows = [dict(id=r[0], prefix=len(r[1]), target_tokens=len(r[3])) for r in batch]
    ref_logp = None
    for method in ("bf16", *policies):
        cache = DynamicCache.from_legacy_cache(tuple(all_pairs[method]))
        logits = model(feeds, past_key_values=cache, use_cache=True).logits
        if name == "lambada":
            correct = ((logits.argmax(dim=-1) == targets) | (targets == -1)).all(dim=-1).tolist()
            for row, flag in zip(rows, correct, strict=True):
                row[method] = int(flag)
        else:
            logp = logits.float().log_softmax(dim=-1)
            if method == "bf16":
                ref_logp, ref_prob = logp, logp.exp()
            kl = (ref_prob * (ref_logp - logp)).sum(-1).mean(-1)
            nll = -logp.gather(-1, targets[..., None]).squeeze(-1).mean(-1)
            for row, (k, n) in zip(rows, torch.stack((kl, nll), -1).tolist(), strict=True):
                row[method] = {"kl": k, "nll": n}
        del cache, logits
    return rows


def greedy_correct(model, batch, state):
    from packed_decode import DenseLayer, decoding, make_workspace, next_logits
    length = len(batch[0][1])
    steps = max(len(r[3]) for r in batch)
    targets = torch.tensor([r[3] + [-1] * (steps-len(r[3])) for r in batch], device=model.device)
    ids = torch.tensor([[r[2][0]] for r in batch], device=model.device)
    work = () if isinstance(state[0], DenseLayer) else make_workspace(state[0], model.config.num_attention_heads)
    seq = torch.full((len(batch),), length, device=model.device, dtype=torch.int32)
    correct = torch.ones_like(seq, dtype=torch.bool)
    with decoding(model, state, work, seq):
        for t in range(steps):
            predicted = next_logits(model, ids, seq).argmax(-1)
            correct &= (predicted == targets[:, t]) | (targets[:, t] == -1)
            ids = predicted[:, None]
            seq.add_(1)
    return correct.tolist()


def serial_words(model, batch, policies):
    from packed_decode import dense_layer, mixed_layer
    prefix = torch.tensor([r[1] for r in batch], device=model.device)
    steps = max(len(r[3]) for r in batch)
    pairs, queries = capture_prefix(model, prefix)
    layers = {m: [] for m in ("bf16", *policies)}
    for (k,v), q in zip(pairs, queries, strict=True):
        layers["bf16"].append(dense_layer(k, v, steps))
        prepared = prepare_layer(model, k, v, q, policies)
        for m in policies:
            packed, _ = encode_prefix(k, v, prepared, m)
            layers[m].append(mixed_layer(packed, steps))
    rows = [dict(id=r[0], prefix=len(r[1]), target_tokens=len(r[3])) for r in batch]
    for m, state in layers.items():
        for row, flag in zip(rows, greedy_correct(model, batch, state), strict=True):
            row[m] = int(flag)
    return rows


def summary(name, rows, methods):
    rng = np.random.default_rng(SEED)
    pairs = [(a, b) for a in ("two_four_risk", "mixed_risk") if a in methods for b in methods if a != b]
    if name == "lambada":
        scores = {m: np.array([r[m] for r in rows]) for m in methods}
        delta = {}
        for a, b in pairs:
            d = scores[a] - scores[b]
            counts = np.array([(d == 1).sum(), (d == -1).sum(), (d == 0).sum()])
            boot = rng.multinomial(len(d), counts / len(d), size=10000)
            interval = np.quantile((boot[:, 0] - boot[:, 1]) / len(d), [.025, .975])
            delta[a + "_minus_" + b] = dict(more_correct=int(counts[0]), fewer_correct=int(counts[1]),
                                            delta=float(d.mean()), ci95=interval.tolist())
        return dict(accuracy={m: float(x.mean()) for m, x in scores.items()},
                    correct={m: int(x.sum()) for m, x in scores.items()}, paired=delta)
    idx = rng.integers(0, len(rows), size=(10000, len(rows)))
    v = {m: {k: np.array([r[m][k] for r in rows]) for k in ("kl", "nll")} for m in methods}
    means = {m: dict(kl=float(x["kl"].mean()), nll=float(x["nll"].mean()),
                     ppl=float(np.exp(x["nll"].mean()))) for m, x in v.items()}
    delta = {}
    for a, b in pairs:
        d = v[a]["nll"] - v[b]["nll"]
        entry = dict(nll_delta=float(d.mean()), nll_ci95=np.quantile(d[idx].mean(-1), [.025,.975]).tolist())
        if b != "bf16":
            k, base = v[a]["kl"], v[b]["kl"]
            ratios = 1 - k[idx].mean(-1) / base[idx].mean(-1)
            entry.update(kl_fraction_lower=float(1 - k.mean() / base.mean()),
                         kl_fraction_lower_ci95=np.quantile(ratios, [.025,.975]).tolist())
        delta[a + "_minus_" + b] = entry
    return dict(means=means, paired=delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--data-file", type=Path)
    parser.add_argument("--dataset", choices=("wikitext", "lambada"), required=True)
    parser.add_argument("--wiki-split", choices=("validation", "test"), default="test")
    parser.add_argument("--prefix-tokens", type=int, default=PREFIX, help="WikiText prefix length")
    parser.add_argument("--serial", action="store_true", help="score LAMBADA using the actual greedy decoder")
    parser.add_argument("--matched", action="store_true", help="hold the 2/4-bit histogram and codec fixed; vary the score")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--merge", type=Path, nargs="+")
    parser.add_argument("--extend", type=Path, help="reuse verified rows for policies already evaluated")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.merge:
        reports = [json.loads(p.read_text()) for p in args.merge]
        report = reports[0].copy()
        for r in reports:
            assert all(r[k] == report[k] for k in ("dataset","file","revision","model","model_revision","total",
                                                    "policy_names","torch","transformers"))
            assert r.get("backend") == report.get("backend")
        assert report["dataset"] == args.dataset
        rows = sorted((row for r in reports for row in r["rows"]), key=lambda row: row["id"])
        assert [r["id"] for r in rows] == list(range(report["total"]))
    else:
        torch.set_num_threads(2)
        if args.serial and args.dataset != "lambada":
            parser.error("--serial evaluates the LAMBADA greedy final-word task")
        repo, file, rev = ((DATA, DATA_FILE, DATA_REV) if args.dataset == "wikitext"
                           else (LAMBADA, LAMBADA_FILE, LAMBADA_REV))
        if args.dataset == "wikitext":
            file = file.replace("/test-", "/" + args.wiki_split + "-")
        where = str(args.model_dir) if args.model_dir else MODEL
        tokenizer = AutoTokenizer.from_pretrained(where, revision=MODEL_REV)
        data = args.data_file or hf_hub_download(repo, file, repo_type="dataset", revision=rev)
        samples = samples_for(args.dataset, data, tokenizer, args.prefix_tokens)
        if args.limit:
            samples = samples[:args.limit]
        if not (0 <= args.part < args.parts) or min(args.prefix_tokens, args.batch) < 1 or args.limit < 0:
            parser.error("Invalid shard or batch size")
        groups = defaultdict(list)
        for row in samples:
            # Whole length groups stay together to avoid many tiny GPU batches across shards.
            shard_key = len(row[1]) if args.dataset == "lambada" else row[0]
            if shard_key % args.parts == args.part:
                groups[len(row[1])].append(row)
        model = AutoModelForCausalLM.from_pretrained(where, revision=MODEL_REV, dtype=torch.bfloat16,
                    attn_implementation="sdpa", use_safetensors=True).cuda().eval()
        policies = MATCHED_SCORES if args.matched else POLICIES
        report = dict(dataset=args.dataset, dataset_repo=repo, revision=rev, file=file, model=MODEL,
                      model_revision=MODEL_REV, dtype="bfloat16", policy_names=("bf16", *policies), total=len(samples),
                      torch=str(torch.__version__), transformers=transformers.__version__,
                      gpu=torch.cuda.get_device_name())
        report["backend"] = "serial_greedy_packed_or_flash" if args.serial else "restore_chronological_sdpa"
        old = {}
        if args.extend:
            previous = json.loads(args.extend.read_text())
            assert all(report[k] == previous[k] for k in ("total","dataset","file","revision","model_revision"))
            assert report["backend"] == previous.get("backend", "restore_chronological_sdpa")
            old = {r["id"]: r for r in previous["rows"]}
            policies = tuple(m for m in policies if m not in previous["policy_names"])
        rows = []
        with torch.inference_mode():
            for length in sorted(groups):
                group = groups[length]
                for i in range(0, len(group), args.batch):
                    chunk = group[i:i+args.batch]
                    new_rows = (serial_words(model, chunk, policies) if args.serial
                                else evaluate_batch(model, chunk, args.dataset, policies))
                    for row in new_rows:
                        if old:
                            previous_row = old[row["id"]]
                            assert previous_row["bf16"] == row["bf16"] and previous_row["prefix"] == row["prefix"]
                            row.update(previous_row)
                    rows.extend(new_rows)
                if length % 20 < args.parts:
                    print("finished prefix length", length, "examples", len(rows), flush=True)
        rows.sort(key=lambda x: x["id"])
    report.setdefault("backend", "restore_chronological_sdpa")
    if args.dataset == "wikitext" and rows:
        lengths = {r["prefix"] for r in rows}
        assert len(lengths) == 1
        report.update(prefix_tokens=lengths.pop(), scored_tokens=sum(r["target_tokens"] for r in rows))
    report.update(rows=rows, evaluated=len(rows), summary=summary(args.dataset, rows, report["policy_names"]) if rows else {})
    args.output.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
