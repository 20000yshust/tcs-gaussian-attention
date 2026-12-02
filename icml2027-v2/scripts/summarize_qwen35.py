"""Compare the finite length response of the two Qwen3.5 checkpoints on paired text streams."""
import argparse
import json
from pathlib import Path

import numpy as np

from summarize_trained import block_sensitivity, combine, interval, summarize


def paired_changes(dense_path, moe_path, reps):
    with np.load(dense_path) as d, np.load(moe_path) as m:
        for name in ("context_ids", "strata", "fields", "lengths", "modes"):
            if not np.array_equal(d[name], m[name]):
                raise ValueError(f"unpaired inputs in {name}")
        # Average heads within each checkpoint before resampling the identical streams.
        dense = d["means"].mean(axis=(2, 3))
        moe = m["means"].mean(axis=(2, 3))
        modes, fields = d["modes"], d["fields"].tolist()
        rng = np.random.default_rng(190731)
        indices = rng.integers(len(dense), size=(reps, len(dense)))
        result = {}
        for mode in ("native", "yarn"):
            rows = np.flatnonzero(modes == mode)
            lo, hi = rows[0], rows[-1]
            base, other = dense.mean(0), moe.mean(0)
            observed = 100 * (base[hi] / base[lo] - other[hi] / other[lo])
            bd, bm = dense[indices].mean(1), moe[indices].mean(1)
            bootstrap = 100 * (bd[:, hi] / bd[:, lo] - bm[:, hi] / bm[:, lo])
            result[mode] = {name: {"moe_minus_dense_reduction_pp": float(observed[k]),
                                   "paired_95_interval_pp": interval(bootstrap[:, k])}
                            for k, name in enumerate(fields)}
        return result


def table(reports):
    rows = []
    for a, b in zip(reports["dense"]["rows"], reports["moe"]["rows"], strict=True):
        assert a["tokens"] == b["tokens"] and a["mode"] == b["mode"]
        mode = "Native" if a["mode"] == "native" else "YaRN"
        n = f"{a['tokens']:,}".replace(",", "{,}")
        means = [a["dense_gaussian_H2_causal"], a["gaussian_mark"]["mean"], b["gaussian_mark"]["mean"],
                 a["native_value_rms"]["mean"], b["native_value_rms"]["mean"]]
        rows.append(" & ".join([mode, n, *[f"{v:.5f}" for v in means]]) + r" \\")
    return "\n".join(rows) + "\n"


def run(args):
    data = args.data
    gaussian = json.loads((data / "qwen-gaussian-comparison.json").read_text())
    reports, manifests = {}, {}
    panels = {}
    for tag, heads in (("dense", 24), ("moe", 32)):
        prefix = f"qwen35-{tag}"
        manifest = json.loads((data / f"{prefix}-contexts.json").read_text())
        manifests[tag] = manifest
        panels[tag] = data / f"{prefix}-panels.npz"
        blocks = data / f"{prefix}-blocks.npz"
        if args.runs:
            combine(args.runs / f"runs-{tag}", manifest, panels[tag])
            combine(args.runs / f"blocks-{tag}", manifest, blocks, ids=[0, 1, 2, 3])
        with np.load(panels[tag]) as stored:
            if str(stored["model_revision"]) != manifest["model_revision"]:
                raise ValueError("revision mismatch")
        report = summarize(panels[tag], manifest, gaussian, args.bootstrap, expected_heads=heads, max_keys_per_row=None)
        report["prefix_block_sensitivity"] = block_sensitivity(panels[tag], blocks)
        reports[tag] = report
    if manifests["dense"]["contexts"] != manifests["moe"]["contexts"]:
        raise ValueError("article assignments, offsets or full token hashes differ between models")
    contexts = manifests["dense"]["contexts"]
    articles = [aid for c in contexts for aid in c["article_ids"]]
    if len(set(articles)) != len(articles) or len({r["token_sha256"] for r in contexts}) != len(contexts):
        raise ValueError("reused input articles or contexts")
    comparison = {"dataset": manifests["dense"]["dataset"], "dataset_revision": manifests["dense"]["dataset_revision"],
                  "streams": len(contexts), "distinct_articles": len(articles), "paired_token_hashes": True,
                  "attention": "block 4, all causal keys, pre-output-gate",
                  "models": reports, "paired_changes": paired_changes(panels["dense"], panels["moe"], args.bootstrap)}
    args.out.write_text(json.dumps(comparison, indent=2) + "\n")
    args.table.write_text(table(reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, help="parent directory of runs-dense, runs-moe, blocks-dense and blocks-moe")
    parser.add_argument("--out", type=Path, default=Path("data/qwen35-length.json"))
    parser.add_argument("--table", type=Path, default=Path("tables/qwen35-length.tex"))
    parser.add_argument("--bootstrap", type=int, default=20_000)
    run(parser.parse_args())
