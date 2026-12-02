"""Validate the finite-length quadrature with direct Gaussian self-attention.

From the supplement root:
    OPENBLAS_NUM_THREADS=1 python scripts/check_finite_length.py --workers 8 \
        --full-reference data/finite-length-full-reference.jsonl
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import numpy as np
from two_layer_ideal_reference import reference_summary


ABS_NORMAL = math.sqrt(2 / math.pi)


def prefix_mean(scores, positions, stratum_sizes, n, horizon):
    result = 0.
    for pos, size in zip(positions, stratum_sizes):
        weights = (horizon * scores[pos]) * scores[:pos + 1]
        weights -= weights.max()
        np.exp(weights, out=weights)
        result += size * np.sqrt(weights @ weights) / weights.sum()
    return ABS_NORMAL * result / n


def causal_batch(job):
    first, stop, seed, lengths, strata, horizon = job
    edges = [np.arange(strata + 1, dtype=np.int64) * n // strata for n in lengths]
    widths = [np.diff(e) for e in edges]
    rows = []
    for rep in range(first, stop):
        rng = np.random.default_rng(np.random.SeedSequence([seed, rep]))
        scores = rng.standard_normal(max(lengths))
        # The same uniforms and nested contexts pair the estimates across lengths.
        uniforms = rng.random(strata)
        estimates = []
        for n, bounds, sizes in zip(lengths, edges, widths):
            pos = bounds[:-1] + (uniforms * sizes).astype(np.int64)
            estimates.append(prefix_mean(scores, pos, sizes, n, horizon))
        rows.append(estimates)
    return rows


def validate_prefix_code(horizon):
    scores = np.random.default_rng(419).standard_normal(17)
    n = len(scores)
    logits = horizon * np.outer(scores, scores)
    logits[np.triu_indices(n, 1)] = -np.inf
    w = np.exp(logits - logits.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    dense = ABS_NORMAL * np.sqrt((w**2).sum(axis=1)).mean()
    prefix = prefix_mean(scores, np.arange(n), np.ones(n), n, horizon)
    if abs(prefix - dense) > 1e-14:
        raise AssertionError((dense, prefix))
    return abs(prefix - dense)


def summarize(means, mean_cov, counts):
    se = np.sqrt(np.diag(mean_cov))
    ratio = means[-1] / means[0]
    gradient = np.zeros(len(means))
    gradient[0], gradient[-1] = -1 / means[0], 1 / means[-1]
    log_se = float(np.sqrt(gradient @ mean_cov @ gradient))
    return {
        "contexts": counts, "mean": means.tolist(), "mean_se": se.tolist(),
        "covariance_of_means": mean_cov.tolist(), "ratio": float(ratio),
        "ratio_95_interval": (ratio * np.exp(np.array([-1, 1]) * 1.96 * log_se)).tolist(),
    }


def read_full(path, horizon, lengths):
    draws = {n: [] for n in lengths}
    with path.open() as data:
        for line in data:
            row = json.loads(line)
            if row["n"] in draws:
                draws[row["n"]].append(ABS_NORMAL * row["res"][str(horizon)]["sqrt_mean"])
    samples = [np.asarray(draws[n]) for n in lengths]
    if any(len(x) < 2 for x in samples):
        raise ValueError("the direct data need at least two contexts at each requested length")
    # The original full-attention runs used independent random streams at each length.
    cov = np.diag([x.var(ddof=1) / len(x) for x in samples])
    return summarize(np.array([x.mean() for x in samples]), cov, [len(x) for x in samples])


def table_rows(lengths, predicted, ratios, checks):
    rows = []
    for i, n in enumerate(lengths):
        cells = [f"{n:,}"]
        for column, check in enumerate(checks):
            value, se = check["mean"][i], check["mean_se"][i]
            cells.extend([f"{predicted[i, column]:.6f}", f"{value:.5f}({round(se * 1e5)})"])
        rows.append(" & ".join(cells) + r" \\")
    ratio_cells = ["Last / first"]
    intervals = [r"$95\%$ interval"]
    for ratio, check in zip(ratios, checks):
        lo, hi = check["ratio_95_interval"]
        ratio_cells.extend([f"{ratio:.5f}", f"{check['ratio']:.5f}"])
        intervals.extend(["---", f"$[{lo:.5f},{hi:.5f}]$"])
    rows.extend([r"\midrule", " & ".join(ratio_cells) + r" \\", " & ".join(intervals) + r" \\"])
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, default=Path("data/finite-length.json"))
    parser.add_argument("--full-data", type=Path, default=Path("data/fixed-strength-direct.jsonl"))
    parser.add_argument("--full-reference", type=Path,
                        help="additional binned-key draws for the full H=2 head at the largest length")
    parser.add_argument("--out", type=Path, default=Path("data/finite-length-checks.json"))
    parser.add_argument("--draws", type=Path, default=Path("data/finite-length-causal.npz"))
    parser.add_argument("--table", type=Path, default=Path("tables/finite-length.tex"))
    parser.add_argument("--seed", type=int, default=431907)
    parser.add_argument("--contexts", type=int, default=4096)
    parser.add_argument("--strata", type=int, default=64)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    pred = json.loads(args.prediction.read_text())
    lengths = pred["window_lengths"]
    horizon = float(pred["horizon"])
    if args.contexts < 2 or not 1 <= args.strata <= min(lengths) or args.workers < 1:
        parser.error("use at least two contexts, 1 to min(lengths) strata, and a positive worker count")
    small_error = validate_prefix_code(horizon)
    full = read_full(args.full_data, horizon, lengths)
    indices = [pred["lengths"].index(n) for n in lengths]
    predicted = np.array(pred["grids"][-1]["means"])[indices]
    endpoint = None
    if args.full_reference:
        if horizon != 2.:
            parser.error("the binned-key reference sampler uses H=2")
        endpoint = reference_summary(args.full_reference).get(lengths[-1])
        if endpoint is None:
            parser.error("the reference file has no draws at the largest requested length")
        endpoint["n"] = lengths[-1]
        endpoint["minus_prediction_in_mc_se"] = (endpoint["mean"] - predicted[-1, 0]) / endpoint["mc_se"]
    jobs = [(start, min(start + 16, args.contexts), args.seed, lengths, args.strata, horizon)
            for start in range(0, args.contexts, 16)]
    if args.workers == 1:
        batches = list(map(causal_batch, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            batches = list(pool.map(causal_batch, jobs))
    samples = np.concatenate(batches)
    np.savez_compressed(args.draws, lengths=lengths, means=samples)
    causal = summarize(samples.mean(axis=0), np.cov(samples.T) / len(samples),
                       [len(samples)] * len(lengths))
    for column, check in enumerate((full, causal)):
        delta = np.asarray(check["mean"]) - predicted[:, column]
        check["direct_minus_prediction_in_se"] = (delta / check["mean_se"]).tolist()
    report = {
        "horizon": horizon, "lengths": lengths, "causal_seed": args.seed,
        "causal_position_strata": args.strata, "dense_prefix_check_abs_error": small_error,
        "full": full, "causal": causal,
    }
    if endpoint is not None:
        report["binned_full_endpoint"] = endpoint
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    args.table.write_text(table_rows(lengths, predicted, pred["ratio"], (full, causal)))


if __name__ == "__main__":
    main()
