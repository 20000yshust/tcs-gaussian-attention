"""Independent estimate of E[M_n] for the ideal last head, with a rounding bound.

Draw exact multinomial counts for n-1 quantized Gaussian keys. Integrate the marks
and use stratified importance samples of the remaining query with its own key.
Each output block has sufficient statistics for the mean, SE, and rounding envelope.
Set OPENBLAS_NUM_THREADS=1 when using multiple workers.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

RADIUS, QUERY_LIMIT = 10, 8
FINE_INV, COARSE_INV, ORDER = 8192, 32, 10
FACTOR = math.sqrt(2 / math.pi)
STRATA, SEED = 16, 462731


@lru_cache(maxsize=2)
def mesh(radius=RADIUS):
    # First split signs and unit-width annuli. A one-shot multinomial over the
    # individual far-tail bins can lose probabilities smaller than machine epsilon
    # in the binomial inversion routine. All subsequent draws use conditional masses.
    edges = np.arange(radius * FINE_INV + 1) / FINE_INV
    survival = ndtr(-edges)
    cells = (survival[:-1] - survival[1:]).reshape(radius, FINE_INV)
    probs = cells / cells.sum(axis=1, keepdims=True)
    width = FINE_INV // COARSE_INV
    offsets = (np.arange(width) + 0.5 - width / 2) / FINE_INV
    powers = np.column_stack([offsets**k / math.factorial(k) for k in range(ORDER + 1)])
    centers = (np.arange(2 * radius * COARSE_INV) + 0.5) / COARSE_INV - radius
    return probs, powers, centers


def gaussian_counts(n, gen, radius=RADIUS):
    if n > np.iinfo(np.int64).max:
        from two_layer_lattice import binomial, count_total, far_probability, unit_marginal

        counts = unit_marginal(n, gen, radius)
        inv = 1
        while inv < FINE_INV:
            p = far_probability(inv, radius)
            far = binomial(counts, p, gen)
            left = np.where(np.arange(len(p)) < len(p) // 2, far, counts - far)
            refined = np.empty(2 * len(p), dtype=counts.dtype)
            refined[::2], refined[1::2] = left, counts - left
            counts = refined
            if counts.dtype == object and counts.max() <= 1 << 62:
                counts = counts.astype(np.int64)
            inv *= 2
        if count_total(counts) != n:
            raise ArithmeticError("ideal-reference histogram lost keys")
        return counts.astype(np.float64)
    probs, _, _ = mesh(radius)
    rest = np.empty(2, dtype=np.int64)
    rest[0] = gen.binomial(n, 0.5)
    rest[1] = n - rest[0]
    counts = np.zeros((2, radius, FINE_INV), dtype=np.int64)
    for j in range(radius):
        further = gen.binomial(rest, ndtr(-j - 1) / ndtr(-j))
        for side in range(2):
            local = rest[side] - further[side]
            if local:
                counts[side, j] = gen.multinomial(local, probs[j])
        rest = further
    counts[:, -1, -1] += rest
    return np.r_[counts[0].ravel()[::-1], counts[1].ravel()]


def row_risk(moments, q, radius=RADIUS):
    # A degree-10 Taylor expansion within each coarse key bin evaluates both
    # normalizers. For |q|<=8, the largest |s * offset| is 1/2 for s=4q.
    _, _, centers = mesh(radius)
    s = np.r_[2 * q, 4 * q]
    coeff = np.ones((len(s), ORDER + 1))
    np.multiply.accumulate(np.broadcast_to(s[:, None], (len(s), ORDER)), axis=1, out=coeff[:, 1:])
    z = ((coeff @ moments.T) * np.exp(s[:, None] * centers)).sum(axis=1)
    den, second = np.split(z, 2)
    return FACTOR * np.sqrt(second + np.exp(4 * q * q)) / (den + np.exp(2 * q * q))


def block(job):
    p, block_id, count = job
    n = 1 << p
    radius = RADIUS if p <= 40 else 13
    _, powers, _ = mesh(radius)
    gen = np.random.default_rng(np.random.SeedSequence([SEED, p, block_id]))
    mu = 0.4 * np.sqrt(2 * np.log(float(n)))
    strata = np.arange(STRATA)
    estimates = []
    # Relative per-exponential Taylor remainder, using positivity of the exact sum.
    a = 4 * QUERY_LIMIT / (2 * COARSE_INV)
    eps = math.exp(2 * a) * a ** (ORDER + 1) / math.factorial(ORDER + 1)
    lo_taylor = (1 - eps) / math.sqrt(1 + eps)
    hi_taylor = (1 + eps) / math.sqrt(1 - eps)
    for _ in range(count):
        counts = gaussian_counts(n - 1, gen, radius)
        moments = counts.reshape(-1, len(powers)) @ powers
        # |N(mu,1)| has proposal density phi(t-mu)+phi(t+mu). Average both
        # query signs with the same n-1 keys and keep the self logit 2q^2 exact.
        t = np.abs(mu + ndtri((strata + gen.random(STRATA)) / STRATA))
        keep = t <= QUERY_LIMIT
        t = t[keep]
        plus, minus = np.split(row_risk(moments, np.r_[t, -t], radius), 2)
        weighted = 0.5 * (plus + minus) * np.exp(0.5 * mu * mu) / np.cosh(mu * t)
        inflation = np.exp(2 * t / FINE_INV)
        estimates.append(
            [
                weighted.sum(),
                (weighted / inflation).sum() * lo_taylor,
                (weighted * inflation).sum() * hi_taylor,
            ]
        )
    estimates = np.asarray(estimates) / STRATA
    value, lower, upper = estimates.mean(axis=0)
    ssd = np.square(estimates[:, 0] - value).sum()
    return dict(
        n=n, block=block_id, count=count, mean=value, within_ssd=ssd, lower=lower, upper=upper
    )


def reference_summary(path):
    groups = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            groups.setdefault(row["n"], []).append(row)
    result = {}
    for n, rows in sorted(groups.items()):
        rows.sort(key=lambda r: r["block"])
        if len({r["block"] for r in rows}) != len(rows):
            raise ValueError(f"duplicate reference block at n={n}")
        total = sum(r["count"] for r in rows)

        def average(key):
            return sum(r["count"] * r[key] for r in rows) / total

        mean = average("mean")
        ssd = sum(r["within_ssd"] + r["count"] * (r["mean"] - mean) ** 2 for r in rows)
        # Either a remaining key is outside the mesh or the Gaussian query was
        # omitted. The ideal conditional row risk is at most sqrt(2/pi).
        radius = RADIUS if n <= 1 << 40 else 13
        key_tail = FACTOR * 2 * (n - 1) * ndtr(-radius)
        query_tail = FACTOR * 2 * ndtr(-QUERY_LIMIT)
        result[n] = dict(
            count=total,
            mean=mean,
            mc_se=math.sqrt(ssd / (total - 1) / total),
            lower=average("lower") - key_tail,
            upper=average("upper") + key_tail + query_tail,
        )
    return result


def check():
    # Compare the accelerated sum with all keys, with and without quantizing,
    # including adversarial query strengths at the cutoff. Also exercise the self term.
    _, powers, centers = mesh()
    rng = np.random.default_rng(90517)
    t = np.array([-8.0, -5.0, -2.0, -0.3, 0.0, 0.3, 2.0, 5.0, 8.0])
    worst = 0.0
    for n in (127, 4096, 1048576):
        x = rng.standard_normal(n - 1)
        indices = np.floor((x + RADIUS) * FINE_INV).astype(int)
        counts = np.bincount(indices, minlength=len(centers) * len(powers))
        actual = row_risk(counts.reshape(-1, len(powers)) @ powers, t)
        direct = []
        for points in (x, (indices + 0.5) / FINE_INV - RADIUS):
            out = []
            for q in t:
                weights = np.exp(2 * q * points)
                out.append(
                    FACTOR
                    * np.sqrt(weights @ weights + np.exp(4 * q * q))
                    / (weights.sum() + np.exp(2 * q * q))
                )
            direct.append(np.array(out))
        rel = np.max(np.abs(actual / direct[1] - 1))
        worst = max(worst, rel)
        assert rel < 1e-9
        assert np.all(np.abs(np.log(actual / direct[0])) <= 2 * np.abs(t) / FINE_INV + 1e-9)
    print(f"Maximum relative error against the quantized all-key sum: {worst:.3g}")
    # At trillion-key scale, a single very rare high key appreciably changes the
    # collision norm. Check an entire tail of the implemented histogram sampler.
    n, runs, threshold = 1 << 40, 2048, 7.5
    begin = round((threshold + RADIUS) * FINE_INV)
    hits = sum(gaussian_counts(n - 1, rng)[begin:].sum() for _ in range(runs))
    probability = ndtr(-threshold)
    mean = runs * (n - 1) * probability
    sigma = math.sqrt(mean * (1 - probability))
    print(
        f"Keys above {threshold}: {hits} across {runs} clouds, "
        f"binomial expectation {mean:.2f}, SD {sigma:.2f}"
    )
    assert abs(hits - mean) < 6 * sigma


def sample_tail_counts(job):
    p, i = job
    radius = 13
    cutoffs = (9.5, 10.0) if p == 76 else (10.0, 10.5)
    rng = np.random.default_rng(np.random.SeedSequence([672391, p, i]))
    counts = gaussian_counts((1 << p) - 1, rng, radius)
    hits = []
    for t in cutoffs:
        stop = round((radius - t) * FINE_INV)
        hits.append(int(counts[:stop].sum() + counts[-stop:].sum()))
    return p, cutoffs, hits


def check_large_counts(workers, draws=256):
    groups = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for p, cutoffs, hits in pool.map(
            sample_tail_counts, ((p, i) for p in (76, 84) for i in range(draws))
        ):
            groups.setdefault((p, cutoffs), []).append(hits)
    output = []
    for (p, cutoffs), samples in groups.items():
        for t, hits in zip(cutoffs, np.sum(samples, axis=0)):
            prob = 2 * ndtr(-t)
            expected = draws * ((1 << p) - 1) * prob
            sd = math.sqrt(expected * (1 - prob))
            if abs(hits - expected) > 6 * sd:
                raise ArithmeticError((p, t, hits, expected, sd))
            output.append(
                dict(
                    log2n=p,
                    absolute_threshold=t,
                    clouds=draws,
                    hits=int(hits),
                    expected=expected,
                    binomial_sd=sd,
                )
            )
    print(json.dumps(output, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", nargs="+", help="log2(n):first_block:stop_block")
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--check-large-counts",
        action="store_true",
        help="check rare-key frequencies above the 64-bit count range",
    )
    args = parser.parse_args()
    if args.check:
        check()
    if args.check_large_counts:
        check_large_counts(args.workers)
    if not args.jobs:
        if not (args.check or args.check_large_counts):
            parser.error("specify --check or --jobs with --output")
        return
    if not args.output or args.block_size < 2:
        parser.error("--jobs requires --output and a block size of at least two")
    done = set()
    if args.output.exists():
        for r in (json.loads(s) for s in args.output.read_text().splitlines()):
            if r["count"] != args.block_size:
                raise ValueError("block size differs from saved stream")
            done.add((r["n"], r["block"]))
    jobs = []
    for job in args.jobs:
        p, start, stop = map(int, job.split(":"))
        if not (0 < p <= 84 and 0 <= start < stop):
            parser.error(f"invalid range {job}")
        jobs.extend((p, i, args.block_size) for i in range(start, stop) if (1 << p, i) not in done)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.output.open("a") as out:
        for r in pool.map(block, jobs):
            out.write(json.dumps(r, allow_nan=False) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
