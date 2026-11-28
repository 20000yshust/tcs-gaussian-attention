"""Verify the near-rank-one limit and reproduce the finite-context hardmax study."""

import argparse
import csv
from math import pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.spatial import ConvexHull
from scipy.special import log_ndtr, roots_hermitenorm, roots_legendre, xlogy


def prefix_average(ratio):
    """Integral of q / (ratio + (1-ratio)*q) for q uniform on [0,1]."""
    gap = 1 - ratio
    value = np.empty_like(gap)
    close = gap < 1e-4
    value[close] = 0.5 + gap[close]/6 + gap[close]**2/12
    value[~close] = (gap[~close] + xlogy(ratio[~close], ratio[~close])) / gap[~close]**2
    return value


def limit_curve(lam, order=112):
    """Expected full and causal risks, integrating over slope and Gaussian mark."""
    nodes, angular_weights = roots_legendre(order)
    z, normal_weights = roots_hermitenorm(order)
    # A difference of independent standard Cauchy slopes has scale two.
    s = 2 * lam * np.tan(pi*(1 + nodes)/4)[:, None]
    log_a = s * (s/2 - z)
    log_l = np.logaddexp(log_ndtr(z), log_a + log_ndtr(s-z))
    inv_l = np.exp(-log_l)
    ratio = np.exp(np.minimum(0, log_a-log_l))
    # The signs of two independent leading query coordinates agree half the time.
    weights = angular_weights[:, None] * normal_weights / (4*sqrt(2*pi))
    return np.array([(weights*inv_l).sum(), (weights*inv_l*prefix_average(ratio)).sum()])


def hull_indices(tokens, indices):
    if len(indices) <= 2:
        return indices
    return indices[ConvexHull(tokens[indices]).vertices]


def pooled_hardmax(tokens, epsilons, block_size=48):
    """Integrate out the marks. The same token is a query and a visible key."""
    n = len(tokens)
    if n == 0:
        raise ValueError("the context must contain at least one token")
    full_hull = hull_indices(tokens, np.arange(n))
    counts = np.zeros((len(epsilons), 2, n), dtype=np.int64)
    previous_hull = np.empty(0, dtype=int)
    for start in range(0, n, block_size):
        rows = np.arange(start, min(start+block_size, n))
        candidates = np.concatenate((previous_hull, rows))
        for mask, indices in enumerate((full_hull, candidates)):
            score_1 = tokens[rows, 0, None] * tokens[indices, 0]
            score_2 = tokens[rows, 1, None] * tokens[indices, 1]
            if mask == 1:
                score_1[indices[None, :] > rows[:, None]] = -np.inf
            for k, epsilon in enumerate(epsilons):
                winners = indices[(score_1 + epsilon*score_2).argmax(axis=1)]
                np.add.at(counts[k, mask], winners, 1)
        # A point inside the old hull can never maximize a later linear score.
        previous_hull = hull_indices(tokens, candidates)
    assert np.all(counts.sum(axis=-1) == n)
    return np.sum((counts / n)**2, axis=-1)


def check_prefix_kernel():
    """Simulate the marked Poisson limit directly on two nested time intervals."""
    rng = np.random.default_rng(90671)
    s = 1.5
    fractions = (0.4, 1.0)
    mass = 48
    cutoff = -np.log(mass)
    hits = np.zeros(len(fractions), dtype=int)
    batches, size = 64, 512
    for _ in range(batches):
        xs, ys, times = [], [], []
        # Split the point process into x > cutoff and y > cutoff >= x.
        # In either coordinate the intensity above the cutoff has mass exp(-cutoff).
        # Reversing the two coordinates gives the same Gaussian increment law.
        for reverse in (False, True):
            counts = rng.poisson(mass, size)
            shape = (size, counts.max())
            coordinate = cutoff + rng.exponential(size=shape)
            other = coordinate + rng.normal(-s*s/2, s, size=shape)
            visible = np.arange(shape[1]) < counts[:, None]
            if reverse:
                visible &= other <= cutoff
            x, y = (other, coordinate) if reverse else (coordinate, other)
            xs.append(np.where(visible, x, -np.inf))
            ys.append(np.where(visible, y, -np.inf))
            times.append(rng.random(shape))
        x, y, time = (np.concatenate(parts, axis=1) for parts in (xs, ys, times))
        second = y.argmax(axis=1)
        for i, q in enumerate(fractions):
            first_prefix = np.where(time <= q, x, -np.inf)
            first = first_prefix.argmax(axis=1)
            above = (first_prefix.max(axis=1) > cutoff) & (y.max(axis=1) > cutoff)
            hits[i] += np.count_nonzero(above & (first == second))
    z, weights = roots_hermitenorm(120)
    for q, count in zip(fractions, hits, strict=True):
        log_tail = log_ndtr(s-z)
        if q < 1:
            log_tail = np.logaddexp(log_tail, np.log(1/q-1))
        log_denom = np.logaddexp(log_ndtr(z), s*(s/2-z) + log_tail)
        predicted = weights @ np.exp(-log_denom) / sqrt(2*pi)
        trials = batches*size
        se = sqrt(predicted*(1-predicted)/trials)
        missing = np.exp(-mass*q) + np.exp(-mass)
        assert abs(count/trials-predicted) <= 5*se + missing
        print(f"Prefix ratio {q:g}: integral {predicted:.5f}, Poisson estimate {count/trials:.5f} (SE {se:.5f}).")


def verify():
    for ratio in (0, 1e-3, 0.3, 0.99, 1-1e-7, 1):
        direct = quad(lambda q: q/(ratio + (1-ratio)*q), 0, 1, epsabs=1e-12)[0]
        np.testing.assert_allclose(prefix_average(np.array([ratio], dtype=float)), direct, atol=1e-11)
    np.testing.assert_allclose(limit_curve(0), [0.5, 0.25], atol=1e-13)
    for lam in (0.25, 0.5, 1, 2, 3):
        low = limit_curve(lam, 80)
        high = limit_curve(lam, 160)
        np.testing.assert_allclose(low, high, rtol=3e-6, atol=1e-9)
        assert 0 < high[1] < high[0] < 0.5
    rng = np.random.default_rng(78241)
    epsilons = np.array([0, 0.002, 0.2, 1])
    for n in (1, 2, 19, 145):
        tokens = rng.standard_normal((n, 2))
        actual = pooled_hardmax(tokens, epsilons, block_size=7)
        for k, eps in enumerate(epsilons):
            scores = (tokens * [1, eps]) @ tokens.T
            for mask in range(2):
                if mask == 1:
                    scores[np.triu_indices(n, 1)] = -np.inf
                counts = np.bincount(scores.argmax(axis=1), minlength=n)
                np.testing.assert_allclose(actual[k, mask], np.sum((counts/n)**2), atol=1e-14)
    check_prefix_kernel()
    print("Rank-one endpoints, prefix integral, doubled quadrature order and dense hardmax checks passed.")


def finite_study():
    lambdas = np.array([0, 0.25, 0.5, 1, 2, 3])
    records = []
    repetitions = 96
    for n in (512, 32_768):
        rng = np.random.default_rng(314159 + n)
        epsilons = lambdas / sqrt(2*np.log(n))
        samples = np.array([pooled_hardmax(rng.standard_normal((n, 2)), epsilons)
                            for _ in range(repetitions)])
        means = samples.mean(axis=0)
        errors = samples.std(axis=0, ddof=1) / sqrt(repetitions)
        for i, lam in enumerate(lambdas):
            limits = limit_curve(lam)
            records.append(dict(n=n, contexts=repetitions, lam=lam, epsilon=epsilons[i],
                                full=means[i, 0], full_se=errors[i, 0], full_limit=limits[0],
                                causal=means[i, 1], causal_se=errors[i, 1], causal_limit=limits[1]))
        print(f"Evaluated {repetitions} independent contexts of length {n}.", flush=True)
    return records


def plot(path, records):
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), layout="constrained", sharey=True)
    grid = np.linspace(0, 3.05, 100)
    limits = np.array([limit_curve(lam) for lam in grid])
    for j, (ax, mask) in enumerate(zip(axes, ("full", "causal"), strict=True)):
        ax.plot(grid, limits[:, j], color="#222222", label="Limit", linewidth=1.6)
        for n, marker, color in ((512, "o", "#256688"), (32_768, "s", "#a64a2b")):
            group = [row for row in records if row["n"] == n]
            ax.errorbar([r["lam"] for r in group], [r[mask] for r in group],
                        yerr=[1.96*r[mask+"_se"] for r in group], fmt=marker, fillstyle="none",
                        color=color, markersize=4, capsize=2, label=f"n = {n:,}")
        ax.set(title=mask.capitalize() + " attention", xlabel=r"$\varepsilon\sqrt{2\log n}$",
               xticks=(0, 0.5, 1, 2, 3), xlim=(-0.08, 3.1), ylim=(0, 0.57))
        ax.grid(axis="y", color="#dce2e5", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Expected squared pooled mean")
    axes[1].legend(frameon=False, loc="upper right")
    fig.savefig(path, metadata={"Title": "Crossover for a weak second score direction", "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, help="write the seeded finite-context estimates to CSV")
    parser.add_argument("--plot", type=Path, help="draw the crossover and the finite-context estimates")
    args = parser.parse_args()
    verify()
    if args.table or args.plot:
        rows = finite_study()
        if args.table:
            with args.table.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        if args.plot:
            plot(args.plot, rows)
