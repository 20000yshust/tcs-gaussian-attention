"""Check the growing-strength and hardmax calculations and draw Figure 2."""

import argparse
from fractions import Fraction
from itertools import permutations
from math import exp, factorial, log, log1p, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import exp1, gamma, gammaincc
from scipy.stats import chi, norm


def hardmax_risk(n, causal):
    if causal:
        harmonic = sum(Fraction(1, k) for k in range(1, n + 1))
        return Fraction(1, 4) + Fraction(3, 4 * n) + (harmonic - 1) / n**2
    return Fraction(n + 1, 2 * n)


def permutation_risk_numerator(order, causal):
    """Average independent signs exactly, conditional on the key order."""
    n = len(order)
    low = high = 0
    if not causal:
        low, high = order.index(0), order.index(n - 1)
    twice_column_mass = [0] * n
    sum_row_norms = 0
    for i, rank in enumerate(order):
        if causal and rank < order[low]:
            low = i
        if causal and rank > order[high]:
            high = i
        twice_column_mass[high] += 1
        twice_column_mass[low] += 1
        sum_row_norms += 4 if high == low else 2
    # The diagonal uses the same query sign twice. Off-diagonal signs factor.
    return 4 * n + sum(x * x for x in twice_column_mass) - sum_row_norms


def check_permutations():
    for n in range(1, 9):
        for causal in (False, True):
            total = sum(permutation_risk_numerator(order, causal)
                        for order in permutations(range(n)))
            actual = Fraction(total, 4 * n**2 * factorial(n))
            assert actual == hardmax_risk(n, causal), (n, causal, actual)
    print("Both finite hardmax risks match exact permutation averages for n=1,...,8.")


def check_record_moments():
    def beta_integral(a, b):
        return Fraction(factorial(a) * factorial(b), factorial(a + b + 1))

    mean = beta_integral(2, 0) / (1 - beta_integral(0, 2))
    second = (beta_integral(4, 0) + 2 * beta_integral(2, 2) * mean) / (
        1 - beta_integral(0, 4)
    )
    assert (mean, second, mean / 2, (second - mean**2) / 8) == (
        Fraction(1, 2), Fraction(7, 24), Fraction(1, 4), Fraction(1, 192)
    )
    print("Record recursion gives E[W]=1/4 and Var(W)=1/192 exactly.")


def check_stein():
    # The difference between the two projections is N(0,2).
    for t in (0.03, 0.4, 1, 5, 24):
        def integrand(d):
            signed_mass = np.tanh(t * d / 2)
            participation = (1 + signed_mass**2) / 2
            return (participation + d * signed_mass / (2 * t)) * exp(-d*d/4) / sqrt(pi)

        assert abs(quad(integrand, 0, np.inf, epsabs=1e-11)[0] - 1) < 1e-9
    print("Two-key Gaussian quadrature satisfies the finite-temperature Stein identity.")


def row_limit(c, rank):
    x = 1 / (2 * c**2)
    if rank == 1:
        inverse_moment = exp1(x) / sqrt(2*pi)
    else:
        inverse_moment = gamma((rank-1)/2) * gammaincc((rank-1)/2, x) / (
            sqrt(2) * gamma(rank/2)
        )
    return gammaincc(rank/2, x) - inverse_moment / c


def check_geometry():
    for r in range(1, 6):
        for c in (0.3, 0.8, 1.2, 3):
            integral = quad(lambda x: (1-1/(c*x))*chi.pdf(x, r), 1/c, np.inf)[0]
            assert abs(row_limit(c, r) - integral) < 1e-9
        # n=1/survival(z). Evaluate the exact shell mean without rounding n.
        z, shift = 30, 1.0
        log_shell = chi.logsf(z-shift/z, r) - norm.logsf(z) - (r-1)*log(z)
        shell_limit = sqrt(2*pi)*exp(shift) / (2**(r/2-1)*gamma(r/2))
        assert abs(exp(log_shell) / shell_limit - 1) < 0.012
        if r == 1:
            continue
        # Change variables v=sqrt(log n)*tan(theta/2) in the angular bound.
        angular_density = 2*gamma(r/2) / (sqrt(pi)*gamma((r-1)/2))
        log_n = 100_000
        angular = angular_density * 2**(r-1) * quad(
            lambda v: exp(-v*v)*v**(r-2)/(1+v*v/log_n)**(r-1), 0, 20
        )[0]
        angular_limit = 2**(r-1)*gamma(r/2)/sqrt(pi)
        assert abs(angular/angular_limit-1) < 1e-4
    print("Row limit, extreme-shell counts, and angular integrals checked in ranks 1 through 5.")


def extremal_covariance(q):
    # Integrate the joint distribution directly, without the derivative C'(q).
    low = quad(lambda k: log1p(q*k)/k, 0, 1)[0]
    high = quad(lambda y: log1p(q*y/(q+(1-q)*y))/y, 0, 1)[0]
    return low + high


def check_aligned_variances():
    full = extremal_covariance(1) / 4
    causal = quad(extremal_covariance, 0, 1, epsabs=1e-10)[0] / 4
    assert abs(full - pi*pi/24) < 1e-9
    assert abs(causal - 0.25) < 1e-9
    print(f"Aligned values, (log n) E[pooled mean squared]: full {full:.9f}, causal {causal:.9f}.")


def shared_key_risks(n, rank, rng):
    # One token has independent query, key, and scalar value coordinates.
    # Both masks reuse the entire key array. Gaussian values are averaged exactly.
    keys = rng.standard_normal((n, rank))
    queries = rng.standard_normal((n, rank))
    key_indices = np.arange(n)
    full_counts = np.zeros(n, dtype=int)
    causal_counts = np.zeros(n, dtype=int)
    for start in range(0, n, 128):
        stop = min(start + 128, n)
        scores = np.einsum("id,jd->ij", queries[start:stop], keys)
        full_counts += np.bincount(scores.argmax(axis=1), minlength=n)
        scores[key_indices > np.arange(start, stop)[:, None]] = -np.inf
        causal_counts += np.bincount(scores.argmax(axis=1), minlength=n)
    return (np.sum(full_counts**2)/n**2, np.sum(causal_counts**2)/n**2)


def softmax_risks(tokens, strength):
    """Conditional pooled and individual risks for B=I including the query token."""
    n = len(tokens)
    key_indices = np.arange(n)
    columns = np.zeros((2, n))
    row_squared_norms = np.zeros(2)
    for start in range(0, n, 128):
        stop = min(start + 128, n)
        scores = strength * np.einsum("id,jd->ij", tokens[start:stop], tokens)
        for mask in range(2):
            if mask == 1:
                scores[key_indices > np.arange(start, stop)[:, None]] = -np.inf
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            weights /= weights.sum(axis=1, keepdims=True)
            columns[mask] += weights.sum(axis=0)
            row_squared_norms[mask] += np.einsum("ij,ij->", weights, weights)
    pooled = np.einsum("ij,ij->i", columns, columns) / n**2
    individual = row_squared_norms / n
    assert np.all(pooled <= individual + 1e-12)
    return np.stack((pooled, individual), axis=1)


def check_uniform_rows():
    for n in (1, 2, 17, 130):
        actual = softmax_risks(np.zeros((n, 1)), 0)
        harmonic = sum(1/k for k in range(1, n + 1))
        expected = [[1/n, 1/n], [(2*n-harmonic)/n**2, harmonic/n]]
        np.testing.assert_allclose(actual, expected, rtol=1e-13)
    print("Masked and full softmax implementations reproduce all uniform-weight risks.")


def finite_softmax_study():
    rng = np.random.default_rng(923764)
    replicates = 64
    print("B=I, H_n=sqrt(2 log n), independent marks. Estimates with Monte Carlo SE.")
    print("n    rank mask      pooled (SE)        individual (SE)      row limit")
    for n in (256, 1024):
        for rank in (1, 3):
            samples = np.array([
                softmax_risks(rng.standard_normal((n, rank)), sqrt(2*log(n)))
                for _ in range(replicates)
            ])
            means = samples.mean(axis=0)
            errors = samples.std(axis=0, ddof=1) / sqrt(replicates)
            for mask, name in enumerate(("full", "causal")):
                print(f"{n:<4} {rank:>4} {name:<6} "
                      f"{means[mask, 0]:.5f} ({errors[mask, 0]:.5f})  "
                      f"{means[mask, 1]:.5f} ({errors[mask, 1]:.5f})  "
                      f"{row_limit(1, rank):.5f}")


def plot(path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import ScalarFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.85), layout="constrained")
    strengths = np.geomspace(0.16, 8, 180)
    for rank, color in ((1, "#355b7d"), (2, "#a44829"), (3, "#23795f")):
        left.plot(strengths, row_limit(strengths, rank), color=color, label=f"Rank {rank}")
    left.set(xscale="log", xticks=[0.25, 0.5, 1, 2, 4, 8], ylim=(0, 1),
             title="Limiting row risk", xlabel=r"$H_n/\sqrt{2\log n}$", ylabel=r"$q_c(B)$")
    left.xaxis.set_major_formatter(ScalarFormatter())
    left.legend(frameon=False)
    lengths = [64, 128, 256, 512, 1024, 2048]
    rng = np.random.default_rng(53479)
    means, errors = [], []
    for n in lengths:
        samples = np.array([shared_key_risks(n, 3, rng) for _ in range(80)])
        means.append(samples.mean(axis=0))
        errors.append(samples.std(axis=0, ddof=1)/sqrt(len(samples)))
    for col, (mask, style, marker) in enumerate((("Full", "-", "o"), ("Causal", "--", "s"))):
        right.plot(lengths, [float(hardmax_risk(n, bool(col))) for n in lengths],
                   style, color="#355b7d", label=f"{mask}, rank 1 (exact)")
        right.errorbar(lengths, np.array(means)[:, col], yerr=1.96*np.array(errors)[:, col],
                       fmt=marker+style, color="#23795f", capsize=2, markersize=3,
                       label=f"{mask}, rank 3 (MC)")
    right.set(xscale="log", xticks=[64, 256, 1024, 2048], ylim=(0, 0.64),
              xlabel="Context length", ylabel=r"$\mathbb{E} P_n$", title="Pooling with shared keys, hardmax")
    right.xaxis.set_major_formatter(ScalarFormatter())
    right.legend(frameon=False, fontsize=7, ncol=2, loc="upper center",
                 columnspacing=0.7, handlelength=1.5)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.5, color="#dce2e5")
    fig.savefig(path, metadata={"Title": "Growing score strength and pooling with shared Gaussian keys"})
    plt.close(fig)
    print(f"Rank-3 hardmax at n={lengths[-1]}, means {means[-1]}, Monte Carlo SE {errors[-1]}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="generate Fig. 2 including its seeded simulation")
    parser.add_argument("--softmax", action="store_true",
                        help="reproduce the finite-temperature shared-context estimates")
    args = parser.parse_args()
    check_permutations()
    check_record_moments()
    check_stein()
    check_geometry()
    check_aligned_variances()
    check_uniform_rows()
    if args.softmax:
        finite_softmax_study()
    if args.plot:
        plot(args.plot)


if __name__ == "__main__":
    main()
