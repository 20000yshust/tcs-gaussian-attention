"""Finite-length mean absolute pooled error of the Gaussian extremal head.

Run from the supplement root with NumPy and SciPy:
    OPENBLAS_NUM_THREADS=2 python scripts/finite_length.py --out data/finite-length.json
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit, roots_legendre


ABS_NORMAL = math.sqrt(2 / math.pi)
KEY_RADIUS = 10
QUERY_RADIUS = 8
LOG_CUTOFF = 30
DEFAULT_LENGTHS = (2**15, 2**16, 2**18, 2**19, 2**20)


def normal_nodes(left, right, panel_width, order):
    nodes, weights = roots_legendre(order)
    edges = np.linspace(left, right, 1 + math.ceil((right - left) / panel_width))
    half = (np.diff(edges) / 2)[:, None]
    x = (edges[:-1, None] + half * (1 + nodes)).ravel()
    w = (half * weights).ravel() * np.exp(-0.5 * x**2) / math.sqrt(2 * math.pi)
    return x, w


def mask_factors(n, deficit):
    """Return F(1-d) and F'(1-d) for the full and causal row mixtures."""
    if n == 1:
        return ((1., 0.), (1., 0.))
    with np.errstate(divide="ignore"):
        log_phi = np.log1p(-deficit)
    full = np.exp((n - 1) * log_phi)
    full_derivative = 1. if n == 2 else (n - 1) * np.exp((n - 2) * log_phi)

    y = n * deficit
    small = y < 0.02
    causal = np.empty_like(y)
    derivative = np.empty_like(y)
    regular = ~small
    causal[regular] = -np.expm1(n * log_phi[regular]) / y[regular]
    derivative[regular] = (causal[regular] - full[regular]) / deficit[regular]
    # F(1-d) = sum_k (-nd)^k binom(n,k+1) / n^(k+1).
    # Differentiate the same polynomial to avoid cancellation near d=0.
    coefficients = [1.]
    for k in range(1, min(n, 8)):
        coefficients.append(-coefficients[-1] * (1 - k / n) / (k + 1))
    near_zero = y[small]
    causal[small] = np.polynomial.polynomial.polyval(near_zero, coefficients)
    slopes = [-n * k * c for k, c in enumerate(coefficients) if k]
    derivative[small] = np.polynomial.polynomial.polyval(near_zero, slopes)
    return ((full, full_derivative), (causal, derivative))


def conditional_means(q, horizon, lengths, keys, probs, step, key_radius=KEY_RADIUS):
    # Divide all row weights by the self weight. The resulting log self weight is zero.
    log_ratio = horizon * q * (keys - q)
    max_log_ratio = max(0., horizon * q * (key_radius - q))
    lo = -math.ceil((LOG_CUTOFF + math.log(max(lengths)) + max_log_ratio) / step)
    hi = math.ceil(4 / step)
    grid = np.arange(lo, hi + 1) * step
    grid_weights = np.full(grid.size, step)
    grid_weights[[0, -1]] *= 0.5

    # Above 7 in log coordinates both Laplace kernels are zero in float64.
    a = np.exp(np.minimum(grid[:, None] + log_ratio, 7.))
    b_sq = a**2
    first = np.exp(-a)
    second = np.exp(-b_sq)
    # d = E[1-exp(-uW)] + E[exp(-uW) (1-exp(-t^2 W^2))].
    lost = -np.expm1(-a) @ probs
    deficit = lost[:, None] + (first * probs) @ (-np.expm1(-b_sq)).T
    np.clip(deficit, 0., 1., out=deficit)
    marked_key = (a * first * probs) @ (a * second).T

    self_a = np.exp(grid)
    left = grid_weights * np.exp(-self_a)
    right = grid_weights * np.exp(-self_a**2)
    other_term = (left[:, None] * right) * marked_key
    self_term = (left * self_a)[:, None] * (right * self_a)
    result = np.empty((len(lengths), 2))
    for i, n in enumerate(lengths):
        for j, (value, slope) in enumerate(mask_factors(n, deficit)):
            result[i, j] = np.sum(self_term * value + other_term * slope)
    return (2 * math.sqrt(2) / math.pi) * result


def evaluate(horizon, lengths, step, query_order, key_order, key_radius=KEY_RADIUS,
             query_radius=QUERY_RADIUS, query_panel_width=1.):
    keys, probs = normal_nodes(-key_radius, key_radius, 0.5, key_order)
    probs /= probs.sum()  # Law conditional on all non-self keys lying in range.
    queries, weights = normal_nodes(0., query_radius, query_panel_width, query_order)
    weights *= 2
    if horizon == 0:
        queries, weights = [0.], [1.]
    result = np.zeros((len(lengths), 2))
    for q, weight in zip(queries, weights):
        result += weight * conditional_means(q, horizon, lengths, keys, probs, step, key_radius)
    return result


def two_keys(horizon):
    queries, qw = normal_nodes(0., QUERY_RADIUS, 0.5, 24)
    keys, kw = normal_nodes(-KEY_RADIUS, KEY_RADIUS, 0.5, 24)
    other_weight = expit(horizon * queries[:, None] * (keys - queries[:, None]))
    full = ABS_NORMAL * (2 * qw) @ np.hypot(other_weight, 1 - other_weight) @ kw
    return np.array([full, (ABS_NORMAL + full) / 2])


def run(horizon, lengths):
    all_lengths = sorted(set(lengths) | {1, 2})
    meshes = [
        dict(step=0.40, query_order=5, key_order=8),
        dict(step=0.25, query_order=8, key_order=12),
        dict(step=0.16, query_order=12, key_order=18),
    ]
    estimates = [evaluate(horizon, all_lengths, **mesh) for mesh in meshes]
    # The direct harmonic-sum check is limited to the validation window.
    # The finite-strength quadrature itself never enumerates the causal prefixes.
    zero_lengths = [n for n in all_lengths if n <= max(DEFAULT_LENGTHS)]
    zero = evaluate(0., zero_lengths, **meshes[-1])
    reference = ABS_NORMAL * np.array([
        [1 / math.sqrt(n), np.mean(1 / np.sqrt(np.arange(1, n + 1)))]
        for n in zero_lengths
    ])
    fine = estimates[-1]
    indices = [all_lengths.index(n) for n in lengths]
    window_means = fine[indices]
    ratio = window_means[-1] / window_means[0]
    window = lengths[-1] / lengths[0]
    intervals = []
    for left, right, pair_ratio in zip(lengths[:-1], lengths[1:], window_means[1:] / window_means[:-1]):
        intervals.append({
            "lengths": [left, right], "ratio": pair_ratio.tolist(),
            "reduction_percent": (100 * (1 - pair_ratio)).tolist(),
            "exponent": (-np.log(pair_ratio) / math.log(right / left)).tolist(),
        })
    return {
        "horizon": horizon, "lengths": all_lengths, "window_lengths": lengths,
        "columns": ["full", "causal"], "key_radius": KEY_RADIUS,
        "query_radius": QUERY_RADIUS, "log_cutoff": LOG_CUTOFF,
        "grids": [dict(**mesh, means=arr.tolist()) for mesh, arr in zip(meshes, estimates)],
        "max_window_change_last_refinement": float(np.abs(fine[indices] - estimates[-2][indices]).max()),
        "zero_strength_check_lengths": zero_lengths,
        "max_zero_strength_error": float(np.abs(zero - reference).max()),
        "max_singleton_error": float(np.abs(fine[0] - ABS_NORMAL).max()),
        "max_two_key_error": float(np.abs(fine[1] - two_keys(horizon)).max()),
        "ratio": ratio.tolist(), "reduction_percent": (100 * (1 - ratio)).tolist(),
        "window_exponent": (-np.log(ratio) / math.log(window)).tolist(),
        "adjacent_windows": intervals,
        "pure_power_ratio": window**(-min(0.5, 1 / (1 + horizon**2))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=float, default=2.)
    parser.add_argument("--lengths", type=int, nargs="+", default=DEFAULT_LENGTHS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    lengths = sorted(set(args.lengths))
    if len(lengths) < 2 or lengths[0] < 1 or not (0 <= args.horizon < math.inf):
        parser.error("specify at least two distinct positive lengths and a finite nonnegative horizon")
    args.out.write_text(json.dumps(run(args.horizon, lengths), indent=2) + "\n")
