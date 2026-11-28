"""Independently minimize the Gaussian rate functions, optionally drawing Fig. 1."""

import argparse
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar


def free_energy(b):
    return 1 + b * b if b <= 1 else 2 * b


def minimize_on_intervals(function, endpoints):
    # Include each boundary and use a separate minimization inside each cell.
    cells = sorted(set(endpoints))
    candidates = [function(point) for point in cells]
    for left, right in zip(cells, cells[1:]):
        result = minimize_scalar(
            function,
            bounds=(left, right),
            method="bounded",
            options={"xatol": 1e-11},
        )
        if not result.success:
            raise RuntimeError(result.message)
        candidates.append(result.fun)
    return min(candidates)


def typical_row(horizon, power):
    if horizon == 0:
        return power

    def rate(b):
        return (b / horizon) ** 2 + power * (2 * free_energy(b) - free_energy(2 * b))

    return minimize_on_intervals(rate, [0, min(0.5, horizon), min(1, horizon), horizon])


def expected_row(horizon):
    if horizon == 0:
        return 1

    def query_rate(b):
        def key_rate(s):
            return s * s - 1 + 2 * max(0, free_energy(b) - 2 * b * s)

        cuts = [0, 3]
        if b > 0:
            cuts.append(min(3, free_energy(b) / (2 * b)))
        return (b / horizon) ** 2 + minimize_on_intervals(key_rate, cuts)

    return minimize_on_intervals(query_rate, [0, 1 / sqrt(3), 1, max(2, 2 * horizon)])


def expected_pool(horizon):
    if horizon == 0:
        return 1

    def key_rate(s):
        def query_rate(b):
            return (b / horizon) ** 2 + max(0, free_energy(b) - 2 * b * s)

        cuts = [0, 1, max(2, 2 * horizon)]
        if s > 1:
            cuts.append(1 / (s + sqrt(s * s - 1)))
        return s * s - 1 + 2 * minimize_on_intervals(query_rate, cuts)

    alpha = horizon * horizon / (1 + horizon * horizon)
    switch = 1 / sqrt(alpha * (2 - alpha))
    return minimize_on_intervals(key_rate, [0, 1, min(3, switch), 3])


def closed_expected(horizon, queries):
    critical = sqrt(queries / 2)
    if horizon <= critical:
        return 1
    return 2 * queries / (horizon**2 * (1 + sqrt(1 + 4 * queries / horizon**2)))


def plot(path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    horizon = np.linspace(0, 3.5, 500)
    panels = [
        (1, r"Individual token squared error", 1 / sqrt(2)),
        (2, r"Squared error of the pooled mean", 1),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True, layout="constrained")
    for ax, (queries, title, threshold) in zip(axes, panels):
        typical = np.minimum(1, 2 / (1 + (2 / queries) * horizon**2))
        expected = [closed_expected(h, queries) for h in horizon]
        ax.plot(horizon, typical, color="#196C85", linewidth=2, label="Typical context")
        ax.plot(horizon, expected, color="#9C3D23", linewidth=1.8, linestyle="--",
                label="Expectation")
        ax.axvline(threshold, color="#6E777A", linewidth=1, linestyle=":")
        ax.set(xlabel="Attention horizon $H$", title=title, xlim=(0, 3.5), ylim=(0, 1.07))
        ax.yaxis.set_major_locator(MultipleLocator(0.25))
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#DCE2E5", linewidth=0.5)
    axes[0].set_ylabel("Exponent in $n^{-\\gamma}$")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8)
    fig.savefig(path, metadata={"Title": "Gaussian attention context-length exponents"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="also write the phase diagram to this path")
    args = parser.parse_args()
    horizons = sorted(
        {0, 1 / sqrt(2), 1, 2, 4, *np.geomspace(0.05, 7, 66)}
        | {threshold + offset for threshold in (1 / sqrt(2), 1)
           for offset in (-1e-4, -1e-5, 1e-5, 1e-4)}
    )
    worst = [0.0] * 4
    for h in horizons:
        computed = (
            typical_row(h, 0.5),
            typical_row(h, 1),
            expected_row(h),
            expected_pool(h),
        )
        formulas = (
            min(0.5, 1 / (1 + h * h)),
            min(1, 2 / (1 + 2 * h * h)),
            closed_expected(h, 1),
            closed_expected(h, 2),
        )
        for i, (actual, formula) in enumerate(zip(computed, formulas)):
            worst[i] = max(worst[i], abs(actual - formula))
        assert all(abs(actual - formula) < 1e-7 for actual, formula in zip(computed, formulas)), (
            h, computed, formulas
        )
        assert formulas[1] + 1e-10 >= formulas[2]
        assert 2 * formulas[0] + 1e-10 >= formulas[3]
    print(f"Verified four variational formulas at {len(horizons)} horizons.")
    print("Maximum numerical deviations:", ", ".join(f"{error:.3g}" for error in worst))
    if args.plot:
        plot(args.plot)


if __name__ == "__main__":
    main()
