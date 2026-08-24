"""The probabilistic and deflated Sharpe ratios.

A Sharpe ratio computed from a finite track record is an estimate, and a noisy
one. The probabilistic Sharpe ratio (Bailey and Lopez de Prado) asks a sharper
question than "is the Sharpe high": given the length of the track and the shape
of its returns, what is the probability the true Sharpe exceeds a benchmark. Fat
tails and negative skew, which real strategies have, make that probability lower
than the point estimate suggests.

The deflated Sharpe ratio goes further and charges the strategy for the search
that found it. If a thousand variants were tried and the best kept, the best
Sharpe is high partly because it is the maximum of a thousand noisy draws, not
because the strategy is good. The deflation sets the benchmark to the Sharpe you
would expect to see as that maximum under no skill at all, and asks whether the
observed Sharpe clears it. A strategy that only looks good because it won a large
search does not.
"""

from __future__ import annotations

import math

from .stats import EULER_MASCHERONI, kurtosis, norm_cdf, norm_ppf, sharpe, skewness


def probabilistic_sharpe_ratio(
    observed_sharpe: float,
    n_observations: int,
    benchmark_sharpe: float = 0.0,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """The probability the true per-observation Sharpe exceeds ``benchmark``.

    All Sharpe ratios here are per observation, not annualised, and the skew and
    kurtosis are of the return series. With Gaussian returns (skew 0, kurtosis 3)
    this collapses to the normal CDF of the observed Sharpe scaled by the root of
    the track length, which is the closed form the tests check against.
    """
    if n_observations < 2:
        raise ValueError("need at least two observations")
    denominator = math.sqrt(
        1.0 - skew * observed_sharpe + (kurt - 1.0) / 4.0 * observed_sharpe ** 2
    )
    z = (observed_sharpe - benchmark_sharpe) * math.sqrt(n_observations - 1) / denominator
    return norm_cdf(z)


def expected_maximum_sharpe(sharpe_variance: float, n_trials: int) -> float:
    """The Sharpe you should expect as the best of ``n_trials`` under no skill.

    This is the maximum of many independent standard-normal draws, scaled by the
    spread of Sharpe estimates across the trials. The expected maximum of N
    standard normals is close to the two-term expansion below, which is the form
    the deflated Sharpe paper uses.
    """
    if n_trials < 1:
        raise ValueError("need at least one trial")
    if n_trials == 1:
        return 0.0
    if sharpe_variance < 0:
        raise ValueError("variance cannot be negative")
    gamma = EULER_MASCHERONI
    term = (1.0 - gamma) * norm_ppf(1.0 - 1.0 / n_trials) + gamma * norm_ppf(
        1.0 - 1.0 / (n_trials * math.e)
    )
    return math.sqrt(sharpe_variance) * term


def deflated_sharpe_ratio(
    observed_sharpe: float,
    n_observations: int,
    sharpe_variance: float,
    n_trials: int,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """The probabilistic Sharpe ratio against the deflated benchmark.

    The benchmark is the expected best Sharpe from a search of this size under no
    skill, so the deflated Sharpe is the probability the observed Sharpe is
    better than search luck alone would produce. A value near one is a strategy
    that survives the charge; a value near a half is one that does not.
    """
    benchmark = expected_maximum_sharpe(sharpe_variance, n_trials)
    return probabilistic_sharpe_ratio(
        observed_sharpe, n_observations, benchmark, skew, kurt
    )


def sharpe_with_moments(returns: list[float]) -> tuple[float, float, float]:
    """Convenience: the per-observation Sharpe, skew and kurtosis of a series."""
    return sharpe(returns), skewness(returns), kurtosis(returns)
