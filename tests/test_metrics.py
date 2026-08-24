"""The probabilistic and deflated Sharpe ratios."""

import math

from deflatedsharpe.metrics import (
    deflated_sharpe_ratio, expected_maximum_sharpe, probabilistic_sharpe_ratio,
)
from deflatedsharpe.stats import norm_cdf


def test_psr_matches_its_gaussian_closed_form():
    # With no skew and Gaussian kurtosis the probabilistic Sharpe ratio is the
    # normal CDF of the observed Sharpe scaled by the root track length, over the
    # one-plus-half-Sharpe-squared denominator. This is the exact identity, not
    # the small-Sharpe simplification.
    sr, n = 0.12, 500
    denom = math.sqrt(1.0 + 0.5 * sr ** 2)
    expected = norm_cdf(sr * math.sqrt(n - 1) / denom)
    assert abs(probabilistic_sharpe_ratio(sr, n, 0.0, 0.0, 3.0) - expected) < 1e-12


def test_psr_rises_with_track_length():
    # The same Sharpe is more convincing over a longer record.
    short = probabilistic_sharpe_ratio(0.1, 100)
    long = probabilistic_sharpe_ratio(0.1, 2000)
    assert long > short


def test_negative_skew_and_fat_tails_lower_the_psr():
    # Real strategies have both, and both should make a Sharpe less believable.
    plain = probabilistic_sharpe_ratio(0.1, 1000, 0.0, 0.0, 3.0)
    nastier = probabilistic_sharpe_ratio(0.1, 1000, 0.0, -0.5, 6.0)
    assert nastier < plain


def test_expected_maximum_grows_with_the_number_of_trials():
    values = [expected_maximum_sharpe(1.0, n) for n in (2, 10, 100, 1000)]
    assert values == sorted(values)
    # The expected maximum of a million standard normals is about 4.75; the
    # two-term expansion the paper uses should land near it.
    assert 4.5 < expected_maximum_sharpe(1.0, 1_000_000) < 5.0


def test_deflated_sharpe_is_a_half_at_the_search_luck_benchmark():
    # A strategy whose Sharpe is exactly what the best of N trials would give
    # under no skill is a coin toss: the deflated Sharpe is one half.
    variance, trials = 0.02, 500
    benchmark = expected_maximum_sharpe(variance, trials)
    dsr = deflated_sharpe_ratio(benchmark, 1000, variance, trials)
    assert abs(dsr - 0.5) < 1e-6


def test_a_bigger_search_makes_the_same_sharpe_less_impressive():
    # The deflated Sharpe of a fixed observed Sharpe falls as the search grows.
    small = deflated_sharpe_ratio(0.15, 1000, 0.02, 10)
    large = deflated_sharpe_ratio(0.15, 1000, 0.02, 5000)
    assert large < small
