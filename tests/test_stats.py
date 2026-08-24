"""The normal functions and the moments, against values a reader can verify."""

import math
import random

import pytest

from deflatedsharpe.stats import (
    kurtosis, mean, norm_cdf, norm_ppf, sharpe, skewness, stdev,
)


def test_norm_cdf_known_values():
    for x, expected in [
        (0.0, 0.5),
        (1.0, 0.8413447460685429),
        (-1.0, 0.15865525393145707),
        (1.959963984540054, 0.975),
        (-3.0, 0.0013498980316301035),
    ]:
        assert abs(norm_cdf(x) - expected) < 1e-12


def test_norm_ppf_inverts_the_cdf():
    for x in [-3.5, -1.0, -0.2, 0.0, 0.4, 1.0, 2.5, 3.7]:
        assert abs(norm_ppf(norm_cdf(x)) - x) < 1e-9


def test_norm_ppf_known_quantiles():
    assert abs(norm_ppf(0.975) - 1.959963984540054) < 1e-9
    assert abs(norm_ppf(0.5)) < 1e-12
    assert abs(norm_ppf(0.99) - 2.3263478740408408) < 1e-9


def test_norm_ppf_rejects_out_of_range():
    for p in [0.0, 1.0, -0.1, 1.2]:
        with pytest.raises(ValueError):
            norm_ppf(p)


def test_moments_on_a_known_series():
    values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
    assert abs(mean(values) - 5.0) < 1e-12
    assert abs(stdev(values, ddof=0) - 2.0) < 1e-12
    # symmetric-ish; check skew and kurtosis are finite and sane
    assert abs(skewness(values)) < 2.0
    assert 1.0 < kurtosis(values) < 6.0


def test_skew_sign_is_right():
    random.seed(1)
    right_tail = [random.expovariate(1.0) for _ in range(20000)]
    assert skewness(right_tail) > 1.0, "a right-skewed sample should read positive"


def test_sharpe_is_mean_over_sd():
    returns = [0.01, -0.02, 0.03, 0.00, 0.015]
    assert abs(sharpe(returns) - mean(returns) / stdev(returns, ddof=1)) < 1e-15
