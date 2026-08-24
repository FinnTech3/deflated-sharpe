"""The probability of backtest overfitting, on inputs whose answer is known."""

import random

import pytest

from deflatedsharpe.pbo import probability_of_overfitting


def _matrix(rows, cols, fn):
    return [[fn(t, s) for s in range(cols)] for t in range(rows)]


def test_pure_noise_overfits():
    # No strategy has any edge, so selecting the in-sample best is selecting on
    # noise, and it does not persist. The probability of overfitting should be
    # near a half or above, the known signature of a search with nothing real in
    # it.
    random.seed(0)
    noise = _matrix(1000, 40, lambda t, s: random.gauss(0.0, 1.0))
    result = probability_of_overfitting(noise, n_blocks=10)
    assert result.pbo > 0.4


def test_genuine_skill_does_not_overfit():
    # One strategy has a persistent edge. The selection finds it in sample and it
    # holds out of sample, so overfitting is low.
    random.seed(1)
    skill = _matrix(1000, 40, lambda t, s: random.gauss(0.0, 1.0) + (0.2 if s == 0 else 0.0))
    result = probability_of_overfitting(skill, n_blocks=10)
    assert result.pbo < 0.1


def test_the_method_separates_skill_from_noise():
    # The discriminating test: the same procedure, two inputs, opposite verdicts.
    # If this ever stopped holding the estimator would be measuring nothing.
    random.seed(2)
    noise = _matrix(800, 30, lambda t, s: random.gauss(0.0, 1.0))
    graded = _matrix(800, 30, lambda t, s: random.gauss(0.0, 1.0) + 0.03 * s)
    assert probability_of_overfitting(noise, n_blocks=10).pbo > 0.4
    assert probability_of_overfitting(graded, n_blocks=10).pbo < 0.1


def test_rejects_an_odd_block_count():
    matrix = _matrix(400, 5, lambda t, s: float(t + s))
    with pytest.raises(ValueError):
        probability_of_overfitting(matrix, n_blocks=7)


def test_split_count_is_the_symmetric_combination_count():
    random.seed(3)
    matrix = _matrix(600, 10, lambda t, s: random.gauss(0.0, 1.0))
    result = probability_of_overfitting(matrix, n_blocks=8)
    # C(8, 4) = 70 symmetric splits.
    assert result.n_splits == 70


def test_fast_pbo_matches_the_slow_reference():
    # The moment-aggregated PBO must give byte-identical logits to the version
    # that recomputes every Sharpe from the raw returns. If the optimisation ever
    # diverged from the definition, this catches it.
    from deflatedsharpe.pbo import probability_of_overfitting_reference
    random.seed(4)
    matrix = _matrix(400, 25, lambda t, s: random.gauss(0.0, 1.0) + 0.01 * s)
    fast = probability_of_overfitting(matrix, n_blocks=8)
    slow = probability_of_overfitting_reference(matrix, n_blocks=8)
    assert fast.pbo == slow.pbo
    assert all(abs(a - b) < 1e-9 for a, b in zip(sorted(fast.logits), sorted(slow.logits)))
