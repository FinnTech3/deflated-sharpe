"""The probability of backtest overfitting, by combinatorially symmetric
cross-validation.

The deflated Sharpe ratio charges a single chosen strategy for the size of the
search. The probability of backtest overfitting (Bailey, Borwein, Lopez de Prado
and Zhu) asks a complementary question about the whole selection procedure: if I
pick the best strategy in sample, how often does it turn out below average out of
sample? A procedure that mostly selects strategies which then disappoint is
overfitting, whatever the winner's in-sample Sharpe looks like.

The method needs no assumptions about the return distribution. Split the track
into an even number of equal blocks, and for every way of choosing half the
blocks as in-sample and the other half as out-of-sample, rank the strategies in
sample, take the best, and look up where it lands out of sample. The probability
of overfitting is the fraction of splits in which the in-sample best falls in the
bottom half out of sample.

Using every symmetric split rather than one arbitrary cut is what makes the
estimate stable, but it is also many splits: sixteen blocks give nearly thirteen
thousand. Recomputing every strategy's Sharpe on every split from its returns
would be billions of operations. Because a Sharpe ratio is built from the count,
the sum and the sum of squares of the returns, and those are additive across
blocks, the per-block moments are computed once and then aggregated per split.
That is exact, not an approximation, and it is what makes sixteen blocks
tractable. A slow reference that recomputes from the raw returns is kept for the
differential test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations

from .stats import sharpe


@dataclass(frozen=True)
class PboResult:
    pbo: float                      # probability of backtest overfitting
    logits: list[float]             # one relative-rank logit per split
    n_splits: int
    n_strategies: int
    # The in-sample winner's own Sharpe, in sample and then out of sample, one
    # pair per split. The gap between the two, high in sample and scattered
    # around zero out of sample, is the picture of overfitting.
    is_best_sharpe: list[float] = field(default_factory=list)
    oos_best_sharpe: list[float] = field(default_factory=list)

    @property
    def median_logit(self) -> float:
        ordered = sorted(self.logits)
        n = len(ordered)
        return ordered[n // 2] if n % 2 else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])


def _blocks(n_rows: int, n_blocks: int) -> list[list[int]]:
    """Contiguous row-index blocks, so a block is a stretch of time and the
    in-sample and out-of-sample halves resemble fitting one period and trading
    another."""
    edges = [round(i * n_rows / n_blocks) for i in range(n_blocks + 1)]
    return [list(range(edges[i], edges[i + 1])) for i in range(n_blocks)]


def _block_moments(matrix, blocks):
    """Per block and per strategy: (count, sum, sum of squares). These aggregate
    additively, so any union of blocks yields a Sharpe without touching the raw
    returns again."""
    n_strategies = len(matrix[0])
    moments = []
    for block in blocks:
        count = len(block)
        sums = [0.0] * n_strategies
        sqs = [0.0] * n_strategies
        for r in block:
            row = matrix[r]
            for s in range(n_strategies):
                v = row[s]
                sums[s] += v
                sqs[s] += v * v
        moments.append((count, sums, sqs))
    return moments


def _sharpe_from_moments(count: int, total: float, total_sq: float) -> float:
    if count < 2:
        return 0.0
    m = total / count
    var = (total_sq - count * m * m) / (count - 1)
    if var <= 0.0:
        return 0.0
    return m / math.sqrt(var)


def probability_of_overfitting(
    returns_matrix: list[list[float]],
    n_blocks: int = 16,
) -> PboResult:
    """Estimate the PBO of selecting the highest-Sharpe strategy.

    ``returns_matrix`` is time by strategy. ``n_blocks`` must be even; the default
    of sixteen gives twelve thousand-odd symmetric splits.
    """
    n_rows = len(returns_matrix)
    n_strategies = len(returns_matrix[0])
    if n_blocks % 2 != 0:
        raise ValueError("the number of blocks must be even")
    if n_strategies < 2:
        raise ValueError("need at least two strategies to rank")
    if n_rows < n_blocks * 2:
        raise ValueError("not enough observations for this many blocks")

    blocks = _blocks(n_rows, n_blocks)
    moments = _block_moments(returns_matrix, blocks)
    total = [
        (sum(m[0] for m in moments),
         [sum(m[1][s] for m in moments) for s in range(n_strategies)],
         [sum(m[2][s] for m in moments) for s in range(n_strategies)])
    ][0]

    half = n_blocks // 2
    logits: list[float] = []
    is_best_sharpe: list[float] = []
    oos_best_sharpe: list[float] = []
    overfit = 0
    for chosen in combinations(range(n_blocks), half):
        is_count = sum(moments[b][0] for b in chosen)
        oos_count = total[0] - is_count
        is_sharpe, oos_sharpe = [], []
        for s in range(n_strategies):
            is_sum = sum(moments[b][1][s] for b in chosen)
            is_sq = sum(moments[b][2][s] for b in chosen)
            is_sharpe.append(_sharpe_from_moments(is_count, is_sum, is_sq))
            oos_sharpe.append(
                _sharpe_from_moments(oos_count, total[1][s] - is_sum, total[2][s] - is_sq)
            )

        best = max(range(n_strategies), key=lambda s: is_sharpe[s])
        is_best_sharpe.append(is_sharpe[best])
        oos_best_sharpe.append(oos_sharpe[best])
        rank = _relative_rank(oos_sharpe, best)
        rank = min(max(rank, 1.0 / (n_strategies + 1)), n_strategies / (n_strategies + 1))
        logit = math.log(rank / (1.0 - rank))
        logits.append(logit)
        if logit <= 0.0:
            overfit += 1

    return PboResult(
        pbo=overfit / len(logits),
        logits=logits,
        n_splits=len(logits),
        n_strategies=n_strategies,
        is_best_sharpe=is_best_sharpe,
        oos_best_sharpe=oos_best_sharpe,
    )


def _relative_rank(values: list[float], index: int) -> float:
    target = values[index]
    below = sum(1 for v in values if v < target)
    equal = sum(1 for v in values if v == target)
    return (below + 0.5 * equal) / len(values)


def probability_of_overfitting_reference(
    returns_matrix: list[list[float]],
    n_blocks: int = 16,
) -> PboResult:
    """A slow, obviously correct PBO that recomputes each Sharpe from the raw
    returns on each split. Used only to check the fast version agrees."""
    n_rows = len(returns_matrix)
    n_strategies = len(returns_matrix[0])
    blocks = _blocks(n_rows, n_blocks)
    half = n_blocks // 2
    everything = set(range(n_blocks))
    logits, overfit = [], 0
    for chosen in combinations(range(n_blocks), half):
        is_rows = [r for b in chosen for r in blocks[b]]
        oos_rows = [r for b in (everything - set(chosen)) for r in blocks[b]]
        is_perf = [sharpe([returns_matrix[r][s] for r in is_rows]) for s in range(n_strategies)]
        oos_perf = [sharpe([returns_matrix[r][s] for r in oos_rows]) for s in range(n_strategies)]
        best = max(range(n_strategies), key=lambda s: is_perf[s])
        rank = _relative_rank(oos_perf, best)
        rank = min(max(rank, 1.0 / (n_strategies + 1)), n_strategies / (n_strategies + 1))
        logit = math.log(rank / (1.0 - rank))
        logits.append(logit)
        if logit <= 0.0:
            overfit += 1
    return PboResult(pbo=overfit / len(logits), logits=logits,
                     n_splits=len(logits), n_strategies=n_strategies)
