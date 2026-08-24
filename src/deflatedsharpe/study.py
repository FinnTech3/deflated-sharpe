"""The demonstration: search a family of rules, then charge the winner.

This is the honest-backtest instinct turned on the search itself. That project
charged a strategy for what a real trade would cost; this one charges it for the
fact that it was the best of many. The procedure is the one everyone runs: build
a grid of trading rules across a handful of liquid names, rank them by Sharpe,
keep the winner, and admire its backtest. Then it asks the two questions that
backtest never does. Given the size of the search, is the winner's Sharpe better
than the best a search that size would throw up by luck alone? And across all the
ways of splitting the history, does the in-sample winner stay good out of sample?
"""

from __future__ import annotations

from dataclasses import dataclass

from .metrics import deflated_sharpe_ratio, expected_maximum_sharpe
from .pbo import probability_of_overfitting
from .stats import kurtosis, mean, sharpe, skewness, stdev
from .strategies import TRADING_DAYS, build_family, load_prices


@dataclass(frozen=True)
class SearchResult:
    n_strategies: int
    n_days: int
    best_label: str
    best_sharpe_annual: float
    best_sharpe_daily: float
    benchmark_sharpe_annual: float
    deflated_sharpe: float
    probability_of_overfitting: float
    median_logit: float


def run_search(symbols: tuple[str, ...] = ("SPY", "AAPL", "MSFT", "KO"), n_blocks: int = 16):
    """Pool a grid of rules across several names, pick the best by Sharpe, and
    measure whether the winner survives the two charges."""
    prices = load_prices()

    matrix = None
    labels: list[str] = []
    for symbol in symbols:
        asset_matrix, asset_labels = build_family(prices[symbol])
        labels.extend(f"{symbol}:{name}" for name in asset_labels)
        if matrix is None:
            matrix = [row[:] for row in asset_matrix]
        else:
            for t in range(len(matrix)):
                matrix[t].extend(asset_matrix[t])

    n_days = len(matrix)
    n_strategies = len(labels)

    daily_sharpes = [
        sharpe([matrix[t][s] for t in range(n_days)]) for s in range(n_strategies)
    ]
    best = max(range(n_strategies), key=lambda s: daily_sharpes[s])
    best_returns = [matrix[t][best] for t in range(n_days)]
    root = TRADING_DAYS ** 0.5

    # Deflate for the size of the search. The spread of Sharpes across the trials
    # sets the scale of the luck; the number of trials sets how far the maximum of
    # that luck reaches.
    sharpe_variance = stdev(daily_sharpes, ddof=1) ** 2
    dsr = deflated_sharpe_ratio(
        observed_sharpe=daily_sharpes[best],
        n_observations=n_days,
        sharpe_variance=sharpe_variance,
        n_trials=n_strategies,
        skew=skewness(best_returns),
        kurt=kurtosis(best_returns),
    )
    benchmark = expected_maximum_sharpe(sharpe_variance, n_strategies)

    pbo = probability_of_overfitting(matrix, n_blocks=n_blocks)

    return SearchResult(
        n_strategies=n_strategies,
        n_days=n_days,
        best_label=labels[best],
        best_sharpe_annual=daily_sharpes[best] * root,
        best_sharpe_daily=daily_sharpes[best],
        benchmark_sharpe_annual=benchmark * root,
        deflated_sharpe=dsr,
        probability_of_overfitting=pbo.pbo,
        median_logit=pbo.median_logit,
    ), matrix, daily_sharpes, pbo
