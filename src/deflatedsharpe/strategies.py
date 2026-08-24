"""A family of trading rules to search over, and the data behind it.

The point of the family is to be large and ordinary. These are the rules a person
tries first when they sit down to find a signal: moving-average crossovers over a
grid of windows, and trend-following rules that go long after a run up and short
after a run down. None is exotic and none is chosen in advance; the family is a
grid, and the search picks the winner. That is exactly the situation the deflated
Sharpe ratio and the probability of overfitting are built to judge.

Positions never use information from the day they are traded. The signal is formed
from prices up to yesterday's close, and it earns today's return. Getting this
wrong is the most common way a backtest invents performance, so it is done in one
place and only one place.
"""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "prices.json"
TRADING_DAYS = 252


def load_prices() -> dict[str, list[float]]:
    """The committed adjusted-close series, by symbol."""
    raw = json.loads(DATA.read_text())
    return {sym: raw[sym]["adjclose"] for sym in raw}


def daily_returns(prices: list[float]) -> list[float]:
    return [prices[i] / prices[i - 1] - 1.0 for i in range(1, len(prices))]


def _moving_average(prices: list[float], window: int) -> list[float | None]:
    out: list[float | None] = [None] * len(prices)
    running = 0.0
    for i, p in enumerate(prices):
        running += p
        if i >= window:
            running -= prices[i - window]
        if i >= window - 1:
            out[i] = running / window
    return out


def _crossover_positions(prices: list[float], fast: int, slow: int) -> list[int]:
    """Plus one when the fast average is above the slow, minus one when below,
    read from yesterday so today's return is earned without look-ahead."""
    fast_ma = _moving_average(prices, fast)
    slow_ma = _moving_average(prices, slow)
    positions = [0] * len(prices)
    for i in range(1, len(prices)):
        f, s = fast_ma[i - 1], slow_ma[i - 1]
        if f is None or s is None:
            positions[i] = 0
        else:
            positions[i] = 1 if f > s else -1
    return positions


def _momentum_positions(prices: list[float], lookback: int) -> list[int]:
    positions = [0] * len(prices)
    for i in range(1, len(prices)):
        if i - 1 - lookback >= 0:
            past = prices[i - 1] / prices[i - 1 - lookback] - 1.0
            positions[i] = 1 if past > 0 else -1
    return positions


def strategy_returns(prices: list[float], positions: list[int]) -> list[float]:
    """The daily return of holding ``positions`` in an asset with these prices.

    Position on day i multiplies the asset return from i-1 to i. The position was
    set from prices up to i-1, so no future information enters.
    """
    rets = daily_returns(prices)
    return [positions[i + 1] * rets[i] for i in range(len(rets))]


def build_family(prices: list[float]):
    """Every rule in the grid, as a returns matrix and matching labels.

    Returns ``(matrix, labels)`` where the matrix is time by strategy: each row a
    trading day, each column one rule's daily return. The grid is intentionally
    broad, a few hundred crossovers and a few dozen momentum lookbacks, so the
    search has plenty of variants to find a lucky winner among.
    """
    columns: list[list[float]] = []
    labels: list[str] = []

    fasts = list(range(5, 55, 5))
    slows = list(range(20, 210, 10))
    for fast in fasts:
        for slow in slows:
            if fast >= slow:
                continue
            positions = _crossover_positions(prices, fast, slow)
            columns.append(strategy_returns(prices, positions))
            labels.append(f"xover_{fast}_{slow}")

    for lookback in range(10, 260, 10):
        positions = _momentum_positions(prices, lookback)
        columns.append(strategy_returns(prices, positions))
        labels.append(f"mom_{lookback}")

    n_rows = len(columns[0])
    matrix = [[columns[s][t] for s in range(len(columns))] for t in range(n_rows)]
    return matrix, labels
